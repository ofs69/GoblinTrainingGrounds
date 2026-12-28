"""Expose reusable spatial features in a single CPU head graph."""
import numpy as np
from onnx import TensorProto, helper, numpy_helper


def _cache_marginals(g, index, channels):
    """Replace each centroid with its marginal until the prefix is joined."""
    inputs = []
    centers = []
    # The final dot products for the spatial centroids can change rounding
    # with batch size and the ORT thread pool. Cache their 1-D marginals,
    # then do both dot products at the original full window width.
    for n in g.node[:index]:
        equation = next((a.s for a in n.attribute if a.name == "equation"), None)
        if equation not in (b"bhij,i->bh", b"bhij,j->bh"):
            inputs.append(n)
            continue
        axis = 3 if equation == b"bhij,i->bh" else 2
        tag = f"centroid_{axis}"
        coords = next(t for t in g.initializer if t.name == n.input[1])
        value = next(v for v in g.value_info if v.name == n.output[0])
        heads = value.type.tensor_type.shape.dim[1].dim_value
        width, = coords.dims
        centers.append((tag, heads, width, n.input[1]))
        g.initializer.append(numpy_helper.from_array(np.array([axis], np.int64),
                                                     tag + "_axis"))
        inputs.extend([
            helper.make_node("ReduceSum", [n.input[0], tag + "_axis"], [tag + "_sum"],
                             keepdims=0),
            helper.make_node("Flatten", [tag + "_sum"], list(n.output), axis=1),
        ])

    if not centers:
        return inputs, [], channels
    join = []
    if [c[0] for c in centers] != ["centroid_3", "centroid_2"]:
        raise ValueError("unexpected attention centroid order")
    # Channel order from JepaModel.frontend: pooled features, mass,
    # y, x, and optionally the cut flag.
    cut = int(any(v.name == "cut" for v in g.input))
    sizes = [channels - sum(h for _, h, _, _ in centers) - cut]
    sizes += [h * w for _, h, w, _ in centers]
    parts = ["features", "y_marginal", "x_marginal"]
    if cut:
        sizes.append(1)
        parts.append("window_cut")
    channels = sum(sizes)
    g.initializer.append(numpy_helper.from_array(np.array(sizes, np.int64),
                                                 "pooled_sizes"))
    join.append(helper.make_node("Split", ["pooled", "pooled_sizes"], parts, axis=1))
    restored = ["features"]
    for (tag, h, w, coords), part in zip(centers, parts[1:3], strict=True):
        g.initializer.append(numpy_helper.from_array(np.array([-1, h, w], np.int64),
                                                     tag + "_shape"))
        join.extend([
            helper.make_node("Transpose", [part], [tag + "_rows"], perm=[0, 2, 1]),
            helper.make_node("Reshape", [tag + "_rows", tag + "_shape"], [tag + "_grid"]),
            helper.make_node("Einsum", [tag + "_grid", coords], [tag + "_value"],
                             equation="bhi,i->bh"),
            helper.make_node("Transpose", [tag + "_value"], [tag + "_cols"], perm=[1, 0]),
            helper.make_node("Unsqueeze", [tag + "_cols", "batch_axis"], [tag]),
        ])
        restored.append(tag)
    if cut:
        restored.append("window_cut")
    g.initializer.append(numpy_helper.from_array(np.array([0], np.int64), "batch_axis"))
    join.append(helper.make_node("Concat", restored, ["project_rows"], axis=1))
    return inputs, join, channels


def enable_pooled_prefix(m):
    """Expose the row-local features at the input to JepaModel.inp.

    The projection and all temporal operators still run across the exact
    original window. A zero-width default preserves two-input callers
    (auto-crop, older clients and the first or irregular window).
    """
    g = m.graph
    projections = [(i, n) for i, n in enumerate(g.node)
                   if n.op_type == "Conv" and n.input[1].endswith(".inp.weight")]
    if len(projections) != 1:
        raise ValueError("expected one head input projection")
    index, projection = projections[0]
    weights = next(t for t in g.initializer if t.name == projection.input[1])
    if len(weights.dims) != 3 or weights.dims[2] != 1:
        raise ValueError("the head input projection must be a pointwise Conv1d")
    channels = weights.dims[1]
    fresh = projection.input[0]
    inputs, join, channels = _cache_marginals(g, index, channels)
    g.input.append(helper.make_tensor_value_info(
        "pooled_prefix", TensorProto.FLOAT, [1, channels, "prefix"]))
    g.initializer.append(numpy_helper.from_array(
        np.empty((1, channels, 0), np.float32), "pooled_prefix"))
    g.output.append(helper.make_tensor_value_info(
        "pooled", TensorProto.FLOAT, [1, channels, "window"]))

    # The intermediate channel counts and downstream widths have changed.
    del g.value_info[:]
    for v in g.output:
        v.type.tensor_type.shape.dim[-1].dim_param = "window"
    projection.input[0] = "project_rows" if join else "pooled"
    inputs.append(helper.make_node(
        "Concat", ["pooled_prefix", fresh], ["pooled"], axis=2, name="pool_window"))
    inputs.extend(join)
    inputs.extend(g.node[index:])
    del g.node[:]
    g.node.extend(inputs)
