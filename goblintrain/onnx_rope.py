"""Rotate Q and K together while preserving the original packed attention input.

Arrange the projection columns once so the GPU reads adjacent pairs as two
contiguous arrays. Keep the traced trigonometry in ONNX: evaluating it on
the export CPU changes DirectML's rounding.
"""
from collections import Counter

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort


def _run(model, feeds):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(model.SerializeToString(), opts,
                                   providers=["CPUExecutionProvider"])
    return session.run(None, feeds)[0]


def _tables(extractor, producer, q, seq, dim, constants):
    """Reuse the first block's three angle tables, before repeat_interleave."""
    parts = producer(q, "Concat").input
    if len(parts) != 4:
        raise ValueError("expected three rotary axes and an unrotated tail")
    nodes, sources = [], []
    for i, trig in enumerate(("Cos", "Sin")):
        inputs, width = [], 0
        for axis, part in enumerate(parts[:3]):
            terms = producer(producer(part, "Cast").input[0], "Add").input
            table = producer(terms[i], "Mul").input[1]
            if table in extractor.initializers:
                # The exporter can fold small tables into repeated constants.
                a = numpy_helper.to_array(extractor.initializers[table])
                if not np.array_equal(a[:, ::2], a[:, 1::2]):
                    raise ValueError("expected paired rotary coefficients")
                name = f"rope_{trig}_{axis}"
                constants[name] = a[:, ::2]
                width += a.shape[1] // 2
            else:
                expanded = producer(table, "Reshape").input[0]
                repeated = producer(expanded, "Expand").input[0]
                name = producer(repeated, "Unsqueeze").input[0]
                producer(name, trig)
                sources.append(name)
                spec = extractor.value_infos[name].type.tensor_type
                height, cols = (d.dim_value for d in spec.shape.dim)
                if height != seq or not cols or spec.elem_type != TensorProto.FLOAT:
                    raise ValueError("unexpected rotary coefficient shape or type")
                width += cols
            inputs.append(name)
        # cos=1 and sin=0 rotate the last two pairs by zero.
        if not 0 < width < dim // 2:
            raise ValueError("unexpected rotary width")
        tail = f"rope_{trig}_tail"
        constants[tail] = np.full((seq, dim // 2 - width), 1 - i, np.float32)
        name = "rope_" + trig.lower()
        nodes.append(helper.make_node("Concat", inputs + [tail], [name + "_flat"], axis=1))
        nodes.append(helper.make_node("Reshape", [name + "_flat", "rope_angles"], [name]))
    return nodes, sources


def _rotary_nodes(src, dst):
    nodes = []

    def op(kind, inputs, *outputs, **attrs):
        names = [f"{dst}_{o}" for o in outputs] if outputs else [dst]
        nodes.append(helper.make_node(kind, inputs, names, name="node_" + names[0],
                                      **attrs))
        return names[0] if len(names) == 1 else names

    even, odd, v = op("Split", [src, "rope_thirds"], "even", "odd", "v", axis=2)
    x = op("Reshape", [even, "rope_pairs"], "x")
    y = op("Reshape", [odd, "rope_pairs"], "y")
    x = op("Cast", [x], "x32", to=TensorProto.FLOAT)
    y = op("Cast", [y], "y32", to=TensorProto.FLOAT)
    xc = op("Mul", [x, "rope_cos"], "xc")
    ys = op("Mul", [y, "rope_sin"], "ys")
    a = op("Sub", [xc, ys], "a")
    yc = op("Mul", [y, "rope_cos"], "yc")
    xs = op("Mul", [x, "rope_sin"], "xs")
    b = op("Add", [yc, xs], "b")
    a = op("Cast", [a], "a16", to=TensorProto.FLOAT16)
    b = op("Cast", [b], "b16", to=TensorProto.FLOAT16)
    a = op("Unsqueeze", [a, "rope_axis"], "au")
    b = op("Unsqueeze", [b, "rope_axis"], "bu")
    pairs = op("Concat", [a, b], "interleaved", axis=3)
    qk = op("Reshape", [pairs, "rope_qk"], "qk")
    qk = op("Transpose", [qk], "heads", perm=[1, 0, 2])
    q, k = op("Split", [qk, "rope_halves"], "q", "k", axis=0)

    # Keep the original rank and axis for the fp32 key reduction. Even a
    # mathematically equivalent layout can change fp16 rounding on the GPU.
    k = op("Reshape", [k, "rope_k_shape"], "k4")
    k32 = op("Cast", [k], "k32", to=TensorProto.FLOAT)
    mean = op("ReduceMean", [k32, "rope_tokens"], "mean", keepdims=1)
    mean = op("Cast", [mean], "mean16", to=TensorProto.FLOAT16)
    k = op("Sub", [k, mean], "centered")
    k = op("Reshape", [k, "rope_heads"], "k3")
    q = op("Mul", [q, "rope_scale"], "scaled")
    q = op("Transpose", [q], "qt", perm=[1, 0, 2])
    k = op("Transpose", [k], "kt", perm=[1, 0, 2])
    q = op("Reshape", [q, "rope_part"], "qu")
    k = op("Reshape", [k, "rope_part"], "ku")
    v = op("Reshape", [v, "rope_part"], "vu")
    op("Concat", [q, k, v], axis=3)
    return nodes


def _check_fixture(extractor, sources, nodes, init, linear, packed, shape, order):
    """Exercise all positions and large token-constant outliers on the CPU."""
    rng = np.random.default_rng(42)
    sample = rng.standard_normal(shape, dtype=np.float32)
    sample += rng.uniform(-300, 300, (shape[0], 1, *shape[2:]))
    sample = sample.astype(np.float16)
    if sources:
        tables = extractor.extract_model([], sources).graph
        init = list(tables.initializer) + init
        nodes = list(tables.node) + nodes
    check = helper.make_graph(nodes, "rotary", [extractor.value_infos[linear]],
                              [packed], initializer=init)
    candidate = helper.make_model(check, opset_imports=extractor.model.opset_import,
                                  ir_version=extractor.model.ir_version)
    projected = sample.reshape(*shape[:2], -1)[..., order]
    return sample, _run(candidate, {linear: projected})


def group_rotary(model):
    """Verify every packed block against its trace before applying the rewrite."""
    g = model.graph
    producers = {v: n for n in g.node for v in n.output}
    uses = Counter(v for n in g.node for v in n.input)
    uses.update(v.name for v in g.output)
    extractor = onnx.utils.Extractor(model)

    def producer(v, kind):
        n = producers.get(v)
        if n is None or n.op_type != kind:
            raise ValueError(f"expected {kind} producing {v} in packed attention")
        return n

    def unpack(v):
        return producer(producer(v, "Unsqueeze").input[0], "Transpose").input[0]

    replacements = {}
    projections = []
    for mha in g.node:
        if mha.op_type != "MultiHeadAttention":
            continue
        dst, = mha.input
        q, _, v = producer(dst, "Concat").input
        src = producer(producer(unpack(v), "Gather").input[0], "Transpose").input[0]
        linear = producer(src, "Reshape").input[0]
        product, bias = producer(linear, "Add").input
        _, weight = producer(product, "MatMul").input
        if any(uses[x] != 1 for x in (weight, bias, product, linear, src)):
            raise ValueError("cannot reorder a shared QKV projection")
        spec = extractor.value_infos[src].type.tensor_type
        shape = tuple(d.dim_value for d in spec.shape.dim)
        b, seq, three, heads, dim = shape
        if (spec.elem_type != TensorProto.FLOAT16 or b != 1 or three != 3
                or not seq or not heads or not dim or dim % 2):
            raise ValueError(f"unexpected fp16 QKV layout {shape}")
        size = heads * dim
        for name, rank in ((weight, 2), (bias, 1)):
            t = extractor.initializers.get(name)
            if t is None or len(t.dims) != rank or t.dims[-1] != 3 * size:
                raise ValueError("expected constant QKV weights and bias")
        projections.extend([weight, bias])
        packed = helper.make_tensor_value_info(
            dst, TensorProto.FLOAT16, [b, seq, heads, 3, dim])
        extractor.value_infos[dst] = packed
        nodes = _rotary_nodes(linear, dst)
        if not replacements:
            # The first third holds Q-even followed by K-even, the second
            # holds Q-odd followed by K-odd. V stays in its original order.
            indices = np.arange(3 * size)
            order = np.r_[indices[:2 * size:2], indices[1:2 * size:2], indices[2 * size:]]
            scale = producer(unpack(q), "Mul")
            constants = {
                "rope_scale": numpy_helper.to_array(extractor.initializers[scale.input[1]]),
                "rope_thirds": [size] * 3, "rope_halves": [heads, heads],
                "rope_angles": [seq, 1, dim // 2], "rope_pairs": [seq, 2 * heads, dim // 2],
                "rope_qk": [seq, 2 * heads, dim], "rope_heads": [heads, seq, dim],
                "rope_k_shape": [b, heads, seq, dim], "rope_part": [b, seq, heads, 1, dim],
                "rope_axis": [3], "rope_tokens": [-2],
            }
            tables, sources = _tables(extractor, producer, scale.input[0], seq, dim,
                                      constants)
            init = [numpy_helper.from_array(np.asarray(a), name)
                    for name, a in constants.items()]
            nodes = tables + nodes
            sample, expected = _check_fixture(extractor, sources, nodes, init,
                                               linear, packed, shape, order)
        if shape != sample.shape:
            raise ValueError("packed attention blocks have different shapes")
        original = extractor.extract_model([src], [dst])
        actual = _run(original, {src: sample})
        if not np.array_equal(actual, expected) or not np.isfinite(actual).all():
            raise ValueError(f"rotary rewrite changed the packed input to {mha.name}")
        replacements[dst] = nodes

    if not replacements:
        raise ValueError("expected packed attention in the encoder")
    for name in projections:
        t = extractor.initializers[name]
        data = np.take(numpy_helper.to_array(t), order, axis=-1)
        t.CopyFrom(numpy_helper.from_array(data, name))

    live = {v.name for v in g.output}
    kept = []
    for n in reversed(g.node):
        if live.intersection(n.output):
            block = replacements.get(n.output[0], [n])
            kept.extend(reversed(block))
            for node in reversed(block):
                live.update(node.input)
    del g.node[:]
    g.node.extend(reversed(kept))
    for field in (g.initializer, g.value_info):
        for i in reversed(range(len(field))):
            if field[i].name not in live:
                del field[i]
    g.initializer.extend(init)
    onnx.checker.check_model(model, full_check=True)
    return len(replacements)
