"""CPU-only export and streaming checks with small synthetic inputs."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from goblintrain import export_bundle as eb, parity  # noqa: E402
from goblintrain.jepa_train import JepaModel  # noqa: E402
from goblintrain.onnx_head import enable_pooled_prefix  # noqa: E402
from goblintrain.onnx_rope import group_rotary  # noqa: E402


def session(graph):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.log_severity_level = 3
    return ort.InferenceSession(graph.SerializeToString(), opts,
                                providers=["CPUExecutionProvider"])


class Attention(torch.nn.Module):
    """Same rotary axes and packed head width as the frozen encoder."""

    def __init__(self):
        super().__init__()
        self.qkv = torch.nn.Linear(128, 384, dtype=torch.float16)

    def forward(self, frames):
        n = frames.shape[1]
        qkv = self.qkv(frames).reshape(1, n, 3, 2, 64).permute(2, 0, 3, 1, 4)
        pos = torch.arange(n, device=frames.device)
        axes = [pos // 16, (pos % 16) // 4, pos % 4]

        def rotate(x):
            rotate_axis = sys.modules[__name__].rotate_queries_or_keys
            parts = [rotate_axis(x[..., i*20:(i+1)*20], p.float(), 0, False)
                     for i, p in enumerate(axes)]
            return torch.cat([*parts, x[..., 60:]], dim=-1)

        y = F.scaled_dot_product_attention(rotate(qkv[0]), rotate(qkv[1]), qkv[2])
        return y.transpose(1, 2).reshape(1, n, 128)


class GraphTests(unittest.TestCase):
    def setUp(self):
        tmp = HERE / ".tmp"
        tmp.mkdir(exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        torch.manual_seed(42)

    def trace_attention(self):
        path = self.folder / "encoder.onnx"
        mod = Attention().eval()
        frames = torch.randn(1, 64, 128, dtype=torch.float16)
        with patch.object(sys.modules[__name__], "rotate_queries_or_keys", None,
                          create=True), eb._fp16_safe_sdpa():
            eb._patch_rope_for_onnx(SimpleNamespace(blocks=[SimpleNamespace(attn=mod)]))
            eb.export(mod, (frames,), path, ["frames"], ["lat"])
        eb.fuse_attention(path)
        return onnx.load(path), frames

    def test_shared_projection_is_left_untouched(self):
        graph, _ = self.trace_attention()
        weight = next(n.input[1] for n in graph.graph.node if n.op_type == "MatMul")
        graph.graph.node.append(onnx.helper.make_node("Identity", [weight], ["also_used"]))
        original = graph.SerializeToString()
        with self.assertRaisesRegex(ValueError, "shared QKV"):
            group_rotary(graph)
        self.assertEqual(graph.SerializeToString(), original)

    def test_packed_input_including_centering_scaling_and_tail(self):
        graph, frames = self.trace_attention()

        def packed():
            mha, = [n for n in graph.graph.node if n.op_type == "MultiHeadAttention"]
            self.assertEqual(mha.domain, "com.microsoft")
            dst, = mha.input
            extract = onnx.utils.Extractor(graph)
            extract.value_infos[dst] = onnx.helper.make_tensor_value_info(
                dst, onnx.TensorProto.FLOAT16, [1, 64, 2, 3, 64])
            return session(extract.extract_model(["frames"], [dst]))

        ref = packed()
        self.assertEqual(group_rotary(graph), 1)
        grouped = packed()
        self.assertFalse(any(n.op_type in {"Gather", "Neg"} for n in graph.graph.node))
        for x in (frames, torch.ones_like(frames), frames * 300):
            feed = {"frames": x.numpy()}
            np.testing.assert_array_equal(grouped.run(None, feed)[0],
                                          ref.run(None, feed)[0])

    def test_prefix_replay_matches_uncached_head(self):
        model = JepaModel(dim=8, heads=3, tcn_ch=16, mask_ch=(8,),
                          dilations=(1, 2), pos_head=False).eval()
        path = self.folder / "head.onnx"
        mod = eb.Head(model, 0.25).eval()
        x = torch.randint(-32, 33, (1, 271, 8, 6, 6), dtype=torch.int8)
        cut = torch.zeros(1, 271)
        cut[:, [17, 64, 127, 192, 257]] = 1
        w = torch.export.Dim("W", min=32, max=512)
        eb.export(mod, (x[:, :128].contiguous(), cut[:, :128]), path,
                  ["x_i8", "cut"], ["vmarg", "conf", "h"],
                  dynamic_shapes={"x_i8": {1: w}, "cut": {1: w}})
        graph = onnx.load(path)
        original = session(graph)
        enable_pooled_prefix(graph)
        onnx.checker.check_model(graph, full_check=True)
        optimized = session(graph)
        previous = None
        for start, end in [(0, 128), (0, 192), (64, 256), (128, 271), (147, 271)]:
            args = (x[:, start:end].numpy(), cut[:, start:end].numpy(), start, 64, 64)
            ref, empty = parity.head_window(original, *args, None)
            self.assertIsNone(empty)
            with patch.object(optimized, "run", wraps=optimized.run) as run:
                got, previous = parity.head_window(optimized, *args, previous)
            feeds = run.call_args.args[1]
            reuse = end - start == 192
            self.assertEqual("pooled_prefix" in feeds, reuse)
            self.assertEqual(feeds["x_i8"].shape[1], 64 if reuse else end - start)
            self.assertEqual(got.keys(), ref.keys())
            for name in ref:
                np.testing.assert_array_equal(got[name], ref[name])


if __name__ == "__main__":
    unittest.main()
