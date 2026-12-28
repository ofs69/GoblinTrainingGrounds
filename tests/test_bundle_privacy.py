"""CPU-only checks of staged ONNX exports. No project or checkpoints needed."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import onnx
from onnx import TensorProto, helper
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from goblintrain import bundle_privacy, export_bundle, parity, tx  # noqa: E402
from goblintrain.project import ProjectError  # noqa: E402


def graph():
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
    w = helper.make_tensor("w", TensorProto.FLOAT, [1], [1.25])
    op = helper.make_node("Add", ["x", "w"], ["y"], name="/m/block/Add")
    return helper.make_model(helper.make_graph([op], "test_graph", [x], [y], [w]))


def dirty():
    model = graph()
    model.doc_string = "/home/example/export.py"
    model.graph.node[0].metadata_props.add(key="stack_trace", value=r"C:\Users\example")
    model.graph.initializer[0].doc_string = "site-packages"
    return model


class BundlePrivacy(unittest.TestCase):
    def setUp(self):
        tmp = HERE / ".tmp"
        tmp.mkdir(exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.project = SimpleNamespace(root=root, tx_dir=root / ".tx",
                                       ids=lambda: [], map_lines=lambda: [])
        self.out = root / "bundle"
        self.man = {"graphs": {"encoder": "encoder.onnx"}, "default": "first",
                    "basis_id": "testbasis",
                    "packs": {"first": {"checkpoint": "runs/example/model.pt", "epoch": 1,
                                        "graphs": {"head": "head.onnx"}}}}

    def old_bundle(self):
        (self.out / "packs/first").mkdir(parents=True)
        (self.out / "manifest.json").write_text(json.dumps(self.man), "utf-8")
        for name in ("encoder.onnx", "packs/first/head.onnx"):
            onnx.save(dirty(), self.out / name)

    def test_nested_annotations_only(self):
        model = graph()
        attrs = model.graph.node[0].attribute
        attrs.add().g.CopyFrom(graph().graph)
        attrs.add().t.CopyFrom(model.graph.initializer[0])
        fn = model.functions.add(name="test_function")
        fn.node.add().attribute.add().graphs.add().CopyFrom(model.graph)
        expected = model.SerializeToString()
        attrs[0].doc_string = "path"
        attrs[0].g.input[0].doc_string = "path"
        attrs[1].t.metadata_props.add(key="test", value="path")
        fn.node[0].attribute[0].graphs[0].node[0].doc_string = "path"
        self.assertEqual(bundle_privacy.drop_provenance(model), 4)
        self.assertEqual(model.SerializeToString(), expected)

    def test_new_and_reused_graphs_share_clean_ids(self):
        self.old_bundle()
        self.man["packs"]["second"] = {"graphs": {"head": "head.onnx"},
                                        "label": 'Test "B"'}
        with tx.bundle_stage(self.project, self.out) as stage:
            (stage / "packs/second").mkdir(parents=True)
            onnx.save(graph(), stage / "packs/second/head.onnx")
            bundle_privacy.stage_bundle(stage, self.out, self.man)
            self.assertIn(b"stack_trace", (self.out / "encoder.onnx").read_bytes())
        data = graph().SerializeToString()
        for path in self.out.rglob("*.onnx"):
            self.assertEqual(path.read_bytes(), data)
        expected = "model-" + hashlib.sha256(data).hexdigest()[:16]
        man = json.loads((self.out / "manifest.json").read_text("utf-8"))
        self.assertEqual([p["checkpoint"] for p in man["packs"].values()],
                         [expected, expected])
        with tx.bundle_stage(None, self.out) as stage:
            bundle_privacy.stage_bundle(stage, self.out, man)
            self.assertFalse(list(stage.rglob("*.onnx")))

    def test_export_checks_privacy_even_without_numerical_verification(self):
        args = export_bundle.build_parser().parse_args([
            "--no-verify", "--ckpt", "C:/Users/example/local.pt"])
        model = SimpleNamespace(heads=8, pos_head=True, gen_env=True,
                                ext_head=True, plat_head=True, rev_head=True)
        prior = None
        for name in ("first", "second"):
            with tx.bundle_stage(self.project, self.out) as stage:
                pack = stage / "packs" / name
                pack.mkdir(parents=True)
                files = {} if prior else {k: stage / f"{k}.onnx"
                                          for k in ("encoder", "transnet")}
                pfiles = {k: pack / f"{k}.onnx" for k in ("head", "mask", "env_step")}
                for path in [*files.values(), *pfiles.values()]:
                    onnx.save(dirty(), path)
                prior = export_bundle.finish(
                    args, prior is None, prior, self.out, stage, name, files, pfiles,
                    {"env_state": 16}, None, model, {"epoch": 1, "v_std": 1.0},
                    {"tcn_ch": 256}, "testbasis", 30., 384, 24, 64, torch.float16)
            self.assertEqual(prior, json.loads((self.out / "manifest.json").read_text("utf-8")))
            self.assertRegex(prior["packs"][name]["checkpoint"], r"^model-[0-9a-f]{16}$")
        self.assertEqual(len(list(self.out.rglob("*.onnx"))), 8)
        for path in self.out.rglob("*.onnx"):
            self.assertEqual(path.read_bytes(), graph().SerializeToString())

    def test_rejects_unlisted_graph(self):
        self.old_bundle()
        onnx.save(dirty(), self.out / "unlisted.onnx")
        with self.assertRaisesRegex(ProjectError, "unlisted ONNX"):
            with tx.bundle_stage(None, self.out) as stage:
                bundle_privacy.stage_bundle(stage, self.out, self.man)

    @patch("getpass.getuser", return_value="example_user")
    def test_checks_wire_bytes_for_local_identity(self, _user):
        self.old_bundle()
        model = graph()
        # A tensor of bytes is opaque to the protobuf string-field pass.
        data = "example_user".encode("utf-16-le")
        model.graph.initializer.append(helper.make_tensor(
            "opaque", TensorProto.UINT8, [len(data)], data, raw=True))
        with self.assertRaisesRegex(ProjectError, "local information"):
            with tx.bundle_stage(None, self.out) as stage:
                onnx.save(model, stage / "encoder.onnx")
                bundle_privacy.stage_bundle(stage, self.out, self.man)

    def test_unremovable_text_stops_export_before_promotion(self):
        self.old_bundle()
        original = (self.out / "manifest.json").read_bytes()
        for leak in (r"D:\tools\secret", "/home/example/weights", "file:///tmp/x",
                     "EXAMPLE_USER"):
            with self.subTest(leak=leak), patch("getpass.getuser", return_value="example_user"):
                with self.assertRaises(ProjectError) as err:
                    with tx.bundle_stage(self.project, self.out) as stage:
                        model = graph()
                        model.graph.name = leak
                        (stage / "packs/first").mkdir(parents=True)
                        onnx.save(model, stage / "packs/first/head.onnx")
                        bundle_privacy.stage_bundle(stage, self.out, self.man)
                self.assertNotIn(leak, str(err.exception))
                self.assertEqual((self.out / "manifest.json").read_bytes(), original)
                self.assertIn(b"stack_trace", (self.out / "encoder.onnx").read_bytes())
                self.assertFalse(list(self.project.tx_dir.iterdir()))

    def test_rejects_sensitive_label_and_external_tensor(self):
        self.old_bundle()
        pack = self.man["packs"]["first"]
        pack["label"] = "run in /tmp/example"
        with self.assertRaisesRegex(ProjectError, "manifest.json"):
            with tx.bundle_stage(None, self.out) as stage:
                bundle_privacy.stage_bundle(stage, self.out, self.man)
        del pack["label"]
        with self.assertRaisesRegex(ProjectError, "self-contained"):
            with tx.bundle_stage(None, self.out) as stage:
                model = graph()
                w = model.graph.initializer[0]
                w.data_location = TensorProto.EXTERNAL
                w.external_data.add(key="location", value="../not-a-file")
                (stage / "encoder.onnx").write_bytes(model.SerializeToString())
                bundle_privacy.stage_bundle(stage, self.out, self.man)

    def test_recover_partial_replacement(self):
        self.old_bundle()
        txn = tx.Transaction(self.project, "bundle", [])
        new = txn.path("new", "manifest.json")
        new.write_text("pending")
        live = self.out / "encoder.onnx"
        old = txn.path("old", "encoder.onnx")
        staged = txn.path("new", "encoder.onnx")
        def rel(p):
            return str(p.relative_to(self.project.root))

        txn._journal({"state": "committing", "moves": [
            [rel(live), rel(old)], [rel(staged), rel(live)],
            [rel(new), rel(self.out / "manifest.json")]]})
        live.rename(old)
        live.write_bytes(b"partial")
        tx.recover(self.project)
        self.assertEqual(live.read_bytes(), dirty().SerializeToString())
        self.assertFalse(txn.dir.exists())

    def test_recover_after_manifest_rename_keeps_clean_bundle(self):
        self.old_bundle()
        with self.assertRaisesRegex(OSError, "interrupted cleanup"):
            with patch.object(tx.shutil, "rmtree", side_effect=OSError("interrupted cleanup")):
                with tx.bundle_stage(self.project, self.out) as stage:
                    bundle_privacy.stage_bundle(stage, self.out, self.man)
        tx.recover(self.project)
        self.assertEqual((self.out / "encoder.onnx").read_bytes(), graph().SerializeToString())
        self.assertEqual(json.loads((self.out / "manifest.json").read_text("utf-8")), self.man)
        self.assertFalse(list(self.project.tx_dir.iterdir()))

    def test_parity_keeps_the_local_reference_out_of_the_bundle(self):
        self.old_bundle()
        with tx.bundle_stage(None, self.out) as stage:
            bundle_privacy.stage_bundle(stage, self.out, self.man)
        args = parity.build_parser().parse_args([
            "--bundle", str(self.out), "--dataset", "fixture", "--id", "000001",
            "--skip-latents"])
        with self.assertRaisesRegex(SystemExit, "--ckpt"):
            parity.run(args)
        args.ckpt = "local.pt"
        with patch.object(parity, "track_parity", return_value=True) as tracks:
            self.assertTrue(parity.run(args))
            self.assertEqual(tracks.call_args.args[0].ckpt, "local.pt")


if __name__ == "__main__":
    unittest.main()
