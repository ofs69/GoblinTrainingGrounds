"""Privacy checks for the final ONNX graphs and format-5 manifest."""
import getpass
import hashlib
import json
import mmap
import os
from pathlib import Path
import re

import onnx
from google.protobuf.descriptor import FieldDescriptor

from .project import ProjectError


def _messages(message):
    """Include attributes, tensor lists, sparse tensors and local functions."""
    yield message
    for field, value in message.ListFields():
        if field.message_type is not None:
            for child in value if field.is_repeated else (value,):
                yield from _messages(child)


def drop_provenance(model):
    """Remove only exporter annotations. Leave names, operators and data intact."""
    count = 0
    for message in _messages(model):
        for field in ("metadata_props", "doc_string"):
            if field in message.DESCRIPTOR.fields_by_name:
                value = getattr(message, field)
                if value:
                    count += len(value) if field == "metadata_props" else 1
                    message.ClearField(field)
    return count


_PATH = re.compile(
    r"(?i)[a-z]:[\\/]|\\|file:/|(?:^|[\s'\"(=])(?:~|\.{1,2})?/"
    r"|/(?:users|home|root|tmp|private|projects|workspace|appdata)/"
    r"|\b(?:projects|runs|weights|checkpoints|venv)/"
    r"|site-packages|stack_trace|traceback \(most recent call last\)")


def _local_markers():
    names = {os.getenv("USERNAME"), os.getenv("USER"), Path.home().name}
    try:
        names.add(getpass.getuser())
    except (OSError, KeyError):  # no login entry in a container
        pass
    names = {name for name in names if name}
    identity = re.compile("|".join(
        re.escape(s) if len(s) >= 6 else rf"(?<!\w){re.escape(s)}(?!\w)"
        for s in names) or r"(?!)", re.IGNORECASE)
    # Also check the final wire bytes, including opaque and unknown fields.
    # Short account names can occur by chance in numeric tensor data.
    markers = {s for s in names if len(s) >= 6}
    markers.update(("stack_trace", "site-packages"))
    for path in (Path.home(), Path(__file__).resolve().parent.parent):
        if path != Path(path.anchor):
            markers.update((str(path), path.as_posix()))
    return identity, [s.encode(enc) for s in markers
                      for enc in ("utf-8", "utf-16-le", "utf-16-be")]


def _check_text(text, identity, field):
    # TorchScript uses /m/... for module names and /Op for top-level nodes.
    # These are graph identifiers. Never rewrite a reference to a tensor.
    if (field in {"onnx.NodeProto.name", "onnx.NodeProto.input", "onnx.NodeProto.output"}
            and re.fullmatch(r"/(?:m/[\w./-]+|[\w.-]+)", text)):
        text = text[1:]
    if identity.search(text) or _PATH.search(text):
        raise ProjectError("export stopped: possible username, local path or "
                           f"stack trace in {field}. No bundle files were promoted.")


def _check_manifest(value, identity):
    # Inspect unescaped strings, including pack names used as dictionary keys.
    if isinstance(value, dict):
        for key, child in value.items():
            _check_text(key, identity, "manifest.json")
            _check_manifest(child, identity)
    elif isinstance(value, list):
        for item in value:
            _check_manifest(item, identity)
    elif isinstance(value, str):
        _check_text(value, identity, "manifest.json")


def _check_graph(model, identity):
    for message in _messages(model):
        if isinstance(message, onnx.TensorProto) and (
                message.external_data or message.data_location == onnx.TensorProto.EXTERNAL):
            raise ProjectError("export needs self-contained ONNX graphs")
        for field, value in message.ListFields():
            if field.type not in (FieldDescriptor.TYPE_STRING, FieldDescriptor.TYPE_BYTES):
                continue
            if field.name == "raw_data":  # numeric tensor storage
                continue
            for text in value if field.is_repeated else (value,):
                if isinstance(text, bytes):
                    text = text.replace(b"\0", b"").decode("utf-8", errors="replace")
                _check_text(text, identity, field.full_name)


def component(name):
    """Bundle references are single names on both Windows and Linux."""
    if not name or name in (".", "..") or any(c in name for c in "/\\:\0"):
        raise ProjectError("export needs plain pack and graph names without paths")
    return name


def stage_bundle(stage, out, manifest):
    """Check all declared graphs, staging changes to reused files beside new ones."""
    identity, markers = _local_markers()
    stripped = 0
    declared = set()

    def graph(relative):
        nonlocal stripped
        declared.add(relative)
        dest = stage / relative
        root = stage if dest.exists() else out
        source = root / relative
        if (relative.suffix != ".onnx"
                or source.resolve() != root.resolve() / relative
                or (out / relative).resolve() != out.resolve() / relative
                or not source.is_file()):
            raise ProjectError("bundle must reference local ONNX files")
        # Do not follow external tensor filenames in an inherited model.
        model = onnx.load(source, load_external_data=False)
        removed = drop_provenance(model)
        _check_graph(model, identity)
        onnx.checker.check_model(model, full_check=True)
        if removed:
            dest.parent.mkdir(parents=True, exist_ok=True)
            onnx.save(model, dest)
            stripped += removed
            source = dest
        with (source.open("rb") as f,
              mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data):
            if any(data.find(marker) >= 0 for marker in markers):
                raise ProjectError("export stopped: local information remains in ONNX data")
        return source

    for filename in manifest["graphs"].values():
        graph(Path(component(filename)))
    for name, pack in manifest["packs"].items():
        base = Path("packs") / component(name)
        for kind, filename in pack["graphs"].items():
            path = graph(base / component(filename))
            if kind == "head":
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                pack["checkpoint"] = "model-" + digest[:16]
        if "head" not in pack["graphs"]:
            raise ProjectError("bundle pack has no head graph")

    for root in (stage, out):
        if any(p.relative_to(root) not in declared for p in root.rglob("*.onnx")):
            raise ProjectError("unlisted ONNX file in bundle. Use a dedicated bundle directory.")
    _check_manifest(manifest, identity)
    text = json.dumps(manifest, indent=2, ensure_ascii=False)
    (stage / "manifest.json").write_text(text, "utf-8")
    print(f"  bundle privacy check passed for {len(declared)} graphs "
          f"({stripped} annotations removed at final check)", flush=True)
