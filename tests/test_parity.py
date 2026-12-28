"""Verify GoblinScript executable selection without opening a GUI or a project."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from goblintrain import parity  # noqa: E402


class ClientSelection(unittest.TestCase):
    def test_ui_lab_is_skipped_only_for_automatic_selection(self):
        tmp = HERE / ".tmp"
        tmp.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp) as folder:
            root = Path(folder)
            name = "goblinscript.exe" if os.name == "nt" else "goblinscript"
            release = root / "target/release" / name
            lab = root / "target/debug" / name
            package = root / "dist/candidate" / name
            for path in (release, lab, package):
                path.parent.mkdir(parents=True)
                path.touch()
            os.utime(release, (100, 100))

            def help_text(command, **kwargs):
                binary, option = command
                self.assertEqual(option, "--help")
                return b"--lab <LAB>" if Path(binary) == lab else b"--bundle <DIR>"

            with patch.object(parity, "GS", root), \
                    patch.object(parity.subprocess, "check_output", help_text):
                self.assertEqual(parity.find_exe(None), release)
                self.assertEqual(parity.find_exe(package), package)
                with self.assertRaisesRegex(SystemExit, "UI lab"):
                    parity.find_exe(lab)
                with self.assertRaisesRegex(SystemExit, "no goblinscript binary"):
                    parity.find_exe(root / "absent")


if __name__ == "__main__":
    unittest.main()
