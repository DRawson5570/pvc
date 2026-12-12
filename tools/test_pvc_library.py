"""Offline tests for the PVC library. No server or weights required."""
import argparse
import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock

import pvc_library as lib


class LibraryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.page = self.root / "input.pvc"
        self.side = lib.manifest(self.page)
        with self.page.open("wb") as f:
            f.write(struct.pack("<4s4I", b"PVCP", 3, 2, 32, 10))
            for layer in range(3, 40, 4):
                f.write(struct.pack("<I", layer))
                for width in (1024, 1024, 256):
                    f.write(struct.pack("<Q", 2 * width))
                    f.write(bytes(2 * width))
            f.write(struct.pack("<Q", 4) + b"test")
        self.side.write_bytes(struct.pack("<7IQ", 0x50564354, 3, 2, 17, 23, 0, 0, 4) + b"test")
        self.client = lib.Library.__new__(lib.Library)
        self.client.store = self.root
        self.client.vocab = 100
        self.client.model = [[11, 22]]
        self.client.ring = 4096
        self.client.call = Mock()
        self.args = argparse.Namespace(action="import", name="example", source=self.page)

    def test_import_is_independent_and_exclusive(self):
        self.assertEqual(self.client.run(self.args)["cells"], 2)
        page, ids = self.client.open_page("example")
        self.assertEqual(ids, [17, 23])
        self.assertFalse(page.samefile(self.page))
        self.assertFalse(lib.manifest(page).samefile(self.side))
        with self.assertRaisesRegex(ValueError, "already in use"):
            self.client.run(self.args)
        self.client.model = [[33, 44]]
        with self.assertRaisesRegex(ValueError, "Different local model"):
            self.client.open_page("example")
        self.client.call.assert_not_called()

    def test_reject_changed_tensor(self):
        self.client.run(self.args)
        page, _ = self.client.open_page("example")
        with page.open("r+b") as f:
            f.seek(42)
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.client.open_page("example")

    def test_refuse_partial_state(self):
        original = self.side.read_bytes()
        for bad in (original[:-1], original[:-1] + b"!", original[:20] + b"\1" + original[21:]):
            self.side.write_bytes(bad)
            with self.assertRaises(ValueError):
                self.client.run(self.args)
        self.assertFalse((self.root / "example.library.json").exists())

    def test_delta_seed_and_symlink(self):
        for suffix in (".d1", ".seed.tok", ".tmp"):
            extra = Path(str(self.page) + suffix)
            extra.touch()
            with self.assertRaisesRegex(ValueError, "Unexpected sidecar"):
                self.client.run(self.args)
            extra.unlink()
        target = self.side.rename(self.root / "target")
        self.side.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.client.run(self.args)

    def test_reuse_proof(self):
        loaded = "task 1 | PVC loaded: 2 cells from input.pvc\n"
        reuse = "task 1 | PVC prefix reuse: 2 cells kept (0 preamble), 1 suffix tokens to compile\n"
        saved = "task 1 | PVC saved: 4 cells to input.pvc (save 0.1s)\n"
        lib.receipt(io.StringIO(loaded + reuse + saved), Path("input.pvc"), 4, 2)
        for bad in (saved, loaded + saved, loaded + reuse.replace("task 1", "task 2") + saved,
                    loaded + reuse + saved.replace("4 cells", "3 cells"), "task 1 | PVC save failed\n"):
            with self.assertRaises(ValueError):
                lib.receipt(io.StringIO(bad), Path("input.pvc"), 4, 2, timeout=0.1)

    def test_no_answer_without_load(self):
        with self.assertRaisesRegex(ValueError, "Missing server receipt"):
            lib.receipt(io.StringIO("task 1 | PVC loaded: 2 cells from other.pvc\n"),
                        Path("input.pvc"), 2, reading=True, timeout=0.01)

    def test_unload_checks_cells(self):
        self.client.call.side_effect = [{}, {}, {"pvc_n_cells": 2}]
        with self.assertRaisesRegex(ValueError, "still resident"):
            self.client.run(argparse.Namespace(action="unload"))

    def test_untrusted_names(self):
        for name in ("", ".", "../bad", "bad/name", ".hidden", "a" * 97):
            with self.assertRaises(argparse.ArgumentTypeError):
                lib.label(name)

    def test_split_model_replacement(self):
        first = self.root / "model-00001-of-00002.gguf"
        second = self.root / "model-00002-of-00002.gguf"
        first.touch()
        second.touch()
        before = lib.model_files(first)
        second.write_bytes(b"changed")
        self.assertNotEqual(before, lib.model_files(first))


if __name__ == "__main__":
    unittest.main()
