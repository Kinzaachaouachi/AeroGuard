"""Infrastructure-only tests, independently runnable via unittest (no team startup)."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.services.objective6 import local_setup as setup


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "project"
        (self.root / "backend/services/objective6").mkdir(parents=True)
        self.source = Path(self.tmp.name) / "original"
        self.paths = setup.file_list()
        for p in self.paths:
            f = self.source / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(("synthetic fixture " + p.as_posix()).encode())
        (self.source / ".env").write_text("fixture only")
        (self.source / "history_v9").mkdir()
        (self.source / "history_v9/simulations.json").write_text('{"fixture":1}')
        self.locations = setup.locations(self.root)
        keep = self.root / "backend/services/objective6/router.py"
        keep.write_bytes(b"existing adapter")
        self.keep = keep

    def prepare(self, **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            setup.prepare(self.source, root=self.root, **kw)

    def no_targets(self):
        self.assertFalse(any(p.exists() for p in self.locations.values()))
        self.assertEqual(self.keep.read_bytes(), b"existing adapter")

    def test_dry_run_no_changes(self):
        self.prepare()
        self.no_targets()

    def test_categorization(self):
        cases = {
            "server_v91.py": "backend",
            "assets/environmental_flights.parquet": "data",
            setup.ENGINE + "/retrieval/embedding_model_pretrained/model.safetensors": "models",
            setup.ENGINE + "/validation/B9/B9_final_summary.json": "research",
            "test_simulation_v91.py": "tests",
        }
        for name, label in cases.items():
            self.assertEqual(setup.category(Path(name)), label)

    def test_copy_and_alias_integrity(self):
        self.prepare(apply=True)
        for p in self.paths:
            original = self.source / p
            canonical = self.locations[setup.category(p)] / p
            alias = self.locations["runtime"] / p
            self.assertEqual(setup.digest(original), setup.digest(canonical))
            self.assertTrue(os.path.samefile(canonical, alias))
            self.assertFalse(os.path.samefile(original, alias))
        self.assertFalse((self.locations["runtime"] / ".env").exists())
        self.assertFalse((self.locations["runtime"] / "history_v9").exists())
        self.assertEqual(self.keep.read_bytes(), b"existing adapter")
        with contextlib.redirect_stdout(io.StringIO()):
            setup.verify(self.root)

    def test_missing_refused(self):
        (self.source / self.paths[0]).unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.prepare(apply=True)
        self.no_targets()

    def test_pointer_refused(self):
        (self.source / self.paths[0]).write_text("version https://git-lfs.github.com/spec/v1\n")
        with self.assertRaisesRegex(ValueError, "Git LFS pointer"):
            self.prepare(apply=True)
        self.no_targets()

    def test_existing_destination_never_overwritten(self):
        dest = self.locations["models"]
        dest.mkdir(parents=True)
        marker = dest / "existing"
        marker.write_text("keep")
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.prepare(apply=True)
        self.assertEqual(marker.read_text(), "keep")
        self.assertFalse(self.locations["runtime"].exists())

    def test_no_ntfs_link_support_no_install(self):
        with patch.object(setup.os, "link", side_effect=OSError("unsupported")):
            with self.assertRaisesRegex(ValueError, "hard links"):
                self.prepare(apply=True)
        self.no_targets()

    def test_copy_failure_cleans_stage(self):
        with patch.object(setup.shutil, "copy2", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                self.prepare(apply=True)
        self.no_targets()
        self.assertEqual(list(self.keep.parent.glob(".stage_v91-*")), [])

    def test_history_copied_only_on_opt_in(self):
        with patch.object(setup, "port_busy", return_value=False):
            self.prepare(apply=True, include_history=True)
        copy = self.locations["runtime"] / "history_v9/simulations.json"
        self.assertEqual(copy.read_text(), '{"fixture":1}')
        self.assertFalse(os.path.samefile(copy, self.source / "history_v9/simulations.json"))

    def test_history_copy_stops_when_port_busy(self):
        with patch.object(setup, "port_busy", return_value=True):
            with self.assertRaisesRegex(ValueError, "Stop Operations"):
                self.prepare(apply=True, include_history=True)
        self.no_targets()

    def test_verify_detects_mutated_source_copy(self):
        self.prepare(apply=True)
        p = self.paths[0]
        (self.locations[setup.category(p)] / p).write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed"):
            setup.verify(self.root)
        self.assertNotEqual((self.source / p).read_text(), "changed")

    def test_launch_refuses_occupied_ports(self):
        with patch.object(setup, "preflight", return_value=([], Path("python"), "node")), \
             patch.object(setup, "port_busy", return_value=True), \
             patch.object(setup.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(ValueError, "Ports busy"):
                setup.launch(self.source, Path("python"), "preview")
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
