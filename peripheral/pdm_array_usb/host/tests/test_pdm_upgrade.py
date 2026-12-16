"""Upgrade safety checks with neither a programmer nor a board attached."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pdm_upgrade as up


class UpgradeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "backup.json"
        self.bitstream = self.path.with_suffix(".fs")
        self.bitstream.write_bytes(b"//Device-package: GW1NR-9C-QFN88P\n//UserCode: 0x1234\n")
        pages = "54" * 4096
        self.record = dict(version=1, controller="A", mics=16, pages=pages, crc32=up.checksum(pages))

    def test_backup_cannot_be_overwritten_or_edited(self):
        up.save_file(self.path, self.record)
        with self.assertRaises(FileExistsError):
            up.save_file(self.path, self.record)
        self.path.write_text(self.path.read_text().replace("A", "B"))
        with self.assertRaises(ValueError):
            up.read_file(self.path)

    def test_wrong_controller_or_slot_count(self):
        with patch.object(up, "geometry", return_value=32), patch.object(up, "request") as request:
            for controller in ("B", "A"):
                with self.assertRaises(ValueError):
                    up.recover(None, controller, self.record)
            request.assert_not_called()

    def test_failed_trial_never_programs(self):
        self.bitstream.write_bytes(b"//Device-package: GW1NR-9C-QFN88P\n//UserCode: 0x00001234\n")
        with patch.object(up, "gowin", return_value=0x1234) as cli, patch.object(
                up, "snapshot", side_effect=[self.record, dict(self.record, mics=32)]):
            with self.assertRaisesRegex(RuntimeError, "SRAM"):
                up.update(None, "A", self.path, None, self.bitstream)
            self.assertEqual([call.args[1] for call in cli.call_args_list], [0, 2, 0, 1, 0])
            self.assertEqual(up.read_file(self.path), self.record)

    def test_program_failure_preserves_backup_without_retry(self):
        self.bitstream.write_bytes(b"//Device-package: GW1NR-9C-QFN88P\n//UserCode: 0x00001234\n")
        with patch.object(up, "gowin", side_effect=[1, None, 0x1234, RuntimeError("program")]) as cli, \
                patch.object(up, "snapshot", return_value=self.record):
            with self.assertRaisesRegex(RuntimeError, "program"):
                up.update(None, "A", self.path, None, self.bitstream)
            self.assertEqual([c.args[1] for c in cli.call_args_list], [0, 2, 0, 5])
            self.assertEqual(up.read_file(self.path), self.record)

    def test_zero_exit_error_text_is_failure(self):
        with patch.object(up.subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = "Error: verify failed. Finished."
            with self.assertRaises(RuntimeError):
                up.gowin(self.path, 5)

    def test_restore_requires_matching_bytes(self):
        with patch.object(up, "geometry", return_value=16), patch.object(up, "request"), \
                patch.object(up, "snapshot", return_value=dict(self.record, pages="00" * 4096)):
            with self.assertRaisesRegex(ValueError, "differs"):
                up.recover(None, "A", self.record)
