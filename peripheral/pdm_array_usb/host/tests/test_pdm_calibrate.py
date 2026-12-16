import json
import unittest
from unittest import mock

import numpy as np

import pdm_calibrate as cal
import pdm_capture as pc


def fixture(gains=None, levels=(1, 0.8, 1.2), noise=400, frequency=1000):
    # Slot 1 is mic 3; slot 2 is mic 1. Mic 2 is absent.
    c = pc.Capture()
    gains = gains or [4096] * 16
    c.header = dict(mode="ram", rate=4, format=4, sample_bytes=3, mask=7, mics=16,
                    disconnected=0xfff4, gain=gains, map=[0, 3, 1, 2])
    c.end = dict(stop="done", frames=48000, next=48000, dropped=0, order_errors=0,
                 crc_errors=0, overrun=0, hw_drops=0, clip_mask=0)
    tone = np.sin(np.arange(48000) * 2 * np.pi * frequency / 48000) * 200000
    x = tone[:, None] * np.array(levels) + np.random.default_rng(9).normal(0, noise, (48000, 3))
    x = (x - 20000) * np.array([gains[m] for m in c.physical_mics]) / 4096
    data = x.astype("<i4").view("u1").reshape(-1, 4)[:, :3].tobytes()
    # One damaged packet, recovered out of order from snapshot RAM.
    c.damaged.append((6001, 3000))
    c.runs = [(a, b - a, data[a*9:b*9]) for a, b in ((0, 6001), (9001, 48000), (6001, 9001))]
    return c


class CalibrationTest(unittest.TestCase):
    def test_fixture_exclusion_checks_assembly_but_only_reads_selected_mics(self):
        good = fixture()
        good.header.update(mask=10, map=[])
        tone = np.sin(np.arange(48000) * 2*np.pi/48) * 200000
        pcm = np.repeat(tone.astype("<i4"), 2).view("u1").reshape(-1, 4)[:, :3]
        good.runs = [(0, 48000, pcm.tobytes())]
        report = dict(board_sn=None, population=11, invert=0, fixture=None, exclude=1)
        with mock.patch.object(pc, "read_info", return_value=good.header), \
                mock.patch.object(pc, "run_command", return_value=good) as send, mock.patch("builtins.print"):
            cal.calibrate(None, report, diagnostic=True)
            self.assertIn("mask=0xa ", send.call_args.args[1])
            self.assertEqual([m["mic"] for m in report["before"]["mics"]], [1, 3])
            with self.assertRaisesRegex(ValueError, "exclusions"):
                cal.calibrate(None, report, install=True)
            self.assertEqual(send.call_count, 1)
        with self.assertRaisesRegex(ValueError, "population mismatch"):
            cal.check_population(good.header, 10, 1)
        with self.assertRaisesRegex(ValueError, "at least two"):
            cal.check_population(good.header, 11, 3)

    def test_check_reports_actual_frequency_without_retuning(self):
        good = fixture()
        result = cal.measure(good, 11, good.gains, 0, diagnostic=True)
        self.assertEqual(result["peak_hz"], 1000)
        self.assertTrue(result["tone_valid"])
        self.assertAlmostEqual(result["peak_dbfs"], -29.03, places=2)
        good.header["map_version"] = 3
        v3 = cal.measure(good, 11, good.gains, 0, diagnostic=True)
        self.assertAlmostEqual(v3["peak_dbfs"], -35.05, places=2)
        report = dict(board_sn=None, population=11, invert=0, fixture=None)
        with mock.patch.object(pc, "read_info", return_value=good.header), \
                mock.patch.object(pc, "run_command", return_value=fixture(frequency=990)), \
                mock.patch("builtins.print") as output:
            with self.assertRaisesRegex(ValueError, "990.00 Hz"):
                cal.calibrate(None, report, diagnostic=True)
        self.assertFalse(report["before"]["tone_valid"])
        self.assertIn("-          -  CHECK", output.call_args.args[0])
        self.assertNotIn("gain_q12", report)

    def test_full_process(self):
        first = fixture()
        report = dict(board_sn="MIC-001", population=11, invert=0, fixture="jig")
        expected = [4096, 3413, 0, 5120] + [0] * 12
        saved = pc.Capture()
        saved.end = dict(stop="saved")
        installed = fixture(expected)
        key, data = cal.encode_profile("MIC-001", 11, 0, expected)
        installed.header["cal"] = key
        replies = [first, fixture(expected), saved, installed]
        with mock.patch.object(pc, "read_info", return_value=first.header), \
                mock.patch.object(pc, "run_command", side_effect=replies) as send:
            cal.calibrate(None, report, install=True)
        self.assertEqual(report["gain_q12"], expected)
        for call in send.call_args_list[:2]:
            self.assertIn(" cal=off", call.args[1])
        self.assertEqual(send.call_args_list[2].args[1], "cal-save " + key + " " + data)
        self.assertIn(" cal=" + key, send.call_args_list[3].args[1])
        self.assertLess(max(abs(m["deviation_db"]) for m in report["after"]["mics"]), 0.01)
        json.dumps(report, allow_nan=False)

    def test_flash_commands_require_verified_readback(self):
        baseline, key = "MIC-001-aaaaaaaa", "MIC-001-12345678"
        flash = dict(state="ready", generation=3, active=key, factory=baseline)
        reply = pc.Capture()
        reply.end = dict(stop="saved")
        with mock.patch.object(pc, "run_command", return_value=reply) as send, \
                mock.patch.object(pc, "read_info", return_value={"flash": flash}):
            with self.assertRaises(pc.ProtocolError):
                pc.update_flash(None, flash, baseline, restore=True)
            self.assertEqual(send.call_args.args[1], "cal-restore MIC-001-aaaaaaaa 3")
            self.assertEqual(send.call_count, 1)
            pc.update_flash(None, dict(flash, generation=2, active=baseline), key)
            self.assertEqual(send.call_args.args[1], "cal-write MIC-001-12345678 2")
            with self.assertRaises(pc.ProtocolError):
                pc.update_flash(None, flash, key, restore=True)
            self.assertEqual(send.call_count, 2)

    def test_no_write_when_retest_fails(self):
        raw, bad = fixture(), fixture()
        bad.header["gain"] = [4096, 3413, 0, 5120] + [0] * 12
        report = dict(board_sn="A", population=11, invert=0, fixture="jig")
        with mock.patch.object(pc, "read_info", return_value=raw.header), \
                mock.patch.object(pc, "run_command", side_effect=[raw, bad]) as send:
            with self.assertRaisesRegex(ValueError, "residual"):
                cal.calibrate(None, report, install=True)
        self.assertEqual(send.call_count, 2)
        self.assertNotIn("calibration_id", report)

    def test_invalid_conditions(self):
        c = fixture()
        for key in ("clip_mask", "hw_drops", "crc_errors", "overrun", "order_errors"):
            with self.subTest(key=key), mock.patch.dict(c.end, {key: 1}):
                with self.assertRaisesRegex(ValueError, key):
                    cal.measure(c, 11, c.gains, 0)
        with self.assertRaisesRegex(ValueError, "population"):
            cal.measure(c, 15, c.gains, 0)
        c.runs.pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            cal.measure(c, 11, c.gains, 0)
        with self.assertRaisesRegex(ValueError, "tone"):
            cal.measure(fixture(noise=100000), 11, c.gains, 0)
        with self.assertRaisesRegex(ValueError, "polarity"):
            cal.measure(fixture(levels=(1, -1, 1)), 11, c.gains, 0)

    def test_remapped_export(self):
        c = fixture()
        c.end["clip_mask"] = 2
        c.header["gain"][3] = 8192
        summary = "\n".join(pc.summary_lines(c))
        self.assertIn("mic 3 +6.02 dB", summary)
        self.assertIn("clipped mics: 3", summary)
        self.assertEqual(pc.channel_lines(c)[2].split()[0], "3")
        with mock.patch.object(pc, "write_wavs") as write, mock.patch("builtins.print"):
            pc.export(c, "x", True)
        self.assertEqual(write.call_args.args[1][1], ("x_mic03.wav", [1]))
        with self.assertRaises(ValueError):
            pc.capture_command(True, 4, 4, [1], 48000, calibration="bad\ninfo")
