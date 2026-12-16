from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pdm_dc_compare as bench


class DCBenchTest(unittest.TestCase):
    def setUp(self):
        self.rate = bench.RATE
        t = np.arange(self.rate*7)/self.rate
        self.audio = .01 + .0001*np.sin(2*np.pi*50*t)
        self.audio[:5*self.rate] += bench.stimulus()

    def test_scaling_and_spectrum(self):
        row = bench.levels(self.audio)
        self.assertTrue(row["tone_ok"])
        self.assertAlmostEqual(row["dc_dbfs"], -40)
        self.assertAlmostEqual(row["quiet_dbfs"], -83.0103, places=3)
        self.assertAlmostEqual(row["quiet_20_100_dbfs"], -83.0103, places=3)
        self.assertAlmostEqual(row["tone_dbfs"], -23.0103, places=3)
        self.assertLess(row["quiet_8000_20000_dbfs"], -140)
        with self.assertRaisesRegex(ValueError, "tone absent"):
            bench.levels(np.zeros(7*self.rate))

    def test_reject_wrong_route_mode_gain_and_drops(self):
        h = dict(protocol=5, mode="ram", format=4, disconnected=64, dc=2, gain=[4096]*16)
        meta = dict(errors=[], end=dict(stop="done", clip_mask=0, hw_drops=0))
        loaded = self.rate, self.audio[:, None], [1], [1], h, meta
        with mock.patch.object(bench.analyzer, "load", return_value=loaded):
            p = Path("test.pdmcap")
            self.assertTrue(bench.inspect(p, 20, [1])[0]["tone_ok"])
            for mode, mics in [(10, [1]), (20, [3])]:
                with self.assertRaises(ValueError):
                    bench.inspect(p, mode, mics)
            with mock.patch.dict(h, gain=[4096, 8192]):
                with self.assertRaises(ValueError):
                    bench.inspect(p, 20, [1])
            with mock.patch.dict(meta["end"], hw_drops=1):
                with self.assertRaises(ValueError):
                    bench.inspect(p, 20, [1])

    def test_summary_has_two_runs_per_mode(self):
        row = bench.levels(self.audio)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                bench, "inspect", side_effect=lambda p, hz, m: [dict(row, dc_hz=hz, mic=m[0])]), \
                mock.patch("builtins.print"):
            bench.analyze(Path(tmp), [1])
            summary = bench.json.loads((Path(tmp)/"dc_report.json").read_text())["summary"]
            self.assertEqual([(r["dc_hz"], r["usable_tones"]) for r in summary],
                             [(0, 2), (10, 2), (20, 2), (80, 2)])
