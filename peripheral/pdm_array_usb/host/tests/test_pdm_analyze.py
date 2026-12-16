import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pdm_acoustics as ac
import pdm_analyze as analyze
import pdm_production as prod


def packet(kind, data):
    if isinstance(data, dict):
        data = json.dumps(data).encode()
    return b"PD" + kind + struct.pack("<I", len(data)) + data


class MeasurementTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.wav = self.folder / "test.wav"

    def test_file_formats_and_gaps(self):
        for protocol, fmt, width in ((4, 2, 2), (5, 4, 3), (5, 5, 4)):
            path = self.folder / "test.pdmcap"
            h = dict(protocol=protocol, mask=3, mode="ram", mics=16, rate=4, format=fmt,
                     sample_bytes=width, gain=[4096, 2048], dc=2, map=[1, 0])
            header = packet(b"H", h)
            scale = 2 ** (8 * width - 16)
            pcm = b"".join((v * scale).to_bytes(width, "little", signed=True)
                           for v in (1000, 0, -1000, 0)) * 240
            index = struct.pack("<II", 0, 480)
            if protocol == 5:
                base = b"PDD" + struct.pack("<I", 16 + len(pcm)) + index
                data = base + struct.pack("<I", zlib.crc32(base)) + pcm + struct.pack("<I", zlib.crc32(base+pcm))
            else:
                data = packet(b"D", index + pcm)
            path.write_bytes(header + data + packet(b"E", dict(frames=480, next=480, stop="done")))
            report = analyze.inspect(path, population=2)
            first, second = report["channels"]
            self.assertEqual((first["mic"], first["gain_q12"], first["dc_mode"]), (1, 2048, 2))
            self.assertAlmostEqual(first["rms_dbfs"], ac.db(.064))
            self.assertEqual(second["status"], "EXCLUDED")
            self.assertNotIn("ac_dbfs", second)
            analyze.save(report, self.folder)
            self.assertTrue((self.folder/"events.csv").exists())
            path.write_bytes(header + data + packet(b"E", dict(frames=480, next=481, stop="done")))
            with self.assertRaises(ValueError):
                analyze.inspect(path)
            path.write_bytes(header + data[:-5])
            with self.assertRaises(ValueError):
                analyze.inspect(path)

    def test_known_fixture_and_geometry(self):
        x = np.pad(ac.stimulus(), (950, 1024))
        f = np.fft.rfftfreq(len(x))
        delayed = np.fft.irfft(np.fft.rfft(x)*np.exp(-2j*np.pi*f*2.25), n=len(x))
        audio = np.column_stack([x, -.5*delayed, np.zeros(len(x))])
        wavfile.write(self.wav, ac.RATE, audio)
        report = analyze.inspect(self.wav, fixture=True, geometry={0: 0, 1: 2}, population=3)
        r, s, missing = report["channels"]
        self.assertEqual(report["fixture"]["start_frame"], 950)
        self.assertLess(r["response_span_db"], .01)
        self.assertAlmostEqual(s["delay_samples"], .25, places=2)
        self.assertTrue(s["inverted"])
        self.assertAlmostEqual(s["phase_8000_deg"], 165, delta=.2)
        self.assertAlmostEqual(s["gain_1000_db"], -6.02, delta=.02)
        self.assertEqual(missing["status"], "EXCLUDED")
        self.assertNotIn("equivalent_ambient_spl_db", r)
        self.assertIn("dr_db", s)
        analyze.save(report, self.folder)
        with self.assertRaises(ValueError):
            analyze.inspect(self.wav, fixture=True, population=3, reference=2)

    def test_coherence_tone_and_silence(self):
        r = np.random.default_rng(5)
        self.assertNotIn("delay_samples", ac.matching(r.normal(size=96000), r.normal(size=96000), 0))
        x = ac.stimulus()
        with self.assertRaises(ValueError):
            ac.align(np.zeros_like(x), x)
        x[3*ac.RATE:6*ac.RATE] = 0
        rows, _ = ac.fixture({0: x}, 0, {}, None)
        self.assertEqual(rows[0]["fixture"], "BAD_TONE")

    def test_harmonics_crosstalk_and_alias(self):
        t = np.arange(48000)/48000
        x = .2*np.sin(2*np.pi*1000*t)
        y = x + .002*np.cos(2*np.pi*2000*t)
        self.assertAlmostEqual(ac.tone_stats(y)["thd_pct"], 1)
        self.assertAlmostEqual(ac.tone_stats(y)["thdn_pct"], 1)
        wavfile.write(self.wav, 48000, np.column_stack([x, .001*x, .0001*x]))
        rows = analyze.inspect(self.wav, driven=0)["channels"]
        self.assertTrue(rows[1]["same_lane"])
        self.assertTrue(rows[2]["adjacent_lane"])
        self.assertAlmostEqual(rows[1]["crosstalk_db"], -60)
        self.assertAlmostEqual(rows[2]["crosstalk_db"], -80)
        folded = np.sin(2*np.pi*32000*t)*.00002
        wavfile.write(self.wav, 48000, folded)
        r = analyze.inspect(self.wav, alias=(32000, ac.db(.2/np.sqrt(2))))
        self.assertEqual(r["folded_hz"], 16000)
        self.assertAlmostEqual(r["channels"][0]["rejection_db"], 80)
        with self.assertRaises(ValueError):
            analyze.inspect(self.wav, alias=(18000, -10))

    def test_events_and_rails(self):
        x = np.random.default_rng(5).normal(size=(48000, 5)) * 1e-6
        x[24000, 2] = -1
        wavfile.write(self.wav, 48000, x)
        r = analyze.inspect(self.wav, settle=.25)
        self.assertEqual(r["channels"][2]["clip_samples"], 1)
        self.assertAlmostEqual(r["events"][0]["start_s"], .5)
        self.assertGreater(r["channels"][2]["isolated_ms"], 0)

    def test_production_reports(self):
        run = dict(board_sn="ABC", fixture_id="F", slots=16, bitstream="BBDC", population=3, power_event="JIG-03")
        logs = dict(vectors="array: 16 mics, FIFO\nvectors=50/50 samples=43520\nPASS: digital vectors",
                    cold_boot="DEVICE_ID #1: 00 00 d1\nDEVICE_ID #2: 00 00 d1\nDEVICE_ID #3: 00 00 d1\n"
                              "slots=16 depth=512\nPASS: first access",
                    probe="replay=1 last=511 next=540 gap=28 drops=28\n"
                          "PASS: first command, E1-E5, pages, replay, overflow gap and STOP",
                    live="array: 16 mics, FIFO\npresent=00000003 suspect=0000fffc expected=00000003\n"
                         "rate=48000 mask=0000ffff format=s24\n"
                         "frames=28800000 bad=0 order=0 FPGA=0 buffer=0 hw_drops=0 FIFO=256/512 clip=00000000\n"
                         "PASS: live stream")
        result = prod.assess(run, {}, ["live"])
        self.assertEqual(result["result"], "INCOMPLETE")
        self.assertEqual(result["checks"]["live"]["status"], "SKIPPED")
        self.assertEqual(result["checks"]["probe"]["status"], "UNMEASURED")
        x = ac.stimulus()
        rows, fixture = ac.fixture({0: x, 1: x}, 0, {}, None)
        channels = [dict(mic=m, status="OK", **r) for m, r in rows.items()]
        logs["acoustic"] = json.dumps(dict(run, detected=3, errors=[], test=0, rate_hz=48000,
                                           channels=channels, fixture=fixture))
        phase = dict(mics=[dict(mic=m, valid=True, deviation_db=0) for m in (0, 1)])
        logs["calibration"] = json.dumps(dict(run, schema="pdm-relative-v1", fixture="F", mic_count=16,
                                              installed=True, passed=True, rate_hz=48000, calibration_id="A",
                                              after=phase, readback=phase))
        paths = {k: self.folder/k for k in logs}
        for k, text in logs.items():
            paths[k].write_text(text)
        self.assertEqual(prod.assess(run, paths, [])["result"], "PASS")
        warm = prod.assess(dict(run, power_event=None), paths, [])
        self.assertEqual(warm["result"], "INCOMPLETE")
        self.assertEqual(warm["checks"]["cold_boot"]["status"], "UNMEASURED")
        for bad in (logs["cold_boot"].replace("#1: 00 00 d1", "#1: ee ee ee"),
                    logs["cold_boot"].replace("depth=512", "depth=256"),
                    "DEVICE_ID #1: ee ee ee\n" + logs["cold_boot"], logs["probe"]):
            self.assertFalse(prod.digital("cold_boot", bad, 3, 16))
        self.assertEqual(prod.assess(dict(run, board_sn="BAD"), paths, [])["result"], "FAIL")
        paths["live"].write_text(logs["live"].replace("order=0", "order=1"))
        self.assertEqual(prod.assess(run, paths, [])["result"], "FAIL")


if __name__ == "__main__":
    unittest.main()
