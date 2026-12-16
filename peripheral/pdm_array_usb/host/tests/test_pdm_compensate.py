import json
import subprocess
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pdm_compensate as v2


def fixture(seed, delay=1.375):
    """Independent noise floors; 1 sample propagation plus a tilted, late mic."""
    x = np.pad(v2.ac.stimulus(), (960, 960))
    f = np.fft.rfftfreq(len(x))
    tilted = (.82 + np.minimum(f * 3, .5)) * np.exp(-2j*np.pi*f*delay)
    y = np.fft.irfft(np.fft.rfft(x) * tilted, n=len(x))
    rng = np.random.default_rng(seed)
    return np.column_stack([x + rng.normal(0, 1e-6, x.size), np.zeros_like(x),
                            y + rng.normal(0, 1e-6, x.size)]).astype(np.float32)


def capture(path, mapping, gain):
    # A real protocol-5 packet, with the two enabled slots in arbitrary order.
    header = dict(mics=16, mask=3, map=mapping, format=2, sample_bytes=2, rate=4, mode="ram",
                  protocol=5, gain=gain, disconnected=0xfffc)
    pcm = np.array([[100, 200], [-100, -200]], dtype="<i2").tobytes()
    head = b"PDD" + struct.pack("<III", 16 + len(pcm), 0, 2)
    body = head + struct.pack("<I", zlib.crc32(head)) + pcm + struct.pack("<I", zlib.crc32(head + pcm))

    def packet(tag, obj):
        payload = json.dumps(obj).encode()
        return b"PD" + tag + struct.pack("<I", len(payload)) + payload

    path.write_bytes(packet(b"H", header) + body + packet(b"E", dict(frames=2, next=2, stop="done")))


class CompensationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def take(self, seed, delay=1.375):
        path = self.root / f"{seed}.wav"
        wavfile.write(path, 48000, fixture(seed, delay))
        return path

    def fit(self, a, b, c):
        return v2.fit([a, b], c, 5, 0, {0: 0, 2: 1}, "ARRAY", "BBDC", "A")

    def test_independent_fit_and_apply(self):
        a, b, c = map(self.take, range(3))
        profile = json.loads(json.dumps(self.fit(a, b, c)))
        before, after = profile["before"]["2"], profile["after"]["2"]
        self.assertAlmostEqual(before["delay_samples"], .375, places=3)
        self.assertLess(abs(after["delay_samples"]), .001)
        self.assertGreater(abs(before["gain_8000_db"]), 2)
        self.assertLess(max(abs(v2.errors(after)[1:])), .05)
        output = self.root / "corrected.wav"
        v2.apply(profile, c, output, "ARRAY", "BBDC")
        rate, x = wavfile.read(output)
        self.assertEqual(rate, 48000)
        self.assertFalse(x[:, 1].any())
        np.testing.assert_array_equal(x[:, 0], wavfile.read(c)[1][:, 0])
        raw = v2.ac.matching(x[550000:700000, 2], x[550000:700000, 0], 0)
        self.assertAlmostEqual(raw["delay_samples"], 1, places=3)
        with self.assertRaises(FileExistsError):
            v2.apply(profile, c, output, "ARRAY", "BBDC")
        with self.assertRaisesRegex(ValueError, "identity"):
            v2.apply(profile, c, output, "other", "BBDC")
        profile["correction"]["2"]["delay_samples"] = 0
        with self.assertRaisesRegex(ValueError, "checksum"):
            v2.apply(profile, c, output, "ARRAY", "BBDC")

    def test_reject_duplicate_unstable_and_failed_holdout(self):
        a, b, c = self.take(0), self.take(1), self.take(2, 1.75)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.fit(a, b, a)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.fit(a, c, b)
        with self.assertRaisesRegex(ValueError, "verification failed"):
            self.fit(a, b, c)

    def test_remapping_uses_physical_settings(self):
        p = self.root / "a.pdmcap"
        capture(p, [1, 0], [4096, 2048])
        data, config = v2.recording(p, 3)
        self.assertAlmostEqual(data[0][0], 200/15625)
        capture(p, [0, 1], [4096, 2048])
        self.assertEqual(v2.recording(p, 3)[1], config)
        capture(p, [0, 1], [4096, 4096])
        self.assertNotEqual(v2.recording(p, 3)[1], config)
        with self.assertRaises(ValueError):
            v2.recording(p, 5)
        capture(p, [0, 0], [4096, 4096])
        with self.assertRaises(ValueError):
            v2.recording(p, 3)

    def test_impulse_does_not_wrap_and_no_peak_normalization(self):
        x = np.zeros(4096)
        x[0] = .8
        setting = dict(delay_samples=-.25, gain_db=[0]*len(v2.BANDS))
        y = v2.compensate(x, setting)
        self.assertLess(np.max(abs(y[-300:])), 1e-10)
        with self.assertRaisesRegex(ValueError, "headroom"):
            v2.process({0: np.full(4096, .9)}, {"0": dict(delay_samples=0, gain_db=[3]*len(v2.BANDS))})
        with self.assertRaisesRegex(ValueError, "parameters"):
            v2.compensate(x, dict(delay_samples=2.1, gain_db=[0]*len(v2.BANDS)))

    def test_between_original_four_bands(self):
        x = np.random.default_rng(1).normal(0, .01, 168000)
        f = np.fft.rfftfreq(len(x), 1/48000)
        y = np.fft.irfft(np.fft.rfft(x) * 10**(-2*np.exp(-((f-2000)/450)**2)/20))
        row = v2.ac.matching(y, x, 0, v2.BANDS)
        self.assertLess(row["gain_2000_db"], -1.9)
        self.assertLess(max(abs(row[f"gain_{hz}_db"]) for hz in v2.ac.BANDS), .05)
        setting = v2.estimate([{1: row}, {1: row}])["1"]
        corrected = v2.ac.matching(v2.compensate(y, setting), x, 0, v2.BANDS)
        self.assertLess(abs(corrected["gain_2000_db"]), .2)

    def test_inverted_mic_rejected(self):
        x = fixture(7)
        with self.assertRaisesRegex(ValueError, "polarity"):
            v2.measure({0: x[:, 0], 2: -x[:, 2]}, 0, {0: 0, 2: 1})

    def test_16_slot_cli(self):
        takes = []
        for seed in range(3):
            x = fixture(seed)
            audio = np.repeat(x[:, :1], 16, axis=1)
            audio[:, 6] = 0
            audio[:, 15] = x[:, 2]
            takes.append(self.root / f"take{seed}.wav")
            wavfile.write(takes[-1], 48000, audio)
        common = ["--board-sn", "SIM16", "--bitstream", "SIM"]
        profile, output = self.root / "sim.json", self.root / "test.wav"
        cli = [sys.executable, "-B", v2.__file__]
        subprocess.run([*cli, "fit", *takes[:2], "--verify", takes[2], *common,
                        "--fixture-id", "SIM", "--population", "0xffbf", "--equidistant",
                        "--out", profile], check=True, stdout=subprocess.PIPE)
        result = json.loads(profile.read_text())
        self.assertEqual(len(result["correction"]), 15)
        self.assertNotIn("6", result["correction"])
        self.assertAlmostEqual(result["correction"]["15"]["delay_samples"], -1.375, places=3)
        subprocess.run([*cli, "apply", profile, takes[2], *common, "--out", output], check=True)
        rate, corrected = wavfile.read(output)
        self.assertEqual((rate, corrected.shape), (48000, audio.shape))
        self.assertFalse(corrected[:, 6].any())
        self.assertAlmostEqual(v2.ac.matching(corrected[550000:700000, 15],
                                              corrected[550000:700000, 0], 0)["delay_samples"], 0, places=3)

    def test_excluded_physical_mics(self):
        paths = []
        for seed in range(3):
            x = fixture(seed)
            audio = np.column_stack([np.ones_like(x[:, 0]), x[:, 0], -np.ones_like(x[:, 0]), x[:, 2]])
            paths.append(self.root / f"input{seed}.wav")
            wavfile.write(paths[-1], 48000, audio)
        with self.assertRaisesRegex(ValueError, "reference"):
            v2.fit(paths[:2], paths[2], 15, 0, {1: 0, 3: 1}, "SIM", "B", "F", 5)
        profile = v2.fit(paths[:2], paths[2], 15, 1, {1: 0, 3: 1}, "SIM", "B", "F", 5)
        self.assertEqual(set(profile["correction"]), {"1", "3"})
        output = self.root / "compensated.wav"
        v2.apply(profile, paths[2], output, "SIM", "B")
        self.assertFalse(wavfile.read(output)[1][:, [0, 2]].any())


if __name__ == "__main__":
    unittest.main()
