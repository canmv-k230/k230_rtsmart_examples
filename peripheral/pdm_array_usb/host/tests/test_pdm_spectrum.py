"""Physical channel order and fixed-scale spectral measurements."""

from types import SimpleNamespace
import unittest

import numpy as np

import pdm_spectrum as dsp


def fixture(rate=48000, scale=4_000_000):
    angle = 2 * np.pi * 1000 * np.arange(rate) / rate
    values = np.column_stack((0.1 + 0.25 * np.cos(angle - np.pi / 3),
                              np.ones(rate), 0.5 * np.cos(angle)))
    return SimpleNamespace(rate=rate, full_scale=scale, channels=[9, 6, 2], missing=[],
                           header={"disconnected": 1 << 6}, data=np.rint(values * scale).astype(np.int32))


class SpectrumTest(unittest.TestCase):
    def test_remap_gain_phase_coherence_and_width(self):
        for rate in (8000, 16000, 24000, 32000, 48000):
            for scale in (15625, 4000000, 1024000000):
                with self.subTest(rate=rate, scale=scale):
                    store = fixture(rate, scale)
                    original = store.data.copy()
                    self.assertEqual(dsp.connected(store), [2, 9])
                    r = dsp.analyze(store, 0, rate, 9, 2, 50, waterfall=True)
                    self.assertEqual(r.valid, 16)
                    k = np.argmax(r.dbfs[1])
                    self.assertEqual(r.hz[k], 1000)
                    np.testing.assert_allclose(r.dbfs[:, k], [-6.0206, -12.0412], atol=.002)
                    self.assertAlmostEqual(r.phase[1, k], -60, delta=.01)
                    self.assertAlmostEqual(r.coherence[1, k], 1)
                    np.testing.assert_allclose(r.history[:, k], r.dbfs[1, k], atol=.002)
                    np.testing.assert_array_equal(store.data, original)

    def test_short_gap_and_repair(self):
        s = fixture(8000)
        self.assertIsNone(dsp.analyze(s, 0, 399, 2, 9, 50))
        r = dsp.analyze(s, 0, 800, 2, 9, 50)
        self.assertEqual(r.valid, 3)
        self.assertTrue(np.isnan(r.phase).all() and np.isnan(r.coherence).all())
        s.missing = [(500, 510)]
        r = dsp.analyze(s, 0, 1600, 2, 9, 50, True)
        self.assertEqual((r.valid, r.total), (5, 7))
        self.assertAlmostEqual(r.phase[0, 50], 60, delta=.001)
        np.testing.assert_array_equal(np.flatnonzero(np.isnan(r.history[:, 50])), [1, 2])
        s.missing = [(0, 8000)]
        r = dsp.analyze(s, 0, 1600, 2, 9, 50, True)
        self.assertEqual(r.valid, 0)
        self.assertTrue(np.isnan(r.history).all() and np.isnan(r.dbfs).all())
        s.missing.clear()
        self.assertEqual(dsp.analyze(s, 0, 1600, 2, 9, 50).valid, 7)

    def test_silence_and_independent_noise_have_no_spurious_phase(self):
        s = fixture()
        s.data[:] = 100
        r = dsp.analyze(s, 0, s.rate, 9, 2, 100)
        self.assertFalse(np.isfinite(r.dbfs).any())
        self.assertFalse(np.isfinite(r.coherence).any())
        s.data[:] = np.random.default_rng(5).integers(-100000, 100000, s.data.shape)
        r = dsp.analyze(s, 0, s.rate, 9, 2, 20)
        self.assertLess(np.nanmedian(r.coherence), .15)
        self.assertTrue(np.isnan(r.phase[r.coherence < .8]).all())

    def test_nyquist_and_bounded_history(self):
        s = fixture(8000)
        s.data = np.tile(s.data, (10, 1))
        s.data[:, 0] = np.tile([2000000, -2000000], len(s.data) // 2)
        r = dsp.analyze(s, 2000, len(s.data), 9, 2, 200, True)
        self.assertEqual(r.hz[-1], 4000)
        self.assertAlmostEqual(r.dbfs[1, -1], -6.0206, delta=.001)
        self.assertEqual(r.history.shape[0], 39)
        self.assertEqual(r.total, 9)
