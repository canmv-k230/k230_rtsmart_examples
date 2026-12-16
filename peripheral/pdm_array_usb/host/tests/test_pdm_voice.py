"""Signal-level tests of the monitor path without Qt or an audio device."""

import unittest

import numpy as np

from pdm_voice import enhance


def level(x):
    return 10 * np.log10(np.mean(x ** 2))


class VoiceTest(unittest.TestCase):
    def test_target_stereo_balance_and_peak_limit_at_every_rate(self):
        for rate in (8000, 16000, 24000, 32000, 48000):
            with self.subTest(rate=rate):
                tone = np.sin(2 * np.pi * 500 * np.arange(rate + 7) / rate) * 0.01
                x = np.column_stack((tone, -tone / 2))
                x[rate // 2 + 1] = [1.8, -0.9]
                x[-1] = [-1.6, 0.8]
                original = x.copy()
                y = enhance(x, rate)
                self.assertEqual(y.shape, x.shape)
                np.testing.assert_array_equal(x, original)
                np.testing.assert_allclose(y[:, 1], -0.5 * y[:, 0], atol=1e-8)
                self.assertLessEqual(np.max(np.abs(y)), 10 ** (-1 / 20) + 1e-10)
                self.assertAlmostEqual(level(y[rate // 10:rate // 4, 0]), -20, delta=0.3)

    def test_quiet_gaps_at_matched_active_level(self):
        rate = 16000
        rng = np.random.default_rng(42)
        x = rng.normal(0, 0.0003, (rate * 3, 2))
        x[rate:2*rate] += 0.01 * np.sin(2 * np.pi * 500 * np.arange(rate) / rate)[:, None]
        y = enhance(x, rate)
        active = slice(20000, 28000)
        quiet = slice(3000, 11000)
        self.assertAlmostEqual(level(y[active]), -20, delta=0.3)
        # At equal active RMS, peak normalization has the same contrast as x.
        contrast = level(y[active]) - level(y[quiet])
        self.assertGreater(contrast - (level(x[active]) - level(x[quiet])), 13)
        background = x[:rate]
        self.assertLess(level(enhance(background, rate)), level(background))

    def test_high_pass_and_gain_cap(self):
        rate = 48000
        t = np.arange(rate * 2) / rate
        # A tone below the AGC target by 40 dB, separated from silence.
        x = np.zeros((len(t), 2))
        x[rate:, 0] = np.sqrt(2) * 0.001 * np.sin(2 * np.pi * 500 * t[rate:])
        x[rate:, 1] = np.sqrt(2) * 0.001 * np.sin(2 * np.pi * 20 * t[rate:])
        y = enhance(x, rate)[rate + 4800:rate + 14400]
        self.assertAlmostEqual(level(y[:, 0]), -30, delta=0.2)
        self.assertLess(level(y[:, 1]), -53)

    def test_silence_and_short_selection(self):
        for n in (0, 1, 2, 97, 481, 8000):
            x = np.zeros((n, 2))
            np.testing.assert_array_equal(enhance(x, 48000), x)
