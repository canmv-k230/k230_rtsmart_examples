"""Offline, stereo-linked monitoring for the PDM capture viewer."""

import numpy as np
from scipy import ndimage, signal

HIGH_PASS_HZ = 80
TARGET_DBFS = -20
MAX_GAIN_DB = 30
EXPANSION_DB = 15
CEILING_DBFS = -1


def _voice_gain(level):
    """Gain in dB for 10 ms frames of the louder side of the stereo mix."""
    # Track the lower envelope over two seconds. Bound it so digital
    # silence and selections of uninterrupted speech are both usable.
    floor = ndimage.percentile_filter(level, 15, size=min(201, len(level)))
    # A click should drive the peak limiter, not the slower AGC.
    steady = ndimage.median_filter(level, size=5)
    above = steady - np.clip(floor, -80, -59)
    active = above >= 9
    if not active.any():
        return np.full_like(level, -EXPANSION_DB)

    # Average power only over active frames. Interpolate through pauses
    # instead of turning up the room as speech dies away.
    weight = ndimage.gaussian_filter1d(active.astype(float), 12)
    power = ndimage.gaussian_filter1d(active * 10 ** (steady / 10), 12)
    valid = np.flatnonzero(weight > 0.01)
    rms_db = 10 * np.log10(power[valid] / weight[valid])
    gain = np.interp(np.arange(len(level)), valid, TARGET_DBFS - rms_db)

    # Soft expansion with a short hold across consonants and syllables.
    opened = ndimage.maximum_filter1d(np.clip((above - 3) / 6, 0, 1), 9, origin=2)
    reduction = EXPANSION_DB * (1 - ndimage.gaussian_filter1d(opened, 1.5))
    return np.minimum(gain, MAX_GAIN_DB) - reduction


def monitor(stereo, rate, gain_db, high_pass=True):
    """Fixed gain in PDM FS units; only reduce gain to avoid overload."""
    if not len(stereo):
        return stereo.copy()
    if high_pass:
        sos = signal.butter(2, HIGH_PASS_HZ, "highpass", fs=rate, output="sos")
        # Start at the first sample to avoid a DC step after a gap.
        zi = signal.sosfilt_zi(sos)[:, :, None] * stereo[0]
        y, _ = signal.sosfilt(sos, stereo, axis=0, zi=zi)
    else:
        y = stereo.copy()
    return _limit(y, rate, gain_db)


def enhance(stereo, rate):
    """Process one contiguous, DC-centered (frames, 2) mix in PDM FS units."""
    if not len(stereo):
        return stereo.copy()
    sos = signal.butter(2, HIGH_PASS_HZ, "highpass", fs=rate, output="sos")
    y = signal.sosfilt(sos, stereo, axis=0)
    hop = rate // 100
    starts = np.arange(0, len(y), hop)
    lengths = np.diff(np.r_[starts, len(y)])
    power = np.add.reduceat(y * y, starts, axis=0).max(axis=1) / lengths
    return _limit(y, rate, _voice_gain(10 * np.log10(np.maximum(power, 1e-16))))


def _limit(y, rate, gain):
    """Apply a fixed or per-frame gain in dB to a private stereo buffer."""
    hop = rate // 100
    starts = np.arange(0, len(y), hop)
    # Limit both ends of each ramp by the peak in that frame. Linear
    # interpolation then cannot overshoot, even on a one-sample transient.
    peaks = np.maximum.reduceat(np.abs(y), starts, axis=0).max(axis=1)
    limit = CEILING_DBFS - 20 * np.log10(np.maximum(peaks, 1e-8))
    # Recover no faster than 1 dB per 10 ms after a limited peak.
    index = np.arange(len(limit))
    limit = np.minimum.accumulate(limit - index) + index
    gain = np.minimum(gain, limit)
    edges = np.r_[gain[0], np.minimum(gain[:-1], gain[1:]), gain[-1]]
    amplitude = 10 ** (edges / 20)
    # Interpolate in chunks to bound scratch space on long recordings.
    for start in range(0, len(y), rate * 10):
        chunk = y[start:start + rate * 10]
        positions = np.arange(len(chunk)) / hop + start // hop
        chunk *= np.interp(positions, np.arange(len(edges)), amplitude)[:, None]
    return y
