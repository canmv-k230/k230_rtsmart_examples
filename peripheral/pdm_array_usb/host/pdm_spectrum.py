"""Bounded, gap-aware spectrum measurements on the viewer's original PCM."""

from dataclasses import dataclass

import numpy as np


MIN_WINDOWS = 4
MIN_COHERENCE = 0.8
MAX_WINDOWS = 16
HISTORY_SECONDS = 4


@dataclass
class Spectrum:
    hz: np.ndarray
    dbfs: np.ndarray          # [physical mic row, frequency], bin-centered peak
    phase: np.ndarray         # mic minus reference in degrees
    coherence: np.ndarray
    valid: int
    total: int
    history: np.ndarray      # [time, frequency], oldest first; gaps are NaN


def connected(store):
    """Physical mic numbers in display order, independent of slot routing."""
    missing = store.header.get("disconnected", 0)
    return sorted(m for m in store.channels if not (missing >> m) & 1)


def _db(power):
    with np.errstate(divide="ignore"):
        return 10 * np.log10(power)


def analyze(store, start, stop, mic, reference, window_ms, waterfall=False):
    """Welch averages ending at stop (exclusive), restricted to [start, stop)."""
    size = store.rate * window_ms // 1000
    hop = size // 2
    if stop - start < size:
        return None
    # Keep the analysis interval bounded even on multi-minute recordings.
    span = min(stop - start, store.rate * HISTORY_SECONDS)
    rows = 1 + (span - size) // hop
    recent = min(rows, MAX_WINDOWS, 1 + (store.rate - size) // hop)
    if not waterfall:
        rows = recent
    starts = stop - size - hop * np.arange(rows - 1, -1, -1)
    valid = np.ones(rows, dtype=bool)
    for a, b in reversed(store.missing):
        if b <= starts[0]:
            break
        valid &= (starts >= b) | (starts + size <= a)

    window = np.hanning(size + 1)[:-1]
    window *= 2 / window.sum() / store.full_scale
    hz = np.fft.rfftfreq(size, 1 / store.rate)
    mics = connected(store)
    dbfs, phase, coherence = np.full((3, len(mics), len(hz)), np.nan)
    history = np.full((rows if waterfall else 0, len(hz)), np.nan)
    use = valid[-recent:]
    count = int(use.sum())
    result = Spectrum(hz, dbfs, phase, coherence, count, recent, history)

    def transform(channel):
        track = store.channels.index(channel)
        data = store.data[starts[0]:stop, track]
        frames = np.lib.stride_tricks.sliding_window_view(data, size)[::hop]
        if not waterfall or channel != mic:
            frames = frames[-recent:][use]
        # Only one channel at a time, without copying the entire capture.
        centered = frames - frames.mean(axis=1, keepdims=True)
        bins = np.fft.rfft(centered * window, axis=1)
        bins[:, 0] = 0
        bins[:, -1] *= 0.5  # Nyquist has no mirror.
        if waterfall and channel == mic:
            history[valid] = _db(np.abs(bins[valid]) ** 2)
            return bins[-recent:][use]
        return bins

    if not count:
        if waterfall and valid.any():
            transform(mic)
        return result
    ref = transform(reference)
    rr = np.mean(np.abs(ref) ** 2, axis=0)
    for i, channel in enumerate(mics):
        bins = ref if channel == reference else transform(channel)
        xx = np.mean(np.abs(bins) ** 2, axis=0)
        dbfs[i] = _db(xx)
        if count < MIN_WINDOWS or channel == reference:
            continue
        cross = np.mean(bins * ref.conj(), axis=0)
        # Avoid reporting phase on silence or numerical residue (< -140 dBFS).
        excited = (xx > 1e-14) & (rr > 1e-14)
        np.divide(np.abs(cross) ** 2, xx * rr, out=coherence[i], where=excited)
        np.clip(coherence[i], 0, 1, out=coherence[i])
        reliable = coherence[i] >= MIN_COHERENCE
        phase[i, reliable] = np.angle(cross[reliable], deg=True)
    return result
