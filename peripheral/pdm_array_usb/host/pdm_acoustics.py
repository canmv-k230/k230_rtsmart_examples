"""Fixed-scale microphone fixture measurements. Frequencies in Hz; delays in samples."""
import numpy as np
from scipy import signal

RATE = 48000
BANDS = (250, 1000, 4000, 8000)
MIN_COHERENCE = 0.8


def db(amplitude):
    return 20 * np.log10(np.maximum(np.abs(amplitude), 1e-12))


def stimulus():
    """Silence, tone, log sweep, white noise, low-level DR tone."""
    t = np.arange(5 * RATE) / RATE
    tone = np.sin(2 * np.pi * 1000 * t)
    sweep = signal.chirp(t, 20, 5, 20000, method="logarithmic")
    noise = np.random.default_rng(230).standard_normal(4 * RATE)
    return np.concatenate([np.zeros(3 * RATE), .25 * tone[:3 * RATE],
                           .25 * sweep * signal.windows.tukey(len(t), .02),
                           .05 * noise, .001 * tone[:2 * RATE]])


def amplitude(x, rate, freq):
    """RMS complex amplitude of a coherent tone, with its original phase."""
    return x @ np.exp(-2j * np.pi * freq * np.arange(len(x)) / rate) * np.sqrt(2) / len(x)


def tone_stats(x):
    # Integer-second FFT, rectangular window. Reject clock drift instead of
    # reporting fundamental leakage as THD. Do not count DC or ultrasonic bins.
    spectrum = np.abs(np.fft.rfft(x)) * np.sqrt(2) / len(x)
    step = len(x) // RATE
    inband = spectrum[20*step:20000*step+1].copy()
    fundamental = spectrum[1000*step]
    if fundamental < 1e-9:
        return None
    inband[980*step] = 0
    residual = np.linalg.norm(inband)
    harmonics = np.linalg.norm(spectrum[2000*step:20000*step+1:1000*step])
    return dict(tone_dbfs=float(db(fundamental)), thd_pct=float(100 * harmonics / fundamental),
                thdn_pct=float(100 * residual / fundamental), residual_dbfs=float(db(residual)))


def band_rms(x, rate):
    """20 Hz to 20 kHz, or Nyquist at lower rates."""
    p = np.abs(np.fft.rfft(x - x.mean())) ** 2
    f = np.fft.rfftfreq(len(x), 1 / rate)
    p[1:(len(x)+1)//2] *= 2
    return np.sqrt(p[(f >= 20) & (f <= 20000)].sum()) / len(x)


def matching(x, ref, geometry, bands=BANDS):
    """Welch transfer to reference. Remove expected propagation before fitting delay."""
    kw = dict(fs=RATE, nperseg=4800, noverlap=2400)
    f, xx = signal.welch(x, **kw)
    _, rr = signal.welch(ref, **kw)
    _, cross = signal.csd(ref, x, **kw)
    coherence = np.clip(abs(cross)**2 / np.maximum(xx * rr, 1e-50), 0, 1)
    cross *= np.exp(2j * np.pi * f * geometry / RATE)
    use = (f >= 100) & (f <= 8000)
    result = dict(coherence=float(np.median(coherence[use])))
    # Do not unwrap through long, incoherent regions or infer gain there.
    if np.mean(coherence[use] >= MIN_COHERENCE) < .9:
        return result
    for hz in bands:
        # At least three Welch bins per band. A single poorly excited
        # bin must not bias a wide band or hide an incoherent region.
        b = np.abs(f - hz) <= max(20, hz * (2**(1/12) - 1))
        valid = b & (coherence >= MIN_COHERENCE)
        if valid.any() and valid.sum() >= .9 * b.sum():
            result[f"gain_{hz}_db"] = float(db(np.sqrt(xx[valid].sum()/rr[valid].sum())))
            result[f"phase_{hz}_deg"] = float(np.angle(cross[valid].sum(), deg=True))
    good = use & (coherence >= MIN_COHERENCE)
    # Locate the main correlation lobe first, including inverted microphones.
    phat = cross / np.maximum(np.abs(cross), 1e-30)
    corr = np.fft.irfft(np.where(good, phat, 0))
    coarse = int(np.argmax(np.abs(corr)))
    if coarse > len(corr)//2:
        coarse -= len(corr)
    omega = 2 * np.pi * f[good] / RATE
    phase = np.unwrap(np.angle(cross[good] * np.exp(1j * omega * coarse)))
    slope, intercept = np.polyfit(omega, phase, 1)
    result.update(delay_samples=float(coarse - slope), inverted=bool(np.cos(intercept) < 0))
    return result


def response(sweep, original):
    """Relative response of the entire source-room-mic path, referenced to 1 kHz."""
    freqs = np.fft.rfftfreq(len(sweep), 1 / RATE)
    measured = abs(np.fft.rfft(sweep)) ** 2
    intended = abs(np.fft.rfft(original)) ** 2
    values = {}
    for center in (100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000,
                   1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000):
        b = np.abs(freqs - center) < center * .10
        values[center] = db(np.sqrt(measured[b].sum() / intended[b].sum()))
    return {str(k): float(v - values[1000]) for k, v in values.items()}


def align(x, generated):
    sweep = generated[6*RATE:11*RATE]
    if len(x) < len(generated):
        raise ValueError("record the entire 17 s fixture including silence and low tone")
    centered = x - np.mean(x)
    corr = signal.correlate(centered, sweep, mode="valid", method="fft")
    peak = int(np.argmax(abs(corr)))
    energy = np.linalg.norm(centered[peak:peak+len(sweep)]) * np.linalg.norm(sweep)
    score = abs(corr[peak]) / max(energy, 1e-20)
    start = peak - 6*RATE
    if score < .15 or start < 0 or start + len(generated) > len(x):
        raise ValueError("missing or misaligned fixture sweep; record with pre/post-roll")
    return start, float(score)


def fixture(data, reference, geometry, spl, bands=BANDS):
    """Data keyed by physical mic. Never infer SPL from the WAV amplitude."""
    generated = stimulus()
    start, score = align(data[reference], generated)

    def section(x, a, b):
        return x[start+round(a*RATE):start+round(b*RATE)]

    rows, responses = {}, {}
    for mic, x in data.items():
        row = rows[mic] = {}
        silence = section(x, .5, 2.5)
        noise = band_rms(silence, RATE)
        row["silence_dbfs"] = float(db(noise))
        tone = section(x, 3.5, 5.5)
        stats = tone_stats(tone)
        blocks = [abs(amplitude(b, RATE, 1000)) for b in np.split(tone, 20)]
        if (not stats or stats["tone_dbfs"] < -60 or stats["thdn_pct"] > 23 or
                np.ptp(db(blocks)) > .5 or stats["tone_dbfs"] - db(noise) < 13):
            row["fixture"] = "BAD_TONE"
            continue
        row.update(stats)
        if spl is not None:
            row["equivalent_ambient_spl_db"] = spl + row["silence_dbfs"] - stats["tone_dbfs"]
        low = tone_stats(section(x, 15.5, 16.5))
        if low and abs(low["tone_dbfs"] - stats["tone_dbfs"] - db(.001/.25)) <= 1:
            row["low_tone_dbfs"] = low["tone_dbfs"]
            row["dr_db"] = float(db(1/np.sqrt(2)) - low["residual_dbfs"])
        row.update(matching(section(x, 11.25, 14.75), section(data[reference], 11.25, 14.75),
                            geometry.get(mic, 0) - geometry.get(reference, 0), bands))
        if any(f"gain_{freq}_db" not in row for freq in bands):
            row["fixture"] = "LOW_COHERENCE"
            continue
        responses[mic] = response(section(x, 6, 11), generated[6*RATE:11*RATE])
        row["response_span_db"] = float(np.ptp(list(responses[mic].values())))
        row["fixture"] = "VALID"
    spread = {}
    if len(rows) >= 2 and all(r["fixture"] == "VALID" for r in rows.values()):
        for freq in bands:
            spread[str(freq)] = float(np.ptp([r[f"gain_{freq}_db"] for r in rows.values()]))
    return rows, dict(start_frame=start, sweep_correlation=score, reference=reference,
                      response_db=responses, gain_spread_db=spread)
