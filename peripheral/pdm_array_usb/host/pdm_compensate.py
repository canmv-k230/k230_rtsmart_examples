#!/usr/bin/env python3
"""Offline V2 residual delay and sixth-octave matching for 48 kHz arrays."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

import pdm_acoustics as ac
import pdm_analyze as analyzer
import pdm_capture as pc

SCHEMA = "pdm-offline-v2"
BANDS = tuple(round(125 * 2**(i/6)) for i in range(37))
MAX_DELAY = 2.0
MAX_GAIN = 3.0
DELAY_SPREAD = .05
GAIN_SPREAD = .25


def populated(mask):
    if not 0 < mask <= 0xffffffff or mask.bit_count() < 2:
        raise ValueError("need at least two populated physical mics")
    return [m for m in range(32) if mask >> m & 1]


def recording(path, mask, exclude=0):
    if exclude < 0 or exclude & ~mask:
        raise ValueError("exclude only populated physical mics")
    rate, x, slots, mics, h, meta = analyzer.load(path)
    active = populated(mask & ~exclude)
    count = h.get("mics", len(mics))
    if (rate != ac.RATE or not 2 <= count <= 32 or mask >= 1 << count or
            any(mics.count(m) != 1 for m in active)):
        raise ValueError(f"{path}: expected 48 kHz and each populated input exactly once")
    if h:
        if (h.get("protocol") != 5 or h.get("test") or "gain" not in h or "disconnected" not in h
                or ((1 << count)-1) & ~h["disconnected"] != mask):
            raise ValueError(f"{path}: require live v5 capture with matching population and gain readback")
    if meta["errors"] or not len(x):
        raise ValueError(f"{path}: failed or empty capture")
    clip = meta.get("end", {}).get("clip_mask", 0)
    rail = 4194304/4000000 if h else 1.
    data = {}
    for m in active:
        i = mics.index(m)
        v = x[:, i].astype(float, copy=False)
        if (not np.isfinite(v).all() or v.min() <= -rail or v.max() >= meta.get("wav_positive_rail", rail)
                or clip >> slots[i] & 1):
            raise ValueError(f"{path}: invalid or clipped mic {m}")
        data[m] = v
    # Compare physical processing, not the packed slot order.
    config = dict(mics=count, scale=meta["scale"], format=h.get("format"), cal=h.get("cal"),
                  dc=h.get("dc", 0), invert=h.get("invert", 0) & (mask & ~exclude),
                  gains=[pc.header_gains(h)[m] for m in active] if h else None)
    return data, config


def measure(data, reference, geometry):
    rows, info = ac.fixture(data, reference, geometry, None, BANDS)
    for m, row in rows.items():
        if row["fixture"] != "VALID" or row["inverted"] or row["coherence"] < .9:
            raise ValueError(f"mic {m}: invalid tone, polarity or coherence; check the fixture")
    # Hash the aligned noise section, not the file name, header or pre-roll.
    i = info["start_frame"] + 12 * ac.RATE
    digest = hashlib.sha256()
    for m in sorted(data):
        digest.update(data[m][i:i + ac.RATE].astype("<f8", copy=False).tobytes())
    return rows, digest.hexdigest()


def errors(row):
    return np.array([row["delay_samples"], *(row[f"gain_{hz}_db"] for hz in BANDS)])


def estimate(measurements):
    correction = {}
    for m in measurements[0]:
        values = np.stack([errors(rows[m]) for rows in measurements])
        span = np.ptp(values, axis=0)
        if not np.isfinite(values).all() or span[0] > DELAY_SPREAD or span[1:].max() > GAIN_SPREAD:
            raise ValueError(f"mic {m}: inconsistent delay or response across takes")
        target = -np.median(values, axis=0)
        if abs(target[0]) > MAX_DELAY or abs(target[1:]).max() > MAX_GAIN:
            raise ValueError(f"mic {m}: correction exceeds limits; check routing and geometry")
        # Do not chase changes smaller than the observed variation.
        target[abs(target) <= np.maximum(span, [.02] + [.1]*len(BANDS))] = 0
        correction[str(m)] = dict(delay_samples=float(target[0]), gain_db=target[1:].tolist())
    return correction


def compensate(x, setting):
    delay = setting["delay_samples"]
    levels = np.asarray(setting["gain_db"], dtype=float)
    if (not abs(delay) <= MAX_DELAY or levels.shape != (len(BANDS),) or
            not np.all(np.abs(levels) <= MAX_GAIN)):
        raise ValueError("invalid V2 filter parameters")
    if delay == 0 and not levels.any():
        return x
    # Offline, centered FIRs: remove their common latency. A late mic gets
    # a negative delay, with no circular wrap from the end of the take.
    taps = np.sinc(np.arange(-32, 33) - delay) * np.kaiser(65, 9)
    taps /= taps.sum()
    if levels.any():
        gains = 10**(levels / 20)
        # Keep the final target through the upper edge of the 8 kHz band.
        upper = BANDS[-1] * 2**(1/12)
        eq = signal.firwin2(2049, [0, *BANDS, upper, 12000, ac.RATE/2],
                            [gains[0], *gains, gains[-1], 1, 1], fs=ac.RATE, window=("kaiser", 7))
        taps = np.convolve(taps, eq)
    return signal.oaconvolve(x, taps, mode="same")


def process(data, correction):
    output = {m: compensate(x, correction[str(m)]) for m, x in data.items()}
    for m, y in output.items():
        if not np.isfinite(y).all() or np.max(abs(y)) >= 1:
            raise ValueError(f"mic {m}: insufficient output headroom; no normalization applied")
    return output


def checksum(profile):
    return hashlib.sha256(json.dumps(profile, sort_keys=True, allow_nan=False).encode()).hexdigest()


def fit(training, verify, mask, reference, geometry, board_sn, bitstream, fixture_id, exclude=0):
    active = populated(mask & ~exclude)
    if len(training) < 2 or reference not in active:
        raise ValueError("need two training takes and a populated reference")
    if not all(v.strip() for v in (board_sn, bitstream, fixture_id)):
        raise ValueError("need board serial, bitstream and fixture ID")
    if not all(m in geometry and np.isfinite(geometry[m]) for m in active):
        raise ValueError("supply expected arrival times for every populated mic")
    takes, digests, config = [], [], None
    for path in [*training, verify]:
        data, actual = recording(path, mask, exclude)
        if config is not None and actual != config:
            raise ValueError(f"{path}: input processing changed between takes")
        config = actual
        rows, digest = measure(data, reference, geometry)
        if digest in digests:
            raise ValueError(f"{path}: duplicate take; need independent recordings")
        digests.append(digest)
        takes.append(rows)
    before = takes.pop()
    correction = estimate(takes)
    after, _ = measure(process(data, correction), reference, geometry)
    for m, row in after.items():
        residual = abs(errors(row))
        phase = max(abs(row[f"phase_{hz}_deg"]) for hz in BANDS)
        if (residual[0] > .05 or residual[1:].max() > .5 or phase > 5 or
                residual[0] > abs(errors(before[m])[0]) + .01 or
                residual[1:].max() > abs(errors(before[m])[1:]).max() + .05):
            raise ValueError(f"mic {m}: independent verification failed")
    profile = dict(schema=SCHEMA, rate_hz=ac.RATE, bands_hz=list(BANDS), board_sn=board_sn,
                   bitstream=bitstream, fixture_id=fixture_id, population=mask, exclude=exclude, reference=reference,
                   geometry={str(m): geometry[m] for m in active}, processing=config,
                   noise_sha256=digests, training=[{str(m): errors(t[m]).tolist() for m in active}
                                                  for t in takes],
                   correction=correction, before={str(m): r for m, r in before.items()},
                   after={str(m): r for m, r in after.items()})
    return dict(profile, sha256=checksum(profile))


def apply(profile, path, output, board_sn, bitstream):
    body = dict(profile)
    digest = body.pop("sha256")
    if (digest != checksum(body) or body["schema"] != SCHEMA or body["rate_hz"] != ac.RATE
            or body["bands_hz"] != list(BANDS) or body["board_sn"] != board_sn
            or body["bitstream"] != bitstream):
        raise ValueError("V2 checksum, identity or format mismatch")
    data, config = recording(path, body["population"], body["exclude"])
    if config != body["processing"]:
        raise ValueError("input processing does not match the verified profile")
    corrected = process(data, body["correction"])
    wav = np.zeros((len(next(iter(data.values()))), config["mics"]), dtype=np.float32)
    for m, y in corrected.items():
        wav[:, m] = y
    with output.open("xb") as f:
        wavfile.write(f, ac.RATE, wav)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    train = sub.add_parser("fit")
    train.add_argument("takes", type=Path, nargs="+")
    train.add_argument("--verify", type=Path, required=True)
    train.add_argument("--fixture-id", required=True)
    train.add_argument("--population", type=lambda s: int(s, 0), required=True)
    train.add_argument("--exclude", type=lambda s: int(s, 0), default=0,
                       help="populated physical mics to omit from analysis and output")
    train.add_argument("--reference", type=int, help="default: lowest included physical mic")
    group = train.add_mutually_exclusive_group(required=True)
    group.add_argument("--geometry", type=Path, help="JSON: physical mic -> arrival delay in samples")
    group.add_argument("--equidistant", action="store_true")
    use = sub.add_parser("apply")
    use.add_argument("profile", type=Path)
    use.add_argument("recording", type=Path)
    for cmd in (train, use):
        cmd.add_argument("--board-sn", required=True)
        cmd.add_argument("--bitstream", required=True)
        cmd.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    try:
        if a.mode == "fit":
            active = populated(a.population & ~a.exclude)
            reference = active[0] if a.reference is None else a.reference
            geometry = {m: 0 for m in active}
            if a.geometry:
                geometry = {int(k): float(v) for k, v in json.loads(a.geometry.read_text()).items()}
            profile = fit(a.takes, a.verify, a.population, reference, geometry,
                          a.board_sn, a.bitstream, a.fixture_id, a.exclude)
            with a.out.open("x", encoding="utf8") as f:
                json.dump(profile, f, indent=2, allow_nan=False)
            for m, row in profile["after"].items():
                print("mic %s: delay %.4f -> %.4f samples, worst gain error %.3f -> %.3f dB" %
                      (m, profile["before"][m]["delay_samples"], row["delay_samples"],
                       max(abs(errors(profile["before"][m])[1:])), max(abs(errors(row)[1:]))))
        else:
            apply(json.loads(a.profile.read_text()), a.recording, a.out, a.board_sn, a.bitstream)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, pc.ProtocolError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
