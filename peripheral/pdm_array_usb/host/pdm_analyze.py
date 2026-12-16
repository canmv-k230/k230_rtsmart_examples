#!/usr/bin/env python3
"""Offline PDM array measurements; no serial connection or playback required."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

import pdm_acoustics as ac
import pdm_capture as pc


class FileReader(pc.PacketReader):
    def configure(self, header):
        # The Dec 14 protocol-4 archives and the native RAM recorder use
        # length-framed PCM without USB CRCs. Never use this on a live link.
        if header.get("protocol") == 4 or ("protocol" not in header and
                                          header.get("firmware") == "k230-pdm-array"):
            return
        super().configure(header)


def load(path, pdm_wav=False):
    if path.suffix.lower() == ".wav":
        rate, x = wavfile.read(path)
        if x.ndim == 1:
            x = x[:, None]
        positive_rail = 1.0
        if x.dtype.kind == "i":
            scale = 2**(8*x.itemsize-1)
            positive_rail -= 1 / scale
            x = x.astype(float) / scale
        elif x.dtype.kind != "f":
            raise ValueError("expected signed PCM or floating-point WAV")
        # scipy left-aligns 24-bit PCM in int32.
        if pdm_wav:
            x = x * (2**23 / pc.DC_FULL_SCALE[0x04])
        slots = list(range(x.shape[1]))
        return rate, x, slots, slots, {}, dict(scale="pdm" if pdm_wav else "wav", errors=[],
                                               wav_positive_rail=positive_rail)

    c = pc.Capture.load(path, reader=FileReader())
    h, end = c.header, c.end or {}
    width = c.sample_bytes
    if (h.get("mics") not in (16, 32) or not 0 < h["mask"] < 1 << h["mics"] or
            pc.SAMPLE_BYTES.get(h["format"]) != width or not 0 <= h["rate"] < len(pc.RATES_HZ)
            or any(not 0 <= m < h["mics"] for m in c.physical_mics)):
        raise ValueError("invalid capture format or routing")
    n = sum(count for _, count, _ in c.runs)
    if (not n or c.truncated is not None or end.get("frames") != n or end.get("next") != n
            or c.frame_range() != (0, n) or c.held() != n):
        raise ValueError("truncated, missing or duplicate frames; refusing to measure padded silence")
    errors = [k for k in ("dropped", "fpga_dropped", "buffer_dropped", "hw_drops",
                          "crc_errors", "order_errors", "overrun", "error") if end.get(k)]
    if end.get("stop") not in ("done", "frames", "host"):
        errors.append("stop")
    if any("gain" in event for event in c.gain_events):
        errors.append("live_gain")
    pcm = c.interleaved(0, n)
    if width == 3:
        x = np.column_stack([pc.decode_channel(pcm, len(c.channels), width, i)
                             for i in range(len(c.channels))])
    else:
        x = np.frombuffer(pcm, "<i" + str(width)).reshape(n, -1)
    scale = pc.dc_full_scale(h) * (256 if width == 3 else 1)
    meta = dict(scale="pdm", errors=errors, end=end, damaged=len(c.damaged),
                resent=len(c.resent), protocol=h.get("protocol"), gain_events=c.gain_events)
    return c.rate_hz, x.astype(float)/scale, c.channels, c.physical_mics, h, meta


def bursts(x, rate):
    """Group contiguous 1 ms outliers; use channel-specific robust HF baseline."""
    lo, hi = min(8000, rate/6), min(20000, rate*.45)
    filtered = signal.sosfilt(signal.butter(5, [lo, hi], fs=rate, btype="bandpass", output="sos"),
                              x - np.median(x))
    size = round(rate/1000)
    frames = filtered[:len(x)//size*size].reshape(-1, size)
    levels = ac.db(np.sqrt(np.mean(frames**2, axis=1)))
    baseline = np.median(levels)
    threshold = max(-75, baseline + 12, baseline + 6*np.median(abs(levels - baseline)))
    return levels, threshold, baseline, size


def annotate_bursts(meta, traces, rate, skip):
    if not traces:
        return
    median = np.median([t[1] for t in traces], axis=0)
    for row, levels, threshold, baseline, size in traces:
        metrics, events = group_bursts(levels, threshold, baseline, size, rate, median)
        row.update(metrics)
        for event in events:
            event["start_s"] += skip/rate
            meta["events"].append(dict(slot=row["slot"], mic=row["mic"], **event))


def group_bursts(levels, threshold, baseline, size, rate, median):
    events = []
    indices = np.flatnonzero(levels > threshold)
    excess = levels - median
    for group in np.split(indices, np.flatnonzero(np.diff(indices) > 1)+1):
        if group.size:
            events.append(dict(start_s=float(group[0]*size/rate), duration_ms=int(group.size),
                               hf_dbfs=float(levels[group].max()), excess_db=float(excess[group].max())))
    return dict(hf_median_dbfs=float(baseline), hf_threshold_dbfs=float(threshold),
                spike_count=len(events), flagged_ms=len(indices),
                isolated_ms=int(np.sum(excess[indices] >= 12))), events


def steady(x, rate, hz):
    if not 0 < hz < rate/2 or len(x) < rate:
        raise ValueError("need a 1 s steady tone and nonzero, sub-Nyquist measurement bin")
    start = (len(x)-rate)//2
    block = x[start:start+rate]
    return float(ac.db(ac.amplitude(block - block.mean(), rate, hz)))


def inspect(path, *, population=None, pdm_wav=False, reference=None, geometry=None,
            fixture=False, spl=None, driven=None, alias=None, settle=0):
    rate, x, slots, mics, h, meta = load(path, pdm_wav)
    skip = round(settle * rate)
    x = x[skip:]
    if (not 1 <= len(slots) <= 32 or rate < 8000 or skip < 0 or len(x) < rate//100
            or not np.isfinite(x).all()):
        raise ValueError("need finite PCM, 1..32 channels and >=10 ms after settling")
    if population is not None and not 0 < population <= 0xffffffff:
        raise ValueError("invalid population")
    present = None
    if "disconnected" in h:
        present = ((1 << h["mics"])-1) & ~h["disconnected"]
    dc_mode = h.get("dc", 0 if h.get("protocol") == 5 else None)
    meta.update(file=str(path), frames=len(x), rate_hz=rate, population=population,
                detected=present, dc=dc_mode, test=h.get("test"), settle_s=settle,
                calibration=h.get("cal"), channels=[], events=[])
    rows, data, traces = meta["channels"], {}, []
    gains = pc.header_gains(h) if "gain" in h and "live_gain" not in meta["errors"] else None
    clip = meta.get("end", {}).get("clip_mask", 0)
    rail = 8388608/8000000 if meta["scale"] == "pdm" else 1
    for slot, mic, samples in zip(slots, mics, x.T):
        row = dict(slot=slot, mic=mic, gain_q12=gains[mic] if gains else None, dc_mode=dc_mode,
                   inverted_input=bool(h.get("invert", 0) >> mic & 1) if h else None)
        rows.append(row)
        if population is not None and not population >> mic & 1:
            row["status"] = "EXCLUDED"
            continue
        if present is not None and not present >> mic & 1:
            row["status"] = "MISSING"
            continue
        dc = float(np.mean(samples))
        upper = meta["wav_positive_rail"] if meta["scale"] == "wav" else rail
        clips = int(np.count_nonzero((samples <= -rail) | (samples >= upper)))
        status = "INVALID" if meta["errors"] or np.ptp(samples) == 0 else "OK"
        if clips or clip >> slot & 1:
            status = "CLIP"
        row.update(status=status, dc_fs=dc, dc_dbfs=float(ac.db(dc)), clip_samples=clips,
                   peak_dbfs=float(ac.db(abs(samples).max())),
                   rms_dbfs=float(ac.db(np.sqrt(np.mean(samples**2)))),
                   ac_dbfs=float(ac.db(ac.band_rms(samples, rate))))
        traces.append((row, *bursts(samples, rate)))
        if mic in data and (fixture or driven is not None):
            raise ValueError("duplicate physical mapping for fixture")
        data[mic] = samples
    annotate_bursts(meta, traces, rate, skip)
    if (driven is not None or alias) and (not data or any(
            r["status"] not in ("OK", "EXCLUDED") for r in rows)):
        raise ValueError("missing, invalid or clipped measurement channel")
    if fixture:
        ref = min(data) if data and reference is None else reference
        if rate != ac.RATE or ref not in data or h.get("test"):
            raise ValueError("fixture needs 48 kHz live audio and a populated reference")
        if geometry and not data.keys() <= geometry.keys():
            raise ValueError("geometry must give expected delay for each populated mic")
        measurements, meta["fixture"] = ac.fixture(data, ref, geometry or {}, spl)
        for row in rows:
            if row["mic"] in measurements:
                row.update(measurements[row["mic"]])
    if driven is not None:
        if driven not in data or len(data) < 2:
            raise ValueError("need driven mic plus victim")
        source = steady(data[driven], rate, 1000)
        if source < -60:
            raise ValueError("weak crosstalk fixture")
        meta["driven"] = driven
        for row in rows:
            mic = row["mic"]
            if mic in data and mic != driven:
                row.update(crosstalk_db=steady(data[mic], rate, 1000) - source,
                           same_lane=mic//2 == driven//2, adjacent_lane=abs(mic//2-driven//2) == 1)
    if alias:
        hz, input_dbfs = alias
        if hz <= rate/2 or hz != int(hz) or not np.isfinite(input_dbfs):
            raise ValueError("specify integer out-of-band Hz and known RMS dBFS")
        folded = abs((hz+rate/2) % rate - rate/2)
        meta.update(input_hz=hz, input_dbfs=input_dbfs, folded_hz=folded)
        for row in rows:
            if row["mic"] in data:
                level = steady(data[row["mic"]], rate, folded)
                row.update(alias_dbfs=level, rejection_db=input_dbfs-level)
    return meta


def table(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r)) or [
        "slot", "mic", "start_s", "duration_ms", "hf_dbfs", "excess_db"]
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save(report, out):
    out.mkdir(parents=True, exist_ok=True)
    for key in ("channels", "events"):
        table(out / (key + ".csv"), report[key])
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="*", type=Path)
    p.add_argument("--out", type=Path, default=Path("analysis"))
    p.add_argument("--stimulus", type=Path, help="create 17 s mono fixture WAV")
    p.add_argument("--population", type=lambda v: int(v, 0))
    p.add_argument("--board-sn")
    p.add_argument("--fixture-id")
    p.add_argument("--bitstream")
    p.add_argument("--pdm-wav", action="store_true", help="WAV exported at unmodified FPGA scale")
    p.add_argument("--settle", type=float, default=0, help="ignore initial seconds")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--fixture", action="store_true")
    modes.add_argument("--driven", type=int, help="isolated 1 kHz input: physical mic")
    modes.add_argument("--alias", nargs=2, type=float, metavar=("INPUT_HZ", "RMS_DBFS"))
    p.add_argument("--reference", type=int)
    p.add_argument("--geometry", type=Path, help="JSON: physical mic -> expected propagation in samples")
    p.add_argument("--spl", type=float, help="calibrated SPL of 1 kHz tone")
    args = p.parse_args()
    if not args.files and not args.stimulus:
        p.error("supply WAV/.pdmcap recordings or --stimulus")
    if len({f.stem for f in args.files}) != len(args.files):
        p.error("capture stems must be distinct")
    if not args.fixture and any(v is not None for v in (args.reference, args.spl, args.geometry)):
        p.error("reference, geometry and SPL require --fixture")
    try:
        if args.stimulus:
            with args.stimulus.open("xb") as f:
                wavfile.write(f, ac.RATE, np.rint(ac.stimulus()*2**31).astype(np.int32))
        geometry = None
        if args.geometry:
            geometry = {int(k): float(v) for k, v in json.loads(args.geometry.read_text()).items()}
        summary = []
        for path in args.files:
            report = inspect(path, population=args.population, pdm_wav=args.pdm_wav,
                             reference=args.reference, geometry=geometry, fixture=args.fixture,
                             spl=args.spl, driven=args.driven, alias=args.alias, settle=args.settle)
            report.update(board_sn=args.board_sn, fixture_id=args.fixture_id, bitstream=args.bitstream)
            save(report, args.out / path.stem)
            summary.extend(dict(file=path.name, rate_hz=report["rate_hz"], frames=report["frames"],
                                scale=report["scale"], **row) for row in report["channels"])
            print(path.name, report["frames"], "frames;", len(report["events"]), "HF events;",
                  "errors:", report["errors"])
        if len(args.files) > 1:
            table(args.out / "summary.csv", summary)
    except (OSError, ValueError, KeyError, pc.ProtocolError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
