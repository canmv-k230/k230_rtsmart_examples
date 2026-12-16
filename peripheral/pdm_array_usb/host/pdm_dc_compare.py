#!/usr/bin/env python3
"""Compare repeated silence and 1 kHz captures at each hardware DC setting."""
import argparse
import json
from pathlib import Path

import numpy as np

import pdm_acoustics as ac
import pdm_analyze as analyzer
import pdm_capture as pc

RATE = ac.RATE
MODES = (0, 10, 20, 80, 80, 20, 10, 0)


def stimulus():
    t = np.arange(2 * RATE) / RATE
    fade = np.clip(np.minimum(t, 2-t) / .06, 0, 1)
    tone = .1 * np.sin(2*np.pi*1000*t) * fade
    return np.pad(tone.astype(np.float32), (3*RATE, 0))


def record(folder, port, device, mics):
    # Optional live mode only. Never change the OS volume or playback device.
    import sounddevice as sd

    signal = np.repeat(stimulus()[:, None], 2, axis=1)
    sd.check_output_settings(device=device, channels=2, dtype="float32", samplerate=RATE)
    folder.mkdir(parents=True, exist_ok=False)
    with pc.open_port(port) as link:
        info = pc.read_info(link)
        if (info["running"] or info.get("ram_bytes", 0) < 7*RATE*len(mics)*3 or
                max(mics) >= info["mics"] or any(info["disconnected"] >> m & 1 for m in mics)):
            raise ValueError("check idle state, snapshot RAM and selected microphones")
        for i, hz in enumerate(MODES):
            command = pc.capture_command(True, 4, 4, mics, 7*RATE, dc_block=hz, calibration="off")

            def play(capture, kind):
                if kind == "H" and capture.physical_mics == mics:
                    sd.play(signal, RATE, device=device)

            path = folder / f"r{i}_dc{hz}.pdmcap"
            print(path, flush=True)
            with path.open("xb") as f:
                try:
                    c = pc.run_command(link, command, f, on_packet=play)
                    pc.recover(link, c, f)
                    if sd.wait() or (c.end or {}).get("stop") != "done":
                        raise ValueError(f"{path}: playback or recording failed")
                finally:
                    sd.stop()


def levels(x):
    # The 2 s quiet window and 1 s tone window avoid filter startup, audio
    # buffering, the 60 ms fades and the return to silence.
    quiet = x[RATE//2:5*RATE//2]
    tone = x[15*RATE//4:19*RATE//4]
    level = ac.tone_stats(tone)
    if level is None:
        raise ValueError("1 kHz tone absent")
    blocks = np.split(tone, 10)
    swing = float(np.ptp(ac.db([ac.amplitude(b, RATE, 1000) for b in blocks])))
    quiet_level = float(ac.db(ac.band_rms(quiet, RATE)))
    # 0.5 Hz bins. Divide by window power to preserve RMS units.
    w = np.hanning(len(quiet))
    power = 2 * abs(np.fft.rfft((quiet - quiet.mean())*w))**2 / (len(w) * np.sum(w*w))
    result = dict(dc_dbfs=float(ac.db(quiet.mean())), quiet_dbfs=quiet_level,
                  tone_dbfs=level["tone_dbfs"], tone_swing_db=swing, residual_dbfs=level["residual_dbfs"],
                  tone_ok=bool(level["tone_dbfs"] - quiet_level >= 12 and swing <= .5 and level["thdn_pct"] <= 23))
    for a, b in ((5, 20), (20, 100), (100, 1000), (1000, 8000), (8000, 20000)):
        result[f"quiet_{a}_{b}_dbfs"] = float(ac.db(np.sqrt(power[2*a:2*b].sum())))
    return result


def inspect(path, hz, mics):
    rate, x, slots, ids, h, meta = analyzer.load(path)
    end = meta.get("end", {})
    if (rate != RATE or len(x) != 7*RATE or slots != mics or ids != mics or
            h.get("protocol") != 5 or h.get("format") != 4 or h.get("mode") != "ram"
            or h.get("test") or h.get("cal") or h.get("invert") or "gain" not in h
            or h.get("dc", 0) != pc.DC_HZ.index(hz) or "disconnected" not in h
            or any(h["disconnected"] >> m & 1 or pc.header_gains(h)[m] != pc.GAIN_UNITY for m in mics)):
        raise ValueError(f"{path}: unexpected capture configuration or population")
    if (meta["errors"] or end.get("stop") != "done" or end.get("clip_mask") != 0 or
            end.get("hw_drops") != 0 or np.max(abs(x)) >= 4194304/4000000):
        raise ValueError(f"{path}: invalid or clipped data")
    return [dict(file=path.name, mic=m, dc_hz=hz, **levels(y)) for m, y in zip(ids, x.T)]


def analyze(folder, mics):
    rows = []
    for i, hz in enumerate(MODES):
        rows.extend(inspect(folder / f"r{i}_dc{hz}.pdmcap", hz, mics))
    results = []
    for hz in sorted(set(MODES)):
        group = [r for r in rows if r["dc_hz"] == hz]
        metrics = {k: float(np.median([r[k] for r in group])) for k in group[0] if k.endswith("dbfs")}
        passed = sum(r["tone_ok"] for r in group)
        metrics.update(dc_hz=hz, usable_tones=passed, total=len(group))
        print(f"{hz:2} Hz: DC {metrics['dc_dbfs']:.2f}, quiet {metrics['quiet_dbfs']:.2f}, "
              f"tone {metrics['tone_dbfs']:.2f} dBFS, usable tones {passed}/{len(group)}")
        results.append(metrics)
    analyzer.table(folder / "dc_channels.csv", rows)
    analyzer.table(folder / "dc_summary.csv", results)
    report = dict(mics=mics, rate_hz=RATE, summary=results, measurements=rows)
    (folder / "dc_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--mics", required=True)
    p.add_argument("--port")
    p.add_argument("--play-device", type=int, help="play 8 tones on this device and record into a NEW folder")
    args = p.parse_args()
    try:
        mics = pc.parse_mics(args.mics, 32)
        if args.play_device is not None:
            record(args.folder, args.port, args.play_device, mics)
        analyze(args.folder, mics)
    except (ImportError, KeyError, ValueError, OSError, pc.ProtocolError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
