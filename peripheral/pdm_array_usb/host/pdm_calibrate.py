#!/usr/bin/env python3
"""Match relative mic sensitivity with a continuous, uniform 1 kHz fixture tone."""

import argparse
import datetime
import json
import re
import sys
import zlib

import numpy as np

import pdm_capture as pc


RATE = 48000
TONE = 1000
BLOCK = RATE // 10
LIMITS = dict(min_dbfs=-50, max_dbfs=-6, min_tone_fraction=0.95, stability_db=0.5,
              raw_deviation_db=3.0, residual_db=0.5, max_phase_deg=60)


def check_population(header, population, exclude=0):
    count = header.get("mics")
    if count not in (16, 32) or "disconnected" not in header:
        raise ValueError("requires a 16/32-mic image with physical input detection")
    present = ((1 << count) - 1) & ~header["disconnected"]
    if present != population:
        raise ValueError("population mismatch: expected %#x, detected %#x" % (population, present))
    if exclude < 0 or exclude & ~population or (population & ~exclude).bit_count() < 2:
        raise ValueError("exclude only populated mics and keep at least two")
    return [mic for mic in range(count) if (population & ~exclude) >> mic & 1]


def measure(capture, population, gains, polarity, calibration=None, diagnostic=False, exclude=0):
    h, end = capture.header or {}, capture.end or {}
    if end.get("stop") != "done":
        raise ValueError(end.get("error") or "capture did not complete")
    mics = check_population(h, population, exclude)
    if (h.get("format") != 4 or h.get("sample_bytes") != 3 or h.get("rate") != 4 or
            h.get("mode") != "ram" or h.get("test") or h.get("dc") or
            h.get("cal") != calibration or h.get("invert", 0) != polarity or
            h.get("gain") != gains or sorted(capture.physical_mics) != mics):
        raise ValueError("unexpected source, format, routing or gain/polarity readback")
    if (capture.truncated is not None or capture.usb_lost() or capture.frame_range() != (0, RATE) or
            end.get("frames") != RATE or end.get("next") != RATE or capture.held() != RATE or
            sum(n for _, n, _ in capture.runs) != RATE):
        raise ValueError("incomplete or damaged calibration snapshot")
    for key in ("dropped", "crc_errors", "order_errors", "overrun", "hw_drops", "clip_mask"):
        if end.get(key) != 0:
            raise ValueError("capture failed: %s=%s" % (key, end.get(key, "unavailable")))

    # Discard settling and end transients. Each block has 100 complete cycles;
    # the complex projection gives the tone RMS, independent of DC and phase.
    basis = np.exp(-2j * np.pi * TONE * np.arange(BLOCK) / RATE) * np.sqrt(2) / BLOCK
    levels, phases, rows = [], [], []
    if diagnostic:
        window = np.hanning(RATE - 2 * BLOCK)
        spectra = []
    # Recovered USB packets arrive at the end, not at their original positions.
    samples = capture.interleaved(0, RATE)
    for mic in mics:
        position = capture.physical_mics.index(mic)
        x = np.asarray(pc.decode_channel(samples, len(mics), 3, position), dtype=float) / 256
        x = x[BLOCK:-BLOCK].reshape(-1, BLOCK)
        if diagnostic:
            # Inspect the original 800 ms without block boundaries. Never
            # move the calibration projection to match a spurious peak.
            ac = x.ravel() - x.mean()
            spectra.append(np.abs(np.fft.rfft(ac * window)) * np.sqrt(2) / window.sum())
        x -= x.mean(axis=1, keepdims=True)
        tone = x @ basis
        rms = np.abs(tone)
        fraction = rms ** 2 / np.maximum(np.mean(x ** 2, axis=1), 1e-20)
        db = 20 * np.log10(np.maximum(rms, 1e-10) / pc.dc_full_scale(h))
        valid = (db.min() >= LIMITS["min_dbfs"] and db.max() <= LIMITS["max_dbfs"] and
                 fraction.min() >= LIMITS["min_tone_fraction"] and np.ptp(db) <= LIMITS["stability_db"])
        if not valid and not diagnostic:
            raise ValueError("mic %d: need stable 1 kHz tone (%.2f..%.2f dBFS RMS, %.1f%% tone)" %
                             (mic, db.min(), db.max(), 100 * fraction.min()))
        levels.append(float(np.median(db)))
        phases.append(tone / np.maximum(rms, 1e-20))
        ratio = np.clip(fraction.min(), 1e-12, 1 - 1e-12)
        rows.append(dict(mic=mic, rms_dbfs=levels[-1], stability_db=float(np.ptp(db)),
                         min_tone_fraction=float(fraction.min()), valid=bool(valid),
                         min_signal_residual_db=float(10 * np.log10(ratio / (1 - ratio)))))

    # A gross phase error may be reversed polarity or bad fixture geometry.
    # Refuse to infer or silently change wiring from one acoustic measurement.
    reference = float(np.median(levels))
    mean_phase = np.mean(phases, axis=0)
    for row, phase in zip(rows, phases):
        if diagnostic:
            row["tone_valid"] = row["valid"]
        if not diagnostic and np.min(np.abs(mean_phase)) < 0.5:
            raise ValueError("incoherent fixture phase; check placement and polarity")
        angles = np.angle(phase * mean_phase.conj(), deg=True)
        row["phase_deg"] = float(np.median(angles))
        if np.max(np.abs(angles)) > LIMITS["max_phase_deg"] or np.min(np.abs(mean_phase)) < 0.5:
            row["valid"] = False
            if not diagnostic:
                raise ValueError("mic %d: check placement and polarity" % row["mic"])
        row["deviation_db"] = row["rms_dbfs"] - reference
    result = dict(reference_dbfs=reference, mics=rows, fifo_peak=end.get("fifo_peak"),
                  usb_resends=len(capture.resent))
    if diagnostic:
        result["tone_valid"] = all(row["tone_valid"] for row in rows)
        spectrum = np.median(spectra, axis=0)
        bins = np.fft.rfftfreq(len(window), 1 / RATE)
        band = np.flatnonzero((bins >= 100) & (bins <= 20000))
        peak = band[np.argmax(spectrum[band])]
        result["peak_hz"] = float(bins[peak]) if spectrum[peak] else None
        result["peak_dbfs"] = float(20 * np.log10(spectrum[peak] / pc.dc_full_scale(h))) if spectrum[peak] else None
    return result


def encode_profile(serial, population, polarity, gains):
    data = "V1:%s:%08x:%08x:%s" % (serial, population, polarity, ",".join(map(str, gains)))
    key = "%s-%08x" % (serial, zlib.crc32(data.encode("ascii")))
    return pc.validate_calibration_id(key), data


def calibrate(link, report, install=False, diagnostic=False):
    serial, population, polarity = report["board_sn"], report["population"], report["invert"]
    exclude = report.get("exclude", 0)
    if exclude and (not diagnostic or install or exclude & polarity):
        raise ValueError("exclusions require --check and must not overlap --invert")
    if not diagnostic and (not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", serial) or not report["fixture"].strip()):
        raise ValueError("invalid serial or missing fixture ID")
    if not 0 < population <= 0xffffffff or population & (population - 1) == 0 or polarity & ~population:
        raise ValueError("need at least two populated mics and a valid polarity mask")
    info = pc.read_info(link)
    report["detected_disconnected"] = info.get("disconnected")
    mics = check_population(info, population, exclude)
    count = report["mic_count"] = info["mics"]

    def snapshot(gains, profile=None):
        command = pc.capture_command(True, 4, 4, mics, RATE, None if profile else gains,
                                     polarity=0 if profile else polarity, calibration=profile or "off")
        capture = pc.run_command(link, command)
        pc.recover(link, capture)
        return measure(capture, population, gains, polarity, profile, diagnostic, exclude)

    before = report["before"] = snapshot([pc.GAIN_UNITY] * count)
    if diagnostic:
        peak = before["peak_hz"]
        print("Array median: 1 kHz %.2f dBFS; strongest bin (100 Hz..20 kHz): %s" %
              (before["reference_dbfs"], "none" if peak is None else
               "%.2f Hz at %.2f dBFS" % (peak, before["peak_dbfs"])))
        comparable = before["tone_valid"]
        print("Mic   1k dBFS  Min S/res dB  Swing dB  Rel dB  Phase deg  Fixture")
        for row in before["mics"]:
            ok = row["valid"] and abs(row["deviation_db"]) <= LIMITS["raw_deviation_db"]
            relative = ("%7.2f %10.1f" % (row["deviation_db"], row["phase_deg"])
                        if comparable else "      -          -")
            print("%3d %9.2f %13.2f %9.2f %s  %s" %
                  (row["mic"], row["rms_dbfs"], row["min_signal_residual_db"], row["stability_db"],
                   relative, ("OK" if ok else "CHECK") if comparable else
                   ("WAIT" if row["tone_valid"] else "CHECK")))
        if not comparable:
            if peak is not None and abs(peak - TONE) > 2 and before["peak_dbfs"] >= LIMITS["min_dbfs"]:
                raise ValueError("dominant frequency is %.2f Hz; verify 1000 Hz playback and sample rate" % peak)
            if before["reference_dbfs"] < LIMITS["min_dbfs"]:
                raise ValueError("1 kHz below -50 dBFS; verify speaker output and playback during capture")
            raise ValueError("need -50..-6 dBFS, Min S/res >= 12.8 dB and Swing <= 0.5 dB on every mic")
        if not all(row["valid"] for row in before["mics"]):
            raise ValueError("check the 1 kHz tone, noise, placement and polarity")
        if any(abs(row["deviation_db"]) > LIMITS["raw_deviation_db"] for row in before["mics"]):
            raise ValueError("sensitivity spread too large")
        return
    trims = [0] * count
    for row in before["mics"]:
        if abs(row["deviation_db"]) > LIMITS["raw_deviation_db"]:
            raise ValueError("mic %d: raw sensitivity out of tolerance" % row["mic"])
        trims[row["mic"]] = pc.gain_from_db(-row["deviation_db"])
    report["gain_q12"] = trims

    def verify(name, profile=None):
        result = report[name] = snapshot(trims, profile)
        if abs(result["reference_dbfs"] - before["reference_dbfs"]) > LIMITS["stability_db"]:
            raise ValueError("reference level changed during calibration")
        for row in result["mics"]:
            if abs(row["deviation_db"]) > LIMITS["residual_db"]:
                raise ValueError("mic %d: residual out of tolerance" % row["mic"])

    verify("after")
    key, data = encode_profile(serial, population, polarity, trims)
    report["calibration_id"] = key
    if install:
        reply = pc.run_command(link, "cal-save %s %s" % (key, data)).end or {}
        if reply.get("stop") != "saved":
            raise ValueError(reply.get("error") or "SD write failed")
        verify("readback", key)
    report["installed"] = install


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port")
    parser.add_argument("--board-sn")
    parser.add_argument("--fixture")
    parser.add_argument("--population", type=lambda s: int(s, 0), required=True,
                        help="expected physical mic mask, e.g. 0xbf")
    parser.add_argument("--invert", type=lambda s: int(s, 0), default=0)
    parser.add_argument("--exclude", type=lambda s: int(s, 0), default=0,
                        help="physical mics to omit from the read-only fixture check")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--install", action="store_true", help="store on K230 SD and retest by ID")
    modes.add_argument("--check", action="store_true", help="one fixture snapshot, no trim or SD writes")
    parser.add_argument("--output", help="new JSON report path")
    args = parser.parse_args(argv)
    if args.exclude and not args.check:
        parser.error("--exclude requires --check; partial profiles cannot be installed")
    report = dict(schema="pdm-relative-v1", utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  board_sn=args.board_sn, fixture=args.fixture, population=args.population,
                  invert=args.invert, rate_hz=RATE, tone_hz=TONE, limits=LIMITS, passed=False)
    if args.check:
        report["exclude"] = args.exclude
        try:
            with pc.open_port(args.port) as link:
                calibrate(link, report, diagnostic=True)
            return 0
        except (ValueError, OSError, pc.ProtocolError) as error:
            print("CHECK:", error, file=sys.stderr)
            return 1
    if not (args.output and args.board_sn and args.fixture):
        parser.error("--board-sn, --fixture and --output are required for calibration")
    try:
        with open(args.output, "x", encoding="utf-8") as out:
            try:
                with pc.open_port(args.port) as link:
                    calibrate(link, report, args.install)
                report["passed"] = True
            except (ValueError, OSError, pc.ProtocolError) as error:
                report["error"] = str(error)
            json.dump(report, out, indent=2, allow_nan=False)
    except OSError as error:
        print(error, file=sys.stderr)
        return 1
    if not report["passed"]:
        print("FAIL:", report["error"], file=sys.stderr)
        return 1
    print("PASS:", report["calibration_id"], "installed" if args.install else "report only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
