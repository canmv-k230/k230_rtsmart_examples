#!/usr/bin/env python3
"""Combine native K230 transcripts, a fixture report and V1 trim readback."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

CHECKS = ("vectors", "probe", "cold_boot", "live", "acoustic", "calibration")


def digital(name, text, mask, slots):
    if "FAIL" in text or text.count("PASS:") != 1:
        return False
    if name == "cold_boot":
        # The very first reply matters; a successful retry cannot replace it.
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        expected = [f"DEVICE_ID #{i}: 00 00 d1" for i in range(1, 4)]
        expected += [f"slots={slots} depth={8192 // slots}", "PASS: first access"]
        return ([line for line in lines if "DEVICE_ID #" in line or
                 line.startswith(("slots=", "PASS:"))] == expected and "op=" not in text)
    if name == "probe":
        result = re.search(r"replay=1 last=(\d+) next=(\d+) gap=(\d+) drops=(\d+)", text)
        if not result or "PASS: first command, E1-E5, pages, replay, overflow gap and STOP" not in text:
            return False
        last, first, gap, drops = map(int, result.groups())
        return last == 8192//slots-1 and gap == first-last-1 == drops > 0
    if f": {slots} mics," not in text:
        return False
    if name == "vectors":
        return f"vectors=50/50 samples={2720*slots}" in text and "PASS: digital vectors" in text
    counts = re.search(r"frames=(\d+) bad=0 order=0 FPGA=0 buffer=0 hw_drops=0 FIFO=(\d+)/(\d+) clip=00000000", text)
    if not counts or "PASS: live stream" not in text:
        return False
    frames, peak, depth = map(int, counts.groups())
    suspect = ((1 << slots)-1) ^ mask
    return (f"present={mask:08x} suspect={suspect:08x} expected={mask:08x}" in text
            and frames >= 28800000 and peak < depth == 8192//slots
            and f"rate=48000 mask={(1 << slots)-1:08x} format=s24" in text)


def measurement(name, obj, run):
    mask = run["population"]
    mics = [i for i in range(run["slots"]) if mask >> i & 1]
    if (obj["board_sn"] != run["board_sn"] or obj["population"] != mask
            or obj["rate_hz"] != 48000):
        return False
    if name == "calibration":
        if (obj["schema"] != "pdm-relative-v1" or obj["fixture"] != run["fixture_id"]
                or obj["mic_count"] != run["slots"] or obj["passed"] is not True
                or obj["installed"] is not True or not obj["calibration_id"]):
            return False
        for phase in ("after", "readback"):
            rows = obj[phase]["mics"]
            if sorted(r["mic"] for r in rows) != mics or not all(
                    r["valid"] is True and abs(r["deviation_db"]) <= .5 for r in rows):
                return False
        return True
    rows = [r for r in obj["channels"] if r["status"] != "EXCLUDED"]
    spread = obj["fixture"]["gain_spread_db"]
    return (obj["fixture_id"] == run["fixture_id"] and obj["bitstream"] == run["bitstream"]
            and obj["detected"] == mask and not obj["errors"] and not obj["test"]
            and sorted(r["mic"] for r in rows) == mics
            and all(r["status"] == "OK" and r["fixture"] == "VALID"
                    and r["inverted"] is False and r["coherence"] >= .8
                    and 0 <= r["thd_pct"] <= .5
                    and all(abs(r[f"phase_{hz}_deg"]) <= 5 for hz in (250, 1000, 4000, 8000))
                    for r in rows)
            and all(0 <= spread[str(hz)] <= 1.5 for hz in (250, 1000, 4000, 8000)))


def assess(run, paths, skip):
    result = dict(run, utc=datetime.now(timezone.utc).isoformat(), checks={})
    for name in CHECKS:
        path = paths.get(name)
        entry = result["checks"][name] = {"status": "SKIPPED" if name in skip else "UNMEASURED"}
        if not path:
            continue
        entry.update(path=str(path), status="FAIL")
        try:
            raw = path.read_bytes()
            entry["sha256"] = hashlib.sha256(raw).hexdigest()
            if name in ("acoustic", "calibration"):
                passed = measurement(name, json.loads(raw), run)
            else:
                passed = digital(name, raw.decode(), run["population"], run["slots"])
            if passed and name == "cold_boot" and not (run.get("power_event") or "").strip():
                entry.update(status="UNMEASURED", reason="first access passed, no FPGA power-cycle reference")
            elif passed:
                entry["status"] = "PASS"
            else:
                entry["reason"] = "identity, evidence or test criteria mismatch"
        except (OSError, ValueError, TypeError, KeyError) as error:
            entry["reason"] = str(error)
    statuses = {c["status"] for c in result["checks"].values()}
    result["result"] = "FAIL" if "FAIL" in statuses else "PASS" if statuses == {"PASS"} else "INCOMPLETE"
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--board-sn", required=True)
    p.add_argument("--fixture-id", required=True)
    p.add_argument("--bitstream", required=True)
    p.add_argument("--population", type=lambda s: int(s, 0), required=True)
    p.add_argument("--slots", type=int, choices=(16, 32), default=16)
    p.add_argument("--power-event", help="external FPGA cold power-cycle log or trace reference")
    for name in CHECKS:
        p.add_argument("--" + name.replace("_", "-"), type=Path)
    p.add_argument("--skip", action="append", choices=CHECKS, default=[])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run = {k: vars(a)[k] for k in ("board_sn", "fixture_id", "bitstream", "slots", "population", "power_event")}
    paths = {k: vars(a)[k] for k in CHECKS}
    if (not 0 < a.population < 1 << a.slots or a.population.bit_count() < 2 or
            not all(v.strip() for v in (a.fixture_id, a.board_sn, a.bitstream)) or
            any(paths[k] for k in a.skip)):
        p.error("invalid identity, population or conflicting --skip")
    report = assess(run, paths, a.skip)
    try:
        with a.out.open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2)
    except OSError as error:
        p.error(str(error))
    print(report["result"], {k: v["status"] for k, v in report["checks"].items()})
    return int(report["result"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
