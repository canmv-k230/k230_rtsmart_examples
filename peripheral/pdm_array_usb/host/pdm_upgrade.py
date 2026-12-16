"""Back up the two 9C User Flash pages before a Gowin configuration update."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zlib

import pdm_capture as pc


def checksum(pages):
    if not isinstance(pages, str) or not re.fullmatch("[0-9a-f]{8192}", pages):
        raise ValueError("expected exactly two hex-encoded 2 KiB pages")
    return "%08x" % zlib.crc32(bytes.fromhex(pages))


def digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_file(path):
    record = json.loads(path.read_text(encoding="ascii"))
    if not isinstance(record, dict) or record.pop("sha256", None) != digest(record):
        raise ValueError("invalid backup SHA-256")
    if (record.get("version") != 1 or record.get("mics") not in (16, 32) or
            not record.get("controller") or record.get("crc32") != checksum(record.get("pages"))):
        raise ValueError("invalid backup format or CRC")
    return record


def save_file(path, record):
    with path.open("x", encoding="ascii") as f:
        json.dump(dict(record, sha256=digest(record)), f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    if read_file(path) != record:
        raise ValueError("backup readback failed")


def request(link, command, expected):
    reply = pc.run_command(link, command, idle_timeout=20)
    end = reply.end or {}
    if end.get("stop") != expected:
        raise pc.ProtocolError(end.get("error", "incomplete Flash transaction"))
    return reply.header or {}


def geometry(link):
    info = pc.read_info(link)
    if (info.get("device") != 209 or info.get("mics") not in (16, 32) or
            info.get("flash", {}).get("state") not in ("ready", "empty", "mismatch", "error")):
        raise ValueError("need a stopped 9C array with User Flash and the current server")
    return info["mics"]


def snapshot(link, controller):
    count = geometry(link)
    header = request(link, "flash-backup", "backup")
    if (header.get("mode") != "flash" or header.get("mics") != count or
            checksum(header.get("pages")) != header.get("crc32")):
        raise ValueError("invalid Flash backup reply")
    return dict(version=1, controller=controller, mics=count,
                pages=header["pages"], crc32=header["crc32"])


def recover(link, controller, record):
    if controller != record["controller"] or geometry(link) != record["mics"]:
        raise ValueError("wrong K230 USB serial number or FPGA slot count")
    request(link, "flash-recover %s %s" % (record["crc32"], record["pages"]), "recovered")
    if snapshot(link, controller) != record:
        raise ValueError("User Flash differs from backup after recovery")
    print("Verified all 4096 bytes, CRC32", record["crc32"])


def gowin(exe, mode, image=None):
    args = [str(exe), "--device", "GW1NR-9C", "--run", str(mode)]
    if image:
        args += ["--fsFile", str(image)]
    proc = subprocess.run(args, cwd=exe.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=120, text=True, errors="replace")
    out = proc.stdout
    # The CLI can report a failure with exit code zero.
    if proc.returncode or re.search(r"error|fail", out, re.I) or "Finished." not in out:
        raise RuntimeError("Gowin operation %d failed: %s" % (mode, out[-400:]))
    if mode == 0:
        result = re.search(r"User Code is:\s*(0x[\da-fA-F]+)", out)
        if (not result or not re.search(r"ID Code is:\s*0x1100481B\b", out, re.I) or
                not re.search(r"Status Code is:\s*0x0003F020\b", out, re.I)):
            raise RuntimeError("unexpected device or configuration status: " + out[-400:])
        return int(result[1], 16)


def update(link, controller, path, exe, source):
    image = source.read_bytes()
    header = image[:2048]
    code = re.search(rb"//UserCode:\s*0x([0-9a-fA-F]{8})", header)
    if not code or b"//Device-package: GW1NR-9C-QFN88P" not in header:
        raise ValueError("not a Gowin GW1NR-9C QN88P bitstream")
    expected = int(code[1], 16)
    with tempfile.TemporaryDirectory() as tmp:
        # Pin the exact image for both the nonpersistent trial and programming.
        trial = Path(tmp) / "pdm.fs"
        trial.write_bytes(image)
        gowin(exe, 0)
        record = snapshot(link, controller)
        save_file(path, record)
        print("Verified backup:", path, "CRC32", record["crc32"], flush=True)
        try:
            gowin(exe, 2, trial)
            if gowin(exe, 0) != expected or snapshot(link, controller) != record:
                raise RuntimeError("SRAM trial failed: image, geometry or User Flash changed")
            if read_file(path) != record:
                raise ValueError("backup changed during preflight")
        except Exception:
            gowin(exe, 1)
            gowin(exe, 0)
            raise
        print("SRAM trial passed; programming %08X" % expected, flush=True)
        gowin(exe, 5, trial)
        gowin(exe, 1)
        if gowin(exe, 0) != expected:
            raise RuntimeError("wrong embedded image after reload")
        recover(link, controller, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="K230 USB CDC, e.g. COM148")
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("backup", "restore", "upgrade"):
        cmd = sub.add_parser(action)
        cmd.add_argument("backup", type=Path, help="board-specific JSON backup (new file unless restoring)")
        if action == "upgrade":
            cmd.add_argument("--programmer", type=Path, required=True, help="Gowin programmer_cli executable")
            cmd.add_argument("--image", type=Path, required=True, help="9C .fs image")
    args = parser.parse_args()
    try:
        from serial.tools.list_ports import comports
        devices = [p for p in comports() if p.device == args.port and (p.vid, p.pid) == (0x1209, 0xabd1)]
        if len(devices) != 1 or not devices[0].serial_number:
            raise ValueError("a single K230 CDC with a USB serial number is required on this port")
        controller = devices[0].serial_number
        with pc.open_port(args.port) as link:
            if args.action == "upgrade":
                update(link, controller, args.backup, args.programmer.resolve(), args.image)
            elif args.action == "restore":
                recover(link, controller, read_file(args.backup))
            else:
                save_file(args.backup, snapshot(link, controller))
                print("Verified backup:", args.backup)
    except (OSError, ValueError, RuntimeError, pc.ProtocolError, subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        print("Stopped:", exc, file=sys.stderr)
        if args.action == "upgrade":
            print("Keep the verified backup. Once the correct FPGA image is running, use restore:",
                  args.backup, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
