"""Tests for pdm_capture.py: decoding the packets of the K230 capturer
(pdm_array_usb.elf), protocol 5 CRC checks, snapshot and stream
recovery with 'resend', files that end
early, WAV export, per-mic gain and the command-line helpers.
"""

import contextlib
import io
import json
import math
import os
import struct
import zlib
import sys
import tempfile
import threading
import time
import unittest
import wave

# pdm_capture.py lives in the directory above this one.
TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import pdm_capture

# Frames the reply leaves out: an overrun's run, and two frames that failed
# the K230 driver's checks.
GAPS = ((10, 15), (20, 21), (30, 31))


def packet(kind, payload):
    if isinstance(payload, dict):
        payload = json.dumps(payload).encode()
    if kind == "D":
        head = b"PDD" + struct.pack("<I", len(payload) + 8) + payload[:8]
        pcm = payload[8:]
        return head + struct.pack("<I", zlib.crc32(head)) + pcm + struct.pack("<I", zlib.crc32(head + pcm))
    return b"PD" + kind.encode() + struct.pack("<I", len(payload)) + payload


def sample_value(mic, index, pcm_format):
    """A distinct value per mic and frame, covering both signs and the extremes."""
    if pcm_format == 0x02:
        span, extreme = 30000, (-32768, 32767)
    else:
        span, extreme = 4_000_000, (-4_194_304, 4_194_303)
    if index % 17 == 3:
        return extreme[mic % 2]
    return (index * 1103 + mic * 7919) % (2 * span) - span


def wire_sample(value, pcm_format):
    """A sample as the K230 puts it in a 'D' packet: 16 bits for 0x02, the 24
    bits for 0x04, and the 32-bit word for 0x05."""
    if pcm_format == 0x02:
        return struct.pack("<h", value)
    if pcm_format == 0x05:
        return struct.pack("<i", value << 8)
    return (value & 0xFFFFFF).to_bytes(3, "little")


def decoded_value(value, pcm_format):
    """What the capture should report for a sample: 32-bit keeps the low byte."""
    return value * 256 if pcm_format == 0x05 else value


def stream_reply(mics, mask, pcm_format, count, chunk):
    """A stream capture's reply as the K230 sends it, and the frames it
    delivers: 'H', frames 0..count-1 except GAPS in 'D' packets of up to
    `chunk` consecutive frames, then 'E'."""
    selected = [mic for mic in range(mics) if mask >> mic & 1]
    lost = {index for a, b in GAPS for index in range(a, b)}
    delivered = [index for index in range(count) if index not in lost]
    data = packet("H", {"capturer": "K230", "protocol": 5, "mode": "stream", "mics": mics,
                        "depth": 512, "rate": 4, "format": pcm_format,
                        "sample_bytes": pdm_capture.SAMPLE_BYTES[pcm_format], "mask": mask,
                        "frames": count})
    run = []
    for index in delivered + [None]:
        if run and (index is None or index != run[-1] + 1 or len(run) == chunk):
            body = b"".join(wire_sample(sample_value(mic, i, pcm_format), pcm_format)
                            for i in run for mic in selected)
            data += packet("D", struct.pack("<II", run[0], len(run)) + body)
            run = []
        if index is not None:
            run.append(index)
    data += packet("E", {"stop": "done", "frames": len(delivered), "next": count,
                         "dropped": len(lost), "crc_errors": 2, "order_errors": 0,
                         "max_level": 30, "overrun": 1, "fpga_dropped": 5,
                         "buffer_dropped": 0})
    return data, delivered


class DecodeTest(unittest.TestCase):
    """'D' packets decode to exactly the selected samples, in every format."""

    def decode(self, data):
        capture = pdm_capture.Capture()
        reader = pdm_capture.PacketReader()
        # Odd-sized pieces exercise packets split across reads.
        for start in range(0, len(data), 997):
            for kind, payload in reader.feed(data[start:start + 997]):
                capture.add(kind, payload)
        self.assertEqual(reader.buffer, b"")
        return capture

    def check(self, mics, mask, pcm_format, chunk=7):
        count = 64
        data, delivered = stream_reply(mics, mask, pcm_format, count, chunk)
        capture = self.decode(data)
        indices = [first + k for first, frames, _ in capture.runs for k in range(frames)]
        self.assertEqual(indices, delivered)
        selected = [mic for mic in range(mics) if mask >> mic & 1]
        self.assertEqual(capture.channels, selected)
        for position, mic in enumerate(selected):
            expected = [decoded_value(sample_value(mic, i, pcm_format), pcm_format)
                        for i in delivered]
            self.assertEqual(capture.channel_values(position), expected, "mic %d" % mic)
        self.assertEqual(capture.missing(0, count), list(GAPS))
        self.assertEqual(capture.end["next"], count)
        return capture

    def test_formats_and_masks(self):
        for mics, mask in ((16, 0x00FF), (16, 0x0002), (32, 0x80000005), (32, 0xFFFFFFFF)):
            for pcm_format in (0x02, 0x04, 0x05):
                for chunk in (1, 7, 64):
                    with self.subTest(mics=mics, format=pcm_format, mask=hex(mask), chunk=chunk):
                        self.check(mics, mask, pcm_format, chunk)

    def test_wav_export(self):
        capture = self.check(16, 0x00FF, 0x04)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "all.wav")
            pdm_capture.write_wav(capture, path, 5, 64)
            with wave.open(path) as w:
                self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate(),
                                  w.getnframes()), (8, 3, 48000, 59))
                data = w.readframes(59)
            row = data[(16 - 5) * 24:(17 - 5) * 24]
            self.assertEqual(int.from_bytes(row[3:6], "little", signed=True),
                             sample_value(1, 16, 0x04))
            self.assertEqual(data[5 * 24:6 * 24], bytes(24))  # Frame 10 never arrived.
            path = os.path.join(directory, "mic6.wav")
            pdm_capture.write_wav(capture, path, positions=[6])
            with wave.open(path) as w:
                self.assertEqual((w.getnchannels(), w.getnframes()), (1, 64))
                data = w.readframes(64)
            self.assertEqual([int.from_bytes(data[3 * i:3 * i + 3], "little", signed=True)
                              for i in (0, 9, 15, 63)],
                             [sample_value(6, i, 0x04) for i in (0, 9, 15, 63)])
            self.assertEqual(data[30:45], bytes(15))  # Frames 10-14.

    def test_wavs_in_small_writes_match_one_write(self):
        # write_wavs writes WAV_WRITE bytes at a time, whole frames each:
        # files written in many pieces match those written in one.
        capture = self.check(16, 0x00FF, 0x04)
        outputs = [("all.wav", None), ("mic6.wav", [6]), ("pair.wav", [1, 7])]
        with tempfile.TemporaryDirectory() as directory:
            def write(name, size):
                saved, pdm_capture.WAV_WRITE = pdm_capture.WAV_WRITE, size
                seen = []
                try:
                    pdm_capture.write_wavs(capture, [(os.path.join(directory, name + path), positions)
                                                     for path, positions in outputs], 3, 61,
                                           lambda done, total: seen.append((done, total)))
                finally:
                    pdm_capture.WAV_WRITE = saved
                self.assertEqual(seen, [(1, 3), (2, 3), (3, 3)])
            write("one_", 1 << 30)
            write("small_", 100)    # 96-byte writes of 24-byte frames.
            write("tiny_", 5)       # Less than a frame: one frame a write.
            for path, positions in outputs:
                with open(os.path.join(directory, "one_" + path), "rb") as f:
                    one = f.read()
                for prefix in ("small_", "tiny_"):
                    with open(os.path.join(directory, prefix + path), "rb") as f:
                        self.assertEqual(f.read(), one, prefix + path)
                with wave.open(os.path.join(directory, "one_" + path)) as w:
                    self.assertEqual((w.getnchannels(), w.getnframes()),
                                     (8 if positions is None else len(positions), 58))

    def test_wav_files_close_together(self):
        # Closing a file on \\wsl.localhost took Windows 0.75 s at 3.4 MB:
        # write_wavs closes each on a thread, all done by the time it returns.
        capture = self.check(16, 0x00FF, 0x04)
        closed = []
        real_open = open

        class SlowClose:
            def __init__(self, f):
                self.f = f

            def __getattr__(self, name):
                return getattr(self.f, name)

            def close(self):
                time.sleep(0.5)
                self.f.close()
                closed.append(self.f.name)

        with tempfile.TemporaryDirectory() as directory:
            paths = [os.path.join(directory, "mic%d.wav" % mic) for mic in range(8)]
            pdm_capture.open = lambda path, mode="r": SlowClose(real_open(path, mode))
            try:
                started = time.monotonic()
                pdm_capture.write_wavs(capture, [(path, [mic]) for mic, path in enumerate(paths)])
                elapsed = time.monotonic() - started
            finally:
                del pdm_capture.open
            self.assertEqual(sorted(closed), sorted(paths))
            self.assertLess(elapsed, 2.0)  # Not 8 x 0.5 s.
            for mic, path in enumerate(paths):
                with wave.open(path) as w:
                    self.assertEqual((w.getnchannels(), w.getnframes()), (1, 64))

    def test_export_window_counts_from_start(self):
        """Frames lost before the first and after the last delivered one are
        silence, and --start counts from START, not from the first frame."""
        row = 3  # one 24-bit mic
        data = packet("H", {"capturer": "K230", "protocol": 5, "mode": "stream", "mics": 16,
                            "depth": 512, "rate": 0, "format": 0x04, "sample_bytes": 3,
                            "mask": 1, "frames": 100})
        data += packet("D", struct.pack("<II", 10, 80) + b"".join(
            wire_sample(sample_value(0, i, 0x04), 0x04) for i in range(10, 90)))
        data += packet("E", {"stop": "done", "frames": 80, "next": 100, "dropped": 20})
        capture = self.decode(data)
        self.assertEqual(capture.frame_range(), (10, 90))
        self.assertEqual(capture.span(), (0, 100))
        with tempfile.TemporaryDirectory() as directory:
            prefix = os.path.join(directory, "all")
            with contextlib.redirect_stdout(io.StringIO()):
                pdm_capture.export(capture, prefix, False)
            with wave.open(prefix + ".wav") as w:
                self.assertEqual(w.getnframes(), 100)
                frames = w.readframes(100)
            self.assertEqual(frames[:10 * row], bytes(10 * row))
            self.assertEqual(frames[90 * row:], bytes(10 * row))
            self.assertEqual(int.from_bytes(frames[10 * row:11 * row], "little", signed=True),
                             sample_value(0, 10, 0x04))
            # 8 kHz: --start 0.0005 is frame 4, --seconds 0.001 eight frames.
            with contextlib.redirect_stdout(io.StringIO()):
                pdm_capture.export(capture, prefix + "_part", False, start=0.0005, seconds=0.001)
            with wave.open(prefix + "_part.wav") as w:
                self.assertEqual(w.getnframes(), 8)
                frames = w.readframes(8)
            self.assertEqual(frames[:6 * row], bytes(6 * row))  # Frames 4-9.
            self.assertEqual(int.from_bytes(frames[6 * row:7 * row], "little", signed=True),
                             sample_value(0, 10, 0x04))

    def test_span_without_end_is_what_arrived(self):
        capture = pdm_capture.Capture()
        capture.add("H", json.dumps({"capturer": "K230", "protocol": 5, "mode": "stream",
                                     "mics": 16, "depth": 512, "rate": 0, "format": 0x04,
                                     "sample_bytes": 3, "mask": 1, "frames": 0}).encode())
        capture.add("D", struct.pack("<II", 10, 2) + bytes(6))
        self.assertIsNone(capture.end)
        self.assertEqual(capture.span(), (10, 12))


class HelperTest(unittest.TestCase):
    def test_processing_controls(self):
        cmd = pdm_capture.capture_command(True, 4, 4, [1], 96, fir=3, spike=0, agc=12)
        self.assertTrue(cmd.endswith(" fir=3 spike=0 agc=12"))
        for opts in (dict(spike=-1), dict(spike=32769), dict(fir=4), dict(agc=10)):
            with self.assertRaises(ValueError):
                pdm_capture.capture_command(False, 4, 4, [1], 1, **opts)

    def test_physical_delays(self):
        for bad in ("-1", "1,", "64", "1.5", "1,2,3", ""):
            with self.assertRaises(ValueError):
                pdm_capture.parse_delay(bad, 2)
        taps = pdm_capture.parse_delay("0,63", 16)
        cmd = pdm_capture.capture_command(False, 4, 4, [0], 100, channel_map=[1, 0], delay=taps)
        self.assertTrue(cmd.endswith(" map=1,0 delay=0,63"))
        self.assertIsNone(pdm_capture.parse_delay(None, 16))

    def test_audio_options(self):
        mapping = pdm_capture.parse_map("2,1,0", 16)
        self.assertEqual(mapping, [2, 1, 0])
        for value in ("0,0", "0,2", "-1,1", "0,1,2,3", ""):
            with self.assertRaises(ValueError):
                pdm_capture.parse_map(value, 3)
        cmd = pdm_capture.capture_command(False, 4, 4, [0, 2], 100, dc_block=20, channel_map=mapping)
        self.assertTrue(cmd.endswith("dc=2 map=2,1,0"))

    def test_arguments(self):
        self.assertEqual(pdm_capture.parse_mics("0-3,7", 16), [0, 1, 2, 3, 7])
        self.assertEqual(pdm_capture.parse_mics(" 0 - 3 , 7 ", 16), [0, 1, 2, 3, 7])
        self.assertEqual(pdm_capture.parse_mics("all", 16), list(range(16)))
        self.assertEqual(pdm_capture.parse_mics(" ALL ", 16), list(range(16)))
        for bad in ("15-16", "", "   ", "7-0", "0,7-2", "-1", "1--3", "0,", "0,,2", "abc"):
            self.assertRaises(ValueError, pdm_capture.parse_mics, bad, 16)
        self.assertEqual(pdm_capture.mic_ranges([0, 1, 2, 3, 7, 9, 10]), "0-3,7,9-10")
        self.assertEqual([pdm_capture.parse_rate(r) for r in ("8", "16", "24000", "48")],
                         [0, 1, 2, 4])
        self.assertRaises(ValueError, pdm_capture.parse_rate, "44.1")
        self.assertEqual([pdm_capture.parse_format(f) for f in ("16", "24", "32")],
                         [0x02, 0x04, 0x05])
        self.assertEqual(pdm_capture.parse_format("0x05"), 0x05)
        for removed in ("0x03", "0x0c", "0x14", "24sign"):
            self.assertRaises(ValueError, pdm_capture.parse_format, removed)

    def test_resync_stops_and_drains(self):
        class Busy:
            """A capturer still sending the rest of a reply."""
            def __init__(self):
                self.chunks = [b"PDD...", b"more", b"PDE{}"]
                self.written = b""
                self.reset = False

            def write(self, data):
                self.written += data

            def read(self, size):
                return self.chunks.pop(0) if self.chunks else b""

            def reset_input_buffer(self):
                self.reset = True

        link = Busy()
        pdm_capture.resync(link, quiet=0.05)
        self.assertEqual((link.written, link.chunks, link.reset), (pdm_capture.STOP, [], True))

    def test_capture_paths_are_unique(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [pdm_capture.reserve_capture_path(directory, "stream") for _ in range(3)]
            self.assertEqual(len(set(paths)), 3)
            self.assertTrue(all(os.path.getsize(p) == 0 for p in paths))

    def test_explains_micropython_reply(self):
        class Repl:
            """MicroPython's REPL: echoes the line, then a traceback."""
            def __init__(self):
                self.out = b""

            def write(self, data):
                line = data.decode().strip()
                self.out += (line + "\r\nTraceback (most recent call last):\r\n  File "
                             "\"<stdin>\", line 1, in <module>\r\nNameError: name '%s' "
                             "isn't defined\r\n>>> " % line).encode()

            def read(self, size):
                chunk, self.out = self.out[:size], self.out[size:]
                return chunk

        with self.assertRaises(pdm_capture.ProtocolError) as caught:
            pdm_capture.read_info(Repl())
        self.assertIn("MicroPython is still running", str(caught.exception))
        self.assertIn("pdm_array_usb.elf", str(caught.exception))

    def test_rejects_garbage(self):
        reader = pdm_capture.PacketReader()
        self.assertRaises(pdm_capture.ProtocolError, reader.feed, b"hello, world")

    def test_errors_name_absolute_offsets(self):
        # An 'info' reply stays strict; the bad byte is counted from the
        # start of the reply, not of the reader's buffer.
        info = packet("H", {"mode": "info", "mics": 16, "protocol": 5}) + packet("E", {"stop": "info"})
        reader = pdm_capture.PacketReader()
        self.assertEqual(len(reader.feed(info[:30])), 0)
        self.assertEqual(len(reader.feed(info[30:])), 2)
        with self.assertRaises(pdm_capture.ProtocolError) as caught:
            reader.feed(b"PD" + b"E" + b"\x02\x00\x00\x00{}" + b"junk and more junk")
        self.assertIn("at byte %d," % (len(info) + 9), str(caught.exception))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "bad.pdmcap")
            with open(path, "wb") as f:
                f.write(info + b"\x00" * 20)
            with self.assertRaises(pdm_capture.ProtocolError) as caught:
                pdm_capture.Capture.load(path)
            self.assertIn("bad.pdmcap: expected a packet at byte %d" % len(info), str(caught.exception))


class FakeLink:
    """A capturer that sends `reply` for the first command and answers
    'resend' from the complete snapshot, in reads of odd sizes."""

    def __init__(self, reply, frames, row, per_packet, answer=None):
        self.pending = bytearray(reply)
        self.frames, self.row, self.per_packet = frames, row, per_packet
        self.answer = answer
        self.commands = []

    def write(self, data):
        line = data.decode().strip()
        if not line or line == "x":
            return
        self.commands.append(line)
        if line.startswith("resend"):
            if self.answer is not None:
                self.pending += packet("E", self.answer)
                return
            fields = dict(token.split("=") for token in line.split()[1:])
            first, count = int(fields["first"]), int(fields["frames"])
            for a in range(first, first + count, self.per_packet):
                n = min(self.per_packet, first + count - a)
                self.pending += snapshot_data(a, n, self.row)
            self.pending += packet("E", {"stop": "resent", "first": first, "frames": count,
                                         "upload_us": 100, "upload_bytes": count * self.row})

    def read(self, size):
        chunk = bytes(self.pending[:min(size, 1531)])
        del self.pending[:len(chunk)]
        return chunk


def snapshot_data(first, count, row):
    """A 'D' packet whose samples say which frame and byte they are."""
    body = bytes((first * row + k) * 7 & 0xFF for k in range(count * row))
    return packet("D", struct.pack("<II", first, count) + body)


class SnapshotRecoveryTest(unittest.TestCase):
    """Bytes lost inside a snapshot upload (Windows' usbser.sys loses 1536 or
    3072 at a time) leave damaged packets that 'resend' fetches again."""

    FRAMES, PER_PACKET = 1024, 64
    HEADER = {"capturer": "K230", "protocol": 5, "mode": "ram", "mics": 16, "depth": 512,
              "rate": 4, "format": 0x05, "sample_bytes": 4, "mask": 0xFFFF, "frames": 1024,
              "ram_bytes": 1 << 20}
    ROW = 64

    def reply(self, damage=True):
        packets = [packet("H", self.HEADER), packet("S", {"ram_used": 0, "frames": 0})]
        packets += [snapshot_data(a, self.PER_PACKET, self.ROW)
                    for a in range(0, self.FRAMES, self.PER_PACKET)]
        packets.append(packet("E", {"stop": "done", "frames": self.FRAMES, "next": self.FRAMES,
                                    "dropped": 0, "tx_bytes": 1, "tx_bytes_per_s": 1,
                                    "upload_us": 1, "upload_bytes": 1}))
        if damage:
            # Packet 3 (frames 64..127) loses 1536 bytes inside; packet 8
            # (frames 384..447) loses its header. Packet 7 has its own CRC.
            packets[3] = packets[3][:2000] + packets[3][2000 + 1536:]
            packets[8] = packets[8][:3] + packets[8][3 + 3072:]
        return b"".join(packets)

    def complete(self):
        reader, capture = pdm_capture.PacketReader(), pdm_capture.Capture()
        for kind, payload in reader.feed(self.reply(damage=False)):
            capture.add(kind, payload)
        return capture

    def test_damaged_packets_are_skipped(self):
        capture = pdm_capture.Capture()
        reader = pdm_capture.PacketReader()
        reader.damaged = capture.damaged
        data = self.reply()
        for start in range(0, len(data), 1531):
            for kind, payload in reader.feed(data[start:start + 1531]):
                capture.add(kind, payload)
        self.assertEqual(capture.damaged, [(64, 64)])
        self.assertEqual(capture.missing(0, self.FRAMES), [(64, 128), (384, 448)])
        self.assertEqual(capture.usb_lost(), 128)
        self.assertEqual(capture.end["stop"], "done")

    def test_intact_snapshot_reads_the_same(self):
        capture = self.complete()
        self.assertEqual(len(capture.runs), self.FRAMES // self.PER_PACKET)
        self.assertEqual(capture.damaged, [])
        self.assertEqual(capture.usb_lost(), 0)

    def test_resend_recovers_and_the_file_loads_complete(self):
        link = FakeLink(self.reply(), self.FRAMES, self.ROW, self.PER_PACKET)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "snapshot.pdmcap")
            with open(path, "wb") as save:
                capture = pdm_capture.run_command(link, "capture mode=ram", save)
                self.assertEqual(pdm_capture.recover(link, capture, save), 128)
            self.assertEqual(link.commands[1:], ["resend first=64 frames=64",
                                                 "resend first=384 frames=64"])
            loaded = pdm_capture.Capture.load(path)
        want = self.complete().interleaved(0, self.FRAMES)
        for result in (capture, loaded):
            self.assertEqual(result.usb_lost(), 0)
            self.assertEqual(result.missing(0, self.FRAMES), [])
            self.assertEqual(result.interleaved(0, self.FRAMES), want)
            self.assertEqual(result.end["stop"], "done")
            self.assertIn("host USB lost data: 1 damaged 'D' packet; 128 frames resent, "
                          "0 still lost", pdm_capture.summary_lines(result))

    def test_refused_resend_stops_recovery(self):
        link = FakeLink(self.reply(), self.FRAMES, self.ROW, self.PER_PACKET,
                        answer={"stop": "error", "error": "no snapshot to resend"})
        capture = pdm_capture.run_command(link, "capture mode=ram")
        self.assertEqual(pdm_capture.recover(link, capture), 0)
        self.assertEqual(len(link.commands), 2)
        lines = pdm_capture.summary_lines(capture)
        self.assertIn("resend failed: no snapshot to resend", lines)
        self.assertEqual(capture.end["stop"], "done")

    def test_rejects_other_protocols(self):
        self.HEADER = dict(self.HEADER, protocol=4)
        link = FakeLink(self.reply(), self.FRAMES, self.ROW, self.PER_PACKET)
        with self.assertRaisesRegex(pdm_capture.ProtocolError, "protocol 5"):
            pdm_capture.run_command(link, "capture mode=ram")

    def test_stream_is_tolerant_too(self):
        # A stream that lost bytes inside a packet goes on from the next one.
        header = packet("H", dict(self.HEADER, mode="stream"))
        data = snapshot_data(0, 64, self.ROW)
        data = header + data[:100] + data[200:] + snapshot_data(64, 64, self.ROW) + packet(
            "R", {"first": 0, "asked": 64, "frames": 0}) + snapshot_data(128, 64, self.ROW)
        capture, reader = pdm_capture.Capture(), pdm_capture.PacketReader()
        reader.damaged = capture.damaged
        for kind, payload in reader.feed(data):
            capture.add(kind, payload)
        self.assertEqual(capture.damaged, [(0, 64)])
        self.assertEqual([run[:2] for run in capture.runs], [(64, 64), (128, 64)])
        self.assertEqual(capture.resent, [{"first": 0, "asked": 64, "frames": 0}])


def stream_packets(frames, per_packet, row, dropped=()):
    """A stream's 'D' packets as (first, count, samples), without the frames
    the FPGA dropped."""
    held = [i for i in range(frames) if not any(a <= i < b for a, b in dropped)]
    out, run = [], []
    for index in held + [None]:
        if run and (index is None or index != run[-1] + 1 or len(run) == per_packet):
            out.append((run[0], len(run), snapshot_data(run[0], len(run), row)[19:-4]))
            run = []
        if index is not None:
            run.append(index)
    return out


class FakeStream:
    """A K230 streaming over a USB link that loses bytes.

    `losses` are (packet, offset, count): the link drops `count` bytes from
    `offset` into live packet `packet` (0 is 'H'), which may run on into the
    packets after it. Frames in `dropped` ranges never existed (the FPGA
    dropped them). The K230 answers a 'resend' line while it streams with
    'D' packets and 'R', and after its 'E' with 'D' packets and an 'E' stop
    "resent"; `resend_losses` are (line, offset, count): the link drops
    `count` bytes from `offset` into the answer to resend line `line` (0 is
    the first). It sends one live packet per read, and holds back each packet
    until the host has asked for what it could tell was missing two packets
    earlier, so answers land mid-stream as they do at 6 MB/s. Protocol 3
    knows no resend during a capture: any byte stops it. A `gain=` token is
    checked as the server checks it (see gains()), and 'H' reports each
    mic's gain; the samples stay as they are."""

    HEADER = {"capturer": "K230", "protocol": 5, "mode": "stream", "mics": 16, "depth": 512,
              "rate": 4, "format": 0x05, "sample_bytes": 4, "mask": 0xFFFF, "frames": 0,
              "ram_bytes": 0, "history_frames": 1 << 20}
    ROW = 64

    def __init__(self, frames=2048, per_packet=64, losses=(), dropped=(), protocol=5,
                 answer_after_end=None, pause_after_answer=False, resend_losses=(),
                 lost_answers=()):
        self.gain = [pdm_capture.GAIN_UNITY] * self.HEADER["mics"]
        self.frames, self.per_packet, self.dropped = frames, per_packet, dropped
        self.pause_after_answer = pause_after_answer  # Until the host sends more.
        self.paused = False
        self.losses, self.protocol = losses, protocol
        self.resend_losses = resend_losses
        self.lost_answers = lost_answers  # Resend lines whose 'R' USB loses whole.
        self.answer_after_end = answer_after_end  # 'E' for lines after the capture.
        self.data = stream_packets(frames, per_packet, self.ROW, dropped)
        self.lock = threading.Lock()
        self.out = bytearray()
        self.line = b""
        self.commands = []
        self.resends = 0       # Resend lines received.
        self.streaming = False
        self.stopped = False
        self.waits = 0

    def live(self, stop, packets=None):
        """The capture's packets as sent: 'H', 'D' packets, 'E'; after a
        stop, `packets` 'D' packets went out."""
        data = self.data[:packets]
        sent = sum(count for _, count, _ in data)
        stop_at = self.frames if packets is None else data[-1][0] + data[-1][1] if data else 0
        end = {"stop": stop, "frames": sent, "next": stop_at, "dropped": stop_at - sent,
               "tx_bytes": 1, "tx_bytes_per_s": 1, "usb_busy": 0.1,
               "fpga_dropped": stop_at - sent, "buffer_dropped": 0}
        header = dict(self.HEADER, protocol=self.protocol, gain=self.gain)
        return ([packet("H", header)] +
                [packet("D", struct.pack("<II", a, n) + samples) for a, n, samples in self.data] +
                [packet("E", end)])

    def start(self):
        packets = self.live("done")
        starts = [sum(len(p) for p in packets[:k]) for k in range(len(packets) + 1)]
        stream = b"".join(packets)
        cut = bytearray(len(stream))
        # Packets after which the host can tell something is missing.
        self.due = [g + 1 for g, (a, _, _) in enumerate(self.data, 1)
                    for x, y in self.dropped if a == y]
        for k, offset, count in self.losses:
            at = starts[k] + offset
            cut[at:at + count] = b"\x01" * count
            self.due.append(k + 1)  # Damaged: the bytes after it are wrong.
            headless = [j for j in range(k + 1, len(packets)) if starts[j] < at + count]
            if headless:
                self.due.append(headless[-1] + 2)  # A gap, once the next packet counts.
        self.chunks = [bytes(stream[i] for i in range(starts[k], starts[k + 1]) if not cut[i])
                       for k in range(len(packets))]
        self.sent_chunks = 0
        self.streaming = True

    def held(self, first, count):
        """'D' packets of the frames in [first, first + count) the K230 has."""
        out, total = b"", 0
        for a, n, _ in self.data:
            x, y = max(a, first), min(a + n, first + count)
            if x < y:
                out += snapshot_data(x, y - x, self.ROW)
                total += y - x
        return out, total

    def write(self, data):
        with self.lock:
            self.paused = False
            for byte in data:
                if self.streaming and not self.line and byte != ord("r"):
                    self.stop()
                    continue
                if byte != 10:
                    self.line += bytes([byte])
                    continue
                line, self.line = self.line.decode(), b""
                if line:
                    self.command(line)

    def gains(self, text):
        """Each mic's gain for a capture's `gain=` token (None: 0 dB), or
        the server's error: decimal or 0x values from 0 to 65535, one for
        every mic or a list for mics 0, 1, ... (4096 after it), no more than
        the FPGA has mics."""
        mics = self.HEADER["mics"]
        if text is None:
            return [pdm_capture.GAIN_UNITY] * mics, None
        try:
            values = [int(value, 0) for value in text.split(",")]
        except ValueError:
            return None, "bad gain value"
        if any(not 0 <= value <= 0xFFFF for value in values):
            return None, "gain values are 0 to 65535"
        if len(values) > mics:
            return None, "gain has %d values; the FPGA has %d mics" % (len(values), mics)
        if len(values) == 1:
            return values * mics, None
        return values + [0x1000] * (mics - len(values)), None

    def command(self, line):
        self.commands.append(line)
        if line == "info":
            self.out += packet("H", dict(self.HEADER, mode="info"))
            self.out += packet("E", {"stop": "info"})
        elif line.startswith("capture"):
            fields = dict(token.split("=", 1) for token in line.split()[1:])
            gain, error = self.gains(fields.get("gain"))
            if error:
                self.out += packet("E", {"stop": "error", "error": error})
                return
            self.gain = gain  # Every capture sets them: none carry over.
            self.start()
        elif line.startswith("resend"):
            fields = dict(token.split("=") for token in line.split()[1:])
            first, count = int(fields["first"]), int(fields["frames"])
            data, total = self.held(first, count)
            for line, offset, lost in self.resend_losses:
                if line == self.resends:
                    data = data[:offset] + data[offset + lost:]
                    if self.streaming and line + 1 < pdm_capture.RESEND_TRIES:
                        self.due.append(self.sent_chunks)  # The host will ask again.
            line = self.resends
            self.resends += 1
            if self.streaming:
                self.out += data
                if line not in self.lost_answers:
                    self.out += packet("R", {"first": first, "asked": count, "frames": total})
                self.paused = self.pause_after_answer
            elif self.answer_after_end is not None:
                self.out += packet("E", self.answer_after_end)
            else:
                self.out += data + packet("E", {"stop": "resent", "first": first, "asked": count,
                                                "frames": total, "upload_us": 1, "upload_bytes": 1})

    def stop(self):
        self.streaming = False
        self.stopped = True
        self.commands.append("(stop)")
        self.out += self.live("host", max(0, self.sent_chunks - 1))[-1]

    def read(self, size):
        with self.lock:
            if not self.out and self.streaming:
                k = self.sent_chunks
                if (self.paused or self.resends < sum(d <= k - 2 for d in self.due)) and \
                        self.waits < 2000:
                    self.waits += 1  # The host has not asked yet.
                else:
                    self.out += self.chunks[k]
                    self.sent_chunks += 1
                    self.streaming = self.sent_chunks < len(self.chunks)
            chunk = bytes(self.out[:min(size, 1531)])
            del self.out[:len(chunk)]
        if not chunk:
            time.sleep(0.001)
        return chunk

    def close(self):
        pass

    def complete(self):
        """The frames as the K230 sent them."""
        capture = pdm_capture.Capture()
        capture.header = dict(self.HEADER)
        capture.runs = [(a, n, samples) for a, n, samples in self.data]
        return capture


class StreamRecoveryTest(unittest.TestCase):
    """Protocol 4: lost bytes in a stream are asked for at once, from the
    K230's history ring, while the stream runs."""

    def record(self, fake, **options):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "stream.pdmcap")
            with open(path, "wb") as save:
                capture = pdm_capture.run_command(fake, "capture mode=stream rate=4 format=0x05",
                                                  save, **options)
                recovered = pdm_capture.recover(fake, capture, save)
            loaded = pdm_capture.Capture.load(path)
        return capture, loaded, recovered

    def check_complete(self, fake, *captures):
        want = fake.complete()
        for capture in captures:
            self.assertEqual(capture.usb_lost(), 0)
            self.assertEqual(capture.missing(0, fake.frames), want.missing(0, fake.frames))
            self.assertEqual(capture.interleaved(0, fake.frames), want.interleaved(0, fake.frames))
            self.assertEqual(capture.end["stop"], "done")
            self.assertIsNone(capture.truncated)

    def test_losses_inside_and_across_packets(self):
        # Packet 5 loses 1536 bytes inside; packet 12 loses its last 500
        # bytes and the start of packet 13, header included.
        fake = FakeStream(losses=[(5, 2000, 1536), (12, 4111 - 500, 1536)])
        capture, loaded, recovered = self.record(fake)
        self.assertEqual(capture.damaged, [(256, 64), (704, 64)])
        self.assertEqual(fake.commands[1:], ["resend first=256 frames=64",
                                             "resend first=704 frames=64",
                                             "resend first=768 frames=64"])
        # All answered by 'R' while streaming; nothing left for recover().
        self.assertEqual([r.get("stop") for r in capture.resent], [None] * 3)
        self.assertEqual(recovered, 0)
        self.check_complete(fake, capture, loaded)
        self.assertIn("host USB lost data: 2 damaged 'D' packets; 192 frames resent, 0 still lost",
                      pdm_capture.summary_lines(loaded))

    def test_damaged_resend_is_asked_again(self):
        # USB damages the resent copy too: the host asks again while the
        # stream runs, since its history ring holds only about 1 s.
        fake = FakeStream(losses=[(5, 2000, 1536)], resend_losses=[(0, 2000, 1536)])
        capture, loaded, recovered = self.record(fake)
        self.assertEqual(capture.damaged, [(256, 64), (256, 64)])
        self.assertEqual(fake.commands[1:], ["resend first=256 frames=64"] * 2)
        self.assertEqual([r.get("stop") for r in capture.resent], [None] * 2)
        self.assertEqual(recovered, 0)
        self.check_complete(fake, capture, loaded)

    def test_resend_tries_are_capped(self):
        # Every resent copy damaged: RESEND_TRIES lines while streaming,
        # then recover() asks once more after the end.
        tries = pdm_capture.RESEND_TRIES
        fake = FakeStream(losses=[(5, 2000, 1536)],
                          resend_losses=[(line, 2000, 1536) for line in range(tries)])
        capture, loaded, recovered = self.record(fake)
        self.assertEqual(fake.commands[1:], ["resend first=256 frames=64"] * (tries + 1))
        self.assertEqual([r.get("stop") for r in capture.resent], [None] * tries + ["resent"])
        self.assertEqual(recovered, 64)
        self.check_complete(fake, capture, loaded)

    def test_lost_answer_does_not_hold_the_end(self):
        # USB loses an 'R' whole: its line never gets an answer. Once the
        # 'E' is in, a short quiet ends the wait (the full idle timeout held
        # Stop for 5 s); the resent frames themselves arrived.
        fake = FakeStream(losses=[(5, 2000, 1536)], lost_answers=[0])
        started = time.monotonic()
        capture, loaded, recovered = self.record(fake)
        self.assertLess(time.monotonic() - started, 2.0)  # Not the 5 s idle timeout.
        self.assertEqual(fake.commands[1:], ["resend first=256 frames=64"])
        self.assertEqual((capture.resent, recovered), ([], 0))
        self.check_complete(fake, capture, loaded)

    def test_resend_answered_after_the_end(self):
        # The last 'D' packet is damaged: the host can tell only once the
        # 'E' follows it, so its line reaches the K230 after the capture.
        fake = FakeStream(frames=1024, losses=[(16, 1000, 1536)])
        capture, loaded, _ = self.record(fake)
        self.assertEqual(capture.damaged, [(960, 64)])
        self.assertEqual(fake.commands[1:], ["resend first=960 frames=64"])
        self.assertEqual(capture.resent[0]["stop"], "resent")
        self.check_complete(fake, capture, loaded)

    def test_fpga_drops_are_asked_once_and_not_usb_loss(self):
        fake = FakeStream(frames=1024, dropped=[(300, 340)])
        capture, loaded, recovered = self.record(fake)
        self.assertEqual(fake.commands[1:], ["resend first=300 frames=40"])
        self.assertEqual(capture.resent, [{"first": 300, "asked": 40, "frames": 0}])
        self.assertEqual(recovered, 0)
        self.check_complete(fake, capture, loaded)
        self.assertEqual(pdm_capture.usb_loss_lines(capture), [])

    def test_unanswered_lines_are_recovered_after(self):
        # The K230 answers the line after the capture with an error: the
        # frames stay lost, and the summary says why.
        fake = FakeStream(frames=1024, losses=[(16, 1000, 1536)],
                          answer_after_end={"stop": "error", "error": "nothing to resend"})
        capture, _, recovered = self.record(fake)
        self.assertEqual(recovered, 0)
        self.assertEqual(capture.usb_lost(), 64)
        self.assertIn("resend failed: nothing to resend", pdm_capture.summary_lines(capture))

    def test_corrupt_index_does_not_request_untrusted_frames(self):
        data = bytearray(packet("D", struct.pack("<II4h", 0, 4, 0, 1, 2, 3)))
        data[7] ^= 128
        reader = pdm_capture.PacketReader()
        reader.configure(dict(mode="stream", mask=1, sample_bytes=2, protocol=5))
        self.assertEqual(reader.feed(data + packet("E", {"next": 4}))[0][0], "E")
        self.assertEqual(reader.damaged, [])

    def test_stop_after_an_answer(self):
        # The host stops once the first 'R' is in; the stop byte is a
        # newline, so it cannot run into a resend line.
        fake = FakeStream(losses=[(5, 2000, 1536)], pause_after_answer=True)
        seen = []
        capture, _, _ = self.record(fake, on_packet=lambda c, kind: seen.append(kind),
                                    should_stop=lambda: "R" in seen)
        self.assertEqual(capture.end["stop"], "host")
        self.assertEqual(fake.commands[1:], ["resend first=256 frames=64", "(stop)"])
        self.assertEqual(capture.resent, [{"first": 256, "asked": 64, "frames": 64}])
        self.assertEqual(capture.usb_lost(), 0)

    def test_resender_rules(self):
        class Lines:
            def __init__(self):
                self.lines = []

            def write(self, data):
                self.lines.append(data.decode().strip())

        link = Lines()
        resender = pdm_capture.Resender(link)
        resender.arrived([(0, 10), (10, 10)], [])
        resender.arrived([(30, 10)], [(20, 5)])        # Damaged, then a gap.
        resender.arrived([(20, 5), (60, 4)], [(40, 4)])  # Resent below, damaged, gap.
        self.assertEqual(link.lines, ["resend first=20 frames=5", "resend first=25 frames=5",
                                      "resend first=40 frames=4", "resend first=44 frames=16"])
        resender.answered({"first": 25, "asked": 5, "frames": 0})
        resender.answered({"stop": "error", "error": "nothing to resend"})  # The oldest.
        self.assertEqual(resender.waiting, [40, 44])
        resender.asking = False
        resender.arrived([(70, 4)], [])
        self.assertEqual(len(link.lines), 4)
        self.assertEqual(resender.next, 74)

    def test_command_line_stream_recovers(self):
        fake = FakeStream(frames=1024, losses=[(5, 2000, 1536)])
        saved = pdm_capture.open_port
        pdm_capture.open_port = lambda name=None: fake
        fake.close = lambda: None
        fake.write_info = True
        try:
            with tempfile.TemporaryDirectory() as directory:
                out = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                    pdm_capture.main(["stream", "--mics", "all", "--format", "32", "--frames",
                                      "1024", "-o", os.path.join(directory, "cli")])
        finally:
            pdm_capture.open_port = saved
        self.assertIn("host USB lost data: 1 damaged 'D' packet; 64 frames resent, 0 still lost",
                      out.getvalue())


class GainTest(unittest.TestCase):
    """Per-mic gain in the FPGA: unsigned Q4.12, 4096 = 0 dB, set
    for each capture by the capture command's gain= token and reported in
    'H' as one value per FPGA mic."""

    def command(self, gains=None, mics=range(8)):
        return pdm_capture.capture_command(False, 4, 0x04, mics, 0, gains)

    def test_db_conversion(self):
        from_db, to_db = pdm_capture.gain_from_db, pdm_capture.gain_to_db
        self.assertEqual(from_db(0), 4096)
        self.assertEqual(from_db(6.02), 8192)     # Two decimals of x2 (6.0206 dB).
        self.assertEqual(from_db(-6.02), 2048)
        self.assertEqual(from_db(3), 5786)        # round(4096 * 10 ** (3 / 20)).
        self.assertEqual(from_db(24.08), 65535)   # The most, x15.99976 (24.0823 dB).
        for db in (24.1, math.inf, math.nan):
            self.assertRaises(ValueError, from_db, db)
        self.assertEqual((from_db(None), from_db(-math.inf)), (0, 0))  # Mute.
        self.assertEqual(from_db(-100), 1)        # Below 1 LSB, yet not mute.
        self.assertEqual((to_db(4096), to_db(0)), (0, -math.inf))
        self.assertAlmostEqual(to_db(8192), 6.0206, places=4)
        self.assertAlmostEqual(to_db(65535), 24.0823, places=4)
        self.assertRaises(ValueError, to_db, 65536)
        self.assertEqual([pdm_capture.fmt_gain(gain) for gain in (8192, 0, 65535, 1)],
                         ["+6.02 dB", "mute", "+24.08 dB", "-72.25 dB"])

    def test_command_gain_token(self):
        base = "capture mode=stream rate=4 format=0x04 mask=0xff frames=0"
        for gains in (None, [], [4096] * 16):
            self.assertEqual(self.command(gains), base)  # 0 dB everywhere: no token.
        self.assertEqual(self.command([8192] * 16), base + " gain=8192")
        self.assertEqual(self.command([0] * 32), base + " gain=0")
        sparse = [4096] * 16
        sparse[2], sparse[5] = 0, 2048
        self.assertEqual(self.command(sparse), base + " gain=4096,4096,0,4096,4096,2048")
        self.assertEqual(self.command([4096] * 15 + [65535]),
                         base + " gain=" + "4096," * 15 + "65535")
        # Mic 0 alone takes two values: one would apply to every mic.
        self.assertEqual(self.command([8192] + [4096] * 15), base + " gain=8192,4096")
        for gains in ([65536], [-1]):
            self.assertRaises(ValueError, self.command, gains)

    def test_fpga_controls(self):
        args = (False, 4, 4, [1, 15], 48000)
        command = pdm_capture.capture_command(*args, mute=2, limit=8192, phase=0x97)
        self.assertIn("mute=0x2 limit=8192 phase=0x97", command)
        self.assertIn("limit=32767", pdm_capture.capture_command(*args, limit=32767))
        for bad in (dict(limit=-1), dict(limit=32768), dict(phase=0xa8), dict(phase=0x54),
                    dict(phase=0x188), dict(mute=1 << 32)):
            self.assertRaises(ValueError, pdm_capture.capture_command, *args, **bad)
        header = {"mics": 16, "audio_caps": 0x2000}
        self.assertEqual(pdm_capture.live_mute_command(header, 1, 2), b"mute 1 0x2\n")
        self.assertRaises(ValueError, pdm_capture.live_mute_command, header, 1, 65536)
        self.assertRaises(ValueError, pdm_capture.live_mute_command, {"mics": 16}, 1, 0)

    def test_gain_text(self):
        gains = [4096] * 16
        gains[1], gains[2], gains[3], gains[6] = 8192, 0, 8192, 2048
        self.assertEqual(pdm_capture.gain_text(gains, range(16)),
                         "mics 1,3 +6.02 dB, mic 2 mute, mic 6 -6.02 dB")
        self.assertEqual(pdm_capture.gain_text(gains, [0, 4, 6]), "mic 6 -6.02 dB")
        self.assertEqual(pdm_capture.gain_text(gains, [0, 4, 5]), "")
        self.assertEqual(pdm_capture.gain_text([2048] * 16, range(16)), "mics 0-15 -6.02 dB")

    def test_gains_reach_the_file_and_summary(self):
        fake = FakeStream(frames=256)
        gains = [4096] * 16
        gains[1], gains[2], gains[3] = 8192, 0, 65535
        command = pdm_capture.capture_command(False, 4, 0x05, range(16), 256, gains)
        self.assertTrue(command.endswith(" frames=256 gain=4096,8192,0,65535"), command)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "gain.pdmcap")
            with open(path, "wb") as save:
                capture = pdm_capture.run_command(fake, command, save)
            loaded = pdm_capture.Capture.load(path)
        for result in (capture, loaded):
            self.assertEqual(result.header["gain"], gains)
            self.assertEqual(result.gains, gains)
            self.assertIn("gain: mic 1 +6.02 dB, mic 2 mute, mic 3 +24.08 dB; the other mics 0 dB",
                          pdm_capture.summary_lines(result))
        # Gains do not carry over: the next capture without gain= is at 0 dB.
        capture = pdm_capture.run_command(fake, pdm_capture.capture_command(
            False, 4, 0x05, range(16), 256))
        self.assertEqual(capture.gains, [4096] * 16)
        self.assertFalse([line for line in pdm_capture.summary_lines(capture)
                          if line.startswith("gain")])

    def test_capturer_checks_the_token(self):
        fake = FakeStream(frames=256)
        capture = pdm_capture.run_command(fake, self.command([4096] * 16))  # No token.
        self.assertEqual((capture.end["stop"], capture.gains), ("done", [4096] * 16))
        capture = pdm_capture.run_command(fake, "capture mode=stream gain=" + "4096," * 16 + "0")
        self.assertEqual(capture.end["error"], "gain has 17 values; the FPGA has 16 mics")
        capture = pdm_capture.run_command(fake, "capture mode=stream gain=0x2000")
        self.assertEqual(capture.gains, [8192] * 16)

    def test_headers_without_gain_are_at_0_db(self):
        header = dict(K230ProtocolTest.HEADER)  # An 'H' without "gain".
        data = (packet("H", header) +
                packet("D", struct.pack("<II", 0, 2) + struct.pack("<hhhh", 1, -1, 2, -2)) +
                packet("E", {"stop": "done", "frames": 2, "next": 2}))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "old.pdmcap")
            with open(path, "wb") as f:
                f.write(data)
            capture = pdm_capture.Capture.load(path)
        self.assertEqual(capture.gains, [4096] * 16)
        self.assertFalse([line for line in pdm_capture.summary_lines(capture)
                          if line.startswith("gain")])
        self.assertEqual(pdm_capture.header_gains({"mics": 4, "gain": [0, 8192]}),
                         [0, 8192, 4096, 4096])
        self.assertEqual(pdm_capture.header_gains(None), [4096] * 32)


class TruncatedFileTest(unittest.TestCase):
    """A recording that died leaves a file without its 'E', perhaps ending
    inside a packet: it loads with what it holds."""

    def write(self, data):
        directory = tempfile.mkdtemp()
        self.addCleanup(lambda: [os.remove(os.path.join(directory, name))
                                 for name in os.listdir(directory)] and os.rmdir(directory))
        path = os.path.join(directory, "cut.pdmcap")
        with open(path, "wb") as f:
            f.write(data)
        return path

    def test_partial_last_packet(self):
        data = b"".join(FakeStream().live("done")[:20])
        path = self.write(data[:-1000])
        capture = pdm_capture.Capture.load(path)
        self.assertEqual(capture.truncated, 4119 - 1000)
        self.assertEqual(capture.frame_range(), (0, 18 * 64))  # Packet 18 has no follower.
        self.assertEqual(capture.missing(0, 18 * 64), [])
        lines = pdm_capture.summary_lines(capture)
        self.assertIn("the file ends early, before the capture's 'E' packet: the last 3119 bytes "
                      "are part of a packet, left out", lines)
        self.assertIn("frames 0 to 1151 (0.024 s), 1152 delivered; stopped: ?", lines)
        with contextlib.redirect_stdout(io.StringIO()):
            pdm_capture.export(capture, path[:-7], False)
        with wave.open(path[:-7] + ".wav") as w:
            self.assertEqual((w.getnchannels(), w.getnframes()), (16, 1152))

    def test_ends_between_packets(self):
        data = b"".join(FakeStream().live("done")[:20])
        capture = pdm_capture.Capture.load(self.write(data))
        self.assertEqual(capture.truncated, 0)
        self.assertEqual(capture.frame_range(), (0, 19 * 64))  # The last packet counts.
        self.assertIn("the file ends early, before the capture's 'E' packet",
                      pdm_capture.summary_lines(capture))

    def test_damaged_and_cut(self):
        packets = FakeStream().live("done")[:20]
        packets[3] = packets[3][:2000] + packets[3][3536:]
        capture = pdm_capture.Capture.load(self.write(b"".join(packets)[:-5]))
        self.assertEqual(capture.damaged, [(128, 64)])
        self.assertEqual(capture.usb_lost(), 64)
        self.assertEqual(capture.truncated, 4114)

    def test_complete_file_is_not_truncated(self):
        capture = pdm_capture.Capture.load(self.write(b"".join(FakeStream(frames=256).live("done"))))
        self.assertIsNone(capture.truncated)
        self.assertFalse(any("ends early" in line for line in pdm_capture.summary_lines(capture)))


class K230ProtocolTest(unittest.TestCase):
    def test_spliced_packet_and_out_of_order_resend(self):
        def data(a):
            return packet("D", struct.pack("<II4h", a, 4, *range(a, a + 4)))

        header = packet("H", dict(self.HEADER, mask=1))
        end = packet("E", dict(stop="done", frames=12, next=12))
        # Remove one packet's worth of bytes across a boundary. Packet
        # length and the next header are still plausible, but PCM is wrong.
        for offset in (19, 23):
            broken = header + data(0)[:offset] + data(4)[offset:] + data(8) + end
            partial = self.load(broken)
            self.assertEqual(partial.damaged, [(0, 4)])
            self.assertEqual(partial.usb_lost(), 8)
            self.assertEqual(partial.channel_values(0), [8, 9, 10, 11])
            result = self.load(broken + data(4) + data(0) + packet("E", dict(stop="resent", frames=8)))
            self.assertEqual(result.usb_lost(), 0)
            self.assertEqual(result.channel_values(0), list(range(12)))
            self.assertEqual(result.interleaved(0, 12), struct.pack("<12h", *range(12)))

    def test_payload_and_crc_bit_flips(self):
        header = packet("H", dict(self.HEADER, mask=1))
        for offset in (19, -1):
            damaged = bytearray(packet("D", struct.pack("<IIh", 0, 1, 123)))
            damaged[offset] ^= 1
            c = self.load(header + damaged + packet("E", dict(stop="done", frames=1, next=1)))
            self.assertEqual(c.damaged, [(0, 1)])
            self.assertEqual(c.held(), 0)

    """Protocol 2, as the K230 capturer (pdm_array_usb.elf) speaks it: 'S'
    status packets, link fields in 'H', and link totals in 'E'."""

    HEADER = {"capturer": "K230", "firmware": "k230-pdm-array", "protocol": 5,
              "link": "usb-hs-cdc", "link_bytes_per_s": 12_000_000, "mode": "stream",
              "device": 209, "mics": 16, "depth": 512, "rate": 4, "format": 0x02,
              "sample_bytes": 2, "mask": 0x3, "frames": 0, "ram_bytes": 0}
    STATUS = {"elapsed_us": 500000, "frames": 24000, "next": 24000, "dropped": 0,
              "crc_errors": 0, "max_level": 30, "fpga_dropped": 0, "buffer_dropped": 0,
              "tx_bytes": 96210, "tx_bytes_per_s": 192420, "frames_per_s": 48000,
              "usb_busy": 0.042, "ram_used": 0}

    def reply(self, header, end, frames=100):
        body = b"".join(struct.pack("<hh", i, -i) for i in range(frames))
        return (packet("H", header) + packet("S", self.STATUS) +
                packet("D", struct.pack("<II", 0, frames) + body) +
                packet("D", struct.pack("<II", frames + 5, 1) + struct.pack("<hh", 7, -7)) +
                packet("E", end))

    def load(self, data):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "k230.pdmcap")
            with open(path, "wb") as f:
                f.write(data)
            return pdm_capture.Capture.load(path)

    def test_stream_status_and_summary(self):
        end = {"stop": "host", "frames": 101, "next": 106, "dropped": 5, "crc_errors": 0,
               "max_level": 30, "overrun": 1, "fpga_dropped": 5, "buffer_dropped": 0,
               "tx_bytes": 1_540_000, "tx_bytes_per_s": 192_500, "usb_busy": 0.25}
        capture = self.load(self.reply(self.HEADER, end))
        self.assertEqual(capture.status["tx_bytes_per_s"], 192420)
        self.assertEqual(capture.missing(0, 106), [(100, 105)])
        self.assertEqual(capture.channel_values(1)[:3], [0, -1, -2])
        lines = pdm_capture.summary_lines(capture)
        self.assertIn("USB link: 1.54 MB sent, 192 KB/s, writing 25% of the time", lines)
        self.assertIn("frames lost: 5 in the FPGA FIFO, 0 in capturer memory", lines)

    def test_snapshot_upload_summary(self):
        header = dict(self.HEADER, mode="ram", ram_bytes=1 << 20)
        end = {"stop": "done", "frames": 101, "next": 106, "dropped": 5, "tx_bytes": 2000,
               "tx_bytes_per_s": 9_870_000, "usb_busy": 0.9, "upload_us": 41_000,
               "upload_bytes": 404_620, "fpga_dropped": 0, "buffer_dropped": 5}
        lines = pdm_capture.summary_lines(self.load(self.reply(header, end)))
        self.assertIn("USB upload: 405 KB in 0.041 s, 9.87 MB/s", lines)

    def test_limits(self):
        # Until the capturer's 'info' reply says otherwise.
        self.assertEqual(pdm_capture.capturer_limits(), (24_000_000, 16 << 20))
        self.assertEqual(pdm_capture.capturer_limits(name="K230"),
                         pdm_capture.CAPTURERS["K230"])
        self.assertEqual(pdm_capture.capturer_limits(dict(self.HEADER, ram_bytes=1 << 24)),
                         (12_000_000, 1 << 24))
        self.assertEqual(pdm_capture.capturer_name(None), "K230")

    def test_lists_capturers(self):
        try:
            from serial.tools import list_ports
        except ImportError:
            self.skipTest("needs pyserial")

        class Port:
            def __init__(self, device, vid, pid):
                self.device, self.vid, self.pid = device, vid, pid

        ports = [Port("COM9", 0x1209, 0xABD1), Port("COM148", 0x1209, 0xABD1),
                 Port("COM3", 0x1209, 0x0001), Port("COM4", None, None)]
        saved = list_ports.comports
        list_ports.comports = lambda: ports
        try:
            self.assertEqual(pdm_capture.list_capturers(),
                             [("COM148", "K230"), ("COM9", "K230")])
            with self.assertRaises(pdm_capture.ProtocolError) as caught:
                pdm_capture.find_port()
            self.assertIn("COM148 (K230)", str(caught.exception))
            del ports[0]
            self.assertEqual(pdm_capture.find_port(), "COM148")
        finally:
            list_ports.comports = saved


if __name__ == "__main__":
    unittest.main()
