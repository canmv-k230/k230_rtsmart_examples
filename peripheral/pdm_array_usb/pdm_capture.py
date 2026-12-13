#!/usr/bin/env python3
"""Record PDM array audio through a CanMV K230 capturer.

The K230 runs pdm_array_usb.elf, the capture server beside this file, which
serves the FPGA's frames on its USB serial port in the packet protocol this
module implements (README.md beside it describes the protocol). It saves every byte of a reply as a .pdmcap file and exports
WAV. It is also the command-line front end; pdm_capture_gui.py is the
Audacity-style window built on it.

    pdm_capture.py info
    pdm_capture.py stream --mics 0-7 --rate 48 --format 16 --seconds 10 --wav
    pdm_capture.py snapshot --mics all --rate 48 --format 24
    pdm_capture.py export build/capture/NAME.pdmcap --per-mic

`stream` forwards selected mics continuously; the K230's high-speed USB
link carries every mic at full rate. `snapshot` keeps everything in K230
RAM (16 MB by default, more with the server's --ram-mb) and uploads it
afterwards. Frames lost anywhere, or
failing the CRC, are counted and left as silence in exported WAV files.
The K230's 'S' status packets report what the link carries while
recording. When the host's USB driver loses part of a snapshot upload, the
tool asks the K230 for those frames again ('resend', protocol 3); from
protocol 4 it does the same for a stream, while it runs. The FPGA applies
a gain per mic, fixed for each capture (capture_command's `gains`; the GUI
sets them); the summary lists the mics not at 0 dB.

Recording needs pyserial; `export` needs only the standard library.
"""

import argparse
import json
import math
import os
import queue
import struct
import sys
import threading
import time
import wave
from array import array

MAGIC = b"PD"
PACKET_HEADER = 7
MAX_PACKET = 1 << 24
RATES_HZ = (8000, 16000, 24000, 32000, 48000)
# Sample formats of 'D' packets, by the capture command's format code: the
# FPGA's 16-bit and 24-bit samples, and the 24-bit sample << 8 in 32 bits.
FORMATS = {"16": 0x02, "24": 0x04, "32": 0x05}
FORMAT_NAMES = {0x02: "16-bit", 0x04: "24-bit", 0x05: "32-bit"}
FORMAT_BITS = {0x02: 16, 0x04: 24, 0x05: 32}
SAMPLE_BYTES = {0x02: 2, 0x04: 3, 0x05: 4}
K230_USB = (0x1209, 0xABD1)     # CanMV K230 USB device (RT-Smart CDC).
WINDOWS_RX_BUFFER = 16 << 20    # usbser.sys receive buffer; see open_port().
# Stops a capture. Any byte but 'r' does; a newline that arrives after the
# capture ended is an empty command line, which the capturer ignores.
STOP = b"\n"
RESEND_WAITING = 64             # Resend lines in flight during a stream, at most.
# Resend lines per lost range during a stream: USB can damage the resent
# copy too, and after the stream the history ring (about 1 s) has moved on.
RESEND_TRIES = 3
WAV_WRITE = 1 << 20             # Bytes per write of a WAV file (see write_wavs).
# Once a stream's 'E' is in, a link this long quiet means the resend answers
# still awaited were lost to USB (an 'R' can be); recover() asks again. The
# K230 answers a resend about 0.1 s after its 'E'. Waiting the full idle
# timeout here held Stop for 5 s.
END_QUIET = 0.5
# Per capturer: sustained 'D' bytes per second and snapshot RAM, used until
# the capturer's own 'info' reply (link_bytes_per_s, ram_bytes) says.
CAPTURERS = {"K230": (24_000_000, 16 << 20)}  # 75% of 32 MB/s measured; default --ram-mb.
# Per-mic gain in the FPGA: unsigned Q4.12, applied before the clip
# and the 16-bit rounding as (s * G + 2048) >> 12. 0 mutes.
GAIN_UNITY = 0x1000             # x1, 0 dB.
GAIN_MAX = 0xFFFF               # x15.99976, +24.08 dB.
GAIN_MAX_DB = 20 * math.log10(GAIN_MAX / GAIN_UNITY)
# Gains that a dB value within 0.005 dB stands for (see gain_from_db): every
# power of two from 1 LSB (x1/4096, 6.02 dB steps) and the maximum.
GAIN_EXACT = tuple(1 << bit for bit in range(16)) + (GAIN_MAX,)


class ProtocolError(Exception):
    pass


class PacketReader:
    """Split a byte stream into (type, payload) packets.

    Anything but a packet is an error until an 'H' starts a capture. From
    then on the reader is tolerant, because Windows' usbser.sys can lose
    bytes anywhere (see open_port) and the capturer can send frames again
    (see recover and Resender): a 'D' packet counts only once the bytes
    after it start another packet. One that does not goes to `damaged` as
    (first index, frame count), and reading resumes at the next packet. Set
    `row` (sample bytes per frame) to read a 'resend' reply that way.
    `offset` is where the buffer starts in the whole stream, so errors name
    the byte of the reply or file. Feed with final=True at the end of a
    file, and with stalled=True when the link has gone quiet for now: a 'D'
    packet still short of its length with another packet starting inside it
    then lost bytes (the capture's last packets, whose 'E' it swallowed).
    """

    def __init__(self):
        self.buffer = bytearray()
        self.row = None      # Sample bytes per frame once tolerant.
        self.damaged = []    # (first, count) of 'D' packets that lost bytes.
        self.offset = 0      # Stream position of buffer[0].

    def feed(self, data, final=False, stalled=False):
        self.buffer += data
        packets = []
        pos = 0 if self.row else self.split(packets)
        if self.row:
            pos = self.split_tolerant(packets, pos, final, stalled or final)
        del self.buffer[:pos]
        self.offset += pos
        return packets

    def split(self, packets):
        pos = 0
        buffer = self.buffer
        while len(buffer) - pos >= PACKET_HEADER:
            if buffer[pos:pos + 2] != MAGIC:
                raise ProtocolError("expected a packet at byte %d, got %s" %
                                    (self.offset + pos, bytes(buffer[pos:pos + 16]).hex(" ")))
            length = struct.unpack_from("<I", buffer, pos + 3)[0]
            if length > MAX_PACKET:
                raise ProtocolError("packet of %d bytes at byte %d is too long" %
                                    (length, self.offset + pos))
            end = pos + PACKET_HEADER + length
            if end > len(buffer):
                break
            kind, payload = chr(buffer[pos + 2]), bytes(buffer[pos + PACKET_HEADER:end])
            packets.append((kind, payload))
            pos = end
            if kind == "H":
                self.row = capture_row(payload)
                if self.row:
                    break
        return pos

    def plausible(self, pos):
        """Whether a packet starts at pos: True, False, or None until more
        bytes arrive."""
        buffer = self.buffer
        have = len(buffer) - pos
        if have < 3:
            return None if buffer[pos:] == MAGIC[:have] else False
        kind = chr(buffer[pos + 2])
        if buffer[pos:pos + 2] != MAGIC or kind not in "HDSER":
            return False
        if kind == "D":
            if have < PACKET_HEADER + 8:
                return None
            length, _, count = struct.unpack_from("<III", buffer, pos + 3)
            return count > 0 and length == 8 + count * self.row
        if have < PACKET_HEADER + 1:
            return None
        return struct.unpack_from("<I", buffer, pos + 3)[0] <= 65536 and buffer[pos + PACKET_HEADER] == ord("{")

    def packet_after(self, pos):
        """True if a whole packet header starts somewhere after pos."""
        at = self.buffer.find(MAGIC, pos + 1)
        while at >= 0 and not self.plausible(at):
            at = self.buffer.find(MAGIC, at + 1)
        return at >= 0

    def split_tolerant(self, packets, pos, final=False, stalled=False):
        buffer = self.buffer
        while True:
            ok = self.plausible(pos)
            if ok is None:
                break
            if not ok:
                at = buffer.find(MAGIC, pos + 1)
                pos = max(pos + 1, len(buffer) - 1) if at < 0 else at  # Keep a trailing 'P'.
                continue
            kind = chr(buffer[pos + 2])
            end = pos + PACKET_HEADER + struct.unpack_from("<I", buffer, pos + 3)[0]
            if end > len(buffer):
                if kind == "D" and stalled and self.packet_after(pos + PACKET_HEADER):
                    # Nothing more is coming, yet a packet starts inside it.
                    self.damaged.append(struct.unpack_from("<II", buffer, pos + PACKET_HEADER))
                    pos += PACKET_HEADER
                    continue
                break
            payload = bytes(buffer[pos + PACKET_HEADER:end])
            if kind == "D":
                after = self.plausible(end)
                if after is None and not final:
                    break  # Wait for the next packet (a file's end has none).
                if after is False:
                    # Bytes went missing inside it, or from the next header.
                    self.damaged.append(struct.unpack_from("<II", payload))
                    pos += PACKET_HEADER
                    continue
            else:
                try:
                    json.loads(payload)
                except ValueError:
                    pos += PACKET_HEADER
                    continue
            packets.append((kind, payload))
            pos = end
        return pos


def capture_row(header_payload):
    """Sample bytes per frame if this 'H' starts a capture (stream or RAM
    snapshot), else None."""
    try:
        header = json.loads(header_payload)
    except ValueError:
        return None  # Capture.add reports it.
    if header.get("mode") not in ("stream", "ram") or "mask" not in header:
        return None
    return bin(header["mask"]).count("1") * header["sample_bytes"]


class Capture:
    """Packets from one command, and from the 'resend' commands that
    complete it, decoded. Runs are in arrival order: resent frames come
    after the frames that were sent with them."""

    def __init__(self):
        self.header = None   # 'H' JSON.
        self.end = None      # 'E' JSON.
        self.runs = []       # (first index, frame count, sample bytes).
        self.status = None   # The latest 'S' JSON: progress and link throughput.
        self.damaged = []    # (first, count) of 'D' packets that lost bytes on USB.
        self.resent = []     # 'R' JSON of each resend answered during the capture,
        #                      'E' JSON of each 'resend' reply after it.
        self.truncated = None  # A loaded file that ends early: bytes dropped at its end.

    def add(self, kind, payload):
        if kind == "H":
            self.header = json.loads(payload)
        elif kind == "E":
            # The first 'E' ends the capture; later ones answer 'resend'.
            if self.end is None:
                self.end = json.loads(payload)
            else:
                self.resent.append(json.loads(payload))
        elif kind == "R":
            self.resent.append(json.loads(payload))
        elif kind == "D":
            if self.header is None:
                raise ProtocolError("data before the header")
            first, count = struct.unpack_from("<II", payload)
            if len(payload) != 8 + count * self.row_bytes:
                raise ProtocolError("data packet at frame %d: %d bytes for %d frames of %d" %
                                    (first, len(payload) - 8, count, self.row_bytes))
            self.runs.append((first, count, payload[8:]))
        elif kind == "S":
            self.status = json.loads(payload)
        else:
            raise ProtocolError("unknown packet type %r" % kind)

    @classmethod
    def load(cls, path):
        """Read a .pdmcap file. One that ends early (the recording program
        or the link died) keeps what it holds, with `truncated` set."""
        capture = cls()
        reader = PacketReader()
        reader.damaged = capture.damaged
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                try:
                    for kind, payload in reader.feed(chunk, final=not chunk):
                        capture.add(kind, payload)
                except ProtocolError as error:
                    raise ProtocolError("%s: %s" % (path, error)) from None
                if not chunk:
                    break
        if capture.header is None:
            raise ProtocolError("%s has no capture header" % path)
        if reader.buffer or capture.end is None:
            capture.truncated = len(reader.buffer)
        return capture

    @property
    def channels(self):
        mask = self.header["mask"]
        return [mic for mic in range(32) if mask >> mic & 1]

    @property
    def sample_bytes(self):
        return self.header["sample_bytes"]

    @property
    def row_bytes(self):
        return len(self.channels) * self.sample_bytes

    @property
    def rate_hz(self):
        return RATES_HZ[self.header["rate"]]

    @property
    def gains(self):
        """Q4.12 gain of each FPGA mic, mic 0 first (see header_gains)."""
        return header_gains(self.header)

    def usb_lost(self):
        """Frames the capturer sent that never arrived intact. Without its
        'E' (a file that ends early), the damaged packets' frames still
        missing."""
        end = self.end or {}
        if "next" not in end:
            ranges = merge_ranges((first, first + count) for first, count in self.damaged)
            return sum(b - a for start, stop in ranges for a, b in self.missing(start, stop))
        held = end["next"] - sum(b - a for a, b in self.missing(0, end["next"]))
        return max(0, end.get("frames", held) - held)

    def held(self):
        """Distinct frame indices delivered."""
        start, stop = self.frame_range()
        return stop - start - sum(b - a for a, b in self.missing(start, stop))

    def frame_range(self):
        """First index and one past the last index delivered."""
        if not self.runs:
            return 0, 0
        return (min(first for first, _, _ in self.runs),
                max(first + count for first, count, _ in self.runs))

    def span(self):
        """The frame indices the capture covers, delivered or not: from
        START (index 0) to the 'E' packet's `next`, so frames lost at either
        end count too. Without an 'E' (a file that ends early), the range
        delivered."""
        first, stop = self.frame_range()
        if self.end and "next" in self.end:
            return 0, max(self.end["next"], stop)
        return first, stop

    def missing(self, start, stop):
        """Index ranges [a, b) in [start, stop) with no delivered frame."""
        gaps = []
        at = start
        for first, count, _ in sorted(self.runs):
            if first + count <= at or first >= stop:
                continue
            if first > at:
                gaps.append((at, first))
            at = max(at, first + count)
        if at < stop:
            gaps.append((at, stop))
        return gaps

    def interleaved(self, start, stop):
        """Samples of frames [start, stop), frame-major; missing frames are zero."""
        row = self.row_bytes
        data = bytearray((stop - start) * row)
        for first, count, samples in self.runs:
            a, b = max(first, start), min(first + count, stop)
            if a < b:
                data[(a - start) * row:(b - start) * row] = samples[(a - first) * row:(b - first) * row]
        return data

    def channel_values(self, position):
        """Delivered samples of one selected mic, as integers in the PCM format's range."""
        values, shift = self.channel_words(position)
        return [value >> shift for value in values]

    def channel_extremes(self, position):
        """(min, max) of one selected mic's delivered samples."""
        values, shift = self.channel_words(position)
        return (min(values) >> shift, max(values) >> shift) if values else None

    def channel_words(self, position):
        """One selected mic as array('h') or array('i'), and the right shift that
        recovers each value: 24-bit samples come back MSB aligned in 32 bits."""
        samples = b"".join(run[2] for run in self.runs)
        words = decode_channel(samples, len(self.channels), self.sample_bytes, position)
        return words, 8 if self.sample_bytes == 3 else 0


def merge_ranges(ranges):
    """Sorted, merged [a, b) ranges."""
    merged = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def decode_channel(samples, channel_count, sample_bytes, position):
    """One channel of frame-major little-endian samples, at C speed.

    16- and 32-bit samples come back as values; 24-bit ones as 32-bit words
    with the sample in bits 31:8, so callers shift right by 8.
    """
    if sample_bytes == 3:
        stride = 3 * channel_count
        count = len(samples) // stride
        wide = bytearray(4 * count)
        for byte in range(3):
            wide[byte + 1::4] = samples[3 * position + byte::stride][:count]
        values = array("i")
        values.frombytes(bytes(wide))
        return values
    values = array({2: "h", 4: "i"}[sample_bytes])
    values.frombytes(bytes(samples))
    return values[position::channel_count]


def write_wav(capture, path, start=None, stop=None, positions=None):
    """Write frames [start, stop) of the selected mics at `positions` (indexes
    into capture.channels; default all) as one PCM WAV file. Samples keep the
    capture's width; missing frames are silence."""
    write_wavs(capture, [(path, positions)], start, stop)


def write_wavs(capture, outputs, start=None, stop=None, progress=None):
    """Write frames [start, stop) as one PCM WAV file for each (path,
    positions) in `outputs`, as write_wav does; the frames are gathered once
    for them all. `progress(files written, files)` runs after each file.

    Files go out WAV_WRITE bytes at a time: on Windows, one 108 MB write to
    \\\\wsl.localhost took 18 s, in 1 MB writes 0.6 s (the close after
    either took 9 s more there). Closing a file there took 0.75 s even at
    3.4 MB but closes overlap, so each runs on a thread of its own: 32 mics
    took 3.5 s instead of 25. They have all closed when this returns."""
    first, end = capture.span()
    start = first if start is None else start
    stop = end if stop is None else stop
    data = capture.interleaved(start, stop)
    count = len(capture.channels)
    width = capture.sample_bytes
    row = count * width
    closers, errors = [], []

    def close(f):
        try:
            f.close()
        except OSError as error:
            errors.append(error)

    try:
        for done, (path, positions) in enumerate(outputs, 1):
            samples, channels = data, count
            if positions is not None and list(positions) != list(range(count)):
                channels = len(positions)
                out_row = channels * width
                samples = bytearray((stop - start) * out_row)
                for slot, position in enumerate(positions):
                    for byte in range(width):
                        samples[slot * width + byte::out_row] = data[position * width + byte::row]
            frame = channels * width
            step = max(1, WAV_WRITE // frame) * frame  # Whole frames: wave counts them per write.
            f = open(path, "wb")
            try:
                with memoryview(samples) as view, wave.open(f, "wb") as out:
                    out.setnchannels(channels)
                    out.setsampwidth(width)
                    out.setframerate(capture.rate_hz)
                    out.setnframes(len(samples) // frame)
                    for at in range(0, len(samples), step):
                        out.writeframesraw(view[at:at + step])
                # The header is patched and every byte flushed; wave leaves
                # a file it was handed open.
            except BaseException:
                f.close()
                raise
            closer = threading.Thread(target=close, args=(f,), name="wav-close")
            closer.start()
            closers.append(closer)
            if progress:
                progress(done, len(outputs))
    finally:
        for closer in closers:
            closer.join()
    if errors:
        raise errors[0]


def parse_mics(text, mic_count=32):
    if text == "all":
        return list(range(mic_count))
    mics = set()
    for part in text.split(","):
        if "-" in part:
            low, high = part.split("-")
            mics.update(range(int(low), int(high) + 1))
        else:
            mics.add(int(part))
    if not mics or min(mics) < 0 or max(mics) >= mic_count:
        raise ValueError("mics must be within 0-%d" % (mic_count - 1))
    return sorted(mics)


def mic_ranges(mics):
    parts = []
    start = previous = None
    for mic in list(mics) + [None]:
        if previous is not None and mic == previous + 1:
            previous = mic
            continue
        if start is not None:
            parts.append(str(start) if start == previous else "%d-%d" % (start, previous))
        start = previous = mic
    return ",".join(parts)


def parse_format(text):
    if text in FORMATS:
        return FORMATS[text]
    value = int(text, 0)
    if value not in FORMAT_NAMES:
        raise ValueError("format must be one of %s or a format code (%s)" % (
            ", ".join(FORMATS), ", ".join("0x%02x" % code for code in FORMAT_NAMES)))
    return value


def parse_rate(text):
    """Rate in kHz (8, 16, 24, 32, 48) or Hz; returns the RATE code."""
    value = float(text)
    hz = value * 1000 if value < 1000 else value
    if hz not in RATES_HZ:
        raise ValueError("rate must be one of 8, 16, 24, 32, 48 kHz")
    return RATES_HZ.index(hz)


def gain_from_db(db):
    """The Q4.12 gain register value for `db` decibels: round(4096 *
    10 ** (db / 20)). None or -inf mutes (0).

    dB values count to the 0.01 dB the tools show, so a value within
    0.005 dB of a power of two (6.02 dB steps) or of the maximum is that
    value exactly: +6.02 dB is 8192 and +24.08 dB is 65535. More than
    0.005 dB above the maximum (+24.0823 dB) raises ValueError. A gain
    below 1 LSB (-72.25 dB) is 1, the quietest that is not mute.
    """
    if db is None or db == -math.inf:
        return 0
    db = float(db)
    if math.isnan(db):
        raise ValueError("gain must be a number of dB")
    for gain in GAIN_EXACT:
        if abs(gain_to_db(gain) - db) <= 0.005:
            return gain
    if db > GAIN_MAX_DB:
        raise ValueError("gain %+.2f dB is above +%.2f dB, the most the FPGA applies" %
                         (db, GAIN_MAX_DB))
    return max(1, round(GAIN_UNITY * 10 ** (db / 20)))


def gain_to_db(gain):
    """Decibels of a Q4.12 gain register value; -inf for 0 (mute)."""
    if not 0 <= gain <= GAIN_MAX:
        raise ValueError("a gain is a Q4.12 value from 0 to %d" % GAIN_MAX)
    return 20 * math.log10(gain / GAIN_UNITY) if gain else -math.inf


def fmt_gain(gain):
    """A Q4.12 gain as '+6.02 dB', or 'mute'."""
    return "%+.2f dB" % gain_to_db(gain) if gain else "mute"


def gain_values(gains):
    """The values of a capture command's gain= token for `gains`, Q4.12
    values of mics 0, 1, 2, ...: none when every one is 4096 (0 dB), one
    when all are equal, else the shortest list that reaches the last mic not
    at 4096 (the capturer gives the mics after the list 4096), and at least
    two, since one value applies to every mic. For that reason too, pass
    one gain per FPGA mic."""
    gains = [int(gain) for gain in gains or ()]
    if any(not 0 <= gain <= GAIN_MAX for gain in gains):
        raise ValueError("a gain is a Q4.12 value from 0 to %d" % GAIN_MAX)
    if all(gain == GAIN_UNITY for gain in gains):
        return []
    if len(set(gains)) == 1:
        return gains[:1]
    last = max(mic for mic, gain in enumerate(gains) if gain != GAIN_UNITY)
    return gains[:max(last + 1, 2)]


def header_gains(header):
    """Q4.12 gain of each FPGA mic in an 'H' header, mic 0 first: 4096 (0 dB)
    for any mic its `gain` list does not reach, and for every mic without
    one."""
    header = header or {}
    gains = list(header.get("gain") or ())
    return gains + [GAIN_UNITY] * (header.get("mics", 32) - len(gains))


def gain_text(gains, mics):
    """The gains of `mics` that are not 0 dB, as 'mics 0-3 +6.02 dB, mic 5
    mute'; '' when every one is at 0 dB."""
    groups = {}
    for mic in mics:
        gain = gains[mic] if mic < len(gains) else GAIN_UNITY
        if gain != GAIN_UNITY:
            groups.setdefault(gain, []).append(mic)
    return ", ".join("mic%s %s %s" % ("s" if len(group) > 1 else "", mic_ranges(group),
                                      fmt_gain(gain))
                     for gain, group in sorted(groups.items(), key=lambda item: item[1][0]))


def capture_command(ram, rate, pcm_format, mics, frames, gains=None):
    """The capturer command line for a capture. SCK is the K230 kernel's
    (BSP_PDM_ARRAY_MAX_HZ); the server refuses sck=. `gains` are Q4.12 gain
    values of mics 0, 1, 2, ..., one per FPGA mic (see gain_values); without
    them every mic is at 0 dB, since gains do not carry over between
    captures."""
    command = "capture mode=%s rate=%d format=0x%02x mask=0x%x frames=%d" % (
        "ram" if ram else "stream", rate, pcm_format, sum(1 << mic for mic in mics), frames)
    values = gain_values(gains)
    if values:
        command += " gain=" + ",".join(str(gain) for gain in values)
    return command


def stream_bytes_per_second(mic_count, pcm_format, rate):
    return mic_count * SAMPLE_BYTES[pcm_format] * RATES_HZ[rate]


def fmt_seconds(value):
    return ("%.3f" % value).rstrip("0").rstrip(".")


def fmt_bytes(count):
    if count >= 1e6:
        return "%.2f MB" % (count / 1e6)
    if count >= 1e3:
        return "%.0f KB" % (count / 1e3)
    return "%d B" % count


def capturer_name(header):
    """The capturer named in an 'H' header: 'K230'."""
    return (header or {}).get("capturer", "K230")


def capturer_limits(header=None, name=None):
    """(sustained link bytes per second, snapshot RAM bytes) of a capturer,
    from its 'info' header when there is one."""
    name = name or capturer_name(header)
    link, ram = CAPTURERS.get(name, CAPTURERS["K230"])
    if header:
        link = header.get("link_bytes_per_s", link)
        ram = header.get("ram_bytes", ram)
    return link, ram


def link_lines(end):
    """What the USB link carried, as the capturer measured it (protocol 2)."""
    if "tx_bytes" not in end:
        return []
    if end.get("upload_us"):
        line = "USB upload: %s in %s s, %s/s" % (
            fmt_bytes(end["upload_bytes"]), fmt_seconds(end["upload_us"] / 1e6),
            fmt_bytes(end["tx_bytes_per_s"]))
    else:
        line = "USB link: %s sent, %s/s, writing %d%% of the time" % (
            fmt_bytes(end["tx_bytes"]), fmt_bytes(end["tx_bytes_per_s"]),
            round(100 * end.get("usb_busy", 0)))
    lines = [line]
    if "fpga_dropped" in end:
        lines.append("frames lost: %d in the FPGA FIFO, %d in capturer memory" % (
            end["fpga_dropped"], end.get("buffer_dropped", 0)))
    return lines


# ---------------------------------------------------------------- reports

def summary_lines(capture):
    header, end = capture.header, capture.end or {}
    rate = capture.rate_hz
    first, stop = capture.frame_range()
    mode = {"stream": "stream", "ram": "RAM snapshot"}.get(header.get("mode"), header.get("mode"))
    lines = ["%s: mics %s of %d, %g kHz, %s" % (
        mode, mic_ranges(capture.channels), header["mics"], rate / 1000,
        FORMAT_NAMES.get(header["format"], hex(header["format"])))]
    gains = capture.gains
    text = gain_text(gains, capture.channels)
    if text:
        unity = [mic for mic in capture.channels if mic >= len(gains) or gains[mic] == GAIN_UNITY]
        lines.append("gain: %s%s" % (text, "; the other mics 0 dB" if unity else ""))
    lines.append("frames %d to %d (%s s), %d delivered; stopped: %s%s" % (
        first, stop - 1, fmt_seconds((stop - first) / rate), end.get("frames", capture.held()),
        end.get("stop", "?"), " (%s)" % end["error"] if end.get("error") else ""))
    if capture.truncated is not None:
        lines.append("the file ends early%s%s" % (
            ", before the capture's 'E' packet" if capture.end is None else "",
            ": the last %d bytes are part of a packet, left out" % capture.truncated
            if capture.truncated else ""))
    problems = ["dropped %d" % end.get("dropped", 0)]
    for key, label in (("crc_errors", "CRC errors"), ("order_errors", "order errors")):
        problems.append("%s %d" % (label, end.get(key, 0)))
    lines.append(", ".join(problems))
    if "max_level" in end:
        lines.append("FIFO peak %d of %d frames; overrun flag %s" % (
            end["max_level"], header["depth"], "SET" if end.get("overrun") else "clear"))
    return lines + link_lines(end) + usb_loss_lines(capture)


def usb_loss_lines(capture):
    """Bytes the host's USB driver lost, and what resend brought back: 'R'
    answers during a stream (no "stop") and 'resend' replies after it."""
    answered = [reply for reply in capture.resent if reply.get("stop", "resent") == "resent"]
    failed = [reply for reply in capture.resent if reply.get("stop", "resent") != "resent"]
    resent = sum(reply.get("frames", 0) for reply in answered)
    lost = capture.usb_lost()
    if not capture.damaged and not resent and not failed and not lost:
        return []  # Gaps asked about were frames the FPGA dropped.
    lines = ["host USB lost data: %d damaged 'D' packet%s; %d frames resent, %d still lost" % (
        len(capture.damaged), "" if len(capture.damaged) == 1 else "s", resent, lost)]
    if failed:
        lines.append("resend failed: %s" % failed[-1].get("error", failed[-1].get("stop")))
    return lines


def channel_lines(capture):
    full_scale = 4_000_000 * 2 ** (FORMAT_BITS.get(capture.header["format"], 24) - 24)
    lines = ["mic       min         max   peak dBFS  note"]
    for position, mic in enumerate(capture.channels):
        extremes = capture.channel_extremes(position)
        if extremes is None:
            continue
        low, high = extremes
        peak = max(abs(low), abs(high))
        db = "%9.1f" % (20 * math.log10(peak / full_scale)) if peak else "     -inf"
        lines.append("%3d %11d %11d %s  %s" % (mic, low, high, db, "constant" if low == high else ""))
    return lines


# ---------------------------------------------------------------- capturer link

def list_capturers():
    """(serial device, 'K230') for each attached capturer, found by the
    CanMV USB device ID 1209:ABD1."""
    from serial.tools import list_ports
    found = []
    for port in list_ports.comports():
        if (port.vid, port.pid) == K230_USB:
            found.append((port.device, "K230"))
    return sorted(found)


def find_port():
    ports = list_capturers()
    if len(ports) == 1:
        return ports[0][0]
    if not ports:
        raise ProtocolError("no capturer found (a K230, USB ID 1209:ABD1); pass a port")
    raise ProtocolError("several capturers found, pass a port: " +
                        ", ".join("%s (%s)" % port for port in ports))


def open_port(name=None):
    import serial
    # The K230 is a USB CDC device: pyserial just opens the device node in
    # raw mode and raises DTR, which the server waits for (it drops what it
    # writes while DTR is low). Data moves in USB bulk transfers; no baud
    # rate applies.
    link = serial.Serial(name or find_port(), timeout=0.05)
    if hasattr(link, "set_buffer_size"):
        # Windows' usbser.sys loses a few packets each time it has to hold
        # the device back because the reader fell behind; a large driver
        # buffer rides out the reader's pauses. Measured with a K230 at
        # 32 MB/s: 9 losses in 256 MB with pyserial's 4 KB, none in 512 MB
        # with 16 MB.
        link.set_buffer_size(rx_size=WINDOWS_RX_BUFFER)
    resync(link)
    return link


def resync(link, quiet=0.3, give_up=10.0):
    """Stop anything the capturer is still sending and drop its output: send
    STOP (a newline, which a capturer between commands takes as an empty
    line), then read until the link stays quiet for `quiet` seconds, at most
    `give_up` seconds."""
    link.write(STOP)
    quiet_since = time.monotonic()
    end = quiet_since + give_up
    while time.monotonic() < end:
        if link.read(1 << 16):
            quiet_since = time.monotonic()
        elif time.monotonic() - quiet_since > quiet:
            break
    if hasattr(link, "reset_input_buffer"):
        link.reset_input_buffer()


def not_firmware(data):
    """Explain a reply that is text, such as MicroPython's REPL, not packets."""
    text = bytes(data[:160]).decode("ascii", "replace").replace("\r", "")
    what = "MicroPython is still running on it" if (
        b"Traceback" in data or b">>>" in data or b"MicroPython" in data) else \
        "it is not running the capture server"
    return ("the capturer answered with text, not capture packets: %s. Run "
            "pdm_array_usb.elf on the K230's RT-Smart image (see the "
            "README.md beside this tool). Its reply began: %r" % (what, text))


class LinkReader:
    """Reads the link on a thread of its own, so reading never waits for the
    parsing: Windows' usbser.sys loses packets whenever it has to hold a fast
    capturer back because nobody was reading (see open_port)."""

    def __init__(self, link):
        self.link = link
        self.chunks = queue.Queue()
        self.error = None
        self.running = True
        self.thread = threading.Thread(target=self.run, name="pdm-link", daemon=True)
        self.thread.start()

    def run(self):
        try:
            while self.running:
                started = time.monotonic()
                chunk = self.link.read(1 << 16)
                if chunk:
                    self.chunks.put(chunk)
                elif time.monotonic() - started < 0.001:
                    time.sleep(0.001)  # A link without a read timeout.
        except Exception as error:  # Raised by read() on the caller's thread.
            self.error = error

    def read(self, timeout=0.05):
        if self.error is not None:
            raise self.error
        try:
            return self.chunks.get(timeout=timeout)
        except queue.Empty:
            return b""

    def close(self):
        self.running = False
        self.thread.join()


def run_command(link, command, save=None, on_packet=None, should_stop=None, idle_timeout=5.0,
                capture=None):
    """Send a command line and return the Capture once 'E' arrives.

    Every byte of the reply goes to `save`. `on_packet(capture, kind)` runs
    after each packet. When `should_stop()` turns true, or on Ctrl-C, the
    capturer is asked to stop and the rest of the reply is still collected.
    A 'resend' reply has no 'H': pass the Capture to add it to. A
    protocol-4 stream asks for lost frames while it runs (see Resender).
    """
    link.write(command.encode("ascii") + b"\n")
    incoming = LinkReader(link)
    try:
        return collect_reply(link, incoming, capture or Capture(), save, on_packet, should_stop,
                             idle_timeout)
    finally:
        incoming.close()


class Resender:
    """Asks a protocol-4 capturer, while it streams, for frames USB lost.

    Each live 'D' packet that arrived damaged, and each jump in the live
    frame index, becomes a 'resend first=N frames=M' line at once; the
    capturer answers from its history ring of frames sent. A jump can also
    be frames the FPGA dropped, which the capturer never had: it then sends
    none. A resent packet that arrives damaged too is asked for again, up to
    RESEND_TRIES lines for its first index. Each line is answered once, in
    order: by 'R' while the capture runs, or by an 'E' with stop "resent"
    if the line reached the capturer after the capture ended. Lines go out
    only until the host asks the capture to stop (the capturer drops what
    follows a stop byte), and at most RESEND_WAITING at a time; recover()
    asks for anything left."""

    def __init__(self, link):
        self.link = link
        self.next = 0          # Index after the newest live frame.
        self.waiting = []      # First index of each line not answered yet.
        self.tries = {}        # Lines sent, by first index.
        self.asking = True
        self.asked = 0

    def ask(self, first, count):
        if not self.asking or len(self.waiting) >= RESEND_WAITING:
            return
        self.link.write(b"resend first=%d frames=%d\n" % (first, count))
        self.waiting.append(first)
        self.tries[first] = self.tries.get(first, 0) + 1
        self.asked += 1

    def arrived(self, runs, damaged):
        """The (first, count) of 'D' packets just read intact, and of those
        that were damaged. Live frames come from self.next on; resent ones
        lie below it. Its 'R' has often been read by the time a damaged
        resent packet shows, so it is asked for again whatever `waiting`
        holds."""
        damaged = set(damaged)
        for first, count in sorted(set(runs) | damaged):
            if first < self.next:
                if (first, count) in damaged and self.tries.get(first, 0) < RESEND_TRIES:
                    self.ask(first, count)
                continue  # Resent, or asked for already.
            if first > self.next:
                self.ask(self.next, first - self.next)
            if (first, count) in damaged:
                self.ask(first, count)
            self.next = first + count

    def answered(self, reply):
        """An 'R', or an 'E' after the capture's own, answers a line."""
        if reply.get("first") in self.waiting:
            self.waiting.remove(reply["first"])
        elif "first" not in reply and self.waiting:
            self.waiting.pop(0)  # An error answers the oldest.


def collect_reply(link, incoming, capture, save, on_packet, should_stop, idle_timeout):
    reader = PacketReader()
    reader.damaged = capture.damaged
    if capture.header is not None:
        reader.row = capture.row_bytes
    resender = None
    last_data = time.monotonic()
    stopping = False
    ended = False
    while not ended or resender is not None and resender.waiting:
        try:
            if not stopping and should_stop is not None and should_stop():
                stopping = True
                link.write(STOP)
                if resender is not None:
                    resender.asking = False
            chunk = incoming.read()
            now = time.monotonic()
            if chunk:
                last_data = now
                if save:
                    save.write(chunk)
            elif now - last_data > (END_QUIET if ended else idle_timeout):
                if ended:
                    break  # Answers lost on the way; recover() asks again.
                raise ProtocolError("no reply for %.0f s" % idle_timeout)
            if chunk or reader.buffer:
                damaged = len(capture.damaged)
                try:
                    # A quiet link may have left a damaged packet waiting.
                    packets = reader.feed(chunk, stalled=not chunk)
                except ProtocolError:
                    if capture.header is None and capture.end is None:
                        raise ProtocolError(not_firmware(reader.buffer)) from None
                    raise
                for kind, payload in packets:
                    answer = kind == "R" or kind == "E" and capture.end is not None
                    capture.add(kind, payload)
                    ended = ended or kind == "E"
                    if kind == "H":
                        if capture.header.get("mode") == "ram":
                            idle_timeout = max(idle_timeout, ram_seconds(capture) + 5)
                        elif capture.header.get("protocol", 0) >= 4 and not stopping:
                            resender = Resender(link)
                    if answer and resender is not None:
                        resender.answered(capture.resent[-1])
                    if on_packet:
                        on_packet(capture, kind)
                if resender is not None:
                    resender.arrived([struct.unpack_from("<II", payload) for kind, payload in packets
                                      if kind == "D"], capture.damaged[damaged:])
        except KeyboardInterrupt:
            if stopping:
                raise
            stopping = True
            link.write(STOP)
            if resender is not None:
                resender.asking = False
            print("\nStopping...", file=sys.stderr)
    return capture


def can_resend(capture):
    """Whether the capturer still holds this capture's frames: a snapshot
    from protocol 3, a stream's history ring from protocol 4."""
    header = capture.header or {}
    protocol = header.get("protocol", 0)
    return "next" in (capture.end or {}) and (
        header.get("mode") == "ram" and protocol >= 3 or header.get("mode") == "stream" and protocol >= 4)


def recover(link, capture, save=None, on_packet=None, rounds=3):
    """Ask the capturer again for frames of the last capture that USB lost.

    Protocol 3 keeps a snapshot in capturer RAM until the next capture, and
    protocol 4 a stream's newest frames (its history ring), and answers
    'resend first=N frames=M' with the frames it holds. The replies join
    `capture` and go to `save` too, so the .pdmcap file loads complete.
    Gives up after `rounds`, or when a round brings nothing (frames the FPGA
    dropped were never there). Returns the frames resent.
    """
    if not can_resend(capture):
        return 0
    end = capture.end
    resent = 0
    for _ in range(rounds):
        if not capture.usb_lost():
            break
        got = 0
        for a, b in capture.missing(0, end["next"]):
            run_command(link, "resend first=%d frames=%d" % (a, b - a), save, on_packet,
                        capture=capture)
            reply = capture.resent[-1]
            if reply.get("stop") != "resent":
                return resent
            got += reply.get("frames", 0)
        resent += got
        if not got:
            break
    return resent


def ram_seconds(capture):
    """How long a RAM capture can run before memory fills."""
    frames = capture.header["ram_bytes"] / max(1, capture.row_bytes)
    if capture.header.get("frames"):
        frames = min(frames, capture.header["frames"])
    return frames / capture.rate_hz


def read_info(link):
    """The 'info' reply header; raises ProtocolError on a device error."""
    info = run_command(link, "info")
    if info.header is None:
        raise ProtocolError("capturer: " + (info.end or {}).get("error", "no reply"))
    return info.header


class Progress:
    """Rewrites one status line twice a second: the audio received and, from
    the capturer's 'S' packets, what the link carries."""

    def __init__(self):
        self.next = 0
        self.frames = 0
        self.last = 0
        self.runs_seen = 0

    def __call__(self, capture, kind):
        now = time.monotonic()
        if kind not in ("D", "S") or now < self.next:
            return
        self.next = now + 0.5
        runs, status = capture.runs, capture.status
        for first, count, _ in runs[self.runs_seen:]:
            self.frames += count
            self.last = max(self.last, first + count)  # Resent frames come late.
        self.runs_seen = len(runs)
        if runs:
            first, last = runs[0][0], self.last
            crc = status["crc_errors"] if status else 0
            text = "%7.1f s audio  %9d frames  missing %d  CRC errors %d" % (
                last / capture.rate_hz, self.frames, max(0, last - first - self.frames), crc)
            if status and capture.header.get("mode") == "stream":
                text += "  USB %s/s, writing %d%%" % (fmt_bytes(status["tx_bytes_per_s"]),
                                                     round(100 * status["usb_busy"]))
        elif status:  # A snapshot still filling capturer RAM.
            text = "%7.1f s into RAM  %9d frames  %s  missing %d" % (
                status["elapsed_us"] / 1e6, status["frames"], fmt_bytes(status["ram_used"]),
                status["dropped"])
        else:
            return
        print("\r" + text + "   ", end="", file=sys.stderr)


def reserve_capture_path(folder, mode):
    """Create an empty, unused FOLDER/pdm_MODE_DATE_TIME[_N].pdmcap and return
    its path, so two recordings started in the same second never share a file."""
    os.makedirs(folder, exist_ok=True)
    stem = os.path.join(folder, "pdm_%s_%s" % (mode, time.strftime("%Y%m%d_%H%M%S")))
    number = 1
    while True:
        path = stem + ("_%d" % number if number > 1 else "") + ".pdmcap"
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return path
        except FileExistsError:
            number += 1


# ---------------------------------------------------------------- command line

def record(args, mode):
    link = open_port(args.port)
    try:
        info = read_info(link)
        mics = parse_mics(args.mics, info["mics"])
        pcm_format = parse_format(args.format or ("16" if mode == "stream" else "24"))
        rate = parse_rate(args.rate)
        rate_hz = RATES_HZ[rate]
        if args.frames is not None:
            frames = args.frames
        elif args.seconds is not None:
            frames = int(round(args.seconds * rate_hz))
        else:
            frames = 10 * rate_hz if mode == "stream" else 0
        load = stream_bytes_per_second(len(mics), pcm_format, rate)
        limit = capturer_limits(info)[0]
        if mode == "stream" and load > limit:
            print("Warning: %d mics need %d KB/s, more than the %s's USB carries (about "
                  "%d KB/s). Expect gaps; use --format 16, a lower --rate, fewer --mics, or "
                  "snapshot." % (len(mics), load // 1000, capturer_name(info), limit // 1000),
                  file=sys.stderr)
        if args.output:
            prefix = args.output
            os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
            path = prefix + ".pdmcap"
        else:
            path = reserve_capture_path(os.path.join("build", "capture"), mode)
            prefix = path[:-len(".pdmcap")]
        if mode == "stream":
            print("Recording %s; Ctrl-C stops early." %
                  ("%s s" % fmt_seconds(frames / rate_hz) if frames else "until Ctrl-C"),
                  file=sys.stderr)
        else:
            print("Capturing into %s RAM..." % capturer_name(info), file=sys.stderr)
        with open(path, "wb") as save:
            capture = run_command(link, capture_command(mode == "snapshot", rate, pcm_format,
                                                        mics, frames),
                                  save, Progress())
            if capture.usb_lost() and can_resend(capture):
                print("\nAsking again for %d frames that USB lost..." % capture.usb_lost(),
                      end="", file=sys.stderr)
                recover(link, capture, save)
        print(file=sys.stderr)
    finally:
        link.close()
    if capture.header is None:
        os.remove(path)
        raise ProtocolError("%s: %s" % (capturer_name(info),
                                        capture.end.get("error", "capture failed")))
    report(capture, path)
    if args.wav and capture.runs:
        export(capture, prefix, False)


def report(capture, path):
    for line in summary_lines(capture):
        print(line)
    if capture.runs:
        for line in channel_lines(capture):
            print(line)
    else:
        print("No frames delivered.")
    print("Capture: %s (%.1f MB)" % (path, os.path.getsize(path) / 1e6))


def export(capture, prefix, per_mic, start=None, seconds=None):
    """Write frames from `start` seconds after START for `seconds`, clipped to
    the capture's span; missing frames are silence."""
    first, stop = capture.span()
    rate = capture.rate_hz
    a = first if start is None else int(round(start * rate))
    b = stop if seconds is None else a + int(round(seconds * rate))
    a, b = max(a, first), min(b, stop)
    if a >= b:
        raise ValueError("no frames in that window")
    if per_mic:
        write_wavs(capture, [("%s_mic%02d.wav" % (prefix, mic), [position])
                             for position, mic in enumerate(capture.channels)], a, b)
        print("Wrote %d WAV files %s_micNN.wav" % (len(capture.channels), prefix))
    else:
        write_wav(capture, prefix + ".wav", a, b)
        print("Wrote %s.wav: %d channels (mics %s)" % (prefix, len(capture.channels),
                                                       mic_ranges(capture.channels)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", help="the K230's serial port (default: the only one found)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="read the FPGA's identity and settings")
    for name, text in (("stream", "record selected mics continuously over USB"),
                       ("snapshot", "record into capturer RAM at full rate, then upload")):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--mics", default="0-7", help="e.g. 0-7, 0,2,5 or all (default 0-7)")
        sub.add_argument("--rate", default="48", help="kHz: 8, 16, 24, 32 or 48 (default 48)")
        sub.add_argument("--format", help="16, 24, 32 or a format code (0x02, 0x04, 0x05) "
                                          "(default 16 for stream, 24 for snapshot)")
        length = sub.add_mutually_exclusive_group()
        length.add_argument("--seconds", type=float, help="capture length")
        length.add_argument("--frames", type=int, help="capture length in frames; 0 = no limit")
        sub.add_argument("-o", "--output", help="output path without extension")
        sub.add_argument("--wav", action="store_true", help="also write a multichannel WAV")
    sub = commands.add_parser("export", help="write WAV from a .pdmcap file")
    sub.add_argument("capture")
    sub.add_argument("--per-mic", action="store_true", help="one mono WAV per mic")
    sub.add_argument("--start", type=float, help="seconds since START")
    sub.add_argument("--seconds", type=float, help="window length")
    sub.add_argument("-o", "--output", help="output path without extension")
    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            link = open_port(args.port)
            try:
                print(json.dumps(read_info(link), indent=2))
            finally:
                link.close()
        elif args.command == "export":
            capture = Capture.load(args.capture)
            export(capture, args.output or os.path.splitext(args.capture)[0], args.per_mic,
                   args.start, args.seconds)
        else:
            record(args, args.command)
    except (ValueError, ProtocolError) as error:
        raise SystemExit("Error: %s" % error)


if __name__ == "__main__":
    main()
