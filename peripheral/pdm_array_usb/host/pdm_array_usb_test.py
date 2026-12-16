#!/usr/bin/env python3
"""Host-side test for pdm_array_usb.elf, the K230 PDM array capture server.

Run it on the computer the K230's USB device port is plugged into, after
starting the server on the K230:

    /sdcard/app/examples/peripheral/pdm_array_usb.elf &

    pip install -r requirements.txt
    python pdm_array_usb_test.py                    # find the K230, run every test
    python pdm_array_usb_test.py --port COM148 --seconds 10
    python pdm_array_usb_test.py --only stream snapshot
    python pdm_array_usb_test.py --only snapshot --snapshots 10
    python pdm_array_usb_test.py --inject-loss      # exercise the recovery
    python pdm_array_usb_test.py --only gain        # per-mic gain, exact values

It talks to the server through the protocol client of pdm_capture.py beside
it, as the capture tools do, so the server and that client are tested
together. Each capture is checked for packet framing, for every frame index
arriving, and for the server's loss counters, and reports what the USB link
carried. Packets that arrive damaged or not at all are asked for again with
'resend' (during a stream, at once; after any capture, from what the server
kept), and the test reports how many were. --inject-loss drops 1536 bytes
once in each capture, as Windows' usbser.sys does. The gain test checks the
FPGA's per-mic gain sample for sample on the slots of unwired lanes, which
read a constant -8,000,000. The exit status is 0 only if every test passes.
"""

import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pdm_capture as pc  # noqa: E402

PROTOCOL = 5
RATES_HZ = pc.RATES_HZ
INJECTED_LOSS = 1536  # What usbser.sys loses at a time (or twice that).
UNITY = pc.GAIN_UNITY  # Q4.12 gain of 0 dB.
UNWIRED = -pc.DC_FULL_SCALE[0x04]
IDLE_TIMEOUT = 10.0   # Seconds without a byte before a reply has failed.


def gained(sample, gain, pcm_format, wide):
    """Q4.12 gain at FIFO precision, followed by output rounding and saturation."""
    width = 32 if wide else 24
    bits = pc.FORMAT_BITS[pcm_format]
    value = ((sample << (width - 24)) * gain + 2048) >> 12
    if bits < width:
        value = (value + (1 << (width - bits - 1))) >> (width - bits)
    bound = 1 << (min(width, bits) - 1)
    return max(-bound, min(bound - 1, value)) << max(0, bits - width)


class TestFailure(Exception):
    pass


def check(condition, message):
    if not condition:
        raise TestFailure(message)


class LossyLink:
    """The server's serial port, opened as the capture tools open it. With
    inject_loss, arm_loss() makes read() drop INJECTED_LOSS bytes once."""

    def __init__(self, port, inject_loss=False):
        self.serial = pc.open_port(port)
        self.inject_loss = inject_loss
        self.random = random.Random()
        self.loss_at = self.loss_left = self.counted = 0
        self.injected = None   # Where the last armed loss fell.

    def arm_loss(self, size):
        """Drop INJECTED_LOSS bytes at a random offset in the middle 80% of
        the next `size` bytes received, as usbser.sys would."""
        self.injected = None
        self.loss_left = 0
        if self.inject_loss and size:
            self.loss_at = self.random.randrange(size // 10, max(size // 10 + 1, size * 9 // 10))
            self.loss_left = INJECTED_LOSS
            self.counted = 0

    def read(self, size):
        chunk = self.serial.read(size)
        if chunk and self.loss_left:
            start, self.counted = self.counted, self.counted + len(chunk)
            if self.loss_at < self.counted:
                if self.injected is None:
                    self.injected = self.loss_at
                lo = max(0, self.loss_at - start)
                hi = min(len(chunk), lo + self.loss_left)
                self.loss_left -= hi - lo
                self.loss_at = self.counted  # Any rest from the next chunk on.
                chunk = chunk[:lo] + chunk[hi:]
        return chunk

    def write(self, data):
        self.serial.write(data)

    def reset_input_buffer(self):
        self.serial.reset_input_buffer()

    def close(self):
        self.serial.close()


class Reply:
    """One command's reply, read by pdm_capture's client: `capture` (its
    header, end, runs, damaged packets and resend answers) and every 'S'
    status in order. A stream asks for lost frames while it runs.
    Pass `capture` to add a 'resend' reply to the capture it completes."""

    def __init__(self, link, command, stop_after=None, capture=None, controls=()):
        self.statuses = []
        headers = []
        started = time.monotonic()

        def seen(capture, kind):
            if kind == "H":
                headers.append(capture.header)
                check(len(headers) == 1, "a second 'H' packet")
            elif kind in "SR":
                check(capture.header is not None, "'%s' before 'H'" % kind)
                if kind == "S":
                    self.statuses.append(capture.status)

        def next_request():
            nonlocal sent
            if sent == len(controls) or len(capture.gain_events) != sent:
                return None
            earliest = capture.gain_events[-1].get("apply_frame", 0) + 512 if sent else 1024
            if capture.held() >= earliest:
                sent += 1
                return (sent, *controls[sent - 1])

        sent = 0
        if controls:
            capture = pc.Capture()
        stop = None if stop_after is None else lambda: time.monotonic() - started > stop_after
        try:
            self.capture = pc.run_command(link, command, on_packet=seen, should_stop=stop,
                                          idle_timeout=IDLE_TIMEOUT, capture=capture,
                                          gain_request=next_request if controls else None)
        except pc.ProtocolError as error:
            raise TestFailure("'%s': %s" % (command, error)) from None
        self.header, self.end = self.capture.header, self.capture.end or {}
        self.injected = None
        self.live_resent = self.rounds = self.resent = 0


def covered(runs):
    """Frames the (first, count, ...) runs hold, each index once."""
    total, at = 0, 0
    for run in sorted(runs):
        first, count = run[0], run[1]
        start = max(first, at)
        total += max(0, first + count - start)
        at = max(at, first + count)
    return total


def frame(capture, index):
    """The samples of one frame as first delivered; None if none arrived."""
    row = capture.row_bytes
    for first, count, samples in capture.runs:
        if first <= index < first + count:
            return samples[(index - first) * row:(index - first + 1) * row]
    return None


def damaged_note(capture):
    return "; %d damaged 'D' packets" % len(capture.damaged) if capture.damaged else ""


def mbps(value):
    return "%.2f MB/s" % (value / 1e6)


class Tests:
    def __init__(self, port, inject_loss, seconds, watermark=None):
        self.port = port
        self.link = LossyLink(port, inject_loss)
        self.seconds = seconds
        self.watermark = watermark  # None: leave watermark= out, the driver's default
        self.info = None
        self.results = []

    def run(self, label, function):
        try:
            detail = function()
            self.results.append((label, "PASS", detail))
        except TestFailure as error:
            self.results.append((label, "FAIL", str(error)))
            self.link.arm_loss(0)
            pc.resync(self.link)  # A failed capture may still be sending.
        print("%-4s  %-38s %s" % (self.results[-1][1], label, self.results[-1][2]), flush=True)

    def test_info(self):
        reply = Reply(self.link, "info")
        h = reply.header
        check(h is not None, "no 'H': %s" % reply.end.get("error"))
        check(reply.end.get("stop") == "info", "stop %r" % reply.end.get("stop"))
        for key, value in (("capturer", "K230"), ("protocol", PROTOCOL), ("mode", "info")):
            check(h.get(key) == value, "%s is %r, not %r" % (key, h.get(key), value))
        check(h.get("mics") in (16, 32), "mics %r" % h.get("mics"))
        check(h.get("device") == 0xd1 and h.get("map_version") == 4, "not a V4 array")
        check(h.get("format_mask", 0) & 7 == 7, "suite requires S16, S24 and S32")
        check(h.get("depth", 0) > 0 and h.get("ram_bytes", 0) > 0 and h.get("link_bytes_per_s", 0) > 0,
              "depth, ram_bytes and link_bytes_per_s must be positive")
        check(set(RATES_HZ) <= set(h.get("rates", [])), "rates %r" % h.get("rates"))
        self.info = h
        text = "%d mics, FIFO %d frames, %d MB RAM, link %s" % (
            h["mics"], h["depth"], h["ram_bytes"] >> 20, mbps(h["link_bytes_per_s"]))
        if "sck_hz" in h:
            text += "; SCK %g MHz" % (h["sck_hz"] / 1e6)
        return text + "; build %s git %s flags 0x%x pages 0x%04x formats 0x%04x link 0x%04x" % (
            h["fpga_build"], h.get("fpga_git", "00000000"), h.get("build_flags", 0),
            h.get("page_mask", 0), h["format_mask"], h["link_config"])

    def test_errors(self):
        for command, words in (("capture format=0x0c", "format"), ("capture mask=0", "mask"),
                               ("capture sck=20", "SCK"), ("capture watermark=%d" % (self.info["depth"] + 1), "depth"),
                               ("capture gain=65536", "gain"),
                               ("capture gain=" + ",".join(["4096"] * (self.info["mics"] + 1)), "gain"),
                               ("raw", "raw"), ("resend first=0", "frames"), ("bogus", "unknown")):
            reply = Reply(self.link, command)
            check(reply.header is None, "'%s' started a capture" % command)
            check(reply.end.get("stop") == "error" and words.lower() in reply.end.get("error", "").lower(),
                  "'%s' gave %s" % (command, reply.end))
        return "9 bad commands refused"

    def capture(self, ram, rate, pcm_format, mask, frames, stop_after=None, gain=None, controls=(), limit=0):
        """mask None leaves mask= out: the server then takes every mic.
        gain, a list of Q4.12 values, is sent as gain=."""
        command = "capture mode=%s rate=%d format=0x%02x frames=%d cal=off" % (
            "ram" if ram else "stream", rate, pcm_format, frames)
        if mask is not None:
            command += " mask=0x%x" % mask
        if limit:
            command += " limit=%d" % limit
        if gain is not None:
            command += " gain=" + ",".join(str(g) for g in gain)
        if self.watermark is not None:
            command += " watermark=%d" % self.watermark
        mics = bin((1 << self.info["mics"]) - 1 if mask is None else mask).count("1")
        seconds = frames / RATES_HZ[rate] if frames else stop_after
        self.link.arm_loss(int(seconds * RATES_HZ[rate] * mics * pc.SAMPLE_BYTES[pcm_format]))
        try:
            reply = Reply(self.link, command, stop_after, controls=controls)
            reply.injected = self.link.injected
        finally:
            self.link.arm_loss(0)  # Spare the resend replies.
        h, e, capture = reply.header, reply.end, reply.capture
        check(h is not None, "no 'H': %s" % e.get("error"))
        for key, value in (("mode", "ram" if ram else "stream"), ("rate", rate), ("format", pcm_format),
                           ("mask", (1 << self.info["mics"]) - 1 if mask is None else mask),
                           ("sample_bytes", pc.SAMPLE_BYTES[pcm_format]), ("protocol", PROTOCOL)):
            check(h.get(key) == value, "header %s is %r, not %r" % (key, h.get(key), value))
        check(ram or h.get("history_frames", 0) > 0, "no history ring for resend")
        if self.watermark:
            check(h.get("watermark") == self.watermark, "header watermark %r, not %d" % (
                h.get("watermark"), self.watermark))
        check(e.get("stop") != "error", "server error: %s" % e.get("error"))
        # The server's counters say where frames went, so they come first.
        counters = ("dropped", "crc_errors", "order_errors", "fpga_dropped", "buffer_dropped", "hw_drops")
        lost = ", ".join("%s %r" % (key, e.get(key)) for key in counters if e.get(key) != 0)
        check(not lost, "server counted %s (FIFO peak %r)" % (lost, e.get("max_level")))
        # Answers to the lines asked while the stream ran: 'R', or 'E' with
        # stop "resent" for a line that reached the server as it ended.
        reply.live_resent = covered([(a["first"], a["frames"]) for a in capture.resent
                                     if a.get("stop", "resent") == "resent"])
        self.recover(reply)
        missing = capture.missing(0, e.get("next", 0))
        check(not missing, "%d ranges still missing after %d resend rounds, first %d frames at %d%s" % (
            len(missing), reply.rounds, missing[0][1] - missing[0][0], missing[0][0],
            damaged_note(capture)) if missing else "")
        reply.frames = covered(capture.runs)
        check(e.get("frames") == reply.frames, "server sent %r frames, %d arrived" % (e.get("frames"), reply.frames))
        check(e.get("max_level", 0) < self.info["depth"], "FIFO reached %r of %d" % (e.get("max_level"),
                                                                                  self.info["depth"]))
        for key in ("device", "map_version", "format_mask", "fpga_build", "fpga_git",
                    "build_flags", "page_mask", "sck_hz", "link_config"):
            check(h.get(key) == self.info[key], "changed %s" % key)
        if pcm_format == 0x05 and not h["format_mask"] & 0x100:
            for first, count, samples in capture.runs:
                check(not any(samples[::4]), "32-bit samples in frames %d..%d have a nonzero low byte"
                      % (first, first + count - 1))
        return reply

    def recover(self, reply, rounds=3):
        """Ask again for the frames of 'D' packets that arrived damaged or not
        at all; the server keeps them until the next capture."""
        capture = reply.capture
        stop = reply.end.get("next", 0)
        while reply.rounds < rounds:
            missing = capture.missing(0, stop)
            if not missing:
                break
            reply.rounds += 1
            for a, b in missing:
                runs = len(capture.runs)
                Reply(self.link, "resend first=%d frames=%d" % (a, b - a), capture=capture)
                answer = capture.resent[-1]
                check(answer.get("stop") == "resent", "'resend first=%d frames=%d' gave %s"
                      % (a, b - a, answer))
                check(answer.get("frames") == b - a, "asked for %d frames at %d, the server sent %r"
                      % (b - a, a, answer.get("frames")))
                reply.resent += covered(capture.runs[runs:])

    def recovered(self, reply):
        """What resend did for a capture, for the result line."""
        capture = reply.capture
        text = ""
        if capture.damaged or reply.resent or reply.live_resent:
            text = "; %d damaged 'D' packet%s, %d frames resent" % (
                len(capture.damaged), "" if len(capture.damaged) == 1 else "s",
                reply.live_resent + reply.resent)
            parts = []
            if reply.live_resent:
                parts.append("%d while streaming" % reply.live_resent)
                # How far behind the newest frame sent each request came:
                # the stream's history ring must hold at least that much.
                lags = [a["newest"] - a["first"] for a in capture.resent if "newest" in a]
                if lags:
                    parts.append("asked %.0f ms behind, history holds %.0f ms" % (
                        1e3 * max(lags) / RATES_HZ[reply.header["rate"]],
                        1e3 * reply.header.get("history_frames", 0) / RATES_HZ[reply.header["rate"]]))
            if reply.rounds:
                parts.append("%d after in %d round%s" % (reply.resent, reply.rounds,
                                                          "" if reply.rounds == 1 else "s"))
            if parts:
                text += " (%s)" % ", ".join(parts)
        if reply.injected is not None:
            text += "; injected %d-byte loss at byte %d" % (INJECTED_LOSS, reply.injected)
        return text

    def test_stream(self, rate, pcm_format, mask):
        frames = int(self.seconds * RATES_HZ[rate])
        reply = self.capture(False, rate, pcm_format, mask, frames)
        e = reply.end
        check(e["stop"] == "done", "stop %r" % e["stop"])
        check(reply.frames == frames, "%d of %d frames" % (reply.frames, frames))
        # A lost piece of the link can take an 'S' packet with it.
        check(len(reply.statuses) + (1 if reply.capture.damaged else 0) >= int(self.seconds * 2) - 1,
              "%d 'S' packets in %.1f s" % (len(reply.statuses), self.seconds))
        counts = [s["frames"] for s in reply.statuses]
        check(counts == sorted(counts), "'S' frame counts went down")
        return "%d frames, %s, USB writing %d%%, FIFO peak %d%s%s" % (
            reply.frames, mbps(e["tx_bytes_per_s"]), round(100 * e["usb_busy"]), e["max_level"],
            self.of_watermark(reply), self.recovered(reply))

    def test_snapshot(self, rate, pcm_format, mask):
        frames = int(self.seconds * RATES_HZ[rate])
        reply = self.capture(True, rate, pcm_format, mask, frames)
        e = reply.end
        check(e["stop"] in ("done", "full"), "stop %r" % e["stop"])
        if e["stop"] == "done":
            check(reply.frames == frames, "%d of %d frames" % (reply.frames, frames))
        check(e.get("upload_us", 0) > 0 and e.get("upload_bytes", 0) > 0, "no upload totals in 'E'")
        used = [s["ram_used"] for s in reply.statuses]
        check(used and used == sorted(used), "'S' ram_used missing or went down")
        return "%d frames, %.1f MB uploaded at %s, FIFO peak %d%s%s" % (
            reply.frames, e["upload_bytes"] / 1e6, mbps(e["tx_bytes_per_s"]), e["max_level"],
            self.of_watermark(reply), self.recovered(reply))

    @staticmethod
    def of_watermark(reply):
        """The FIFO peak above the watermark is the frames that arrived between
        FIFO_IRQ and the driver's first burst: its worst drain latency."""
        watermark = reply.header.get("watermark")
        if not watermark:
            return ""
        late = max(reply.end["max_level"] - watermark, 0)
        return " of watermark %d, so drained up to %d frames (%.2f ms) late" % (
            watermark, late, 1e3 * late / RATES_HZ[reply.header["rate"]])

    def test_default_mask(self):
        reply = self.capture(False, 0, 0x02, None, 800)
        check(reply.end["stop"] == "done" and reply.frames == 800, "stop %r after %d frames"
              % (reply.end["stop"], reply.frames))
        # The stream's frames stay in its history ring until the next capture.
        again = pc.Capture()
        again.header = reply.header
        again = Reply(self.link, "resend first=0 frames=1", capture=again)
        check(again.end.get("stop") == "resent" and again.end.get("frames") == 1,
              "resend after a stream capture gave %s" % again.end)
        check(frame(again.capture, 0) == frame(reply.capture, 0),
              "frame 0 resent from the history differs from the one streamed")
        return "no mask= took mask 0x%x; resend returned frame 0 from the stream's history%s" % (
            reply.header["mask"], self.recovered(reply))

    def samples(self, reply):
        """{mic: [samples]} of a capture."""
        h = reply.header
        mics = [m for m in range(h["mics"]) if h["mask"] >> m & 1]
        width = h["sample_bytes"]
        out = {m: [] for m in mics}
        for index in range(reply.frames):
            row = frame(reply.capture, index)
            check(row is not None, "frame %d missing" % index)
            for k, mic in enumerate(mics):
                out[mic].append(int.from_bytes(row[k * width:(k + 1) * width], "little", signed=True))
        return out

    def test_gain(self):
        """Per-mic gain, checked value for value on the unwired slots, which
        read UNWIRED at 0 dB."""
        mics = self.info["mics"]
        frames = 2400  # 50 ms at 48 kHz
        reference = self.samples(self.capture(True, 4, 0x04, None, frames))
        unwired = [m for m, values in reference.items() if set(values) == {UNWIRED}]
        # Gains to try on the unwired slots, in turn: half, mute, clipping
        # above and at full gain, quarter, the smallest step either side of
        # 0 dB, and 1 LSB. Wired mics stay at 0 dB.
        trial = (0x0800, 0x0000, 0x2000, 0xffff, 0x0400, 0x1001, 0x0fff, 0x0001)
        gains = [UNITY] * mics
        for k, mic in enumerate(unwired):
            gains[mic] = trial[k % len(trial)]
        checked = 0
        for pcm_format, gain in ((0x04, gains), (0x02, gains), (0x05, [0x1001])):
            reply = self.capture(True, 4, pcm_format, None, frames, gain=gain)
            every = gain * mics if len(gain) == 1 else gain
            check(reply.header.get("gain") == every, "'H' gain %s, sent %s" % (reply.header.get("gain"), every))
            got = self.samples(reply)
            for mic in unwired:
                want = gained(UNWIRED, every[mic], pcm_format, self.info["format_mask"] & 0x100)
                wrong = [v for v in got[mic] if v != want]
                check(not wrong, "format 0x%02x mic %d at gain 0x%04x read %d, expected %d (%d of %d samples)"
                      % (pcm_format, mic, every[mic], wrong[0] if wrong else 0, want, len(wrong), frames))
                checked += len(got[mic])
        # Gains last for one capture: the next opens at 0 dB.
        after = self.samples(self.capture(True, 4, 0x04, None, frames))
        check(all(set(after[m]) == {UNWIRED} for m in unwired), "gains carried over into the next capture")
        if not unwired:
            return "'H' gain matched; no unwired slot to check values on"
        return "%d unwired slots at %d gains: %d samples exact in 24-, 16- and 32-bit, then back to 0 dB" % (
            len(unwired), min(len(unwired), len(trial)) + 1, checked)

    def test_controls(self):
        """Use a pulled-down input as a constant source on the production FPGA."""
        mask = self.info.get("disconnected", 0)
        check(mask and self.info["format_mask"] & 0x100, "requires an unwired input and native S32")
        mask &= -mask
        half = [UNITY // 2] * self.info["mics"]
        full = -pc.DC_FULL_SCALE[0x05]

        def run(rate, level, controls):
            frames = 8192 * len(controls)
            reply = self.capture(False, rate, 0x05, mask, frames, controls=controls, limit=level)
            events = reply.capture.gain_events
            check(reply.frames == frames and reply.end.get("stop") == "done", "incomplete controls stream")
            check(reply.header.get("limit") == level, "limiter level not acknowledged")
            check(0 < reply.end.get("epoch_ticks", 0) < 1 << 48, "invalid PCM epoch")
            check(len(events) == len(controls), "missing control reply: %r" % events)
            edge = []
            for i, (event, request) in enumerate(zip(events, controls), 1):
                check(event.get("id") == i and event.get("mute" if len(request) == 1 else "gain") == request[0]
                      and event.get("ramp") == (256 if len(request) == 1 else request[1]),
                      "incorrect control readback: %r" % event)
                start = event.get("apply_frame", -1)
                check((edge[-1] + 256 if edge else 0) < start < reply.frames - 256,
                      "invalid APPLY frame: %r" % event)
                edge.append(start)
            samples = reply.capture.channel_values(0)
            check(max(map(abs, samples)) <= level << 16, "limiter ceiling exceeded")
            return samples, edge, reply.end["epoch_ticks"]

        samples, edges, epoch = run(4, 32767, [(mask,), (0,), (half, 64)])
        # An open pin can pick up transients between commands. Compare the
        # entire transition and both plateaus immediately around each edge.
        for start, old, new, length in zip(edges, (full, 0, full), (0, full, full // 2), (256, 256, 64)):
            for i in range(start - 16, start + length + 16):
                step = min(length, max(0, i - start + 1))
                expected = old + (new - old) * step // length
                check(samples[i] == expected, "control frame %d: %d != %d" % (i, samples[i], expected))

        # A stepped gain reduction releases the limiter from a known ratio.
        level = 20000
        initial = (level << 14) // pc.DC_FULL_SCALE[0x02]
        for rate, hz in enumerate(RATES_HZ):
            samples, (start,), _ = run(rate, level, [(half, 0)])
            step = 3_072_000 // hz
            recovery = (16384 - initial + step - 1) // step
            for i in range(start - 16, start + recovery + 16):
                ratio = min(16384, initial + max(0, i - start + 1) * step)
                expected = full * ratio // (16384 if i < start else 32768)
                check(samples[i] == expected, "%d Hz limiter frame %d: %d != %d" % (hz, i, samples[i], expected))
        return "epoch %d; mute/unmute/gain APPLY %s; exact limiter at 5 rates" % (epoch, edges)

    def test_stop(self):
        reply = self.capture(False, 4, 0x02, 0xff, 0, stop_after=1.5)
        check(reply.end["stop"] == "host", "stop %r" % reply.end["stop"])
        check(reply.frames > 48000, "only %d frames in 1.5 s" % reply.frames)
        return "stopped after %d frames%s" % (reply.frames, self.recovered(reply))

    def test_reopen(self):
        inject = self.link.inject_loss
        self.link.close()
        self.link = LossyLink(self.port, inject)
        return self.test_info()


TESTS = ("info", "errors", "mask", "stream", "snapshot", "gain", "controls", "stop", "reopen")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", help="the K230's USB serial port (default: the only one found)")
    parser.add_argument("--seconds", type=float, default=5.0, help="length of each capture (default 5)")
    parser.add_argument("--snapshots", type=int, default=1, help="number of snapshot tests (default 1)")
    parser.add_argument("--only", nargs="+", choices=TESTS, help="run only these tests")
    parser.add_argument("--watermark", type=int,
                        help="FIFO frames per drain, passed as watermark= (default: the driver's, half "
                             "the FIFO); the FIFO peak above it measures the drain latency")
    parser.add_argument("--inject-loss", action="store_true",
                        help="drop %d bytes once in each capture, at a random offset inside its data, "
                             "to exercise resend" % INJECTED_LOSS)
    args = parser.parse_args()
    try:
        port = args.port or pc.find_port()
    except pc.ProtocolError as error:
        raise SystemExit(str(error))
    wanted = set(args.only or TESTS)
    tests = Tests(port, args.inject_loss, args.seconds, args.watermark)
    print("K230 PDM array capture server on %s" % port)
    tests.run("info", tests.test_info)
    if tests.info is None:
        return 1
    all_mics = (1 << tests.info["mics"]) - 1
    if "errors" in wanted:
        tests.run("errors", tests.test_errors)
    if "mask" in wanted:
        tests.run("default mask", tests.test_default_mask)
    if "stream" in wanted:
        for rate, pcm_format, mask in ((4, 0x05, 1), (4, 0x05, all_mics), (4, 0x04, all_mics),
                                       (4, 0x02, all_mics), (1, 0x02, 0xff),
                                       (0, 0x04, 0x5a5a & all_mics)):
            label = "stream %d kHz %s mask 0x%x" % (RATES_HZ[rate] // 1000, pc.FORMAT_NAMES[pcm_format], mask)
            tests.run(label, lambda r=rate, f=pcm_format, m=mask: tests.test_stream(r, f, m))
    if "snapshot" in wanted:
        for n in range(args.snapshots):
            label = "snapshot 48 kHz 32-bit mask 0x%x%s" % (all_mics, " #%d" % (n + 1) if args.snapshots > 1 else "")
            tests.run(label, lambda: tests.test_snapshot(4, 0x05, all_mics))
    if "gain" in wanted:
        tests.run("gain", tests.test_gain)
    if "controls" in wanted and (args.only or (tests.info.get("disconnected") and
                                               tests.info["format_mask"] & 0x100)):
        tests.run("live S32 controls", tests.test_controls)
    if "stop" in wanted:
        tests.run("stop", tests.test_stop)
    if "reopen" in wanted:
        tests.run("reopen", tests.test_reopen)
    tests.link.close()
    failed = [r for r in tests.results if r[1] != "PASS"]
    print("%d of %d tests passed" % (len(tests.results) - len(failed), len(tests.results)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
