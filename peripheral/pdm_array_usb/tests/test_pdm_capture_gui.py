"""Tests for pdm_capture_gui.py, offscreen. Skipped without PyQt6 and numpy
(use the repo's .venv). A fake K230 answers the capture server's commands,
so recording runs end to end through the recorder thread."""

import atexit
import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

# pdm_capture.py and pdm_capture_gui.py live in the directory above this one.
TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

try:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import numpy as np
    from PyQt6.QtWidgets import QApplication
    import pdm_capture_gui as gui
except ImportError:  # pragma: no cover - system Python without the GUI packages.
    gui = None

import pdm_capture as pc

if gui is not None:
    # Settings the window keeps (the recordings folder) go to a scratch
    # folder, not the user's.
    from PyQt6.QtCore import QSettings
    SETTINGS = tempfile.mkdtemp()
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, SETTINGS)
    atexit.register(shutil.rmtree, SETTINGS, True)


def packet(kind, payload):
    return b"PD" + kind.encode() + struct.pack("<I", len(payload)) + payload


def sample_value(mic, index, pcm_format):
    span = 12000 if pcm_format == 0x02 else 3_000_000
    return (index * 37 + mic * 1000) % (2 * span) - span


def scaled(value, gain, pcm_format):
    """A sample after the FPGA's gain: (s * G + 2048) >> 12, then clipped to
    16 bits for format 0x02 and to 24 bits for the others."""
    bits = 16 if pcm_format == 0x02 else 24
    limit = 1 << bits - 1
    return min(max((value * gain + 2048) >> 12, -limit), limit - 1)


class FakeK230:
    """Speaks the K230 capture server's protocol (pdm_array_usb.elf, protocol
    2): link fields in 'H', 'S' status packets while capturing, and link
    totals in 'E'. Frames 2400-2459 are dropped, as an overrun would, and
    frame 3000 fails its CRC: the K230 drops it too and counts it. A
    capture's gain= token sets each mic's gain, checked as the server checks
    it, the samples carry it and 'H' reports it."""

    GAP = (2400, 2460)
    CRC = 3000
    LINK = {"capturer": "K230", "protocol": 2, "link": "usb-hs-cdc",
            "link_bytes_per_s": 12_000_000}
    MICS = 16

    def __init__(self, port=None):
        self.out = bytearray()
        self.line = b""
        self.job = None
        self.stopped = False
        self.commands = []

    def write(self, data):
        for byte in data:
            if self.job is not None:
                self.stopped = True
            elif byte == 10:
                self.command(self.line.decode())
                self.line = b""
            else:
                self.line += bytes([byte])

    def command(self, line):
        self.commands.append(line)
        if line == "info":
            self.out += packet("H", json.dumps(dict(
                self.LINK, mode="info", device=209, mics=self.MICS,
                depth=512, ram_bytes=64 << 20)).encode())
            self.out += packet("E", b'{"stop":"info"}')
        elif line.startswith("capture"):
            settings = dict(part.split("=") for part in line.split()[1:])
            gain, error = self.gains(settings.get("gain"))
            if error:
                self.out += packet("E", json.dumps({"stop": "error", "error": error}).encode())
                return
            fmt = int(settings["format"], 0)
            self.job = {"mode": settings["mode"], "rate": int(settings["rate"]), "format": fmt,
                        "mask": int(settings["mask"], 0), "frames": int(settings["frames"]),
                        "next": 0, "sent": 0, "gain": gain}
            header = dict(self.job, mics=self.MICS, depth=512, sample_bytes=pc.SAMPLE_BYTES[fmt],
                          ram_bytes=64 << 20 if settings["mode"] == "ram" else 0, **self.LINK)
            self.out += packet("H", json.dumps(header).encode())

    def gains(self, text):
        """Each mic's gain for a gain= token (None: 0 dB), or the server's
        error: values from 0 to 65535, decimal or 0x; one for every mic, or
        mics 0, 1, ... with 4096 after the list; no more than the FPGA has
        mics."""
        if text is None:
            return [4096] * self.MICS, None
        try:
            values = [int(value, 0) for value in text.split(",")]
        except ValueError:
            return None, "bad gain value"
        if any(not 0 <= value <= 0xFFFF for value in values):
            return None, "gain values are 0 to 65535"
        if len(values) > self.MICS:
            return None, "gain has %d values; the FPGA has %d mics" % (len(values), self.MICS)
        if len(values) == 1:
            return values * self.MICS, None
        return values + [4096] * (self.MICS - len(values)), None

    def sample(self, job, mic, index):
        """Mic `mic`'s sample of frame `index` as sent, its gain applied."""
        width = pc.SAMPLE_BYTES[job["format"]]
        value = scaled(sample_value(mic, index, job["format"]), job["gain"][mic], job["format"])
        return (value & (1 << 8 * width) - 1).to_bytes(width, "little")

    def read(self, size):
        if not self.out and self.job is not None:
            self.produce()
        if not self.out:
            time.sleep(0.001)
        chunk = bytes(self.out[:size])
        del self.out[:size]
        return chunk

    def produce(self):
        job = self.job
        limit = job["frames"] or 1 << 30
        if self.stopped or job["next"] >= limit:
            end = {"stop": "host" if self.stopped else "done", "frames": job["sent"],
                   "next": job["next"], "dropped": 61, "crc_errors": 1, "max_level": 40,
                   "overrun": 1, "tx_bytes": 1_234_567, "tx_bytes_per_s": 2_300_000,
                   "usb_busy": 0.31, "fpga_dropped": 60, "buffer_dropped": 0}
            self.out += packet("E", json.dumps(end).encode())
            self.job = None
            return
        mics = [m for m in range(16) if job["mask"] >> m & 1]
        first = job["next"]
        stop = min(first + 480, limit)
        job["next"] = stop
        rows = [i for i in range(first, stop)
                if not self.GAP[0] <= i < self.GAP[1] and i != self.CRC]
        runs = []  # Consecutive indices go in one data packet.
        for i in rows:
            if runs and runs[-1][1] == i:
                runs[-1][1] = i + 1
            else:
                runs.append([i, i + 1])
        for a, b in runs:
            body = b"".join(self.sample(job, m, i) for i in range(a, b) for m in mics)
            self.out += packet("D", struct.pack("<II", a, b - a) + body)
            job["sent"] += b - a
        self.out += packet("S", json.dumps({
            "elapsed_us": 1000 * job["next"] // 48, "frames": job["sent"],
            "next": job["next"], "dropped": 61, "crc_errors": 1, "max_level": 40,
            "fpga_dropped": 60, "buffer_dropped": 0, "tx_bytes": 0,
            "tx_bytes_per_s": 2_250_000, "frames_per_s": 48000, "usb_busy": 0.3,
            "ram_used": 0}).encode())

    def close(self):
        pass


class FakeK230Resend(FakeK230):
    """Protocol 3: the host's USB driver loses 1536 bytes inside the first
    'D' packet of a snapshot, and 'resend' sends the frames again, without
    the ones the capturer never had."""

    LINK = dict(FakeK230.LINK, protocol=3)

    def command(self, line):
        if not line.startswith("resend"):
            return super().command(line)
        fields = dict(part.split("=") for part in line.split()[1:])
        first, count = int(fields["first"]), int(fields["frames"])
        self.out += self.resent(first, count, "E", {"stop": "resent"})

    def resent(self, first, count, kind, fields):
        """'D' packets of the frames of [first, first + count) the capture
        holds, one per frame, then `kind` reporting them."""
        job = self.snapshot
        mics = [m for m in range(16) if job["mask"] >> m & 1]
        rows = [i for i in range(first, min(first + count, job["next"]))
                if not self.GAP[0] <= i < self.GAP[1] and i != self.CRC]
        data = b"".join(self.data_packet(job, mics, i, i + 1) for i in rows)
        return data + packet(kind, json.dumps(dict(fields, first=first, asked=count,
                                                   frames=len(rows))).encode())

    def data_packet(self, job, mics, a, b):
        body = b"".join(self.sample(job, m, i) for i in range(a, b) for m in mics)
        return packet("D", struct.pack("<II", a, b - a) + body)

    def produce(self):
        self.snapshot = self.job
        first_packet = self.job["sent"] == 0
        before = len(self.out)
        super().produce()
        if first_packet and self.snapshot["mode"] == "ram":
            cut = before + 5000
            del self.out[cut:cut + 1536]


class FakeK230Stream(FakeK230Resend):
    """Protocol 4: the host's USB driver loses 1536 bytes four times in a
    stream: inside burst 1's data, across the end of burst 3's data and its
    'S' packet, across the header between the two data packets of burst 6
    (around the CRC-dropped frame 3000), and inside the last burst's data,
    whose 'E' follows at once so that its resend line arrives after the
    capture. A line that arrives during the capture is answered at once with
    'D' packets and 'R'. Bursts wait for the host's lines (HOLD) so the
    answers land mid-stream as they do at full rate."""

    LINK = dict(FakeK230.LINK, protocol=4)
    HOLD = {3: 1, 5: 2, 8: 5}  # Burst: resend lines the host must have sent first.

    def __init__(self, port=None):
        super().__init__(port)
        self.burst = 0
        self.lines = 0
        self.waits = 0

    def write(self, data):
        for byte in data:
            if self.job is not None and (self.line or byte == ord("r")):
                if byte != 10:
                    self.line += bytes([byte])
                    continue
                fields = dict(part.split("=") for part in self.line.decode().split()[1:])
                self.line = b""
                self.lines += 1
                self.out += self.resent(int(fields["first"]), int(fields["frames"]), "R", {})
            else:
                super().write(bytes([byte]))

    def read(self, size):
        if not self.out and self.job is not None and self.lines < self.HOLD.get(self.burst, 0) \
                and self.waits < 2000:
            self.waits += 1  # The host has not asked yet.
            time.sleep(0.001)
            return b""
        return super().read(size)

    def produce(self):
        self.snapshot = job = self.job
        before = len(self.out)
        FakeK230.produce(self)
        burst, self.burst = self.burst, self.burst + 1
        if self.job is None:
            return
        out = self.out
        if burst == 1:
            del out[before + 5000:before + 6536]
        elif burst == 3:
            del out[-1536:]
        elif burst == 6:
            boundary = before + 15 + 120 * 24  # Data packets (2880, 120) and (3001, 359).
            del out[boundary - 700:boundary + 836]
        elif job["next"] >= (job["frames"] or 1 << 30):
            del out[before + 3000:before + 4536]
            FakeK230.produce(self)  # 'E' at once.


@unittest.skipIf(gui is None, "needs PyQt6 and numpy (.venv)")
class TrackStoreTest(unittest.TestCase):
    def test_matches_decoder_in_every_width(self):
        for pcm_format in (0x02, 0x04, 0x05):
            capture = gui.make_demo_capture(0.5, 4, pcm_format, (0, 3, 9))
            store, _ = gui.store_from_capture(capture)
            first, stop = capture.frame_range()
            self.assertEqual((store.base, store.length), (first, stop - first))
            missing = [(a - first, b - first) for a, b in capture.missing(first, stop)]
            self.assertEqual(store.missing, missing)
            present = np.ones(store.length, bool)
            for a, b in missing:
                present[a:b] = False
            for track in range(3):
                expected = capture.channel_values(track)
                self.assertEqual(store.data[:store.length, track][present].tolist(), expected)

    def test_columns_match_brute_force(self):
        rng = np.random.default_rng(7)
        header = {"mask": 0b111, "rate": 4, "format": 0x04, "sample_bytes": 3}
        store = gui.TrackStore(header)
        values = rng.integers(-2 ** 23, 2 ** 23, (70001, 3)).astype(np.int32)
        at = 0
        for size in rng.integers(1, 900, 400):  # Uneven runs, as bursts arrive.
            chunk = values[at:at + size]
            if not len(chunk):
                break
            raw = (chunk.astype(np.int64) & 0xFFFFFF).astype("<u4").view(np.uint8)
            store.add_run(at, len(chunk), raw.reshape(len(chunk), 3, 4)[..., :3].tobytes())
            at += len(chunk)
        store.add_run(at, len(values) - at, (values[at:].astype(np.int64) & 0xFFFFFF)
                      .astype("<u4").view(np.uint8).reshape(-1, 3, 4)[..., :3].tobytes())
        data = values[:store.length]
        for t0, spp, width in ((0, 70001 / 1000, 1000), (123.4, 3.7, 640), (5000, 333.3, 150),
                               (69000, 1.0, 2000), (0, 16.0, 300)):
            mn, mx, mean, std = store.columns(t0, spp, width)
            block = max([lv.block for lv in store.levels if lv.block <= spp] or [1])
            edges = t0 + np.arange(len(mn) + 1) * spp
            edges[-1] = min(edges[-1], store.length)
            j = np.floor(edges / block).astype(int)
            j[-1] = int(np.ceil(edges[-1] / block))
            for i in range(len(mn)):
                a = j[i] * block
                b = max(j[i + 1] * block, a + 1) if i + 1 < len(mn) else j[-1] * block
                b = min(b, store.length)
                part = data[a:b]
                self.assertEqual(mn[i].tolist(), part.min(axis=0).tolist(), (t0, spp, i))
                self.assertEqual(mx[i].tolist(), part.max(axis=0).tolist(), (t0, spp, i))
                x = part.astype(np.float64)
                np.testing.assert_allclose(mean[i], x.mean(axis=0), rtol=1e-9, atol=1e-6,
                                           err_msg=str((t0, spp, i)))
                np.testing.assert_allclose(std[i], x.std(axis=0), rtol=1e-6, atol=1e-3,
                                           err_msg=str((t0, spp, i)))

    def test_last_column_of_a_partial_block(self):
        """17 equal samples at 16 per column: the second column holds one."""
        header = {"mask": 0b1, "rate": 4, "format": 0x04, "sample_bytes": 3}
        store = gui.TrackStore(header)
        store.add_run(0, 17, (1000).to_bytes(3, "little") * 17)
        mn, mx, mean, std = store.columns(0, 16.0, 2)
        self.assertEqual(mean[:, 0].tolist(), [1000.0, 1000.0])
        self.assertEqual(std[:, 0].tolist(), [0.0, 0.0])

    def test_resent_frames_fill_gaps_in_place(self):
        capture = gui.make_demo_capture(2.5, 4, 0x04, (0, 3, 9))
        runs = sorted(capture.runs)
        late = [runs[3], runs[40], runs[41], runs[-1]]  # USB lost them; resent later.
        live = gui.TrackStore(capture.header)
        for run in runs:
            if run not in late:
                live.add_run(*run)
        self.assertEqual(len(live.missing), 4)  # Two USB gaps, the demo's drop and CRC error.
        # Resent runs land behind the live store; one straddles its end.
        first, count, payload = late[-1]
        live.add_run(first - 5, 5 + count, runs[-2][2][-5 * 9:] + payload)
        for run in late[:3]:
            live.add_run(*run)
        whole = gui.TrackStore(capture.header)
        for run in runs:
            whole.add_run(*run)
        self.assertEqual((live.base, live.length, live.delivered, live.missing),
                         (whole.base, whole.length, whole.delivered, whole.missing))
        np.testing.assert_array_equal(live.data[:live.length], whole.data[:whole.length])
        np.testing.assert_array_equal(live.lo, whole.lo)
        np.testing.assert_array_equal(live.hi, whole.hi)
        for mine, theirs in zip(live.levels, whole.levels):
            used = -(-live.length // mine.block)
            for name in ("mn", "mx", "s1", "s2"):
                np.testing.assert_array_equal(getattr(mine, name)[:used],
                                              getattr(theirs, name)[:used], name)

    def test_stats_match_brute_force(self):
        capture = gui.make_demo_capture(0.4, 4, 0x02, (0, 3, 9))
        store, _ = gui.store_from_capture(capture)
        data = store.data[:store.length].astype(np.float64)
        for a, b in ((0, store.length), (5, 6), (17, 4000), (31, 33), (100, 116), (1000, 19111)):
            mn, mx, s1, s2, count = store.stats(a, b)
            part = data[a:b]
            self.assertEqual(count, b - a)
            self.assertEqual(mn.tolist(), part.min(axis=0).tolist())
            self.assertEqual(mx.tolist(), part.max(axis=0).tolist())
            np.testing.assert_allclose(s1, part.sum(axis=0))
            np.testing.assert_allclose(s2, (part * part).sum(axis=0))
        self.assertIsNone(store.stats(50, 50))

    def test_pyramid_matches_brute_force_as_it_grows(self):
        # 3 s grows the store past 16 ** 4 rows: ensure() adds a level and
        # builds it from the level under it.
        capture = gui.make_demo_capture(3.0, 4, 0x02, (0, 3, 9))
        store, _ = gui.store_from_capture(capture)
        self.assertEqual([level.block for level in store.levels], [16, 256, 4096, 65536])
        data = store.data[:store.length]
        wide = data.astype(np.float64)
        for level in store.levels:
            used = -(-store.length // level.block)
            starts = np.arange(0, store.length, level.block)
            np.testing.assert_array_equal(level.mn[:used], np.minimum.reduceat(data, starts, axis=0))
            np.testing.assert_array_equal(level.mx[:used], np.maximum.reduceat(data, starts, axis=0))
            np.testing.assert_allclose(level.s1[:used], np.add.reduceat(wide, starts, axis=0))
            np.testing.assert_allclose(level.s2[:used], np.add.reduceat(wide * wide, starts, axis=0))
        for a, b in ((0, store.length), (70000, 140001), (65535, 65537)):
            mn, mx, s1, s2, count = store.stats(a, b)
            self.assertEqual((mn.tolist(), mx.tolist(), count),
                             (data[a:b].min(axis=0).tolist(), data[a:b].max(axis=0).tolist(), b - a))
            np.testing.assert_allclose(s1, wide[a:b].sum(axis=0))
            np.testing.assert_allclose(s2, (wide[a:b] ** 2).sum(axis=0))


@unittest.skipIf(gui is None, "needs PyQt6 and numpy (.venv)")
class ViewTest(unittest.TestCase):
    """Choosing channels to play, zooming, the cursors and the Measure panel."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = gui.MainWindow(link_factory=FakeK230)
        self.window.resize(1200, 800)
        self.window.show_capture(gui.make_demo_capture(0.5), None)

    def test_choose_tracks_to_play(self):
        w, mods = self.window, gui.Qt.KeyboardModifier
        self.assertEqual(w.playing_tracks(), list(range(8)))
        self.assertIn("Plays all mics (0-7)", w.play_info.text())
        w.choose_track(2, mods.NoModifier)
        self.assertEqual(w.playing_tracks(), [2])
        w.choose_track(0, mods.ControlModifier)
        self.assertEqual(w.playing_tracks(), [0, 2])
        w.choose_track(5, mods.ShiftModifier)
        self.assertEqual(w.playing_tracks(), [0, 1, 2, 3, 4, 5])
        w.choose_track(3, mods.ControlModifier)
        self.assertEqual(w.playing_tracks(), [0, 1, 2, 4, 5])
        self.assertIn("mics 0-2,4-5", w.play_info.text())
        w.choose_track(6, mods.NoModifier)
        w.choose_track(6, mods.NoModifier)  # Clicking the only chosen track clears it.
        self.assertEqual(w.chosen, set())
        w.choose_all_tracks()
        w.view.selection = (10.0, 20.0)
        w.clear_selection()  # Esc clears the time selection first...
        self.assertEqual((w.view.selection, len(w.chosen)), (None, 8))
        w.clear_selection()  # ...then the chosen tracks.
        self.assertEqual(w.playing_tracks(), list(range(8)))

    def test_zoom(self):
        w = self.window
        fitted = w.view.spp
        w.zoom_in_act.trigger()
        w.zoom_in_act.trigger()
        self.assertAlmostEqual(w.view.spp, fitted / 4)
        w.zoom_out_act.trigger()
        self.assertAlmostEqual(w.view.spp, fitted / 2)
        w.fit_view_act.trigger()
        self.assertAlmostEqual(w.view.spp, fitted)
        keys = [k.toString() for k in w.zoom_in_act.shortcuts()]
        self.assertEqual(keys, ["Ctrl+1", "Ctrl+="])

    def test_right_drag_scrolls_the_tracks(self):
        from PyQt6.QtCore import QEvent, QPointF
        from PyQt6.QtGui import QMouseEvent
        w, canvas, Btn = self.window, self.window.canvas, gui.Qt.MouseButton
        w.resize(1200, 400)
        w.show()
        self.app.processEvents()  # The resize lays the channels out first.
        w.track_height(2.0)
        self.app.processEvents()
        bar = w.scroll.verticalScrollBar()
        self.assertGreater(bar.maximum(), 100)
        w.zoom(0.25, gui.PANEL_W + w.plot_width() / 2)  # Room to pan both ways.
        t0, spp, top = w.view.t0, w.view.spp, bar.value()
        self.assertEqual(canvas.contextMenuPolicy(), gui.Qt.ContextMenuPolicy.PreventContextMenu)

        def send(kind, x, y, button, buttons):
            event = QMouseEvent(kind, QPointF(x, y), QPointF(x, y + 500), button, buttons,
                                gui.Qt.KeyboardModifier.NoModifier)
            {QEvent.Type.MouseButtonPress: canvas.mousePressEvent,
             QEvent.Type.MouseMove: canvas.mouseMoveEvent,
             QEvent.Type.MouseButtonRelease: canvas.mouseReleaseEvent}[kind](event)

        x, y = gui.PANEL_W + 400, 150
        send(QEvent.Type.MouseButtonPress, x, y, Btn.RightButton, Btn.RightButton)
        send(QEvent.Type.MouseMove, x - 1, y - 60, Btn.NoButton, Btn.RightButton)
        self.assertEqual(w.view.t0, t0)  # Straight up: time stays.
        self.assertEqual(bar.value(), top + 60)  # The tracks follow the hand.
        send(QEvent.Type.MouseMove, x - 200, y - 40, Btn.NoButton, Btn.RightButton)
        self.assertAlmostEqual(w.view.t0, t0 + 200 * spp)
        self.assertEqual(bar.value(), top + 40)
        send(QEvent.Type.MouseButtonRelease, x - 200, y - 40, Btn.RightButton, Btn.NoButton)
        self.assertIsNone(canvas.pan)
        self.assertIsNone(w.view.selection)  # Not a left drag.

    def test_cursor_flags_on_the_ruler(self):
        w, ruler = self.window, self.window.ruler
        w.view.selection, w.view.cursor = (1000.0, 2000.0), 1000.0
        w.view_changed()
        # Drag flag B left past A: the span flips and A stays where it was.
        ruler.press(w.x_of(2000))
        ruler.move(w.x_of(400))
        ruler.release(w.x_of(400))
        a, b = w.view.selection
        self.assertAlmostEqual(a, 400, delta=w.view.spp)
        self.assertAlmostEqual(b, 1000, delta=w.view.spp)
        self.assertEqual(w.view.cursor, a)
        # A click away from the flags puts cursor A there and drops B.
        x = w.x_of(5000)
        ruler.press(x)
        ruler.release(x)
        self.assertIsNone(w.view.selection)
        self.assertAlmostEqual(w.view.cursor, 5000, delta=w.view.spp)
        # A drag away from the flags pans.
        w.zoom(0.25)
        t0, x = w.view.t0, w.x_of(5000) + 200
        ruler.press(x)
        ruler.move(x - 100)
        ruler.release(x - 100)
        self.assertAlmostEqual(w.view.t0, t0 + 100 * w.view.spp)

    def test_measure_panel(self):
        w = self.window
        store = w.store
        w.view.selection, w.view.cursor = (4800.0, 9600.0), 4800.0
        w.view_changed()
        self.assertEqual(w.cursor_fields["B − A"].text(), "100.000 ms")
        self.assertEqual(w.cursor_fields["1 / (B − A)"].text(), "10.000 Hz")
        self.assertEqual(w.cursor_fields["Frames"].text(), "4,800")
        part = store.data[4800:9600].astype(np.float64) / store.full_scale
        for track in (0, 5):
            peak = np.abs(part[:, track]).max()
            rms = part[:, track].std()
            self.assertEqual(w.level_table.item(track, 1).text(), "%.1f" % (20 * np.log10(peak)))
            self.assertEqual(w.level_table.item(track, 2).text(), "%.1f" % (20 * np.log10(rms)))
        self.assertEqual(w.capture_fields["Missing"].text(), "none")  # The demo's gap is later.

    def test_both_themes_paint(self):
        w = self.window
        for dark in (False, True):
            w.theme_act.setChecked(dark)
            w.theme_act.trigger()  # Toggles, then applies the new state.
            self.assertEqual(w.dark, not dark)
            self.assertFalse(w.grab().isNull())


@unittest.skipIf(gui is None, "needs PyQt6 and numpy (.venv)")
class WriterTest(unittest.TestCase):
    """Save As and WAV export run on a thread (Writer): writing a full
    capture onto \\\\wsl.localhost took Windows tens of seconds."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.scratch = tempfile.mkdtemp()
        self.window = gui.MainWindow(link_factory=FakeK230)
        self.window.resize(1200, 800)
        self.window.show_capture(gui.make_demo_capture(0.5), None)

    def tearDown(self):
        if self.window.writer is not None:
            self.window.writer.wait()
        shutil.rmtree(self.scratch, ignore_errors=True)

    def finish(self, timeout=20):
        deadline = time.monotonic() + timeout
        while self.window.writer is not None:
            self.app.processEvents()
            time.sleep(0.005)
            self.assertLess(time.monotonic(), deadline, "timed out")

    def read(self, path):
        with open(path, "rb") as f:
            return f.read()

    def test_export_matches_write_wav(self):
        w = self.window
        path = os.path.join(self.scratch, "all.wav")
        dialog = mock.Mock(**{"getSaveFileName.return_value": (path, "WAV (*.wav)"),
                              "getExistingDirectory.return_value": self.scratch})
        with mock.patch.object(gui, "QFileDialog", dialog):
            w.export(False)
            self.finish()
            self.assertEqual(w.state[0], "Idle")
            self.assertIn("8 channels", w.statusBar().currentMessage())
            expected = os.path.join(self.scratch, "expected.wav")
            pc.write_wav(w.capture, expected, *w.capture.span(), list(range(8)))
            self.assertEqual(self.read(path), self.read(expected))

            w.choose_track(2, gui.Qt.KeyboardModifier.NoModifier)
            w.choose_track(5, gui.Qt.KeyboardModifier.ControlModifier)
            w.export(True)
            self.assertEqual(w.state[0], "Exporting WAV · 0 of 2 files")
            self.finish()
            self.assertEqual(w.state[0], "Idle")
            for track in (2, 5):
                pc.write_wav(w.capture, expected, *w.capture.span(), [track])
                self.assertEqual(self.read(os.path.join(self.scratch, "demo_mic%02d.wav" % track)),
                                 self.read(expected))

    def test_window_runs_while_exporting(self):
        w = self.window
        release = threading.Event()
        dialog = mock.Mock(**{"getSaveFileName.return_value": (os.path.join(self.scratch, "a.wav"), "")})
        with mock.patch.object(gui, "QFileDialog", dialog), \
                mock.patch.object(gui.pc, "write_wavs", lambda *a, **k: release.wait(10)):
            started = time.monotonic()
            w.export(False)
            self.assertLess(time.monotonic() - started, 1.0)
            self.assertEqual(w.state[0], "Exporting WAV")
            for _ in range(20):
                self.app.processEvents()
                time.sleep(0.005)
            self.assertIsNotNone(w.writer)
            w.export(False)  # Refused while the first is writing.
            self.assertEqual(dialog.getSaveFileName.call_count, 1)
            self.assertIn("Still busy: exporting wav", w.statusBar().currentMessage())
            release.set()
            self.finish()
        self.assertEqual(w.state[0], "Idle")

    def test_export_error_is_shown(self):
        w = self.window

        def fail(*args, **kwargs):
            raise OSError("No space left on device")

        dialog = mock.Mock(**{"getSaveFileName.return_value": (os.path.join(self.scratch, "a.wav"), "")})
        with mock.patch.object(gui, "QFileDialog", dialog), \
                mock.patch.object(gui.pc, "write_wavs", fail), \
                mock.patch.object(gui.QMessageBox, "warning") as warning:
            w.export(False)
            self.finish()
        self.assertEqual(warning.call_args[0][1:], ("Exporting WAV", "No space left on device"))
        self.assertEqual(w.state[0], "Idle")

    def test_save_as_in_background(self):
        w = self.window
        source, target = os.path.join(self.scratch, "a.pdmcap"), os.path.join(self.scratch, "b.pdmcap")
        with open(source, "wb") as f:
            f.write(os.urandom(100000))
        w.path = source
        release = threading.Event()
        real_copy = shutil.copyfile

        def slow_copy(a, b):
            release.wait(10)
            return real_copy(a, b)

        dialog = mock.Mock(**{"getSaveFileName.return_value": (target, "")})
        with mock.patch.object(gui, "QFileDialog", dialog), \
                mock.patch.object(gui.shutil, "copyfile", slow_copy):
            w.save_as()
            self.assertEqual(w.state[0], "Saving capture")
            self.assertEqual(w.path, source)  # Until the copy is whole.
            w.export(False)  # Refused meanwhile.
            self.assertEqual(dialog.getSaveFileName.call_count, 1)
            release.set()
            self.finish()
        self.assertEqual(w.path, target)
        self.assertIn("b.pdmcap", w.windowTitle())
        self.assertEqual(w.state[0], "Idle")
        self.assertEqual(self.read(target), self.read(source))


@unittest.skipIf(gui is None, "needs PyQt6 and numpy (.venv)")
class RecordTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        # Fakes stand in for the capturer: ignore any attached to this machine.
        cls.list_capturers, pc.list_capturers = pc.list_capturers, lambda: []
        # Recordings go to build/capture under the current directory.
        cls.cwd, cls.scratch = os.getcwd(), tempfile.mkdtemp()
        os.chdir(cls.scratch)

    @classmethod
    def tearDownClass(cls):
        pc.list_capturers = cls.list_capturers
        os.chdir(cls.cwd)
        shutil.rmtree(cls.scratch, ignore_errors=True)

    def make_window(self, fake=FakeK230):
        window = gui.MainWindow(link_factory=fake)
        window.resize(1200, 800)
        window.mics_edit.setText("0-7")
        window.format_box.setCurrentIndex(1)  # 24-bit.
        return window

    def wait(self, window, until, timeout=20):
        deadline = time.monotonic() + timeout
        while not until():
            self.app.processEvents()
            time.sleep(0.005)
            self.assertLess(time.monotonic(), deadline, "timed out")
        # The capture file closes in the background (Recorder.run): let it
        # finish before a test deletes it, which Windows refuses meanwhile.
        if window.recorder is None and window.closing is not None:
            window.closing.join(timeout)

    def check_capture(self, window, frames, gains=(), tracks=(0, 5, 7)):
        """The store holds what the fake sent of mics 0-7, at `gains` (Q4.12
        of mics 0, 1, ...; 4096 after the list)."""
        store = window.store
        self.assertEqual(store.length, frames)
        self.assertEqual(store.missing, [FakeK230.GAP, (FakeK230.CRC, FakeK230.CRC + 1)])
        self.assertEqual(gui.error_count(window.capture), 1)
        rows = [0, 2399, 2460, 2999, 3001, frames - 1]
        for track in tracks:
            gain = gains[track] if track < len(gains) else 4096
            self.assertEqual(store.data[rows, track].tolist(),
                             [scaled(sample_value(track, i, 0x04), gain, 0x04) for i in rows])
        saved = pc.Capture.load(window.path)
        self.assertEqual(saved.runs, window.capture.runs)

    def test_record_fixed_length(self):
        window = self.make_window()
        window.duration_box.setCurrentIndex(window.duration_box.findData(0.1))  # 4800 frames.
        window.record()
        self.wait(window, lambda: window.recorder is None)
        try:
            self.assertEqual(window.capture.end["stop"], "done")
            self.check_capture(window, 4800)
            self.assertEqual(window.capture_fields["Missing"].text(), "⚠ 61 in 2 gaps")
            self.assertEqual(window.capture_fields["Errors"].text(), "⚠ 1")
            self.assertEqual(window.run_act.text(), "Start")
            window.grab()  # Paints without errors.
        finally:
            os.remove(window.path)

    def test_recordings_folder(self):
        # On Windows a folder on the host spares the WSL share's slow closes.
        folder = os.path.join(self.scratch, "host folder")
        os.makedirs(folder)
        window = self.make_window()
        self.assertEqual(window.save_folder(), os.path.abspath(gui.CAPTURE_DIR))
        dialog = mock.Mock(**{"getExistingDirectory.return_value": folder})
        try:
            with mock.patch.object(gui, "QFileDialog", dialog):
                window.choose_save_folder()
            self.assertEqual(self.make_window().save_folder(), folder)  # Kept.
            window.duration_box.setCurrentIndex(window.duration_box.findData(0.1))
            window.record()
            self.wait(window, lambda: window.recorder is None)
            self.assertEqual(os.path.dirname(window.path), folder)
            self.check_capture(window, 4800)
        finally:
            window.prefs.remove("save_folder")
        self.assertEqual(self.make_window().save_folder(), os.path.abspath(gui.CAPTURE_DIR))

    def test_stop_does_not_wait_for_the_file_to_close(self):
        # On Windows, closing a capture written on \\wsl.localhost took about
        # 85 ms per MB, after every byte was there: the window is idle again
        # without waiting for it, and the file reads complete meanwhile.
        closed = threading.Event()
        real_open = open

        class SlowClose:
            def __init__(self, f):
                self.f = f

            def __getattr__(self, name):
                return getattr(self.f, name)

            def close(self):
                time.sleep(2.0)
                self.f.close()
                closed.set()

        gui.open = lambda path, mode="r", *a, **k: SlowClose(real_open(path, mode, *a, **k))
        window = None
        try:
            window = self.make_window()
            window.duration_box.setCurrentIndex(window.duration_box.findData(0.1))
            window.record()
            deadline = time.monotonic() + 20
            while window.recorder is not None:
                self.app.processEvents()
                time.sleep(0.005)
                self.assertLess(time.monotonic(), deadline, "timed out")
            self.assertFalse(closed.is_set())
            self.assertEqual(window.state[0], "Idle")
            self.check_capture(window, 4800)
            window.closing.join(10)
            self.assertTrue(closed.is_set())
        finally:
            del gui.open
            if window is not None and window.path:
                if window.closing is not None:
                    window.closing.join()
                os.remove(window.path)

    def test_k230_reports_link(self):
        window = self.make_window()
        # The K230's defaults until it answers 'info'.
        self.assertEqual(window.capturer(), ("K230",) + pc.CAPTURERS["K230"])
        window.record()  # Until stopped.
        self.wait(window, lambda: window.state[0].startswith("Recording ·"))
        self.assertEqual(window.state[0], "Recording · USB 2.25 MB/s · writing 30%")
        window.stop()
        self.wait(window, lambda: window.recorder is None)
        try:
            self.check_capture(window, window.store.length)
            self.assertEqual(window.capture_fields["USB"].text(), "2.30 MB/s, writing 31%")
            self.assertEqual(window.capturer(), ("K230", 12_000_000, 64 << 20))
            self.assertIn("of 12000 KB/s", window.load_meter.text)
            window.mode_box.setCurrentIndex(1)
            self.assertEqual(window.load_meter.text, "58.254 s fits in RAM")
        finally:
            os.remove(window.path)

    def test_snapshot_resend_fills_usb_loss(self):
        window = self.make_window(FakeK230Resend)
        window.mode_box.setCurrentIndex(1)  # RAM snapshot.
        window.duration_box.setCurrentIndex(window.duration_box.findData(0.1))  # 4800 frames.
        window.record()
        self.wait(window, lambda: window.recorder is None)
        try:
            capture = window.capture
            self.assertEqual(capture.end["stop"], "done")
            self.assertEqual(capture.damaged, [(0, 480)])
            self.assertEqual(capture.resent[0]["frames"], 480)
            self.assertEqual(capture.usb_lost(), 0)
            # The first frames were resent last, and the store starts with them.
            self.assertEqual(window.store.base, 0)
            self.check_capture(window, 4800)
            self.assertEqual(pc.Capture.load(window.path).usb_lost(), 0)
        finally:
            os.remove(window.path)

    def test_stream_resend_fills_in_place(self):
        window = self.make_window(FakeK230Stream)
        window.duration_box.setCurrentIndex(window.duration_box.findData(0.1))  # 4800 frames.
        window.record()
        self.wait(window, lambda: window.store is not None)
        live_store = window.store
        self.wait(window, lambda: window.recorder is None)
        try:
            capture = window.capture
            self.assertEqual(capture.end["stop"], "done")
            self.assertEqual(capture.damaged, [(480, 480), (1440, 480), (2880, 120), (4320, 480)])
            # Answered by 'R' while streaming, the last after 'E'. The FPGA
            # dropped the gap at 2400, and the CRC check frame 3000: the K230
            # never had them.
            self.assertEqual([(r.get("stop"), r["first"], r["frames"]) for r in capture.resent],
                             [(None, 480, 480), (None, 1440, 480), (None, 2400, 0),
                              (None, 2880, 120), (None, 3000, 359), ("resent", 4320, 480)])
            self.assertEqual(capture.usb_lost(), 0)
            self.assertIs(window.store, live_store)  # Filled in place, not rebuilt.
            self.check_capture(window, 4800)
            saved = pc.Capture.load(window.path)
            self.assertEqual((saved.usb_lost(), saved.truncated), (0, None))
            self.assertIn("host USB lost data: 4 damaged 'D' packets; 1919 frames resent, "
                          "0 still lost", pc.summary_lines(saved))
        finally:
            os.remove(window.path)

    def test_all_means_every_mic_the_capturer_has(self):
        window = self.make_window()
        window.mics_edit.setText("all")
        self.assertEqual(len(window.settings()[3]), 32)  # Before any 'info'.
        window.duration_box.setCurrentIndex(window.duration_box.findData(0.1))
        window.record()
        self.wait(window, lambda: window.recorder is None)
        try:
            self.assertEqual(window.capture.header["mask"], 0xFFFF)  # The fake has 16.
            self.assertEqual(window.store.nch, 16)
            self.assertEqual(len(window.settings()[3]), 16)
        finally:
            os.remove(window.path)
        messages = []
        saved, gui.QMessageBox.warning = gui.QMessageBox.warning, \
            lambda *args: messages.append(args[2])
        try:
            window.mics_edit.setText("8-31")
            window.record()
            self.wait(window, lambda: window.recorder is None)
        finally:
            gui.QMessageBox.warning = saved
        self.assertEqual(messages, ["this FPGA image has 16 mics (0-15)"])

    def test_stop_while_recording(self):
        window = self.make_window()
        window.record()
        self.wait(window, lambda: window.store is not None and window.store.length >= 4800)
        self.assertTrue(window.view.follow)
        window.stop()
        self.wait(window, lambda: window.recorder is None)
        try:
            self.assertEqual(window.capture.end["stop"], "host")
            self.check_capture(window, window.store.length)
            self.assertFalse(window.view.follow)
        finally:
            os.remove(window.path)

    # ------------------------------------------------------------ gain

    def open_gains(self, window):
        window.gain_button.click()
        self.assertIsNotNone(window.gain_editor)
        return window.gain_editor

    def test_gain_dialog_sets_the_capture(self):
        window = self.make_window()
        window.duration_box.setCurrentIndex(window.duration_box.findData(0.1))  # 4800 frames.
        self.assertEqual(window.gain_button.text(), "0 dB")
        self.assertEqual(len(self.open_gains(window).boxes), 32)  # Before any 'info'.
        window.gain_editor.reject()
        self.assertIsNone(window.gain_editor)
        saved, gui.QMessageBox.information = gui.QMessageBox.information, lambda *args: None
        try:
            window.device_info()
        finally:
            gui.QMessageBox.information = saved
        dialog = self.open_gains(window)
        self.assertEqual(len(dialog.boxes), 16)  # The FPGA's mics.
        dialog.all_box.setValue(-6.02)
        dialog.set_all()
        self.assertEqual(dialog.gains(), [2048] * 16)
        dialog.reset()
        self.assertEqual(dialog.gains(), [4096] * 16)
        dialog.boxes[1].setValue(6.02)
        dialog.boxes[2].setValue(dialog.boxes[2].minimum())
        self.assertEqual(dialog.boxes[2].text(), "Mute")
        dialog.boxes[3].setValue(24.08)
        dialog.accept()
        gains = [4096, 8192, 0, 65535] + [4096] * 12
        self.assertEqual(window.gains, gains)
        self.assertEqual(window.gain_button.text(), "Per mic")
        self.assertIn("mic 1 +6.02 dB, mic 2 mute, mic 3 +24.08 dB", window.gain_button.toolTip())
        dialog = self.open_gains(window)  # Shows them, and keeps them as they were.
        self.assertEqual([box.text() for box in dialog.boxes[:4]],
                         ["0.00 dB", "6.02 dB", "Mute", "24.08 dB"])
        dialog.accept()
        self.assertEqual(window.gains, gains)
        window.record()
        recorder = window.recorder
        self.wait(window, lambda: window.recorder is None)
        try:
            self.assertEqual(recorder.command, "capture mode=stream rate=4 format=0x04 mask=0xff "
                                               "frames=4800 gain=4096,8192,0,65535")
            self.assertEqual(window.capture.header["gain"], gains)
            self.check_capture(window, 4800, gains, tracks=range(8))  # The fake applies them.
            self.assertEqual([window.store.gain_label(track) for track in range(5)],
                             ["", "+6.02 dB", "mute", "+24.08 dB", ""])
            window.grab()  # Paints them beside the channel names.
            saved = pc.Capture.load(window.path)
            self.assertEqual(saved.gains, gains)
            self.assertIn("gain: mic 1 +6.02 dB, mic 2 mute, mic 3 +24.08 dB; the other mics 0 dB",
                          pc.summary_lines(saved))
            window.open_path(window.path)  # A loaded capture shows them too.
            self.assertEqual(window.store.gain_label(3), "+24.08 dB")
            self.assertEqual(window.gains, gains)  # Still set for the next capture.
        finally:
            os.remove(window.path)

    def test_gain_is_fixed_while_recording(self):
        window = self.make_window()
        # Set before any 'info': mic 31 is past this FPGA's 16 mics, and the
        # list form keeps two values, since one would apply to every mic.
        window.set_gains([8192] + [4096] * 30 + [0])
        self.assertTrue(window.gain_button.isEnabled() and window.gain_act.isEnabled())
        window.record()
        try:
            self.assertFalse(window.gain_button.isEnabled())
            self.assertFalse(window.gain_act.isEnabled())
            self.assertIn("fixed while a capture runs", window.gain_button.toolTip())
            window.edit_gains()
            self.assertIsNone(window.gain_editor)
            self.wait(window, lambda: window.store is not None and window.store.length >= 4800)
        finally:
            window.stop()
            self.wait(window, lambda: window.recorder is None)
        try:
            self.assertTrue(window.gain_button.isEnabled() and window.gain_act.isEnabled())
            self.assertEqual(window.capture.header["gain"], [8192] + [4096] * 15)
            self.check_capture(window, window.store.length, [8192], tracks=(0, 1))
        finally:
            os.remove(window.path)

    def test_server_checks_the_gain_token(self):
        command = pc.capture_command(False, 4, 0x04, range(8), 480) + " gain=" + ",".join("0" * 17)
        capture = pc.run_command(FakeK230(), command)
        self.assertIsNone(capture.header)
        self.assertEqual(capture.end["error"], "gain has 17 values; the FPGA has 16 mics")

if __name__ == "__main__":
    unittest.main()
