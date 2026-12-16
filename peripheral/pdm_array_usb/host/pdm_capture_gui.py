#!/usr/bin/env python3
"""Recorder and viewer for the PDM array, laid out like a logic analyzer.

    pdm_capture_gui.py [CAPTURE.pdmcap | --demo]

Record through a CanMV K230 capturer running pdm_array_usb.elf (stream or
RAM snapshot), and watch the channels scroll in, or open a saved .pdmcap
capture. One channel per mic on a shared time axis, a Link row that marks
missing frames and counts the errors the capturer reports, and a Measure
panel with the A and B cursors and each mic's level. Gain sets each mic's
gain in dB before capture or live on supported FPGA images; a channel shows a
gain that is not 0 dB under its name.

Mouse: click places cursor A, drag selects from A to B, Shift-click moves
the nearer cursor, double-click selects everything. Drag a cursor's flag
on the ruler to move it; drag elsewhere on the ruler, or with the middle
button, to pan. The wheel zooms around the pointer; Shift-wheel or a
sideways swipe pans; the wheel over the channel names scrolls them. Click
a channel's name to choose what plays.
Keys: R start/stop, Space play/stop, Cmd/Ctrl-1 or = zoom in, -3 or -
zoom out, -F fit, -E zoom to A-B, Left/Right pan, Cmd/Ctrl-A select all,
Esc clear.

Needs PyQt6, pyqtgraph, numpy and pyserial, and pdm_capture.py beside it.
Monitor and Voice Enhance also use pdm_voice.py and SciPy;
see README.md beside it. Recordings go to build/capture under the current
directory, as the command line's do, or to the folder File > Recordings
Folder chose.
"""

import atexit
import json
import math
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import wave

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PyQt6")

import numpy as np
from PyQt6.QtCore import (QBuffer, QByteArray, QEvent, QIODevice, QPointF, QRectF, QSize, Qt,
                          QSettings, QThread, QTimer, pyqtSignal)
from PyQt6.QtGui import (QAction, QActionGroup, QColor, QFont, QIcon, QKeySequence, QPainter, QPalette, QPen,
                         QPixmap, QPolygonF)
from PyQt6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog,
                             QDialogButtonBox, QDockWidget, QDoubleSpinBox, QFileDialog, QSpinBox,
                             QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
                             QMenu, QMessageBox, QPushButton, QScrollArea, QScrollBar, QSizePolicy,
                             QTableWidget, QTableWidgetItem, QToolBar, QToolButton, QToolTip,
                             QVBoxLayout, QWidget)
from pyqtgraph.functions import arrayToQPath

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pdm_capture as pc  # noqa: E402
from pdm_spectrum_gui import SpectrumDock  # noqa: E402

CAPTURE_DIR = os.path.join("build", "capture")  # Under the current directory, unless set.
PANEL_W = 156      # Channel names.
RULER_H = 36
LINK_H = 40        # The Link row under the channels.
LEVEL_BLOCK = 16
FORMAT_SHORT = {0x02: "16-bit", 0x04: "24-bit", 0x05: "32-bit"}
DURATIONS = ((0, "Until stop"), (0.1, "0.1 s"), (0.5, "0.5 s"), (1, "1 s"), (2, "2 s"),
             (5, "5 s"), (10, "10 s"), (30, "30 s"), (60, "1 min"), (120, "2 min"),
             (300, "5 min"), (600, "10 min"))
GAIN_MIN_DB = -60.0   # The Gain dialog's lowest setting short of mute.
MAX_RECENT = 8
MOD_KEY = "Cmd" if sys.platform == "darwin" else "Ctrl"
FIR_NAMES = ("Flat", "Plain", "Voice 2.8 kHz", "Voice 6.5 kHz")
GAIN_PRESETS = (
    ("0 dB (Unity)", pc.GAIN_UNITY),
    ("+6 dB", pc.gain_from_db(6.0)),
    ("+12 dB", pc.gain_from_db(12.0)),
    ("+18 dB", pc.gain_from_db(18.0)),
    ("+24 dB (Max)", 65535),
    ("-6 dB", pc.gain_from_db(-6.0)),
    ("Mute All", 0),
)


def mod_shortcut(text):
    """Format a shortcut label using Cmd on macOS and Ctrl elsewhere."""
    return text.replace("Ctrl", MOD_KEY)


PLAYBACK_MODES = (
    ("raw", "Raw", "Fixed playback gain; 0 dB preserves the recorded AC level"),
    ("normalize", "Normalize", "Scale the selection to 90% peak, including background noise"),
    ("voice", "Voice Enhance", "80 Hz high-pass, adaptive expansion, linked AGC and peak limiting"),
    ("monitor", "Monitor", "80 Hz high-pass, fixed output gain and -1 dBFS stereo peak limiter"),
)

# Colors from the dataviz reference palette: chrome, the eight categorical
# hues in their validated order (mic N takes hue N mod 8, and its name tag
# says which mic it is), and status colors kept for gaps, errors and state.
DARK = dict(surface="#191919", alt="#1e1e1e", panel="#232323", chrome="#2b2b2b",
            field="#1f1f1f", text="#efefef", text2="#9c9c9c", grid="#2f2f2f",
            baseline="#474747", accent="#338ced", cursor="#e6e6e6", chosen="#17293d",
            good="#0aac23", warning="#fbb315", serious="#f18a59", critical="#dc3c3d",
            series=("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23",
                    "#9887ef", "#eb6263"))
LIGHT = dict(surface="#ffffff", alt="#f6f6f6", panel="#efefef", chrome="#e6e6e6",
             field="#ffffff", text="#191919", text2="#666666", grid="#e4e4e4",
             baseline="#c2c2c2", accent="#257de0", cursor="#303030", chosen="#dcebfb",
             good="#0aac23", warning="#fbb315", serious="#f18a59", critical="#dc3c3d",
             series=("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
                     "#6a4ce2", "#ec4647"))


def theme_colors(dark):
    scheme = DARK if dark else LIGHT
    colors = {name: QColor(value) for name, value in scheme.items() if name != "series"}
    colors["series"] = [QColor(value) for value in scheme["series"]]
    return colors


def ink_for(color):
    """Near-black or white, whichever reads better on `color`."""
    def linear(value):
        value /= 255
        return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4
    lum = 0.2126 * linear(color.red()) + 0.7152 * linear(color.green()) + 0.0722 * linear(color.blue())
    return QColor("#111111") if (lum + 0.05) / 0.0556 >= 1.05 / (lum + 0.05) else QColor("#ffffff")


def make_palette(c):
    palette = QPalette()
    role, group = QPalette.ColorRole, QPalette.ColorGroup
    for name, color in ((role.Window, "chrome"), (role.WindowText, "text"), (role.Base, "field"),
                        (role.AlternateBase, "alt"), (role.Text, "text"), (role.Button, "panel"),
                        (role.ButtonText, "text"), (role.Highlight, "accent"),
                        (role.ToolTipBase, "panel"), (role.ToolTipText, "text"),
                        (role.PlaceholderText, "text2"), (role.Mid, "baseline"),
                        (role.Dark, "surface"), (role.Light, "baseline"), (role.Midlight, "grid"),
                        (role.Link, "accent")):
        palette.setColor(name, c[color])
    palette.setColor(role.HighlightedText, QColor("#ffffff"))
    for name in (role.Text, role.ButtonText, role.WindowText):
        palette.setColor(group.Disabled, name, c["text2"])
    return palette


_QSS_ICON_DIR = None
_QSS_ICONS = {}


def qss_icon(kind, color):
    """Cached HiDPI PNG icon path (forward-slash URL) for QSS subcontrols."""
    global _QSS_ICON_DIR
    hex_color = color.name() if isinstance(color, QColor) else str(color)
    key = (kind, hex_color)
    if key in _QSS_ICONS and os.path.exists(_QSS_ICONS[key]):
        return _QSS_ICONS[key]
    if _QSS_ICON_DIR is None:
        _QSS_ICON_DIR = tempfile.mkdtemp(prefix="pdm_gui_icons_")
        atexit.register(shutil.rmtree, _QSS_ICON_DIR, True)
    path = os.path.join(_QSS_ICON_DIR, f"{kind}_{hex_color.lstrip('#')}.png")
    c = QColor(hex_color)
    pm = QPixmap(24, 24)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    if kind == "chevron":
        pen = QPen(c, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.drawPolyline(QPolygonF([QPointF(5.5, 9.0), QPointF(12.0, 15.5), QPointF(18.5, 9.0)]))
    elif kind == "check":
        pen = QPen(c, 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.drawPolyline(QPolygonF([QPointF(4.5, 12.5), QPointF(9.5, 17.5), QPointF(19.5, 6.5)]))
    elif kind == "dot":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        p.drawEllipse(QRectF(6.5, 6.5, 11.0, 11.0))
    p.end()
    pm.save(path, "PNG")
    url_path = path.replace("\\", "/")
    _QSS_ICONS[key] = url_path
    return url_path


def stylesheet(c):
    names = {name: value.name() for name, value in c.items() if isinstance(value, QColor)}
    names.update(
        chevron=qss_icon("chevron", c["text2"]),
        chevron_accent=qss_icon("chevron", c["accent"]),
        chevron_disabled=qss_icon("chevron", c["grid"]),
        check=qss_icon("check", c["accent"]),
        check_sel=qss_icon("check", "#ffffff"),
        dot=qss_icon("dot", c["accent"]),
        dot_sel=qss_icon("dot", "#ffffff"),
    )
    return """
QMenuBar {{ background: {chrome}; color: {text}; border-bottom: 1px solid {baseline};
            padding: 2px 6px; spacing: 2px; }}
QMenuBar::item {{ background: transparent; padding: 4px 9px; border-radius: 4px; }}
QMenuBar::item:selected {{ background: {panel}; }}
QMenuBar::item:pressed {{ background: {chosen}; color: {text}; }}
QMenu {{ background: {panel}; color: {text}; border: 1px solid {baseline}; padding: 4px 0px; }}
QMenu::item {{ padding: 5px 24px 5px 26px; }}
QMenu::item:selected {{ background: {accent}; color: #ffffff; }}
QMenu::item:disabled {{ color: {text2}; }}
QMenu::item:disabled:selected {{ background: transparent; color: {text2}; }}
QMenu::icon {{ padding-left: 7px; }}
QMenu::indicator {{ width: 14px; height: 14px; margin-left: 6px; }}
QMenu::indicator:non-exclusive:checked {{ image: url("{check}"); }}
QMenu::indicator:non-exclusive:checked:selected {{ image: url("{check_sel}"); }}
QMenu::indicator:exclusive:checked {{ image: url("{dot}"); }}
QMenu::indicator:exclusive:checked:selected {{ image: url("{dot_sel}"); }}
QMenu::separator {{ height: 1px; background: {baseline}; margin: 4px 10px; }}
QToolBar {{ background: {chrome}; border: none; border-bottom: 1px solid {baseline};
           padding: 4px 4px; spacing: 1px; }}
QToolBar::separator {{ background: {baseline}; width: 1px; margin: 6px 3px; }}
QToolButton {{ color: {text}; border: 1px solid transparent; border-radius: 4px; padding: 2px 4px; }}
QToolButton:hover {{ background: {panel}; border-color: {baseline}; }}
QToolButton:checked {{ background: {chosen}; border-color: {accent}; }}
QToolButton:disabled {{ color: {text2}; }}
QComboBox {{ background: {field}; color: {text}; border: 1px solid {baseline}; border-radius: 4px;
             padding: 1px 4px 1px 6px; min-height: 22px; max-height: 22px; }}
QComboBox:hover, QComboBox:focus, QComboBox:on {{ border-color: {accent}; }}
QComboBox:disabled {{ background: {chrome}; color: {text2}; border-color: {grid}; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: top right; width: 18px;
                        border: none; border-top-right-radius: 4px; border-bottom-right-radius: 4px; }}
QComboBox::down-arrow {{ image: url("{chevron}"); width: 11px; height: 11px; }}
QComboBox::down-arrow:on {{ image: url("{chevron_accent}"); }}
QComboBox::down-arrow:disabled {{ image: url("{chevron_disabled}"); }}
QComboBox QAbstractItemView {{ background: {panel}; color: {text}; border: 1px solid {baseline};
                               selection-background-color: {accent}; selection-color: #ffffff;
                               outline: 0; padding: 2px 0px; }}
QLineEdit {{ background: {field}; color: {text}; border: 1px solid {baseline}; border-radius: 4px;
             padding: 1px 6px; min-height: 22px; max-height: 22px; }}
QLineEdit:hover {{ border-color: {text2}; }}
QLineEdit:focus {{ border-color: {accent}; }}
QLineEdit:disabled {{ background: {chrome}; color: {text2}; border-color: {grid}; }}
QLineEdit[state="warning"] {{ border-color: {warning}; }}
QLineEdit[state="error"] {{ border-color: {critical}; background: {chosen}; }}
QToolButton#icon_btn {{ background: {field}; color: {text}; border: 1px solid {baseline};
                        border-radius: 4px; padding: 2px; min-width: 22px; max-width: 22px;
                        min-height: 22px; max-height: 22px; }}
QToolButton#icon_btn:hover {{ border-color: {accent}; background: {panel}; }}
QToolButton#icon_btn:disabled {{ background: {chrome}; border-color: {grid}; }}
QToolButton#pill_button {{ background: {field}; color: {text}; border: 1px solid {baseline};
                          border-radius: 4px; padding: 1px 18px 1px 6px;
                          min-height: 22px; max-height: 22px; }}
QToolButton#pill_button:hover {{ background: {panel}; border-color: {accent}; }}
QToolButton#pill_button:pressed {{ background: {chosen}; border-color: {accent}; }}
QToolButton#pill_button:disabled {{ background: {chrome}; color: {text2}; border-color: {grid}; }}
QToolButton#pill_button[state="active"] {{ background: {chosen}; border-color: {accent}; }}
QToolButton#pill_button[state="warning"] {{ background: {chosen}; border-color: {warning}; }}
QToolButton#pill_button[state="live"] {{ background: {chosen}; border-color: {good}; }}
QToolButton#pill_button[state="error"] {{ background: {chosen}; border-color: {critical}; color: {critical}; }}
QToolButton#pill_button::menu-button {{ subcontrol-origin: padding; subcontrol-position: top right;
                                        border: none; width: 16px;
                                        border-top-right-radius: 4px; border-bottom-right-radius: 4px; }}
QToolButton#pill_button::menu-button:hover {{ background: {panel}; border-left: 1px solid {baseline}; }}
QToolButton#pill_button::menu-arrow {{ image: url("{chevron}"); width: 11px; height: 11px; }}
QToolButton#pill_button::menu-arrow:disabled {{ image: url("{chevron_disabled}"); }}
QLabel#caption {{ color: {text2}; font-size: 11px; }}
QLabel#section {{ color: {text2}; font-size: 11px; font-weight: bold; padding-top: 10px; }}
QDockWidget::title {{ background: {chrome}; padding: 6px 8px; border-bottom: 1px solid {baseline}; }}
QStatusBar {{ background: {chrome}; border-top: 1px solid {baseline}; }}
QTableWidget {{ border: none; gridline-color: {grid}; }}
QHeaderView::section {{ background: {panel}; color: {text2}; border: none;
                        border-bottom: 1px solid {baseline}; padding: 3px 6px; }}
""".format(**names)


def make_icon(kind, color):
    """Toolbar icons, drawn rather than loaded so they follow the theme."""
    size = 22
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(color, 1.7)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    def poly(*points, fill=False):
        shape = QPolygonF([QPointF(x, y) for x, y in points])
        if fill:
            p.setBrush(color)
            p.drawPolygon(shape)
            p.setBrush(Qt.BrushStyle.NoBrush)
        else:
            p.drawPolyline(shape)

    def line(x0, y0, x1, y1):
        p.drawLine(QPointF(x0, y0), QPointF(x1, y1))

    if kind == "start":
        poly((6, 3.5), (18.5, 11), (6, 18.5), fill=True)
    elif kind == "stop":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawRoundedRect(QRectF(5, 5, 12, 12), 2, 2)
    elif kind == "play":  # A speaker.
        poly((3, 8.5), (7, 8.5), (11.5, 4.5), (11.5, 17.5), (7, 13.5), (3, 13.5), fill=True)
        p.drawArc(QRectF(10, 7, 6, 8), -60 * 16, 120 * 16)
        p.drawArc(QRectF(10, 3.5, 10, 15), -60 * 16, 120 * 16)
    elif kind in ("zoom_in", "zoom_out"):
        p.drawEllipse(QRectF(3, 3, 12, 12))
        line(13.5, 13.5, 19, 19)
        line(6, 9, 12, 9)
        if kind == "zoom_in":
            line(9, 6, 9, 12)
    elif kind == "fit":
        line(3, 5, 3, 17)
        line(19, 5, 19, 17)
        line(6.5, 11, 15.5, 11)
        poly((9.5, 8), (6.5, 11), (9.5, 14))
        poly((12.5, 8), (15.5, 11), (12.5, 14))
    elif kind == "zoom_sel":
        poly((7, 4), (4, 4), (4, 18), (7, 18))
        poly((15, 4), (18, 4), (18, 18), (15, 18))
        shade = QColor(color)
        shade.setAlpha(110)
        p.fillRect(QRectF(7.5, 7, 7, 8), shade)
    elif kind == "spectrum":
        for x, y in ((3, 16), (6, 11), (9, 4), (12, 9), (15, 14), (18, 7)):
            line(x, y, x, 19)
    elif kind == "measure":
        dashed = QPen(color, 1.5, Qt.PenStyle.DashLine)
        p.setPen(dashed)
        line(4, 3, 4, 19)
        line(18, 3, 18, 19)
        p.setPen(pen)
        line(7, 11, 15, 11)
        poly((9.5, 8.5), (7, 11), (9.5, 13.5))
        poly((12.5, 8.5), (15, 11), (12.5, 13.5))
    elif kind == "info":
        p.drawEllipse(QRectF(3, 3, 16, 16))
        line(11, 10, 11, 15)
        p.setBrush(color)
        p.drawEllipse(QRectF(10.1, 6, 1.8, 1.8))
    elif kind == "refresh":
        p.drawArc(QRectF(4, 4, 14, 14), 60 * 16, 280 * 16)
        poly((14, 2.5), (14.8, 6.2), (11, 7))
    elif kind == "open":
        poly((3, 7), (3, 17), (19, 17), (19, 8.5), (11, 8.5), (9.5, 6), (3, 6), (3, 7))
    elif kind == "save":
        p.drawRoundedRect(QRectF(4, 4, 14, 14), 2, 2)
        poly((7, 4), (7, 9), (14, 9), (14, 4))
        p.drawRect(QRectF(7, 13, 8, 5))
    elif kind == "export":
        poly((4, 13), (4, 18), (18, 18), (18, 13))
        line(11, 13.5, 11, 4.5)
        poly((7.5, 8), (11, 4.5), (14.5, 8))
    elif kind == "gain":
        for x, y in ((5.5, 9), (11, 14), (16.5, 7)):
            line(x, 4, x, 18)
            p.setBrush(color)
            p.drawEllipse(QRectF(x - 2, y - 2, 4, 4))
            p.setBrush(Qt.BrushStyle.NoBrush)
    elif kind == "routing":
        line(4, 7, 18, 7)
        poly((15, 4.5), (18, 7), (15, 9.5))
        line(18, 15, 4, 15)
        poly((7, 12.5), (4, 15), (7, 17.5))
    elif kind == "delay":
        p.drawEllipse(QRectF(3.5, 3.5, 15, 15))
        line(11, 6.5, 11, 11)
        line(11, 11, 14.5, 13)
    elif kind == "flash":
        poly((12.5, 3.5), (6.5, 12), (11.5, 12), (9.5, 18.5), (15.5, 10), (10.5, 10), (12.5, 3.5))
    elif kind == "shortcuts":
        p.drawRoundedRect(QRectF(2.5, 5.5, 17, 11), 2, 2)
        for x in (6, 9.5, 13, 16):
            line(x, 9, x, 9)
        line(7, 13, 15, 13)
    p.end()
    return QIcon(pixmap)


def fmt_time(seconds, step=None):
    """Seconds with as many decimals as `step` needs (default: microseconds)."""
    if step is None:
        return "%.6f s" % seconds
    if step >= 1:
        return "%.0f s" % seconds
    if step >= 1e-3:
        return "%.*f s" % (max(0, -int(math.floor(math.log10(step)))), seconds)
    return "%.*f ms" % (max(0, -int(math.floor(math.log10(step * 1e3)))), seconds * 1e3)


def fmt_span(seconds):
    if abs(seconds) < 1e-3:
        return "%.1f µs" % (seconds * 1e6)
    if abs(seconds) < 1:
        return "%.3f ms" % (seconds * 1e3)
    return "%.6f s" % seconds


def fmt_hz(hz):
    return "%.3f kHz" % (hz / 1e3) if hz >= 1000 else "%.3f Hz" % hz


def fmt_db(ratio):
    return "-inf" if ratio <= 0 else "%.1f" % (20 * math.log10(ratio))


def nice_step(minimum):
    power = 10 ** math.floor(math.log10(minimum))
    for factor in (1, 2, 5, 10):
        if factor * power >= minimum:
            return factor * power
    return 10 * power


class Level:
    def __init__(self, block, size, channels, dtype):
        self.block = block
        self.mn = np.zeros((size, channels), dtype)
        self.mx = np.zeros((size, channels), dtype)
        self.s1 = np.zeros((size, channels), np.float64)
        self.s2 = np.zeros((size, channels), np.float64)


class TrackStore:
    """Samples of one capture as rows (frames) by tracks, with gaps as zeros,
    plus a min/max/sum pyramid so any zoom level draws quickly."""

    def __init__(self, header):
        self.header = header
        # Samples stay in enabled slot order. Labels, gain, stereo side and
        # individual WAV filenames follow the physical mic in that slot.
        self.slots = [slot for slot in range(32) if header["mask"] >> slot & 1]
        mapping = header.get("map", ())
        self.channels = [mapping[i] if i < len(mapping) else i for i in self.slots]
        self.remapped = any(slot != mic for slot, mic in enumerate(mapping))
        self.dc_block = pc.DC_HZ[header.get("dc", 0)]
        self.nch = len(self.channels)
        self.rate = pc.RATES_HZ[header["rate"]]
        self.bits = pc.FORMAT_BITS.get(header["format"], 24)
        self.sample_bytes = header["sample_bytes"]
        self.gains = pc.header_gains(header)  # Q4.12 per FPGA mic; 4096 without 'gain'.
        self.gain_changes = set()
        self.gain_events_seen = 0
        self.gain_live = False
        self.full_scale = pc.dc_full_scale(header)
        self.dtype = np.int16 if self.sample_bytes == 2 else np.int32
        self.base = None       # Frame index of row 0.
        self.length = 0        # Rows, gaps included.
        self.delivered = 0
        self.data = np.zeros((0, self.nch), self.dtype)
        self.levels = []
        self.missing = []      # Row ranges [a, b) never delivered.
        self.lo = np.full(self.nch, 2 ** 40, np.int64)
        self.hi = np.full(self.nch, -2 ** 40, np.int64)

    def decode(self, payload, count):
        if self.sample_bytes == 3:
            raw = np.frombuffer(payload, np.uint8).reshape(count, self.nch, 3).astype(np.int32)
            values = raw[..., 0] | raw[..., 1] << 8 | raw[..., 2] << 16
            return (values << 8) >> 8
        kind = "<i2" if self.sample_bytes == 2 else "<i4"
        return np.frombuffer(payload, kind).reshape(count, self.nch)

    def add_run(self, first, count, payload):
        if self.base is None:
            self.base = first
        row = first - self.base
        if count == 0 or row < 0:
            return  # Resent before row 0; recording_done rebuilds the store.
        values = self.decode(payload, count)
        if row < self.length:
            # Resent into gaps the live store already passed.
            behind = min(count, self.length - row)
            self.fill(row, values[:behind])
            if behind == count:
                return
            row, values, count = self.length, values[behind:], count - behind
        start = self.length
        if row > start:
            self.missing.append((start, row))
        self.ensure(row + count)
        self.data[row:row + count] = values
        self.length = row + count
        self.delivered += count
        self.lo = np.minimum(self.lo, values.min(axis=0))
        self.hi = np.maximum(self.hi, values.max(axis=0))
        self.update_levels(start, self.length)

    def fill(self, row, values):
        """Put frames resent for rows [row, row + len(values)) into the gaps
        there; rows already delivered keep their samples."""
        end = row + len(values)
        missing = []
        for a, b in self.missing:
            x, y = max(a, row), min(b, end)
            if x >= y:
                missing.append((a, b))
                continue
            part = values[x - row:y - row]
            self.data[x:y] = part
            self.delivered += y - x
            self.lo = np.minimum(self.lo, part.min(axis=0))
            self.hi = np.maximum(self.hi, part.max(axis=0))
            self.update_levels(x, y)
            missing += [gap for gap in ((a, x), (y, b)) if gap[0] < gap[1]]
        self.missing = missing

    def ensure(self, rows):
        if rows <= len(self.data):
            return
        capacity = max(rows, 2 * len(self.data), 1 << 14)
        data = np.zeros((capacity, self.nch), self.dtype)
        data[:self.length] = self.data[:self.length]
        self.data = data
        levels = []
        block = LEVEL_BLOCK
        while block < capacity:
            size = -(-capacity // block)
            level = Level(block, size, self.nch, self.dtype)
            if len(self.levels) > len(levels):
                old = self.levels[len(levels)]
                used = -(-self.length // block)
                for name in ("mn", "mx", "s1", "s2"):
                    getattr(level, name)[:used] = getattr(old, name)[:used]
            levels.append(level)
            block *= LEVEL_BLOCK
        kept = len(self.levels)
        self.levels = levels
        if len(levels) > kept and self.length:
            # Only the new top levels, from the level under them: a full
            # rebuild here froze the window for seconds in long recordings.
            self.update_levels(0, self.length, kept)

    def update_levels(self, a, b, start=0):
        """Recompute the blocks that cover rows [a, b) in every level from
        `start` on; the levels under it must be current."""
        mn = mx = self.data
        s1 = s2 = None
        count = self.length
        for level in self.levels[:start]:
            mn, mx, s1, s2 = level.mn, level.mx, level.s1, level.s2
            count = -(-count // LEVEL_BLOCK)
            a, b = a // LEVEL_BLOCK, -(-b // LEVEL_BLOCK)
        for level in self.levels[start:]:
            j0, j1 = a // LEVEL_BLOCK, -(-b // LEVEL_BLOCK)
            segment = slice(j0 * LEVEL_BLOCK, min(j1 * LEVEL_BLOCK, count))
            starts = np.arange(0, segment.stop - segment.start, LEVEL_BLOCK)
            level.mn[j0:j1] = np.minimum.reduceat(mn[segment], starts, axis=0)
            level.mx[j0:j1] = np.maximum.reduceat(mx[segment], starts, axis=0)
            if s1 is None:
                x = mn[segment].astype(np.float64)
                level.s1[j0:j1] = np.add.reduceat(x, starts, axis=0)
                level.s2[j0:j1] = np.add.reduceat(x * x, starts, axis=0)
            else:
                level.s1[j0:j1] = np.add.reduceat(s1[segment], starts, axis=0)
                level.s2[j0:j1] = np.add.reduceat(s2[segment], starts, axis=0)
            mn, mx, s1, s2 = level.mn, level.mx, level.s1, level.s2
            count = -(-count // LEVEL_BLOCK)
            a, b = j0, j1

    def columns(self, t0, spp, width):
        """Per-pixel min, max, mean and standard deviation for every track
        over rows [t0, t0 + width * spp), clipped to the data. Arrays are
        (columns, tracks); None if nothing is in view."""
        end = min(self.length, t0 + width * spp)
        if end <= t0 or spp <= 0:
            return None
        columns = min(width, int(math.ceil((end - t0) / spp)))
        level = None
        block = 1
        for candidate in self.levels:
            if candidate.block <= spp:
                level, block = candidate, candidate.block
        edges = t0 + np.arange(columns + 1) * spp
        edges[-1] = min(edges[-1], end)
        j = np.floor(edges / block).astype(np.int64)
        j0 = int(j[0])
        j1 = max(int(math.ceil(edges[-1] / block)), j0 + 1)
        starts = np.minimum(j[:-1] - j0, j1 - j0 - 1)
        # Rows each column sums: whole blocks, but the last block ends with
        # the data, and its sums hold only the rows there are.
        bounds = np.minimum((j0 + np.append(starts, j1 - j0)) * block, self.length)
        counts = np.maximum(np.diff(bounds), 1)[:, None]
        if level is None:
            window = self.data[j0:j1]
            mn = np.minimum.reduceat(window, starts, axis=0)
            mx = np.maximum.reduceat(window, starts, axis=0)
            x = window.astype(np.float64)
            s1 = np.add.reduceat(x, starts, axis=0)
            s2 = np.add.reduceat(x * x, starts, axis=0)
        else:
            mn = np.minimum.reduceat(level.mn[j0:j1], starts, axis=0)
            mx = np.maximum.reduceat(level.mx[j0:j1], starts, axis=0)
            s1 = np.add.reduceat(level.s1[j0:j1], starts, axis=0)
            s2 = np.add.reduceat(level.s2[j0:j1], starts, axis=0)
        mean = s1 / counts
        std = np.sqrt(np.maximum(s2 / counts - mean * mean, 0))
        return mn, mx, mean, std

    def gain_label(self, track):
        """The track's gain as '+6.02 dB' or 'mute'; '' at 0 dB."""
        mic = self.channels[track]
        if not self.gain_live and mic in self.gain_changes:
            return "Varies"
        gain = self.gains[mic] if mic < len(self.gains) else pc.GAIN_UNITY
        return "" if gain == pc.GAIN_UNITY else pc.fmt_gain(gain)

    def peak_db(self, track):
        if self.lo[track] > self.hi[track]:
            return None
        peak = max(abs(int(self.lo[track])), abs(int(self.hi[track])))
        return 20 * math.log10(peak / self.full_scale) if peak else -math.inf

    def stats(self, a, b):
        """Per-track min, max, sum and sum of squares over rows [a, b), and the
        row count. Whole blocks come from the coarsest pyramid level that
        holds them, so a long span costs no more than a short one (the
        window asks for the whole capture twice a second while recording)."""
        a, b = max(0, int(a)), min(self.length, int(b))
        if b <= a:
            return None
        parts = []

        def rows(x, y):
            if y > x:
                values = self.data[x:y]
                wide = values.astype(np.float64)
                parts.append((values.min(axis=0), values.max(axis=0), wide.sum(axis=0),
                              (wide * wide).sum(axis=0)))

        def blocks(level):
            def take(x, y):
                if y > x:
                    parts.append((level.mn[x:y].min(axis=0), level.mx[x:y].max(axis=0),
                                  level.s1[x:y].sum(axis=0), level.s2[x:y].sum(axis=0)))
            return take

        # x, y index the entries of the level below `level` (rows at first);
        # its whole blocks go up a level, the edges stay at this one.
        take, x, y = rows, a, b
        for level in self.levels:
            j0, j1 = -(-x // LEVEL_BLOCK), y // LEVEL_BLOCK
            if j1 <= j0:
                break
            take(x, j0 * LEVEL_BLOCK)
            take(j1 * LEVEL_BLOCK, y)
            take, x, y = blocks(level), j0, j1
        take(x, y)
        mn = np.min([part[0] for part in parts], axis=0)
        mx = np.max([part[1] for part in parts], axis=0)
        s1 = np.sum([part[2] for part in parts], axis=0)
        s2 = np.sum([part[3] for part in parts], axis=0)
        return mn, mx, s1, s2, b - a


def store_from_capture(capture, store=None, runs_done=0):
    """Feed a Capture's runs into a TrackStore; returns (store, runs fed) so
    live captures can continue later. A live store takes runs in order and
    fills the gaps that resent frames close, except before its first row; a
    new one sorts them first."""
    # The recorder thread keeps appending: take the count once, up front.
    runs_now = len(capture.runs)
    runs = capture.runs[runs_done:runs_now]
    if store is None:
        store = TrackStore(capture.header)
        runs = sorted(runs, key=lambda run: run[0])
    for first, count, payload in runs:
        store.add_run(first, count, payload)
    for event in capture.gain_events[store.gain_events_seen:]:
        store.gain_events_seen += 1
        if "gain" in event:
            store.gain_changes.update(m for m, g in enumerate(event["gain"]) if store.gains[m] != g)
            store.gains = event["gain"]
    return store, runs_now


def error_count(capture):
    """Frames that failed a check, as the capturer counts them: the totals
    from 'E', or the latest 'S' while recording. They also leave gaps."""
    if capture is None:
        return 0
    if capture.end:
        return sum(capture.end.get(key, 0) for key in ("crc_errors", "order_errors"))
    return (capture.status or {}).get("crc_errors", 0)


def status_text(header, status):
    """The state line while recording, from an 'S' status."""
    if header.get("mode") == "ram":
        return "Capturing into RAM · %s · %s s" % (pc.fmt_bytes(status["ram_used"]),
                                                   pc.fmt_seconds(round(status["elapsed_us"] / 1e6, 1)))
    return "Recording · USB %s/s · writing %d%%" % (pc.fmt_bytes(status["tx_bytes_per_s"]),
                                                    round(100 * status["usb_busy"]))


def link_text(capture):
    """The USB rate the capturer measured: final from 'E', live from 'S';
    a dash before either arrives."""
    if capture is None:
        return "–"
    end = capture.end or {}
    if "tx_bytes" in end:
        if end.get("upload_us"):
            return "%s/s upload" % pc.fmt_bytes(end["tx_bytes_per_s"])
        return "%s/s, writing %d%%" % (pc.fmt_bytes(end["tx_bytes_per_s"]),
                                       round(100 * end.get("usb_busy", 0)))
    status = capture.status
    if status and capture.header and capture.header.get("mode") == "stream":
        return "%s/s, writing %d%%" % (pc.fmt_bytes(status["tx_bytes_per_s"]),
                                       round(100 * status["usb_busy"]))
    return "–"


def make_demo_capture(seconds=3.0, rate=4, pcm_format=0x04, mics=tuple(range(8))):
    """A capture with tones, a dropped burst and a frame lost to a CRC error,
    for trying the window."""
    capture = pc.Capture()
    rate_hz = pc.RATES_HZ[rate]
    sample_bytes = pc.SAMPLE_BYTES[pcm_format]
    capture.header = {"firmware": "demo", "mode": "stream", "device": 0xD1, "mics": 16,
                      "depth": 512, "rate": rate, "format": pcm_format, "sample_bytes": sample_bytes,
                      "mask": sum(1 << m for m in mics), "frames": 0}
    frames = int(seconds * rate_hz)
    t = np.arange(frames) / rate_hz
    capture.header["map_version"] = 4
    scale = pc.dc_full_scale(capture.header)
    rng = np.random.default_rng(1)
    columns = []
    for k, mic in enumerate(mics):
        envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t + k)
        tone = 0.25 * envelope * np.sin(2 * np.pi * 220 * (k + 1) * t)
        columns.append((tone + 0.002 * rng.standard_normal(frames) - 0.01) * scale)
    values = np.stack(columns, axis=1).round().astype(np.int64)
    if sample_bytes == 3:
        raw = (values & 0xFFFFFF).astype("<u4").view(np.uint8).reshape(frames, len(mics), 4)
        data = raw[..., :3].tobytes()
    else:
        data = values.astype("<i2" if sample_bytes == 2 else "<i4").tobytes()
    row = len(mics) * sample_bytes
    gap = (int(1.2 * rate_hz), int(1.2 * rate_hz) + 240)
    crc = int(2.1 * rate_hz)
    burst = 120
    for first in range(0, frames, burst):
        a, b = first, min(first + burst, frames)
        for lo, hi in ((a, min(b, gap[0])), (max(a, gap[1]), b)):
            pieces = [(lo, hi)] if not lo <= crc < hi else [(lo, crc), (crc + 1, hi)]
            for x, y in pieces:
                if x < y:
                    capture.runs.append((x, y - x, data[x * row:y * row]))
    capture.end = {"stop": "done", "frames": sum(r[1] for r in capture.runs), "next": frames,
                   "dropped": gap[1] - gap[0] + 1, "crc_errors": 1, "order_errors": 0,
                   "max_level": 37, "overrun": 1}
    return capture


class ViewState:
    def __init__(self):
        self.t0 = 0.0          # Row at the left edge of the waveforms.
        self.spp = 1.0         # Rows per pixel.
        self.cursor = None     # Row.
        self.selection = None  # (a, b) rows.
        self.playhead = None
        self.follow = False    # Keep the newest data in view while recording.
        self.vertical_scale = "shared"
        self.track_h = 104
        self.auto_height = True  # Share the window height between tracks.


class Recorder(QThread):
    """Runs one capture on the capturer in the background. `settings` are
    (ram, rate, format, mic list text, frames); the mic list is resolved
    against the capturer's 'info', so "all" means every mic it has. `gains`
    are Q4.12 values of mics 0, 1, 2, ...; fitted to the mics the 'info'
    reports (0 dB for any it does not list)."""

    def __init__(self, port, settings, path, link_factory=None, gains=None,
                 dc_block=0, channel_map=None, exclude_disconnected=False, polarity=0, calibration=None,
                 delay=None, fir=0, spike=None, agc=0, mute=0, limit=0, phase=0):
        super().__init__()
        self.port, self.settings, self.path = port, settings, path
        self.gains = list(gains or ())
        self.dc_block = dc_block
        self.channel_map = list(channel_map or ())
        self.exclude_disconnected = exclude_disconnected
        self.polarity, self.calibration = polarity, calibration
        self.delay = delay
        self.fir, self.spike, self.agc = fir, spike, agc
        self.mute, self.limit, self.phase = mute, limit, phase
        self.link_factory = link_factory or pc.open_port
        self.info = None     # The capturer's 'info' header.
        self.command = None
        self.capture = None
        self.error = None
        self.closing = None  # Thread closing the capture file (see run).
        self._stop = False
        self.gain_requests = queue.SimpleQueue()

    def next_gain(self):
        try:
            return self.gain_requests.get_nowait()
        except queue.Empty:
            return None

    def request_stop(self):
        self._stop = True

    def run(self):
        try:
            link = self.link_factory(self.port)
            try:
                info = self.info = pc.read_info(link)
                ram, rate, pcm_format, mics_text, frames = self.settings
                try:
                    mics = pc.parse_mics(mics_text, info["mics"])
                except ValueError:
                    raise pc.ProtocolError("this FPGA image has %d mics (0-%d)" % (
                        info["mics"], info["mics"] - 1)) from None
                count = info["mics"]
                if self.mute >> count:
                    raise pc.ProtocolError("Mute mask exceeds the physical mic count")
                for setting, bit, name in ((self.mute, 0x2000, "Mute"), (self.limit, 0x4000, "Limiter"),
                                           (self.phase, 0x8000, "RX phase")):
                    if setting and not info.get("audio_caps", 0) & bit:
                        raise pc.ProtocolError(name + " not supported by this FPGA")
                gains = (self.gains + [pc.GAIN_UNITY] * count)[:count]
                if len(self.channel_map) > count:
                    raise pc.ProtocolError("Channel map exceeds this FPGA's %d slots. "
                                           "Review DC / Map before recording." % count)
                if self.delay is not None and (len(self.delay) != count or
                                               "delay" not in info.get("flash", {})):
                    raise pc.ProtocolError("Delay table does not match this FPGA. Review DC / Map.")
                self.command = pc.capture_command(ram, rate, pcm_format, mics, frames, gains,
                                                  self.dc_block, self.channel_map, self.exclude_disconnected,
                                                  self.polarity, self.calibration, self.delay,
                                                  self.fir, self.spike, self.agc, self.mute, self.limit, self.phase)

                def seen(capture, kind):
                    self.capture = capture

                save = open(self.path, "wb")
                try:
                    # Streams ask again for lost frames as they run.
                    self.capture = pc.run_command(link, self.command, save, seen,
                                                  lambda: self._stop, gain_request=self.next_gain)
                    # What USB still lacks, from capturer RAM.
                    pc.recover(link, self.capture, save, seen)
                finally:
                    # Every byte is written; only the close is left, and on
                    # Windows closing a file written on a network share such
                    # as \\wsl.localhost costs about 85 ms per MB of the whole
                    # file (a 100 MB stream held Stop for 9 s). Reading it
                    # meanwhile is fine; deleting it waits (recording_done).
                    save.flush()
                    self.closing = threading.Thread(target=save.close, name="pdm-save-close")
                    self.closing.start()
            finally:
                link.close()
            if self.capture.end.get("stop") == "error":
                self.error = self.capture.end.get("error", "capture failed")
        except Exception as error:  # Reported in the window.
            self.error = str(error) or type(error).__name__


class Writer(QThread):
    """Writes files in the background: Save As and WAV export. On Windows a
    full capture took tens of seconds to write onto the WSL share
    (\\wsl.localhost), with the window frozen while it ran in it.
    `work(progress)` does the writing, `progress(files written, files)`;
    `busy` is the state shown meanwhile, `message` once it is done, and
    `done()` runs on the GUI thread after it succeeds."""

    progress = pyqtSignal(int, int)

    def __init__(self, work, busy, message, done=None):
        super().__init__()
        self.work, self.busy, self.message, self.done = work, busy, message, done
        self.error = None

    def run(self):
        try:
            self.work(self.progress.emit)
        except Exception as error:  # Reported in the window.
            self.error = str(error) or type(error).__name__


class Player:
    """Plays rows of the audible tracks through the default output."""

    def __init__(self):
        self.sink = None
        self.buffer = None
        self.start_row = 0
        self.rate = 1

    def playing(self):
        return self.sink is not None

    @staticmethod
    def mix_pcm(store, a, b, tracks, mode, gain_db=0):
        if mode == "monitor":
            from pdm_voice import monitor
            missing = store.header.get("disconnected", 0)
            tracks = [t for t in tracks if not (missing >> store.channels[t]) & 1]
            if not tracks:
                raise ValueError("No connected microphones in the monitor selection")
        # Mix by physical side, not slot. Selecting just one side gives mono.
        left = [t for t in tracks if store.channels[t] % 2 == 0]
        right = [t for t in tracks if store.channels[t] % 2 == 1]
        stereo = np.zeros((b - a, 2), dtype=np.float64)
        if mode == "voice":
            from pdm_voice import enhance

        # Gaps stay silent and cannot contaminate the DC estimate or filter state.
        start = a
        for gap, end in [*store.missing, (b, b)]:
            stop = min(gap, b)
            if start < stop:
                mix = stereo[start - a:stop - a]
                for side, group in enumerate((left or right, right or left)):
                    mix[:, side] = store.data[start:stop, group].mean(axis=1)
                mix -= mix.mean(axis=0)
                if mode == "voice":
                    mix /= store.full_scale
                    mix[:] = enhance(mix, store.rate)
                elif mode == "monitor":
                    mix /= store.full_scale
                    mix[:] = monitor(mix, store.rate, gain_db, high_pass=store.dc_block != 80)
            if gap >= b:
                break
            start = max(start, end)

        if mode == "normalize":
            peak = np.abs(stereo).max()
            if peak:
                stereo *= 0.9 / peak
        elif mode == "raw":
            stereo *= 10 ** (gain_db / 20) / store.full_scale
        elif mode not in ("voice", "monitor"):
            raise ValueError("Unknown playback mode")
        stereo *= 32767
        np.rint(stereo, out=stereo)
        return np.clip(stereo, -32768, 32767, out=stereo).astype("<i2")

    @staticmethod
    def write_mix(path, store, a, b, tracks, mode, gain_db):
        pcm = Player.mix_pcm(store, a, b, tracks, mode, gain_db)
        with wave.open(os.fspath(path), "wb") as wav:
            wav.setparams((2, 2, store.rate, len(pcm), "NONE", "not compressed"))
            wav.writeframes(memoryview(pcm).cast("B"))

    def play(self, store, a, b, tracks, mode, done, gain_db=0):
        self.stop()
        if b - a < 2 or not tracks:
            return False
        pcm = self.mix_pcm(store, a, b, tracks, mode, gain_db)
        fmt = QAudioFormat()
        fmt.setSampleRate(store.rate)
        fmt.setChannelCount(2)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        self.buffer = QBuffer()
        self.buffer.setData(QByteArray(pcm.tobytes()))
        self.buffer.open(QIODevice.OpenModeFlag.ReadOnly)
        self.sink = QAudioSink(QMediaDevices.defaultAudioOutput(), fmt)
        self.sink.stateChanged.connect(lambda state: self._state(state, done))
        self.start_row, self.end_row, self.rate = a, b, store.rate
        self.sink.start(self.buffer)
        return True

    def _state(self, state, done):
        if self.sink is not None and state.name in ("IdleState", "StoppedState") and \
                self.buffer is not None and self.buffer.atEnd():
            self.stop()
            done()

    def position(self):
        if self.sink is None:
            return None
        return min(self.end_row, self.start_row + self.sink.processedUSecs() * self.rate / 1e6)

    def stop(self):
        if self.sink is not None:
            sink, self.sink = self.sink, None
            sink.stop()
            sink.deleteLater()
        self.buffer = None



class Ruler(QWidget):
    """Time axis with the A and B cursor flags. Drag a flag to move that
    cursor; drag anywhere else to pan; click to place cursor A."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.setFixedHeight(RULER_H)
        self.setMouseTracking(True)
        self.mode = None        # "cursor" or "pan" while a button is down.
        self.anchor = None      # The cursor that stays put while one is dragged.
        self.press_x = self.press_t0 = None
        self.moved = False

    def flags(self):
        view = self.window.view
        if view.selection:
            return [("A", view.selection[0]), ("B", view.selection[1])]
        if view.cursor is not None:
            return [("A", view.cursor)]
        return []

    def paintEvent(self, event):
        w, view, store = self.window, self.window.view, self.window.store
        c = w.palette_colors
        p = QPainter(self)
        p.fillRect(self.rect(), c["chrome"])
        p.fillRect(0, 0, PANEL_W, RULER_H, c["panel"])
        p.fillRect(PANEL_W - 1, 0, 1, RULER_H, c["baseline"])
        p.fillRect(0, RULER_H - 1, self.width(), 1, c["baseline"])
        small = QFont(self.font())
        small.setPointSizeF(max(8.0, small.pointSizeF() - 2))
        p.setFont(small)
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        p.setPen(c["text2"])
        p.drawText(QRectF(10, 3, PANEL_W - 14, 14), left, "Time")
        if store is None:
            return
        step, majors, minors = w.time_ticks()
        p.setPen(c["text"])
        p.drawText(QRectF(10, 17, PANEL_W - 14, 14), left, "%s / div" % fmt_time(step, step))
        plot_w = max(1, w.canvas.width() - PANEL_W)
        p.setClipRect(PANEL_W, 0, plot_w, RULER_H)
        if view.selection:
            a, b = (w.x_of(r) for r in view.selection)
            shade = QColor(c["cursor"])
            shade.setAlpha(30)
            p.fillRect(QRectF(a, 0, max(1.0, b - a), RULER_H), shade)
        for x in minors:
            p.fillRect(QRectF(x, RULER_H - 5, 1, 4), c["baseline"])
        p.setPen(c["text2"])
        for x, t in majors:
            p.fillRect(QRectF(x, RULER_H - 10, 1, 9), c["text2"])
            p.drawText(QRectF(x + 4, RULER_H - 24, 140, 13), left, fmt_time(t, step))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        if view.playhead is not None:
            x = w.x_of(view.playhead)
            p.setBrush(c["accent"])
            p.drawPolygon(QPolygonF([QPointF(x - 6, RULER_H - 11), QPointF(x + 6, RULER_H - 11),
                                     QPointF(x, RULER_H - 1)]))
        bold = QFont(small)
        bold.setBold(True)
        p.setFont(bold)
        for letter, row in self.flags():
            x = w.x_of(row)
            p.fillRect(QRectF(x, 15, 1, RULER_H - 15), c["cursor"])
            tag = QRectF(x - 8, 1, 16, 15)
            p.setBrush(c["cursor"])
            p.drawRoundedRect(tag, 3, 3)
            p.setPen(c["surface"])
            p.drawText(tag, Qt.AlignmentFlag.AlignCenter, letter)
            p.setPen(Qt.PenStyle.NoPen)

    def hit_flag(self, x):
        hits = [(abs(self.window.x_of(row) - x), letter, row) for letter, row in self.flags()]
        hits = [hit for hit in hits if hit[0] <= 8]
        return min(hits)[1:] if hits else None

    def press(self, x):
        w = self.window
        if w.store is None or x < PANEL_W:
            return
        flag = self.hit_flag(x)
        if flag is not None:
            letter, _ = flag
            selection = w.view.selection
            self.anchor = None if not selection else selection[1] if letter == "A" else selection[0]
            self.mode = "cursor"
        else:
            self.mode = "pan"
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.press_x, self.press_t0, self.moved = x, w.view.t0, False

    def move(self, x):
        w = self.window
        if self.mode is None:
            shape = Qt.CursorShape.ArrowCursor if x < PANEL_W or w.store is None else \
                Qt.CursorShape.SizeHorCursor if self.hit_flag(x) else Qt.CursorShape.OpenHandCursor
            self.setCursor(shape)
            return
        self.moved = self.moved or abs(x - self.press_x) >= 3
        if self.mode == "pan" and self.moved:
            w.view.follow = False
            w.view.t0 = self.press_t0 - (x - self.press_x) * w.view.spp
        elif self.mode == "cursor":
            row = w.row_of(x)
            if self.anchor is None:
                w.view.cursor = row
            else:
                w.view.selection = (min(self.anchor, row), max(self.anchor, row))
                w.view.cursor = w.view.selection[0]
        else:
            return
        w.view_changed()

    def release(self, x):
        if self.mode == "pan" and not self.moved:
            self.window.place_cursor(self.window.row_of(x))
        self.mode = None
        self.move(x)

    def mousePressEvent(self, event):
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self.press(event.position().x())

    def mouseMoveEvent(self, event):
        self.move(event.position().x())

    def mouseReleaseEvent(self, event):
        self.release(event.position().x())

    def wheelEvent(self, event):
        w = self.window
        pixel, delta = event.pixelDelta(), event.angleDelta()
        dx = pixel.x() if not pixel.isNull() else delta.x() / 3
        dy = pixel.y() if not pixel.isNull() else delta.y() / 3
        if abs(dy) >= abs(dx) and dy:
            w.zoom(math.pow(1.004, -dy), event.position().x())
        elif dx:
            w.scroll_by(-dx)
        event.accept()


class LoadMeter(QWidget):
    """How much of the USB link a stream needs, or how long RAM lasts."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.setFixedSize(128, 28)
        self.text, self.fraction = "", None

    def set(self, text, fraction=None):
        self.text, self.fraction = text, fraction
        self.update()

    def paintEvent(self, event):
        c = self.window.palette_colors
        p = QPainter(self)
        over = self.fraction is not None and self.fraction > 1
        p.setPen(c["critical"] if over or self.text.startswith("⚠") else c["text"])
        p.drawText(QRectF(0, 0, self.width(), 17), Qt.AlignmentFlag.AlignLeft |
                   Qt.AlignmentFlag.AlignVCenter, self.text)
        if self.fraction is None:
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c["baseline"])
        p.drawRoundedRect(QRectF(0, 21, self.width(), 6), 3, 3)
        p.setBrush(c["critical"] if over else c["warning"] if self.fraction > 0.85 else c["accent"])
        p.drawRoundedRect(QRectF(0, 21, max(6.0, self.width() * min(self.fraction, 1.0)), 6), 3, 3)


class TracksCanvas(QWidget):
    """Channel names on the left, waveforms on the right, the Link row last."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.anchor = None
        self.press_x = None
        self.pan = None         # (x, t0, global y, channel scroll) while dragging to scroll.
        self.marks = []         # Link row: (x0, x1, label, row) as last painted.
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        # Right-drag scrolls: no toolbar menu from the main window at its release.
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)

    def resize_for_tracks(self):
        store = self.window.store
        tracks = store.nch if store else 0
        self.setFixedHeight(max(200, tracks * self.window.view.track_h + LINK_H))

    # ------------------------------------------------------------ painting

    def fonts(self):
        bold = QFont(self.font())
        bold.setBold(True)
        small = QFont(self.font())
        small.setPointSizeF(max(8.0, small.pointSizeF() - 2))
        small_bold = QFont(small)
        small_bold.setBold(True)
        return bold, small, small_bold

    def paintEvent(self, event):
        w = self.window
        store, view, c = w.store, w.view, w.palette_colors
        p = QPainter(self)
        p.fillRect(event.rect(), c["surface"])
        if store is None:
            p.fillRect(0, 0, PANEL_W, self.height(), c["panel"])
            p.fillRect(PANEL_W - 1, 0, 1, self.height(), c["baseline"])
            p.setPen(c["text2"])
            p.drawText(QRectF(PANEL_W, 0, self.width() - PANEL_W, self.height()),
                       Qt.AlignmentFlag.AlignCenter,
                       f"Press Start (R) to capture, or open a capture ({MOD_KEY}+O).")
            return
        plot_w = max(1, self.width() - PANEL_W)
        th = view.track_h
        columns = store.columns(view.t0, view.spp, plot_w) if view.spp >= 1 else None
        majors = [x for x, _ in w.time_ticks()[1]]
        visible = event.rect()
        for track in range(store.nch):
            top = track * th
            if top > visible.bottom() or top + th < visible.top():
                continue
            self.paint_track(p, track, top, th, plot_w, columns, majors)
        self.paint_link_row(p, store.nch * th, plot_w, majors)

    def y_range(self, track):
        store, view = self.window.store, self.window.view
        if view.vertical_scale == "full" or store.lo[track] > store.hi[track]:
            limit = store.full_scale * 1.06
            return -limit, limit
        lo, hi = float(store.lo[track]), float(store.hi[track])
        if view.vertical_scale == "shared":
            # Keep the same counts per pixel despite different mic DC offsets.
            # A floating input must not shrink the populated tracks.
            missing = store.header.get("disconnected", 0)
            span = max((store.hi[i] - store.lo[i] for i, mic in enumerate(store.channels)
                        if not missing >> mic & 1), default=0)
            half = max(1.0, 0.56 * span, 0.56 * (hi - lo))
            center = (lo + hi) / 2
            return center - half, center + half
        if hi - lo < 2:
            pad = max(1.0, abs(lo) * 0.01)
            return lo - pad, hi + pad
        pad = (hi - lo) * 0.06
        return lo - pad, hi + pad

    def paint_header(self, p, top, th, color, chosen):
        c = self.window.palette_colors
        p.fillRect(0, top, PANEL_W, th, c["chosen"] if chosen else c["panel"])
        p.fillRect(0, top, 3, th - 1, color)
        p.fillRect(0, top + th - 1, PANEL_W, 1, c["grid"])
        p.fillRect(PANEL_W - 1, top, 1, th, c["baseline"])

    def paint_tag(self, p, rect, color, text, font):
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawRoundedRect(rect, 4, 4)
        p.setPen(ink_for(color))
        p.setFont(font)
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)

    def paint_speaker(self, p, x, y, color, on):
        """Whether Play and Export include the channel."""
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(QPen(color, 1.4))
        p.setBrush(color if on else Qt.BrushStyle.NoBrush)
        p.drawPolygon(QPolygonF([QPointF(x, y + 5), QPointF(x + 4, y + 5), QPointF(x + 8.5, y + 1),
                                 QPointF(x + 8.5, y + 15), QPointF(x + 4, y + 11), QPointF(x, y + 11)]))
        p.setBrush(Qt.BrushStyle.NoBrush)
        if on:
            p.drawArc(QRectF(x + 7, y + 4, 6, 8), -60 * 16, 120 * 16)
            p.drawArc(QRectF(x + 7, y + 1, 10, 14), -60 * 16, 120 * 16)
        else:
            p.drawLine(QPointF(x + 11, y + 5), QPointF(x + 16, y + 11))
            p.drawLine(QPointF(x + 16, y + 5), QPointF(x + 11, y + 11))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)

    def paint_track(self, p, track, top, th, plot_w, columns, majors):
        w = self.window
        store, view, c = w.store, w.view, w.palette_colors
        bold, small, small_bold = self.fonts()
        mic = store.channels[track]
        color = w.mic_color(mic)
        plays = w.audible(track)
        # Channel name: click it to choose what plays.
        self.paint_header(p, top, th, color, track in w.chosen)
        self.paint_tag(p, QRectF(12, top + 8, 28, 18), color, str(store.slots[track]), small_bold)
        p.setFont(bold)
        disconnected = store.header.get("disconnected", 0) >> mic & 1
        p.setPen(c["critical"] if disconnected else c["text"] if plays else c["text2"])
        p.drawText(QPointF(48, top + 22), "Mic %d%s" % (mic, " !" if disconnected else ""))
        self.paint_speaker(p, PANEL_W - 30, top + 9, c["text"] if plays else c["text2"], plays)
        p.setFont(small)
        p.setPen(c["text2"])
        metrics = p.fontMetrics()
        line_end = 0    # Right edge of the lane line's text.
        if th >= 48:
            lane = "lane %d · %s" % (mic // 2, "R" if mic % 2 else "L")
            gain = store.gain_label(track)  # The gain the FPGA applied, when not 0 dB.
            if gain:
                lane += " · "
            p.drawText(QPointF(12, top + 42), lane)
            line_end = 12 + metrics.horizontalAdvance(lane)
            if gain:
                p.setPen(c["text"] if plays else c["text2"])
                p.drawText(QPointF(line_end, top + 42), gain)
                p.setPen(c["text2"])
                line_end += metrics.horizontalAdvance(gain)
        peak = store.peak_db(track)
        if th >= 68 and peak is not None:
            p.drawText(QPointF(12, top + 58), "peak %s dBFS" % (
                "-inf" if peak == -math.inf else "%.1f" % peak))
        lo, hi = self.y_range(track)
        if th >= 84:
            right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            text = "%+.2g" % (hi / store.full_scale)
            # A line lower when a long gain on the lane line would run into it.
            clear = line_end + 6 <= PANEL_W - 8 - metrics.horizontalAdvance(text)
            p.drawText(QRectF(PANEL_W - 64, top + 30 if clear else top + 46, 56, 14), right, text)
            p.drawText(QRectF(PANEL_W - 64, top + th - 18, 56, 14), right,
                       "%+.2g" % (lo / store.full_scale))
        # Waveform.
        inner_top, inner_h = top + 5, th - 11
        scale = inner_h / (hi - lo)

        def y_of(values):
            return inner_top + (hi - values) * scale

        p.save()
        p.setClipRect(PANEL_W, top, plot_w, th - 1)
        p.fillRect(PANEL_W, top, plot_w, th, c["alt"] if track % 2 else c["surface"])
        for x in majors:
            p.fillRect(QRectF(x, top, 1, th), c["grid"])
        self.paint_marks(p, top, th, plot_w)
        if lo < 0 < hi:
            p.fillRect(PANEL_W, int(y_of(0)), plot_w, 1, c["baseline"])
        core = QColor(color if plays else c["text2"])
        envelope = QColor(core)
        envelope.setAlpha(120 if plays else 70)
        if columns is not None:
            mn, mx, mean, std = columns
            x = PANEL_W + np.arange(len(mn), dtype=np.float64) + 0.5
            top_y = y_of(mx[:, track].astype(np.float64))
            bottom_y = np.maximum(y_of(mn[:, track].astype(np.float64)), top_y + 1)
            self.fill_band(p, x, top_y, bottom_y, envelope)
            band_top = np.maximum(y_of(mean[:, track] + std[:, track]), top_y)
            band_bottom = np.minimum(y_of(mean[:, track] - std[:, track]), bottom_y)
            self.fill_band(p, x, band_top, np.maximum(band_bottom, band_top + 0.5), core)
        else:
            a = max(0, int(math.floor(view.t0)) - 1)
            b = min(store.length, int(math.ceil(view.t0 + plot_w * view.spp)) + 2)
            if b > a:
                rows = np.arange(a, b)
                xs = PANEL_W + (rows - view.t0) / view.spp
                ys = y_of(store.data[a:b, track].astype(np.float64))
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                p.setPen(QPen(core, 1.5))
                p.setBrush(Qt.BrushStyle.NoBrush)  # An open path would otherwise be filled.
                p.drawPath(arrayToQPath(xs, ys))
                if 1 / view.spp >= 8:
                    p.setPen(QPen(c["surface"], 1.5))
                    p.setBrush(core)
                    for x, y in zip(xs, ys):
                        p.drawEllipse(QRectF(x - 3.5, y - 3.5, 7, 7))
                p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        self.paint_lines(p, top, th)
        p.restore()

    @staticmethod
    def fill_band(p, x, top_y, bottom_y, color):
        path = arrayToQPath(np.concatenate([x, x[::-1]]), np.concatenate([top_y, bottom_y[::-1]]))
        path.closeSubpath()
        p.fillPath(path, color)

    def paint_marks(self, p, top, th, plot_w):
        """Gaps and the A-B span under the waveform."""
        w = self.window
        store, view, c = w.store, w.view, w.palette_colors
        gap = QColor(c["critical"])
        gap.setAlpha(60)
        right = PANEL_W + plot_w
        for a, b in store.missing:
            x0, x1 = w.x_of(a - 0.5), w.x_of(b - 0.5)
            if x1 >= PANEL_W and x0 <= right:
                p.fillRect(QRectF(x0, top, max(2.0, x1 - x0), th - 1), gap)
        if view.selection:
            a, b = (w.x_of(r) for r in view.selection)
            shade = QColor(c["cursor"])
            shade.setAlpha(22)
            p.fillRect(QRectF(a, top, max(1.0, b - a), th - 1), shade)

    def paint_lines(self, p, top, th):
        """The cursors and the playhead over the waveform."""
        w = self.window
        view, c = w.view, w.palette_colors
        p.setPen(QPen(c["cursor"], 1, Qt.PenStyle.DashLine))
        for _, row in w.ruler.flags():
            x = round(w.x_of(row))
            p.drawLine(QPointF(x, top), QPointF(x, top + th - 1))
        if view.playhead is not None:
            p.fillRect(QRectF(w.x_of(view.playhead) - 0.5, top, 2, th - 1), c["accent"])

    def link_marks(self):
        """(first row, end row, label, color name) for each gap."""
        return [(a, b, "%d missing" % (b - a), "critical") for a, b in self.window.store.missing]

    def paint_link_row(self, p, top, plot_w, majors):
        w = self.window
        store, c = w.store, w.palette_colors
        bold, small, small_bold = self.fonts()
        self.paint_header(p, top, LINK_H, c["text2"], False)
        self.paint_tag(p, QRectF(12, top + 11, 28, 18), c["text2"], "Q", small_bold)
        p.setFont(bold)
        p.setPen(c["text"])
        p.drawText(QPointF(48, top + 19), "Link")
        p.setFont(small)
        p.setPen(c["text2"])
        errors = error_count(w.capture)
        p.drawText(QPointF(48, top + 33), "%d gap%s · %d error%s" % (
            len(store.missing), "" if len(store.missing) == 1 else "s",
            errors, "" if errors == 1 else "s"))
        right = PANEL_W + plot_w
        p.save()
        p.setClipRect(PANEL_W, top, plot_w, LINK_H)
        p.fillRect(PANEL_W, top, plot_w, LINK_H, c["panel"])
        for x in majors:
            p.fillRect(QRectF(x, top, 1, LINK_H), c["grid"])
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.marks = []
        free_from = -1e9
        metrics = p.fontMetrics()
        for a, b, label, color in self.link_marks():
            x0, x1 = w.x_of(a - 0.5), w.x_of(b - 0.5)
            if x1 < PANEL_W - 8 or x0 > right:
                continue
            box = QRectF(x0, top + 10, max(7.0, x1 - x0), 20)
            self.marks.append((box.left(), box.right(), label, a))
            fill = c[color]
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(fill)
            p.drawRoundedRect(box, 4, 4)
            text_w = metrics.horizontalAdvance(label)
            if box.width() >= text_w + 10:
                p.setPen(ink_for(fill))
                p.drawText(box, Qt.AlignmentFlag.AlignCenter, label)
                free_from = box.right()
            elif box.left() > free_from + 4:
                p.setPen(c["text"])
                p.drawText(QRectF(box.right() + 4, box.top(), text_w + 4, box.height()),
                           Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)
                free_from = box.right() + text_w + 8
        p.restore()

    # ------------------------------------------------------------ input

    def press(self, x, modifiers):
        w = self.window
        if w.store is None:
            return
        row = w.row_of(x)
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        if shift and (w.view.selection or w.view.cursor is not None):
            a, b = w.view.selection or (w.view.cursor, w.view.cursor)
            self.anchor = b if abs(row - a) < abs(row - b) else a
            w.view.selection = (min(self.anchor, row), max(self.anchor, row))
            w.view.cursor = w.view.selection[0]
        else:
            self.anchor = row
            w.view.cursor = row
            w.view.selection = None
        self.press_x = x
        w.view_changed()

    def drag(self, x):
        w = self.window
        if self.anchor is None or w.store is None:
            return
        if abs(x - self.press_x) < 3 and w.view.selection is None:
            return
        row = w.row_of(x)
        w.view.selection = (min(self.anchor, row), max(self.anchor, row))
        w.view.cursor = w.view.selection[0]
        w.view_changed()

    def mousePressEvent(self, event):
        w = self.window
        x, y = event.position().x(), event.position().y()
        if w.store is None:
            return
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            # Grab the tracks: sideways pans time, up and down scrolls the
            # channels. The canvas moves as they scroll, so y is global.
            self.pan = (x, w.view.t0, event.globalPosition().y(),
                        w.scroll.verticalScrollBar().value())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if x < PANEL_W:
            track = int(y // w.view.track_h)
            if track < w.store.nch:
                w.choose_track(track, event.modifiers())
            return
        if y >= w.store.nch * w.view.track_h:
            self.jump_to_event(x)
            return
        self.press(x, event.modifiers())

    def mouseMoveEvent(self, event):
        w = self.window
        x, y = event.position().x(), event.position().y()
        if self.pan is not None:
            x0, t0, y0, top = self.pan
            # A drag up or down a pixel or two off straight leaves the time
            # alone, so it doesn't stop the view following a recording.
            if abs(x - x0) >= 3 or w.view.t0 != t0:
                w.view.follow = False
                w.view.t0 = t0 - (x - x0) * w.view.spp
                w.view_changed()
            w.scroll.verticalScrollBar().setValue(int(round(top - (event.globalPosition().y() - y0))))
        elif event.buttons() & Qt.MouseButton.LeftButton:
            self.drag(x)
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor if x < PANEL_W
                           else Qt.CursorShape.CrossCursor)
        w.hover(x, y)
        if w.store is not None and y >= w.store.nch * w.view.track_h:
            label = next((m[2] for m in self.marks if m[0] - 3 <= x <= m[1] + 3), None)
            if label:
                QToolTip.showText(event.globalPosition().toPoint(), label, self)
            else:
                QToolTip.hideText()

    def mouseReleaseEvent(self, event):
        self.anchor = None
        if self.pan is not None and not event.buttons() & (Qt.MouseButton.RightButton |
                                                           Qt.MouseButton.MiddleButton):
            self.pan = None
            self.setCursor(Qt.CursorShape.CrossCursor)

    def leaveEvent(self, event):
        self.window.hover(None, None)

    def mouseDoubleClickEvent(self, event):
        if event.position().x() >= PANEL_W and event.button() == Qt.MouseButton.LeftButton:
            self.window.select_all()

    def jump_to_event(self, x):
        w = self.window
        marks = [a for a, _ in w.store.missing]
        if not marks:
            return
        nearest = min(marks, key=lambda r: abs(w.x_of(r) - x))
        if abs(w.x_of(nearest) - x) <= 8:
            w.place_cursor(nearest)

    def wheelEvent(self, event):
        w = self.window
        mods = event.modifiers()
        pixel, delta = event.pixelDelta(), event.angleDelta()
        # Use pixel deltas from trackpads, else wheel angle (120 per notch).
        dx = pixel.x() if not pixel.isNull() else delta.x() / 3
        dy = pixel.y() if not pixel.isNull() else delta.y() / 3
        x = event.position().x()
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        if x < PANEL_W and not ctrl:
            event.ignore()  # Over the names the scroll area scrolls the channels.
            return
        if mods & Qt.KeyboardModifier.ShiftModifier:
            w.scroll_by(-(dx or dy))  # Some systems turn Shift-wheel into a sideways delta.
        elif ctrl or (dy and abs(dy) >= abs(dx)):
            w.zoom(math.pow(1.004, -dy), x)
        elif dx:
            w.scroll_by(-dx)
        event.accept()

    def event(self, event):
        if event.type() == QEvent.Type.NativeGesture and \
                event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
            self.window.zoom(1 / (1 + event.value()), event.position().x())
            return True
        return super().event(event)


def field(caption, widget):
    """A toolbar control with a small caption above it."""
    box = QWidget()
    layout = QVBoxLayout(box)
    layout.setContentsMargins(2, 0, 2, 0)
    layout.setSpacing(1)
    label = QLabel(caption)
    label.setObjectName("caption")
    layout.addWidget(label)
    layout.addWidget(widget)
    return box


def _is_text_edit_shortcut(event):
    """True when a key event belongs to a focused text/number input rather
    than MainWindow's global playback/navigation shortcuts."""
    key = event.key()
    mods = event.modifiers()
    cmd_mods = mods & (Qt.KeyboardModifier.ControlModifier |
                       Qt.KeyboardModifier.AltModifier |
                       Qt.KeyboardModifier.MetaModifier)
    if key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
               Qt.Key.Key_Home, Qt.Key.Key_End, Qt.Key.Key_Backspace,
               Qt.Key.Key_Delete, Qt.Key.Key_Return, Qt.Key.Key_Enter,
               Qt.Key.Key_Escape, Qt.Key.Key_Space):
        if not (mods & (Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier)):
            return True
    if not cmd_mods and event.text():
        return True
    if mods == Qt.KeyboardModifier.ControlModifier and key in (
            Qt.Key.Key_A, Qt.Key.Key_C, Qt.Key.Key_V, Qt.Key.Key_X,
            Qt.Key.Key_Z, Qt.Key.Key_Y):
        return True
    return False


class SlotsEdit(QLineEdit):
    """Toolbar slots input that keeps text-editing keys from triggering window
    shortcuts (R, Space, Left/Right, Home/End, Ctrl+A, Esc)."""

    def __init__(self, text="0-7", parent=None):
        super().__init__(text, parent)
        self._last_valid = text
        self.setPlaceholderText("0-7 or all")
        self.setProperty("state", "default")

    def event(self, event):
        if event.type() == QEvent.Type.ShortcutOverride and _is_text_edit_shortcut(event):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            cleaned = self.text().strip()
            if cleaned != self.text():
                self.setText(cleaned)
            self.clearFocus()
            return
        if event.key() == Qt.Key.Key_Escape:
            try:
                pc.parse_mics(self.text().strip(), 32)
            except ValueError:
                self.setText(self._last_valid)
            self.clearFocus()
            return
        super().keyPressEvent(event)


def gain_summary(gains, mic_count):
    """The Gain button's text for `gains` of mics 0 .. mic_count - 1."""
    values = set((list(gains) + [pc.GAIN_UNITY] * mic_count)[:mic_count])
    if values == {pc.GAIN_UNITY}:
        return "0 dB"
    if len(values) > 1:
        return "Per mic"
    gain = values.pop()
    return pc.fmt_gain(gain) if gain else "Mute"


class GainDialog(QDialog):
    """Gain of each physical FPGA mic in dB: a box per mic, one
    that sets them all, and a reset to 0 dB. The step below GAIN_MIN_DB is
    Mute. gains() gives Q4.12 values; a box left as it was keeps its mic's
    value exactly."""

    TOP_DB = math.floor(pc.GAIN_MAX_DB * 100) / 100  # +24.08: 65535.

    def __init__(self, window, gains, mic_count, live=None):
        super().__init__(window)
        self.setWindowTitle("Live gain" if live else "Gain")
        self.original = (list(gains) + [pc.GAIN_UNITY] * mic_count)[:mic_count]
        self.mute_boxes = []
        info = live or window.port_info.get(window.port_box.currentData(), {})
        soft_mute = info.get("audio_caps", 0) & 0x2000 or window.mute
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        note = QLabel("Gain of each mic for the next capture. The FPGA applies it before the clip "
                      "and the 16-bit rounding: 0 dB is ×1, +%.2f dB the most; the step below "
                      "%d dB mutes." % (self.TOP_DB, GAIN_MIN_DB))
        note.setObjectName("caption")
        note.setWordWrap(True)
        if live:
            note.setText("Physical microphones" + ("  |  Calibration: " + live["cal"] if live.get("cal") else ""))
        layout.addWidget(note)
        row = QHBoxLayout()
        self.all_box = self.spin_box()
        if len(set(self.original)) == 1:
            self.all_box.setValue(self.shown_db(self.original[0]))
        set_all = QPushButton("Set All")
        set_all.setToolTip("Give every mic the gain on the left")
        set_all.clicked.connect(self.set_all)
        reset = QPushButton("Reset to 0 dB")
        reset.setToolTip("Give every mic 0 dB (×1)")
        reset.clicked.connect(self.reset)
        for button in (set_all, reset):
            button.setAutoDefault(False)  # Return accepts the dialog.
        row.addWidget(QLabel("All mics"))
        row.addWidget(self.all_box)
        row.addWidget(set_all)
        row.addStretch(1)
        row.addWidget(reset)
        layout.addLayout(row)
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        columns = 2 if mic_count <= 16 else 4
        rows = -(-mic_count // columns)
        self.boxes = []
        for mic, gain in enumerate(self.original):
            color = window.mic_color(mic)
            tag = QLabel(str(mic))  # As on the channel names.
            tag.setFixedSize(28, 18)
            tag.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tag.setStyleSheet("background: %s; color: %s; border-radius: 4px; font-weight: bold;"
                              % (color.name(), ink_for(color).name()))
            box = self.spin_box()
            box.setValue(self.shown_db(gain))
            column = (4 if soft_mute else 3) * (mic // rows)
            grid.addWidget(tag, mic % rows, column)
            grid.addWidget(box, mic % rows, column + 1)
            if soft_mute:
                mute = QCheckBox("Mute")
                mute.setToolTip("Physical mic %d: preserve gain and slot, ramp for 256 frames live" % mic)
                mute.setChecked(bool(window.mute & (1 << mic)))
                self.mute_boxes.append(mute)
                grid.addWidget(mute, mic % rows, column + 2)
            if mic // rows:
                grid.setColumnMinimumWidth(column - 1, 12)  # Between the groups.
            self.boxes.append(box)
        self.shown = [box.value() for box in self.boxes]
        self.all_box.valueChanged.connect(self.set_all)
        layout.addLayout(grid)
        if live:
            controls = QHBoxLayout()
            self.ramp = QComboBox()
            self.ramp.addItem("Step", 0)
            if live["live_gain"] == 2:
                for frames in (64, 256, 1024):
                    ms = 1000 * frames / pc.RATES_HZ[live["rate"]]
                    self.ramp.addItem("%d frames (%.2f ms)" % (frames, ms), frames)
                self.ramp.setCurrentIndex(2)
            controls.addWidget(QLabel("Transition"))
            controls.addWidget(self.ramp)
            controls.addStretch(1)
            layout.addLayout(controls)
            self.result = QLabel("Ready")
            self.result.setWordWrap(True)
            layout.addWidget(self.result)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Apply |
                                       QDialogButtonBox.StandardButton.Close)
            self.apply_button = buttons.button(QDialogButtonBox.StandardButton.Apply)
            self.apply_button.clicked.connect(window.apply_live_gain)
            if self.mute_boxes:
                self.apply_button.setText("Apply gain")
                self.mute_button = buttons.addButton("Apply mute", QDialogButtonBox.ButtonRole.ActionRole)
                self.mute_button.clicked.connect(window.apply_live_mute)
            buttons.rejected.connect(self.reject)
            layout.addWidget(buttons)
            return
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def spin_box(self):
        box = QDoubleSpinBox()
        box.setDecimals(2)
        box.setRange(GAIN_MIN_DB - 0.01, self.TOP_DB)  # The bottom value is Mute.
        box.setSingleStep(0.5)
        box.setSuffix(" dB")
        box.setSpecialValueText("Mute")
        box.setAlignment(Qt.AlignmentFlag.AlignRight)
        box.setToolTip("%d to +%.2f dB; step below %d dB, or type Mute, to mute" % (
            GAIN_MIN_DB, self.TOP_DB, GAIN_MIN_DB))
        return box

    @staticmethod
    def shown_db(gain):
        """A box's value for a Q4.12 gain: its bottom for mute, else the
        gain's dB, no lower than GAIN_MIN_DB."""
        if not gain:
            return GAIN_MIN_DB - 0.01
        return max(GAIN_MIN_DB, round(pc.gain_to_db(gain), 2))

    def set_all(self):
        for box in self.boxes:
            box.setValue(self.all_box.value())

    def reset(self):
        self.all_box.setValue(0.0)
        for box in self.boxes:
            box.setValue(0.0)

    def mute_mask(self):
        return sum(1 << i for i, box in enumerate(self.mute_boxes) if box.isChecked())

    def gains(self):
        """Q4.12 gain of each mic, mic 0 first."""
        gains = []
        for box, shown, gain in zip(self.boxes, self.shown, self.original):
            value = box.value()
            if value != shown:
                gain = 0 if value <= box.minimum() else pc.gain_from_db(value)
            gains.append(gain)
        return gains


def dc_label(hz):
    return "%d Hz" % hz if hz else "Off"


class FlashDialog(QDialog):
    """A confirmed write is independent of accepting the routing dialog."""

    def __init__(self, parent, flash=None, cal_id=""):
        super().__init__(parent)
        if hasattr(parent, "cal_mode"):
            self.routing = parent
            self.window_ui = parent.parent()
            flash = parent.flash
            cal_id = parent.cal_edit.text()
        else:
            self.routing = None
            self.window_ui = parent
            if flash is None:
                flash = (parent.port_info.get(parent.port_box.currentData()) or {}).get("flash", {})
            if not cal_id and parent.calibration and parent.calibration != "off":
                cal_id = parent.calibration
        self.port = self.window_ui.port_box.currentData()
        self.setWindowTitle("User Flash calibration")
        layout = QVBoxLayout(self)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Mic", "Gain Q4.12", "Gain dB", "Inverted"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumWidth(440)
        layout.addWidget(self.table)
        self.key = QLineEdit(cal_id)
        self.key.setPlaceholderText("Installed SD calibration ID")
        layout.addWidget(self.key)
        row = QHBoxLayout()
        self.write_btn = QPushButton("Write to Flash")
        self.restore_btn = QPushButton("Restore factory")
        for button, callback in ((self.write_btn, self.commit),
                                 (self.restore_btn, lambda: self.commit(True)),
                                 (QPushButton("Refresh"), self.refresh),
                                 (QPushButton("Close"), self.accept)):
            button.setAutoDefault(False)
            button.clicked.connect(callback)
            row.addWidget(button)
        layout.addLayout(row)
        self.key.textChanged.connect(self.update_buttons)
        self.display(flash)

    def display(self, flash):
        self.flash = flash
        if self.routing is not None:
            self.routing.flash = flash
        state = flash.get("state", "unavailable")
        active = flash.get("active") or "None"
        factory = flash.get("factory") or "None"
        self.status.setText(f"{state.upper()}    Slot {flash.get('slot', '-')}    "
                            f"Generation {flash.get('generation', '-')}\n"
                            f"Active: {active}\nFactory: {factory}")
        gains = flash.get("gain", [])
        self.table.setRowCount(len(gains))
        for i, q in enumerate(gains):
            db = "%.2f" % (20 * math.log10(q / pc.GAIN_UNITY)) if q else "Absent"
            invert = "Yes" if flash["invert"] & (1 << i) else "No"
            for col, value in enumerate((i, q, db, invert)):
                self.table.setItem(i, col, QTableWidgetItem(str(value)))
        self.update_buttons()

    def update_buttons(self):
        ok = self.flash.get("state") in ("ready", "empty", "mismatch")
        factory = self.flash.get("factory")
        self.restore_btn.setEnabled(ok and bool(factory) and factory != self.flash.get("active"))
        self.write_btn.setText("Write to Flash" if factory else "Set factory")
        self.write_btn.setEnabled(ok and bool(self.key.text().strip()))

    def refresh(self):
        info = self.window_ui.query_info()
        self.display((info or {}).get("flash", {}))

    def commit(self, restore=False):
        try:
            key = pc.validate_calibration_id(self.flash["factory"] if restore else self.key.text().strip())
        except ValueError as error:
            QMessageBox.warning(self, "Calibration ID", str(error))
            return
        action = "Restore factory calibration" if restore else (
            "Update active calibration" if self.flash.get("factory") else "Set permanent factory baseline")
        if QMessageBox.question(self, "User Flash", f"{action} on {self.port}?\n{key}",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            link = (self.window_ui.link_factory or pc.open_port)(self.port)
            try:
                info = pc.update_flash(link, self.flash, key, restore)
            finally:
                link.close()
        except Exception as error:
            self.display({})
            QMessageBox.warning(self, "User Flash", str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.window_ui.port_info[self.port] = info
        self.display(info["flash"])
        if self.routing is not None:
            self.routing.cal_mode.setCurrentIndex(0)
        else:
            self.window_ui.calibration = None
            self.window_ui.update_input_controls()
        self.key.clear()
        self.status.setText("Verified\n" + self.status.text())


class DelayDialog(QDialog):
    """Values follow physical inputs, never the editable slot permutation."""

    def __init__(self, parent, flash=None, delay=None, use_flash_default=None):
        super().__init__(parent)
        if hasattr(parent, "cal_mode"):
            self.routing = parent
            self.window_ui = parent.parent()
            flash = parent.flash
            delay = parent.delay
            use_flash_default = parent.cal_mode.currentIndex() == 0
        else:
            self.routing = None
            self.window_ui = parent
            if flash is None:
                flash = (parent.port_info.get(parent.port_box.currentData()) or {}).get("flash", {})
            count = len(flash.get("delay", []))
            if delay is None:
                delay = parent.delay if parent.delay and len(parent.delay) == count else None
            if use_flash_default is None:
                use_flash_default = parent.calibration is None
        self.flash = flash
        self.result_delay = delay
        self.setWindowTitle("Physical mic delay")
        layout = QVBoxLayout(self)
        self.override = QCheckBox("Override calibration delays")
        self.override.setChecked(delay is not None)
        layout.addWidget(self.override)
        grid = QGridLayout()
        layout.addLayout(grid)
        self.spins = []
        stored = flash["delay"]
        default = stored if use_flash_default else [0] * len(stored)
        for mic, tap in enumerate(delay or default):
            col, row = (mic // 8) * 4, mic % 8 + 1
            if row == 1:
                for i, title in enumerate(("Mic", "Ticks", "us")):
                    grid.addWidget(QLabel(title), 0, col + i)
                if col:
                    grid.setColumnMinimumWidth(col - 1, 12)
            spin = QSpinBox()
            spin.setRange(0, 63)
            spin.setValue(tap)
            spin.setAccessibleName("Physical mic %d delay in PDM ticks" % mic)
            us = QLabel("%.3f" % (tap / 2.4))
            us.setMinimumWidth(us.fontMetrics().horizontalAdvance("26.250"))
            spin.valueChanged.connect(lambda t, label=us: label.setText("%.3f" % (t / 2.4)))
            grid.addWidget(QLabel(str(mic)), row, col)
            grid.addWidget(spin, row, col + 1)
            grid.addWidget(us, row, col + 2)
            self.spins.append(spin)
        self.zero = QPushButton("Zero all")
        self.zero.clicked.connect(lambda: self.set_values([0] * len(stored)))
        self.save = QPushButton("Save to User Flash...")
        self.save.setAutoDefault(False)
        self.save.clicked.connect(self.persist)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.addButton(self.zero, QDialogButtonBox.ButtonRole.ResetRole)
        buttons.addButton(self.save, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.default = default
        self.override.toggled.connect(self.toggle)
        self.toggle(self.override.isChecked())

    def set_values(self, taps):
        for spin, value in zip(self.spins, taps):
            spin.setValue(value)

    def toggle(self, enabled):
        if not enabled:
            self.set_values(self.default)
        for control in [*self.spins, self.zero, self.save]:
            control.setEnabled(enabled)

    def values(self):
        return [spin.value() for spin in self.spins]

    def persist(self):
        window = self.window_ui
        port = window.port_box.currentData()
        if QMessageBox.question(self, "User Flash", "Replace physical delays on %s?" % port,
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            link = (window.link_factory or pc.open_port)(port)
            try:
                info = pc.save_delay(link, self.flash, self.values())
            finally:
                link.close()
        except Exception as error:
            QMessageBox.warning(self, "User Flash", str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
        window.port_info[port] = info
        self.flash = info["flash"]
        if self.routing is not None:
            self.routing.flash = info["flash"]
            self.routing.cal_mode.setCurrentIndex(0)
        else:
            window.calibration = None
        self.override.setChecked(False)
        self.accept()

    def accept(self):
        self.result_delay = self.values() if self.override.isChecked() else None
        if self.routing is not None:
            self.routing.delay = self.result_delay
        else:
            self.window_ui.delay = self.result_delay
            self.window_ui.update_input_controls()
        super().accept()


class ShortcutsDialog(QDialog):
    """Reference sheet of keyboard and mouse shortcuts, adapted to the host OS."""

    SECTIONS = (
        ("File", (
            ("Open Capture", "Ctrl+O"),
            ("Save Capture As", "Ctrl+S"),
            ("Export Playing Channels as WAV", "Ctrl+Shift+E"),
            ("Quit", "Ctrl+Q"),
        )),
        ("Capture & Device", (
            ("Start / Stop Capture", "R"),
            ("Play / Stop Playback", "Space"),
            ("Gain & Mute", "Ctrl+G"),
            ("DC Blocker, Routing & Calibration", "Ctrl+Shift+R"),
            ("Refresh Capturers", "F5"),
            ("Device Info", "Ctrl+I"),
        )),
        ("Navigation & View", (
            ("Zoom In", "Ctrl+1, Ctrl+=, Wheel"),
            ("Zoom Out", "Ctrl+3, Ctrl+-, Wheel"),
            ("Fit to Window", "Ctrl+F"),
            ("Zoom to A-B Selection", "Ctrl+E"),
            ("Pan Left / Right", "Left / Right, Shift+Wheel, Middle-drag"),
            ("Fit Channels to Window", "Ctrl+Shift+F"),
            ("Taller / Shorter Channels", "Ctrl+Up / Ctrl+Down"),
            ("Measure Panel", "Ctrl+Shift+M"),
            ("Spectrum Panel", "Ctrl+Shift+S"),
        )),
        ("Selection & Cursors", (
            ("Select All", "Ctrl+A"),
            ("Clear Selection", "Esc"),
            ("Choose All Channels to Play", "Ctrl+Shift+A"),
            ("Cursor to Start / End", "Home / End"),
            ("Place Cursor A / Select A-B", "Click / Drag"),
            ("Move Nearer Cursor", "Shift+Click"),
            ("Choose Channels to Play", "Click name (Ctrl+Click toggle, Shift+Click range)"),
        )),
    )

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        rows = sum(1 + len(items) for _, items in self.SECTIONS)
        table = self.table = QTableWidget(rows, 2)
        table.setHorizontalHeaderLabels(["Action", "Shortcut"])
        table.verticalHeader().hide()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        table.setShowGrid(False)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        bold = QFont(table.font())
        bold.setBold(True)
        row = 0
        for heading, items in self.SECTIONS:
            head_item = QTableWidgetItem(heading.upper())
            head_item.setFont(bold)
            table.setItem(row, 0, head_item)
            table.setItem(row, 1, QTableWidgetItem(""))
            row += 1
            for label, keys in items:
                table.setItem(row, 0, QTableWidgetItem("  " + label))
                key_item = QTableWidgetItem(mod_shortcut(keys))
                key_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row, 1, key_item)
                row += 1
        table.resizeRowsToContents()
        table.setMinimumHeight(min(520, table.horizontalHeader().height() +
                                   sum(table.rowHeight(r) for r in range(rows)) + 8))
        layout.addWidget(table)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.accept)
        layout.addWidget(buttons)


class RoutingDialog(QDialog):
    """A source change exchanges slots, keeping the map a permutation."""

    def __init__(self, window, count, dc_block, channel_map, info, exclude):
        super().__init__(window)
        self.setWindowTitle("DC blocker, channel map and calibration")
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("DC blocker"))
        self.dc_box = QComboBox()
        for hz in pc.DC_HZ:
            self.dc_box.addItem(dc_label(hz), hz)
        self.dc_box.setCurrentIndex(pc.DC_HZ.index(dc_block))
        row.addWidget(self.dc_box)
        row.addStretch()
        reset = QPushButton("Reset map")
        reset.setAutoDefault(False)
        reset.clicked.connect(self.reset_map)
        row.addWidget(reset)
        layout.addLayout(row)
        status = QLabel("Disconnected: " + pc.disconnected_text(info))
        status.setWordWrap(True)
        status.setToolTip("Physical inputs with extreme PDM density for three windows")
        layout.addWidget(status)
        self.exclude_box = QCheckBox("Exclude disconnected mics")
        self.exclude_box.setChecked(exclude)
        self.exclude_box.setToolTip("Scan again before recording and skip affected output slots")
        layout.addWidget(self.exclude_box)
        settings = QGridLayout()
        self.flash = info.get("flash", {})
        self.delay = window.delay if window.delay and len(window.delay) == count else None
        self.delay_button = QPushButton("Mic delays...")
        self.delay_button.setAutoDefault(False)
        self.delay_button.setEnabled(len(self.flash.get("delay", [])) == count)
        self.delay_button.clicked.connect(self.open_delay)
        row.insertWidget(3, self.delay_button)
        self.cal_mode = QComboBox()
        self.cal_mode.addItems(["Auto (User Flash)", "SD profile", "Off"])
        self.cal_mode.setCurrentIndex(2 if window.calibration == "off" else 1 if window.calibration else 0)
        self.flash_button = QPushButton("User Flash...")
        self.flash_button.setAutoDefault(False)
        self.flash_button.clicked.connect(self.open_flash)
        settings.addWidget(QLabel("Calibration"), 0, 0)
        settings.addWidget(self.cal_mode, 0, 1)
        settings.addWidget(self.flash_button, 0, 2)
        self.cal_edit = QLineEdit(window.calibration if self.cal_mode.currentIndex() == 1 else "")
        self.cal_edit.setEnabled(self.cal_mode.currentIndex() == 1)
        self.cal_mode.currentIndexChanged.connect(lambda i: self.cal_edit.setEnabled(i == 1))
        self.cal_edit.setPlaceholderText("Installed SD calibration ID")
        self.cal_edit.setClearButtonEnabled(True)
        self.cal_edit.setToolTip("Installed board serial and CRC32 from pdm_calibrate.py")
        self.invert_edit = QLineEdit(hex(window.polarity))
        self.invert_edit.setToolTip("Physical mic mask, XOR with the installed polarity mask")
        for i, (label, edit) in enumerate((("Calibration ID", self.cal_edit),
                                           ("Invert mask", self.invert_edit))):
            settings.addWidget(QLabel(label), i + 1, 0)
            settings.addWidget(edit, i + 1, 1, 1, 2)
        layout.addLayout(settings)

        processing = QHBoxLayout()
        self.fir_box = QComboBox()
        self.fir_box.addItems(list(FIR_NAMES))
        self.fir_box.setCurrentIndex(window.fir)
        self.agc_box = QComboBox()
        for db in pc.AGC_TARGETS:
            self.agc_box.addItem("-%d dBFS" % db if db else "Off", db)
        self.agc_box.setCurrentIndex(pc.AGC_TARGETS.index(window.agc))
        self.spike_box = QSpinBox()
        self.spike_box.setRange(0, 32768)
        self.spike_box.setSpecialValueText("Off")
        self.spike_box.setValue(1024 if window.spike is None else window.spike)
        self.spike_box.setToolTip("Minimum step on both sides of an extremum, in S16 units")
        for text, control in (("FIR", self.fir_box), ("AGC", self.agc_box), ("Spike", self.spike_box)):
            processing.addWidget(QLabel(text))
            processing.addWidget(control)
        layout.addLayout(processing)
        hardware = QHBoxLayout()
        caps = info.get("audio_caps", 0)
        self.limit_box = QSpinBox()
        self.limit_box.setRange(0, 32767)
        self.limit_box.setSpecialValueText("Off")
        self.limit_box.setValue(window.limit)
        self.limit_box.setToolTip("Linked peak ceiling in S16 units before host AGC")
        self.limit_box.setEnabled(bool(caps & 0x4000 or window.limit))
        hardware.addWidget(QLabel("Limiter"))
        hardware.addWidget(self.limit_box)
        self.phase_boxes = []
        for edge, shift in (("L / even", 0), ("R / odd", 4)):
            box = QSpinBox()
            box.setRange(5, 9)
            box.setValue(((window.phase or 0x88) >> shift) & 15)
            box.setToolTip("PDM sampling offset in 48 MHz ticks (20.83 ns), default 8")
            box.setEnabled(bool(caps & 0x8000 or window.phase))
            hardware.addWidget(QLabel("RX " + edge))
            hardware.addWidget(box)
            self.phase_boxes.append(box)
        layout.addLayout(hardware)

        self.mapping = list(range(count))
        if len(channel_map) <= count:
            self.mapping[:len(channel_map)] = channel_map
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        self.boxes = []
        for slot, source in enumerate(self.mapping):
            col = (slot // 8) * 3
            if slot % 8 == 0:
                grid.addWidget(QLabel("Slot"), 0, col)
                grid.addWidget(QLabel("Physical mic"), 0, col + 1)
                if col:
                    grid.setColumnMinimumWidth(col - 1, 8)
            label = QLabel(str(slot))
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            box = QComboBox()
            box.setAccessibleName("Source for slot %d" % slot)
            box.setToolTip("Selecting another mic exchanges the two slots")
            for mic in range(count):
                warning = " !" if info.get("disconnected", 0) >> mic & 1 else ""
                box.addItem("%d   Lane %d %s%s" % (mic, mic // 2, "R" if mic % 2 else "L", warning))
            box.setCurrentIndex(source)
            box.currentIndexChanged.connect(lambda mic, s=slot: self.swap(s, mic))
            self.boxes.append(box)
            grid.addWidget(label, slot % 8 + 1, col)
            grid.addWidget(box, slot % 8 + 1, col + 1)
        layout.addLayout(grid)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def open_delay(self):
        dialog = DelayDialog(self)
        dialog.exec()
        dialog.deleteLater()

    def open_flash(self):
        dialog = FlashDialog(self)
        dialog.exec()
        dialog.deleteLater()

    def accept(self):
        try:
            mode = self.cal_mode.currentIndex()
            self.calibration = None if mode == 0 else "off" if mode == 2 else (
                pc.validate_calibration_id(self.cal_edit.text().strip()))
            self.polarity = int(self.invert_edit.text().strip() or "0", 0)
            if not 0 <= self.polarity < (1 << len(self.mapping)):
                raise ValueError("Inversion mask exceeds the physical mic count")
        except ValueError as error:
            QMessageBox.warning(self, "Calibration", str(error))
            return
        super().accept()

    def swap(self, slot, mic):
        other = self.mapping.index(mic)
        if slot != other:
            self.mapping[slot], self.mapping[other] = mic, self.mapping[slot]
            self.boxes[other].setCurrentIndex(self.mapping[other])

    def reset_map(self):
        for slot, box in enumerate(self.boxes):
            box.setCurrentIndex(slot)

    def channel_map(self):
        # Do not send an identity tail: before the first info reply the
        # dialog has 32 slots even when the board turns out to have 16.
        end = len(self.mapping)
        while end and self.mapping[end - 1] == end - 1:
            end -= 1
        return self.mapping[:end]


class MainWindow(QMainWindow):
    def __init__(self, link_factory=None):
        super().__init__()
        self.link_factory = link_factory
        # Kept between runs; on Windows in %APPDATA%\\pdm_capture.
        self.prefs = QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                               "pdm_capture", "pdm_capture_gui")
        self.capture = None
        self.store = None
        self.path = None
        self.recorder = None
        self.writer = None
        self.writer_text = ""
        self.runs_done = 0
        self.closing = None  # Thread closing the last capture file (Recorder.run).
        self.port_names = {}       # Port -> capturer name, from the USB IDs.
        self.port_info = {}        # Port -> the capturer's last 'info' header.
        # Q4.12 gain of mics 0, 1, 2, ... for the next capture (0 dB past the
        # list), set with the Gain dialog; kept for the session.
        self.gains = []
        self.gain_editor = None    # The open Gain dialog.
        self.pending_gain = None
        self.gain_id = 0
        self.dc_block = 0
        self.channel_map = []
        self.exclude_disconnected = False
        self.polarity, self.calibration = 0, None
        self.delay = None
        self.fir, self.spike, self.agc = 0, None, 0
        self.mute = self.limit = self.phase = 0
        self.routing_editor = None
        self.delay_editor = None
        self.flash_editor = None
        self.shortcuts_dialog = None
        self.status_seen = None    # The last 'S' status shown.
        self.view = ViewState()
        self.chosen = set()        # Channels picked for playback by clicking their names.
        self.chosen_anchor = None
        self.player = Player()
        self.dark = True
        self.palette_colors = theme_colors(True)
        self.hover_text = None
        self.levels_key, self.levels_time = None, 0.0
        self.setWindowTitle("PDM Capture")
        self.resize(1440, 900)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.ruler = Ruler(self)
        self.canvas = TracksCanvas(self)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.canvas)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.hbar = QScrollBar(Qt.Orientation.Horizontal)
        self.hbar.valueChanged.connect(self.hbar_moved)
        layout.addWidget(self.ruler)
        layout.addWidget(self.scroll, 1)
        layout.addWidget(self.hbar)
        self.setCentralWidget(central)

        self.build_actions()
        self.build_toolbar()
        self.build_measure_dock()
        self.spectrum_dock = SpectrumDock(self)
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.spectrum_dock)
        self.spectrum_dock.hide()
        self.spectrum_act = self.spectrum_dock.toggleViewAction()
        self.spectrum_act.setText("&Spectrum Panel")
        self.spectrum_act.setIconText("Spectrum")
        self.spectrum_act.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.spectrum_act.setToolTip(f"Live spectrum, waterfall, phase and coherence ({MOD_KEY}+Shift+S)")
        self.addAction(self.spectrum_act)
        self.toolbar.insertAction(self.info_act, self.spectrum_act)
        self.panels_menu.addAction(self.spectrum_act)
        self.build_status_bar()
        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self.tick)
        self.apply_theme(True)
        self.update_bandwidth()
        self.update_input_controls()
        self.canvas.resize_for_tracks()
        self.view_changed()

    # ------------------------------------------------------------ UI setup

    def action(self, text, slot, shortcut=None, checkable=False):
        act = QAction(text, self)
        if isinstance(shortcut, (list, tuple)):
            act.setShortcuts([QKeySequence(key) for key in shortcut])
        elif shortcut:
            act.setShortcut(QKeySequence(shortcut))
        act.setCheckable(checkable)
        act.triggered.connect(slot)
        self.addAction(act)
        return act

    def build_actions(self):
        menu = self.menuBar()

        # File
        file_menu = self.file_menu = menu.addMenu("&File")
        self.open_act = self.action("&Open Capture...", self.open_dialog, QKeySequence.StandardKey.Open)
        file_menu.addAction(self.open_act)
        self.recent_menu = file_menu.addMenu("Open &Recent")
        self.clear_recent_act = None
        self.rebuild_recent_menu()
        self.save_act = self.action("&Save Capture As...", self.save_as, QKeySequence.StandardKey.Save)
        file_menu.addAction(self.save_act)
        self.folder_act = self.action("Recordings &Folder...", self.choose_save_folder)
        file_menu.addAction(self.folder_act)
        self.show_save_folder()
        file_menu.addSeparator()
        export_menu = self.export_menu = file_menu.addMenu("&Export")
        self.export_act = self.action("&Playing Channels as WAV...",
                                      lambda: self.export(False), "Ctrl+Shift+E")
        self.export_each_act = self.action("&Each Channel as WAV...", lambda: self.export(True))
        self.export_mix_act = self.action("Playback &Mix as WAV...", self.export_mix)
        export_menu.addAction(self.export_act)
        export_menu.addAction(self.export_each_act)
        export_menu.addAction(self.export_mix_act)
        file_menu.addSeparator()
        self.quit_act = self.action("&Quit", self.close, QKeySequence.StandardKey.Quit)
        file_menu.addAction(self.quit_act)

        # Edit
        edit_menu = self.edit_menu = menu.addMenu("&Edit")
        self.select_all_act = self.action("Select &All", self.select_all, QKeySequence.StandardKey.SelectAll)
        self.clear_sel_act = self.action("C&lear Selection", self.clear_selection, "Esc")
        self.choose_all_act = self.action("Choose All &Channels to Play", self.choose_all_tracks,
                                          "Ctrl+Shift+A")
        self.cursor_start_act = self.action("Cursor to &Start", lambda: self.cursor_to(0), "Home")
        self.cursor_end_act = self.action("Cursor to &End", lambda: self.cursor_to(None), "End")
        edit_menu.addAction(self.select_all_act)
        edit_menu.addAction(self.clear_sel_act)
        edit_menu.addSeparator()
        edit_menu.addAction(self.choose_all_act)
        edit_menu.addSeparator()
        edit_menu.addAction(self.cursor_start_act)
        edit_menu.addAction(self.cursor_end_act)

        # Capture
        capture = self.capture_menu = menu.addMenu("&Capture")
        self.run_act = self.action("Start", self.toggle_run, "R")
        self.run_act.setToolTip("Start capturing (R); press again to stop")
        self.play_act = self.action("Play", self.toggle_play, "Space")
        self.play_act.setToolTip("Play from A to B, or from A to the end (Space)")
        capture.addAction(self.run_act)
        capture.addSeparator()
        capture.addAction(self.play_act)
        modes = self.playback_menu = capture.addMenu("Playback &Mode")
        self.playback_group = QActionGroup(self)
        for key, label, tip in PLAYBACK_MODES:
            action = modes.addAction(label)
            action.setCheckable(True)
            action.setData(key)
            action.setToolTip(tip)
            self.playback_group.addAction(action)

        # Device
        device_menu = self.device_menu = menu.addMenu("&Device")
        self.gain_act = self.action("&Gain && Mute...", self.edit_gains, "Ctrl+G")
        self.routing_act = self.action("&DC Blocker, Routing && Calibration...", self.edit_routing,
                                       "Ctrl+Shift+R")
        self.delay_act = self.action("Physical Mic &Delays...", self.edit_delays)
        self.flash_act = self.action("User &Flash Calibration...", self.edit_flash)
        self.refresh_act = self.action("&Refresh Capturers", self.refresh_ports, "F5")
        self.refresh_act.setToolTip("Look for capturers again (F5)")
        self.info_act = self.action("Device &Info...", self.device_info, "Ctrl+I")
        self.info_act.setIconText("Info")
        self.info_act.setToolTip(f"Read the FPGA's registers through the capturer ({MOD_KEY}+I)")
        device_menu.addAction(self.gain_act)
        device_menu.addAction(self.routing_act)
        device_menu.addAction(self.delay_act)
        device_menu.addAction(self.flash_act)
        device_menu.addSeparator()
        device_menu.addAction(self.refresh_act)
        device_menu.addAction(self.info_act)

        # View
        view = self.view_menu = menu.addMenu("&View")
        self.zoom_in_act = self.action("Zoom &In", lambda: self.zoom(0.5), ["Ctrl+1", "Ctrl+="])
        self.zoom_out_act = self.action("Zoom &Out", lambda: self.zoom(2.0), ["Ctrl+3", "Ctrl+-"])
        self.fit_view_act = self.action("&Fit to Window", self.fit, "Ctrl+F")
        self.zoom_sel_act = self.action("Zoom to &A-B", self.zoom_to_selection, "Ctrl+E")
        for act, short, tip in (
                (self.zoom_in_act, "Zoom In", f"Zoom in ({MOD_KEY}+1, {MOD_KEY}+=, or the wheel)"),
                (self.zoom_out_act, "Zoom Out", f"Zoom out ({MOD_KEY}+3, {MOD_KEY}+-)"),
                (self.fit_view_act, "Fit", f"Show the whole capture ({MOD_KEY}+F)"),
                (self.zoom_sel_act, "Zoom A-B", f"Zoom to the span between cursors A and B ({MOD_KEY}+E)")):
            act.setIconText(short)
            act.setToolTip(tip)
            view.addAction(act)
        self.pan_left_act = self.action("Pan &Left", lambda: self.scroll_by(-self.plot_width() / 8), "Left")
        self.pan_right_act = self.action("Pan &Right", lambda: self.scroll_by(self.plot_width() / 8), "Right")
        view.addAction(self.pan_left_act)
        view.addAction(self.pan_right_act)
        view.addSeparator()
        scale_menu = self.scale_menu = view.addMenu("&Vertical Scale")
        self.scale_group = QActionGroup(self)
        for mode, text in (("shared", "Shared Auto"), ("each", "Fit Each Channel"),
                           ("full", "PDM Full Scale")):
            action = QAction(text, self.scale_group, checkable=True)
            action.setData(mode)
            action.setChecked(self.view.vertical_scale == mode)
            scale_menu.addAction(action)
        self.scale_group.triggered.connect(self.set_vertical_scale)
        self.fit_tracks_act = self.action("Fit &Channels to Window", self.fit_tracks, "Ctrl+Shift+F")
        self.taller_act = self.action("&Taller Channels", lambda: self.track_height(1.25), "Ctrl+Up")
        self.shorter_act = self.action("&Shorter Channels", lambda: self.track_height(0.8), "Ctrl+Down")
        view.addAction(self.fit_tracks_act)
        view.addAction(self.taller_act)
        view.addAction(self.shorter_act)
        view.addSeparator()
        self.panels_menu = view.addMenu("&Panels")
        view.addSeparator()
        self.theme_act = self.action("&Dark Theme", lambda: self.apply_theme(self.theme_act.isChecked()),
                                     checkable=True)
        self.theme_act.setChecked(True)
        view.addAction(self.theme_act)

        # Help
        help_menu = self.help_menu = menu.addMenu("&Help")
        self.shortcuts_act = self.action("&Keyboard Shortcuts...", self.show_shortcuts, "F1")
        self.about_act = self.action("&About PDM Capture...", self.show_about)
        help_menu.addAction(self.shortcuts_act)
        help_menu.addSeparator()
        help_menu.addAction(self.about_act)

    def make_pill_button(self, min_width, slot):
        btn = QToolButton()
        btn.setObjectName("pill_button")
        btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        btn.setIconSize(QSize(14, 14))
        btn.setProperty("state", "default")
        btn.setMinimumWidth(min_width)
        btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        btn.clicked.connect(slot)
        return btn

    @staticmethod
    def set_pill_state(button, state):
        if button.property("state") != state:
            button.setProperty("state", state)
            button.style().unpolish(button)
            button.style().polish(button)
            button.update()

    def pill_icon_color(self, state):
        c = self.palette_colors
        return {
            "active": c["accent"],
            "warning": c["warning"],
            "live": c["good"],
            "error": c["critical"],
        }.get(state, c["text"])

    def refresh_pill_icons(self):
        self.routing_button.setIcon(make_icon(
            "routing", self.pill_icon_color(self.routing_button.property("state"))))
        self.gain_button.setIcon(make_icon(
            "gain", self.pill_icon_color(self.gain_button.property("state"))))

    def build_toolbar(self):
        bar = self.toolbar = QToolBar("Capture")
        bar.setObjectName("capture_bar")
        bar.setMovable(False)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        bar.setIconSize(QSize(22, 22))
        self.addToolBar(bar)
        bar.addAction(self.run_act)
        bar.addSeparator()

        self.port_box = QComboBox()
        self.port_box.setMinimumWidth(124)
        self.port_box.setToolTip("Capturer USB port: a K230 running pdm_array_usb.elf")
        self.refresh_button = QToolButton()
        self.refresh_button.setObjectName("icon_btn")
        self.refresh_button.setIconSize(QSize(14, 14))
        self.refresh_button.setToolTip("Look for capturers again (F5)")
        self.refresh_button.clicked.connect(self.refresh_ports)
        device = QWidget()
        row = QHBoxLayout(device)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(3)
        row.addWidget(self.port_box)
        row.addWidget(self.refresh_button)
        self.mode_box = QComboBox()
        self.mode_box.addItems(["Stream", "RAM snapshot"])
        self.rate_box = QComboBox()
        for hz in pc.RATES_HZ:
            self.rate_box.addItem("%d kHz" % (hz // 1000))
        self.rate_box.setCurrentIndex(4)
        self.format_box = QComboBox()
        for code in FORMAT_SHORT:
            self.format_box.addItem(FORMAT_SHORT[code], code)
            self.format_box.setItemData(self.format_box.count() - 1, pc.FORMAT_NAMES[code],
                                        Qt.ItemDataRole.ToolTipRole)
        self.mics_edit = SlotsEdit("0-15")
        self.mics_edit.setFixedWidth(72)
        self.mics_edit.setToolTip("Output slots to record after mapping, e.g. 0-7, 0,2,5 or all")
        self.routing_button = self.make_pill_button(96, self.edit_routing)
        self.routing_quick_menu = QMenu(self)
        self.routing_quick_menu.aboutToShow.connect(self.populate_routing_quick_menu)
        self.routing_button.setMenu(self.routing_quick_menu)
        self.gain_button = self.make_pill_button(74, self.edit_gains)
        self.gain_quick_menu = QMenu(self)
        self.gain_quick_menu.aboutToShow.connect(self.populate_gain_quick_menu)
        self.gain_button.setMenu(self.gain_quick_menu)
        self.duration_box = QComboBox()
        for seconds, label in DURATIONS:
            self.duration_box.addItem(label, seconds)
        self.duration_box.setToolTip("Capture length. Until stop: a stream runs until you press "
                                     "Stop, a snapshot until capturer RAM is full")
        self.load_meter = LoadMeter(self)
        for caption, widget in (("Capturer", device), ("Mode", self.mode_box),
                                ("Sample rate", self.rate_box), ("Format", self.format_box),
                                ("Slots", self.mics_edit), ("DSP / Route", self.routing_button),
                                ("Gain", self.gain_button),
                                ("Length", self.duration_box), ("Load", self.load_meter)):
            bar.addWidget(field(caption, widget))
        for box in (self.mode_box, self.rate_box, self.format_box):
            box.currentIndexChanged.connect(self.update_bandwidth)
        self.mics_edit.textChanged.connect(self.update_bandwidth)
        self.port_box.currentIndexChanged.connect(self.update_bandwidth)
        self.port_box.currentIndexChanged.connect(self.update_input_controls)
        bar.addSeparator()
        bar.addAction(self.play_act)
        bar.addAction(self.info_act)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        for act in (self.zoom_in_act, self.zoom_out_act, self.fit_view_act, self.zoom_sel_act):
            bar.addAction(act)
            # Icons only, as in logic analyzer tools; the tooltips name them.
            bar.widgetForAction(act).setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.refresh_ports()

    def build_measure_dock(self):
        dock = self.measure_dock = QDockWidget("Measure", self)
        dock.setObjectName("measure")
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable |
                         QDockWidget.DockWidgetFeature.DockWidgetMovable)
        body = QWidget()
        body.setMinimumWidth(270)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(12, 2, 12, 10)
        layout.setSpacing(4)

        def section(title):
            label = QLabel(title.upper())
            label.setObjectName("section")
            layout.addWidget(label)

        def grid(names):
            box = QGridLayout()
            box.setHorizontalSpacing(12)
            box.setVerticalSpacing(3)
            values = {}
            for i, name in enumerate(names):
                key = QLabel(name)
                key.setObjectName("caption")
                value = QLabel("–")
                value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                box.addWidget(key, i, 0)
                box.addWidget(value, i, 1)
                values[name] = value
            layout.addLayout(box)
            return values

        section("Cursors")
        self.cursor_fields = grid(["A", "B", "B − A", "1 / (B − A)", "Frames"])
        section("Playback")
        self.play_info = QLabel()
        self.play_info.setWordWrap(True)
        layout.addWidget(self.play_info)
        self.playback_mode = QComboBox()
        self.playback_mode.setAccessibleName("Playback mode")
        for key, label, tip in PLAYBACK_MODES:
            self.playback_mode.addItem(label, key)
            self.playback_mode.setItemData(self.playback_mode.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        self.playback_gains = {"raw": 0, "monitor": 23}
        self.playback_gain = QDoubleSpinBox()
        self.playback_gain.setDecimals(0)
        self.playback_gain.setRange(-24, 48)
        self.playback_gain.setSingleStep(6)
        self.playback_gain.setSuffix(" dB")
        self.playback_gain.setAccessibleName("Fixed playback gain")
        self.playback_gain.setToolTip("Fixed gain for playback and mix export only")
        self.playback_gain.valueChanged.connect(self.set_playback_gain)
        self.playback_group.triggered.connect(
            lambda act: self.playback_mode.setCurrentIndex(self.playback_mode.findData(act.data())))
        self.playback_mode.currentIndexChanged.connect(self.update_playback_mode)
        self.update_playback_mode()
        playback = QHBoxLayout()
        playback.addWidget(self.playback_mode, 1)
        playback.addWidget(self.playback_gain)
        layout.addLayout(playback)
        section("Capture")
        self.capture_fields = grid(["Mode", "Rate", "Format", "Mics", "Disconnected", "DC blocker",
                                    "Map", "Calibration", "Invert", "Frames", "Length", "Missing",
                                    "RX R/L", "Limiter", "Mute mask", "Epoch ticks", "Apply frame",
                                    "Errors", "Clipped mics", "FPGA drops", "FIFO peak", "Overrun", "USB"])
        self.capture_fields["USB"].setToolTip(
            "What the K230's USB link carried, as it measures it: the stream "
            "rate and the share of time spent writing, or the RAM upload rate")
        section("Levels")
        self.levels_note = QLabel()
        self.levels_note.setObjectName("caption")
        layout.addWidget(self.levels_note)
        table = self.level_table = QTableWidget(0, 5)
        table.setHorizontalHeaderLabels(["Mic", "Peak dBFS", "RMS dBFS", "DC", "Spikes"])
        table.horizontalHeaderItem(4).setToolTip("Cumulative FPGA count before linked AGC; 65535 saturates")
        table.horizontalHeaderItem(2).setToolTip("RMS of the AC part: the DC offset is removed")
        table.horizontalHeaderItem(3).setToolTip("Mean, as a percentage of PDM full scale")
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        table.setShowGrid(False)
        table.setWordWrap(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(table, 1)
        dock.setWidget(body)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.measure_act = dock.toggleViewAction()
        self.measure_act.setText("&Measure Panel")
        self.measure_act.setIconText("Measure")
        self.measure_act.setShortcut(QKeySequence("Ctrl+Shift+M"))
        self.measure_act.setToolTip(f"Show or hide the Measure panel ({MOD_KEY}+Shift+M)")
        self.addAction(self.measure_act)
        self.toolbar.addSeparator()
        self.toolbar.addAction(self.measure_act)
        self.panels_menu.addAction(self.measure_act)

    def build_status_bar(self):
        self.state_label = QLabel()
        self.stats_label = QLabel()
        self.position_label = QLabel()
        bar = self.statusBar()
        for label in (self.position_label, self.stats_label, self.state_label):
            bar.addPermanentWidget(label)
        self.state = ("Idle", "text2")

    def set_state(self, text, color):
        self.state = (text, color)
        self.state_label.setText('<span style="color:%s">●</span> %s  ' %
                                 (self.palette_colors[color].name(), text))

    def apply_theme(self, dark):
        self.dark = dark
        c = self.palette_colors = theme_colors(dark)
        app = QApplication.instance()
        if app.style().name().lower() != "fusion":
            app.setStyle("Fusion")
        app.setPalette(make_palette(c))
        self.setStyleSheet(stylesheet(c))
        self.spectrum_dock.apply_theme()
        self.refresh_icons()
        self.set_state(*self.state)
        self.levels_key = None
        for widget in (self.ruler, self.canvas, self.load_meter):
            widget.update()
        self.update_labels()

    def refresh_icons(self):
        c = self.palette_colors
        ink = c["text"]
        recording = self.recorder is not None
        self.run_act.setIcon(make_icon("stop" if recording else "start",
                                       c["critical"] if recording else c["good"]))
        self.play_act.setIcon(make_icon("stop" if self.player.playing() else "play", ink))
        for act, kind in ((self.info_act, "info"), (self.zoom_in_act, "zoom_in"),
                          (self.zoom_out_act, "zoom_out"), (self.fit_view_act, "fit"),
                          (self.zoom_sel_act, "zoom_sel"), (self.measure_act, "measure"),
                          (self.spectrum_act, "spectrum"), (self.open_act, "open"),
                          (self.save_act, "save"), (self.export_act, "export"),
                          (self.gain_act, "gain"), (self.routing_act, "routing"),
                          (self.delay_act, "delay"), (self.flash_act, "flash"),
                          (self.refresh_act, "refresh"), (self.shortcuts_act, "shortcuts")):
            act.setIcon(make_icon(kind, ink))
        self.refresh_button.setIcon(make_icon("refresh", ink))
        self.refresh_pill_icons()

    def refresh_ports(self):
        current = self.port_box.currentData()
        self.port_box.clear()
        try:
            found = pc.list_capturers()
        except Exception:
            found = []
        self.port_names = dict(found)
        ports = [port for port, _ in found]
        for port, name in found:
            self.port_box.addItem("%s · %s" % (os.path.basename(port).replace("cu.", "", 1), name),
                                  port)
            self.port_box.setItemData(self.port_box.count() - 1, "%s on %s" % (name, port),
                                      Qt.ItemDataRole.ToolTipRole)
        if not ports:
            self.port_box.addItem("No capturer found", None)
        if current in ports:
            self.port_box.setCurrentIndex(ports.index(current))

    def capturer(self):
        """(name, link bytes per second, snapshot RAM bytes) of the chosen
        capturer, from its last 'info' reply once there is one."""
        port = self.port_box.currentData()
        info = self.port_info.get(port)
        name = pc.capturer_name(info) if info else self.port_names.get(port, "K230")
        return (name,) + pc.capturer_limits(info, name)

    def mic_count(self):
        """Mics of the chosen capturer's FPGA, from its last 'info' (else 32)."""
        if self.recorder is not None and self.recorder.info:
            return self.recorder.info["mics"]
        return (self.port_info.get(self.port_box.currentData()) or {}).get("mics", 32)

    def live_gain_header(self):
        recorder = self.recorder
        if recorder is None or recorder._stop:
            return None
        cap = recorder.capture
        if cap is None or cap.end is not None or not cap.header or not cap.header.get("live_gain"):
            return None
        if cap.header.get("mode") == "ram" and cap.runs:
            return None
        return cap.header

    def fit_pill_button(self, button, base_width):
        text_w = button.fontMetrics().horizontalAdvance(button.text())
        # Icon (14) + gap (6) + left pad (6) + menu-button (18) + right pad (14)
        button.setFixedWidth(max(base_width, text_w + 58))
        button.updateGeometry()
        if button.parentWidget() is not None:
            button.parentWidget().updateGeometry()

    def update_input_controls(self):
        """Only gain can change during capture, if advertised by this session."""
        count = self.mic_count()
        live = self.live_gain_header()
        muted = bin(self.mute & ((1 << count) - 1)).count("1")
        if live:
            tip = "Live gain by physical microphone"
        elif self.recorder is not None:
            tip = "Gain is fixed while a capture runs; change it once it stops"
        else:
            tip = "Gain of each mic for the next capture, applied in the FPGA: %s" % (
                pc.gain_text(self.gains, range(count)) or "0 dB for every mic")
        if muted:
            muted_ids = ", ".join(str(i) for i in range(count) if self.mute & (1 << i))
            tip += "; soft-muted mics: " + muted_ids
        summary = gain_summary(self.gains, count)
        self.gain_button.setText(f"{summary} · {muted}M" if muted else summary)
        self.fit_pill_button(self.gain_button, 74)
        if live:
            gain_state = "live"
        elif muted:
            gain_state = "warning"
        elif summary != "0 dB":
            gain_state = "active"
        else:
            gain_state = "default"
        self.set_pill_state(self.gain_button, gain_state)
        for control in (self.gain_button, self.gain_act):
            control.setEnabled(self.recorder is None or bool(live))
            control.setToolTip(tip)

        route = "Custom" if self.channel_map else "1:1"
        if len(self.channel_map) > count:
            route = "Invalid"
        extras = []
        if self.fir:
            extras.append("FIR " + FIR_NAMES[self.fir])
        if self.agc:
            extras.append("AGC -%d dBFS" % self.agc)
        if self.limit:
            extras.append("limiter %d" % self.limit)
        if self.spike is not None:
            extras.append("spike %s" % ("off" if self.spike == 0 else str(self.spike)))
        if self.phase:
            extras.append("RX phase 0x%02x" % self.phase)
        if self.exclude_disconnected:
            extras.append("disconnected mics excluded")
        if self.calibration:
            extras.append("calibration " + self.calibration)
        if self.delay is not None:
            extras.append("manual mic delays: " + ",".join(map(str, self.delay)))
        if self.polarity:
            extras.append("invert mask " + hex(self.polarity))
        base_label = "%s / %s" % (dc_label(self.dc_block), route)
        self.routing_button.setText(f"{base_label} · +{len(extras)}" if extras else base_label)
        self.fit_pill_button(self.routing_button, 96)
        if route == "Invalid":
            route_state = "error"
        elif self.dc_block or self.channel_map or extras:
            route_state = "active"
        else:
            route_state = "default"
        self.set_pill_state(self.routing_button, route_state)
        tip = "DSP, DC blocker, channel map and calibration for the next capture"
        if extras:
            tip += "; " + "; ".join(extras)
        for control in (self.routing_button, self.routing_act):
            control.setEnabled(self.recorder is None)
            control.setToolTip(tip)
        info = self.port_info.get(self.port_box.currentData())
        delay_supported = info is None or len(info.get("flash", {}).get("delay", [])) == count
        self.delay_act.setEnabled(self.recorder is None and delay_supported)
        if self.recorder is not None:
            delay_tip = "Physical mic delays are fixed while a capture runs"
        elif not delay_supported:
            delay_tip = "Physical mic delays are not supported by this FPGA image"
        elif self.delay is not None:
            delay_tip = "Manual mic delays: " + ",".join(map(str, self.delay))
        else:
            delay_tip = "Inspect or override per-mic physical delays in PDM ticks"
        self.delay_act.setToolTip(delay_tip)
        self.flash_act.setEnabled(self.recorder is None)
        self.flash_act.setToolTip(
            "User Flash calibration cannot be accessed while capturing"
            if self.recorder is not None else
            "Inspect, update, or restore FPGA User Flash calibration")
        self.refresh_pill_icons()

    def set_dc_block(self, hz):
        if self.recorder is not None:
            return
        self.dc_block = hz
        self.update_input_controls()

    def set_fir(self, index):
        if self.recorder is not None:
            return
        self.fir = index
        self.update_input_controls()

    def set_agc(self, target):
        if self.recorder is not None:
            return
        self.agc = target
        self.update_input_controls()

    def set_calibration_mode(self, mode):
        if self.recorder is not None:
            return
        self.calibration = mode
        self.update_input_controls()

    def reset_dsp_defaults(self):
        if self.recorder is not None:
            return
        self.dc_block = 0
        self.channel_map = []
        self.exclude_disconnected = False
        self.polarity, self.calibration = 0, None
        self.delay = None
        self.fir, self.spike, self.agc = 0, None, 0
        self.limit = self.phase = 0
        self.update_input_controls()

    def populate_routing_quick_menu(self):
        menu = self.routing_quick_menu
        menu.clear()
        dc_menu = menu.addMenu("DC Blocker")
        dc_group = QActionGroup(dc_menu)
        for hz in pc.DC_HZ:
            act = dc_menu.addAction(dc_label(hz))
            act.setCheckable(True)
            act.setChecked(self.dc_block == hz)
            act.setData(hz)
            act.triggered.connect(lambda _checked=False, v=hz: self.set_dc_block(v))
            dc_group.addAction(act)

        fir_menu = menu.addMenu("FIR Filter")
        fir_group = QActionGroup(fir_menu)
        for idx, name in enumerate(FIR_NAMES):
            act = fir_menu.addAction(name)
            act.setCheckable(True)
            act.setChecked(self.fir == idx)
            act.setData(idx)
            act.triggered.connect(lambda _checked=False, i=idx: self.set_fir(i))
            fir_group.addAction(act)

        agc_menu = menu.addMenu("AGC Target")
        agc_group = QActionGroup(agc_menu)
        for db in pc.AGC_TARGETS:
            act = agc_menu.addAction("-%d dBFS" % db if db else "Off")
            act.setCheckable(True)
            act.setChecked(self.agc == db)
            act.setData(db)
            act.triggered.connect(lambda _checked=False, d=db: self.set_agc(d))
            agc_group.addAction(act)

        cal_menu = menu.addMenu("Calibration")
        cal_group = QActionGroup(cal_menu)
        for label, value in (("Auto (User Flash)", None), ("Off", "off")):
            act = cal_menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(self.calibration == value)
            act.triggered.connect(lambda _checked=False, v=value: self.set_calibration_mode(v))
            cal_group.addAction(act)
        if self.calibration and self.calibration != "off":
            sd_act = cal_menu.addAction("SD: " + self.calibration)
            sd_act.setCheckable(True)
            sd_act.setChecked(True)
            cal_group.addAction(sd_act)

        menu.addSeparator()
        menu.addAction(self.delay_act)
        menu.addAction(self.flash_act)
        menu.addSeparator()
        reset_act = menu.addAction("Reset DSP && Route Defaults")
        has_overrides = any((self.dc_block, self.channel_map, self.exclude_disconnected,
                             self.polarity, self.calibration is not None, self.delay is not None,
                             self.fir, self.spike is not None, self.agc, self.limit, self.phase))
        reset_act.setEnabled(has_overrides)
        reset_act.triggered.connect(self.reset_dsp_defaults)
        menu.addAction(self.routing_act)

    def apply_gain_preset(self, gain_q):
        if self.recorder is not None:
            return
        if gain_q == pc.GAIN_UNITY:
            self.set_gains([])
        else:
            self.set_gains([gain_q] * self.mic_count())

    def unmute_all(self):
        if self.recorder is not None:
            return
        self.mute = 0
        self.update_input_controls()

    def reset_gain_defaults(self):
        if self.recorder is not None:
            return
        self.mute = 0
        self.set_gains([])

    def populate_gain_quick_menu(self):
        menu = self.gain_quick_menu
        menu.clear()
        live = self.live_gain_header()
        if live:
            header = menu.addAction("Live Gain Active")
            header.setEnabled(False)
            menu.addSeparator()
            open_act = menu.addAction("Open Live Gain && Mute...")
            open_act.triggered.connect(self.edit_gains)
            return
        count = self.mic_count()
        current = set((list(self.gains) + [pc.GAIN_UNITY] * count)[:count])
        uniform = current.pop() if len(current) == 1 else None
        preset_group = QActionGroup(menu)
        for label, gain_q in GAIN_PRESETS:
            act = menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(uniform == gain_q)
            act.setData(gain_q)
            act.triggered.connect(lambda _checked=False, q=gain_q: self.apply_gain_preset(q))
            preset_group.addAction(act)
        menu.addSeparator()
        if self.mute & ((1 << count) - 1):
            unmute_act = menu.addAction("Unmute All Soft-Mutes")
            unmute_act.triggered.connect(self.unmute_all)
        reset_act = menu.addAction("Reset to 0 dB")
        reset_act.setEnabled(uniform != pc.GAIN_UNITY or bool(self.mute & ((1 << count) - 1)))
        reset_act.triggered.connect(self.reset_gain_defaults)
        menu.addSeparator()
        menu.addAction(self.gain_act)

    def edit_delays(self):
        if self.recorder is not None:
            return
        if self.delay_editor is not None:
            self.delay_editor.raise_()
            self.delay_editor.activateWindow()
            return
        port = self.port_box.currentData()
        if port is not None:
            if not self.query_info():
                return
        info = self.port_info.get(port, {})
        flash = info.get("flash", {})
        if len(flash.get("delay", [])) != self.mic_count():
            QMessageBox.information(
                self, "Physical mic delay",
                "Physical mic delays are not available for the current capturer.")
            self.update_input_controls()
            return
        dialog = self.delay_editor = DelayDialog(self, flash=flash)

        def closed():
            self.delay_editor = None
            dialog.deleteLater()

        dialog.finished.connect(closed)
        dialog.open()

    def edit_flash(self):
        if self.recorder is not None:
            return
        if self.flash_editor is not None:
            self.flash_editor.raise_()
            self.flash_editor.activateWindow()
            return
        port = self.port_box.currentData()
        if port is not None:
            if not self.query_info():
                return
        info = self.port_info.get(port, {})
        dialog = self.flash_editor = FlashDialog(self, flash=info.get("flash", {}))

        def closed():
            self.flash_editor = None
            dialog.deleteLater()

        dialog.finished.connect(closed)
        dialog.open()

    def show_shortcuts(self):
        if self.shortcuts_dialog is not None:
            self.shortcuts_dialog.raise_()
            self.shortcuts_dialog.activateWindow()
            return
        dialog = self.shortcuts_dialog = ShortcutsDialog(self)

        def closed():
            self.shortcuts_dialog = None
            dialog.deleteLater()

        dialog.finished.connect(closed)
        dialog.open()

    def show_about(self):
        port = self.port_box.currentData()
        info = self.port_info.get(port)
        lines = [
            "PDM Capture",
            "Multi-channel recorder, waveform viewer, and analyzer for the K230 PDM microphone array.",
        ]
        if info:
            lines.append("")
            lines.append("Connected capturer: %s (%d mics, protocol v%s)" % (
                pc.capturer_name(info), info.get("mics", 0), info.get("protocol", "?")))
        QMessageBox.about(self, "About PDM Capture", "\n".join(lines))

    def edit_routing(self):
        if not self.routing_button.isEnabled():
            return
        port = self.port_box.currentData()
        if port is not None:
            if not self.query_info():
                return
        info = self.port_info.get(port, {})
        dialog = self.routing_editor = RoutingDialog(self, self.mic_count(), self.dc_block,
                                                     self.channel_map, info, self.exclude_disconnected)

        def apply():
            self.dc_block = dialog.dc_box.currentData()
            self.channel_map = dialog.channel_map()
            self.exclude_disconnected = dialog.exclude_box.isChecked()
            self.polarity, self.calibration = dialog.polarity, dialog.calibration
            self.delay = dialog.delay
            self.fir = dialog.fir_box.currentIndex()
            self.agc = dialog.agc_box.currentData()
            level = dialog.spike_box.value()
            self.spike = level if level != 1024 else None
            self.limit = dialog.limit_box.value()
            left, right = (box.value() for box in dialog.phase_boxes)
            phase = (right << 4) | left
            self.phase = phase if phase != 0x88 else 0
            self.update_input_controls()

        def closed():
            self.routing_editor = None
            dialog.deleteLater()

        dialog.accepted.connect(apply)
        dialog.finished.connect(closed)
        dialog.open()

    def edit_gains(self):
        """The Gain dialog, for one box per mic of the chosen capturer's FPGA."""
        if not self.gain_button.isEnabled():
            return
        if self.gain_editor is not None:
            self.gain_editor.raise_()
            self.gain_editor.activateWindow()
            return
        live = self.live_gain_header()
        if self.recorder is not None and not live:
            return
        dialog = self.gain_editor = GainDialog(self, self.gains, self.mic_count(), live)

        def closed():
            self.gain_editor = None
            dialog.deleteLater()

        if not live:
            def apply_gain_dialog():
                self.mute = dialog.mute_mask()
                self.set_gains(dialog.gains())

            dialog.accepted.connect(apply_gain_dialog)
        elif self.pending_gain:
            dialog.apply_button.setEnabled(False)
            if dialog.mute_boxes:
                dialog.mute_button.setEnabled(False)
            dialog.result.setText("Waiting for FPGA readback")
        dialog.finished.connect(closed)
        if live:
            dialog.show()  # Keep Stop available while editing a live capture.
        else:
            dialog.open()

    def apply_live_gain(self):
        self.queue_control(False)

    def apply_live_mute(self):
        self.queue_control(True)

    def queue_control(self, mute):
        dialog = self.gain_editor
        if not self.live_gain_header() or self.pending_gain or dialog is None:
            return
        self.gain_id += 1
        gains = None if mute else dialog.gains()
        self.pending_gain = (self.gain_id, gains, time.monotonic() + 2)
        request = ((self.gain_id, dialog.mute_mask()) if mute else
                   (self.gain_id, gains, dialog.ramp.currentData()))
        self.recorder.gain_requests.put(request)
        dialog.result.setText("Waiting for FPGA readback")
        dialog.apply_button.setEnabled(False)
        if dialog.mute_boxes:
            dialog.mute_button.setEnabled(False)

    def check_live_gain(self, capture, finished=False):
        if self.pending_gain is None:
            return
        request, gains, deadline = self.pending_gain
        reply = next((g for g in reversed(capture.gain_events) if g["id"] == request), None)
        if reply is None and not finished and time.monotonic() < deadline:
            return
        self.pending_gain = None
        if reply is None:
            message = "Control update unconfirmed"
        elif "error" in reply:
            message = reply["error"]
        elif ("mute" in reply) != (gains is None):
            message = "Unexpected control response"
        else:
            if gains is None:
                self.mute = reply["mute"]
                self.update_input_controls()
            else:
                self.set_gains(gains)
            message = "FPGA target verified"
            if "apply_frame" in reply:
                message += " at frame %d" % reply["apply_frame"]
        self.statusBar().showMessage(message, 4000)
        if self.gain_editor is not None:
            self.gain_editor.result.setText(message)
            self.gain_editor.apply_button.setEnabled(True)
            if self.gain_editor.mute_boxes:
                self.gain_editor.mute_button.setEnabled(True)

    def set_gains(self, gains):
        self.gains = list(gains)
        self.update_input_controls()

    def settings(self):
        """(ram, rate, format, mics, frames) from the toolbar; raises ValueError.
        "all" is every mic of the last 'info'; the Recorder asks again."""
        ram = self.mode_box.currentIndex() == 1
        rate = self.rate_box.currentIndex()
        pcm_format = self.format_box.currentData()
        text = self.mics_edit.text().strip()
        mics = pc.parse_mics(text, self.mic_count() if text.lower() == "all" else 32)
        frames = int(round(self.duration_box.currentData() * pc.RATES_HZ[rate]))
        return ram, rate, pcm_format, mics, frames

    def update_bandwidth(self):
        name, limit, ram_bytes = self.capturer()
        self.mode_box.setToolTip("Stream: selected mics, live over the %s's USB (about %s/s).\n"
                                 "RAM snapshot: every selected mic at full rate into the %s's "
                                 "%s of RAM, then uploaded." % (name, pc.fmt_bytes(limit), name,
                                                                pc.fmt_bytes(ram_bytes)))
        text = self.mics_edit.text().strip()
        try:
            ram, rate, pcm_format, mics, _ = self.settings()
        except ValueError as error:
            self.set_pill_state(self.mics_edit, "error")
            self.mics_edit.setToolTip("Invalid slot list: %s (use e.g. 0-7, 0,2,5 or all)" % error)
            self.load_meter.set("⚠ bad mic list")
            return
        self.mics_edit._last_valid = text
        count = self.mic_count()
        if max(mics) >= count:
            self.set_pill_state(self.mics_edit, "warning")
            self.mics_edit.setToolTip("Slots exceed this FPGA's %d mics (0-%d)" % (count, count - 1))
        else:
            self.set_pill_state(self.mics_edit, "default")
            self.mics_edit.setToolTip("%d slot%s selected (%s) · 0-%d available" % (
                len(mics), "" if len(mics) == 1 else "s", pc.mic_ranges(mics), count - 1))
        if ram:
            row = len(mics) * pc.SAMPLE_BYTES[pcm_format]
            seconds = ram_bytes / row / pc.RATES_HZ[rate]
            self.load_meter.set("%s s fits in RAM" % pc.fmt_seconds(round(seconds, 3)))
            self.load_meter.setToolTip("Snapshot length that fits in the %s's RAM" % name)
            return
        load = pc.stream_bytes_per_second(len(mics), pcm_format, rate)
        self.load_meter.set("%s%d of %d KB/s" % ("⚠ " if load > limit else "", load // 1000,
                                                 limit // 1000), load / limit)
        self.load_meter.setToolTip("More than USB carries: expect gaps. Use 16-bit, a lower "
                                   "rate, fewer mics, or a RAM snapshot." if load > limit else
                                   "USB load of a stream with these settings")

    # ------------------------------------------------------------ geometry

    def plot_width(self):
        return max(1, self.canvas.width() - PANEL_W)

    def x_of(self, row):
        return PANEL_W + (row - self.view.t0) / self.view.spp

    def row_of(self, x):
        row = self.view.t0 + (x - PANEL_W) * self.view.spp
        limit = self.store.length if self.store else 0
        return float(min(max(row, 0), limit))

    def mic_color(self, mic):
        series = self.palette_colors["series"]
        return series[mic % len(series)]

    def time_ticks(self):
        """(step, [(x, seconds)] major ticks, [x] minor ticks) across the view."""
        store, view = self.store, self.view
        rate = store.rate
        step = nice_step(max(1e-9, 110 * view.spp / rate))
        mantissa = round(step / 10 ** math.floor(math.log10(step) + 1e-9))
        per_major = 4 if mantissa == 2 else 5
        minor = step / per_major
        base = store.base or 0
        start = (base + view.t0) / rate
        end = start + self.plot_width() * view.spp / rate
        majors, minors = [], []
        for i in range(math.ceil(start / minor - 1e-9), math.floor(end / minor + 1e-9) + 1):
            t = i * minor
            x = self.x_of(t * rate - base)
            if i % per_major:
                minors.append(x)
            else:
                majors.append((x, t))
        return step, majors, minors

    def clamp(self):
        view = self.view
        length = self.store.length if self.store else 0
        rate = self.store.rate if self.store else 48000
        plot_w = self.plot_width()
        view.spp = min(max(view.spp, 1 / 32), max(length, rate) / plot_w * 1.02)
        if view.follow:
            view.t0 = max(0.0, length - plot_w * view.spp)
        view.t0 = min(max(view.t0, 0.0), max(0.0, length - plot_w * view.spp))

    def view_changed(self):
        self.clamp()
        view = self.view
        length = self.store.length if self.store else 0
        total = int(length / view.spp)
        page = self.plot_width()
        self.hbar.blockSignals(True)
        self.hbar.setRange(0, max(0, total - page))
        self.hbar.setPageStep(page)
        self.hbar.setSingleStep(max(1, page // 20))
        self.hbar.setValue(int(view.t0 / view.spp))
        self.hbar.blockSignals(False)
        self.ruler.update()
        self.canvas.update()
        self.update_labels()

    def hbar_moved(self, value):
        self.view.follow = False
        self.view.t0 = value * self.view.spp
        self.view_changed()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        QTimer.singleShot(0, self.layout_tracks)
        QTimer.singleShot(0, self.view_changed)

    def zoom(self, factor, x=None):
        if self.store is None:
            return
        view = self.view
        if x is None:
            x = PANEL_W + self.plot_width() / 2 if view.cursor is None else self.x_of(view.cursor)
        x = max(PANEL_W, x)
        row = view.t0 + (x - PANEL_W) * view.spp
        view.spp *= factor
        view.t0 = row - (x - PANEL_W) * view.spp
        self.view_changed()

    def scroll_by(self, pixels):
        self.view.follow = False
        self.view.t0 += pixels * self.view.spp
        self.view_changed()

    def fit(self):
        if self.store is None:
            return
        self.view.follow = False
        self.view.spp = max(self.store.length, 1) / self.plot_width()
        self.view.t0 = 0
        self.view_changed()

    def zoom_to_selection(self):
        if self.store is None or not self.view.selection:
            return
        a, b = self.view.selection
        self.view.follow = False
        self.view.spp = max(b - a, 2) / self.plot_width()
        self.view.t0 = a
        self.view_changed()

    def select_all(self):
        if self.store is not None and self.store.length:
            self.view.selection = (0.0, float(self.store.length))
            self.view.cursor = 0.0
            self.view_changed()

    def clear_selection(self):
        """Esc: clear the A-B span, then the chosen channels."""
        if self.view.selection is None:
            self.chosen = set()
        self.view.selection = None
        self.view_changed()

    def place_cursor(self, row):
        """Cursor A at `row`, and no B."""
        if self.store is None:
            return
        self.view.cursor = float(row)
        self.view.selection = None
        self.view_changed()

    def cursor_to(self, row):
        if self.store is None:
            return
        self.view.cursor = float(self.store.length if row is None else row)
        self.view.selection = None
        x = self.x_of(self.view.cursor)
        if not PANEL_W <= x <= PANEL_W + self.plot_width():
            self.view.t0 = self.view.cursor - self.plot_width() * self.view.spp / 2
        self.view_changed()

    def set_vertical_scale(self, action):
        self.view.vertical_scale = action.data()
        self.canvas.update()

    def track_height(self, factor):
        self.view.auto_height = False
        self.view.track_h = int(min(320, max(56, self.view.track_h * factor)))
        self.canvas.resize_for_tracks()
        self.canvas.update()

    def fit_tracks(self):
        self.view.auto_height = True
        self.layout_tracks()

    def layout_tracks(self):
        """Size channels to share the window height, within limits, when auto."""
        if self.view.auto_height and self.store is not None:
            room = self.scroll.viewport().height() - LINK_H
            self.view.track_h = int(min(220, max(56, room // self.store.nch)))
        self.canvas.resize_for_tracks()
        self.canvas.update()

    # ------------------------------------------------------------ what plays

    def audible(self, track):
        """Whether Play and Export include the channel: the chosen ones, or all."""
        return track in self.chosen if self.chosen else True

    def playing_tracks(self):
        return [t for t in range(self.store.nch) if self.audible(t)] if self.store else []

    def choose_track(self, track, modifiers):
        """Click: play only this channel (click again for all). Cmd/Ctrl-click
        adds or removes it; Shift-click chooses the range from the last click."""
        if modifiers & Qt.KeyboardModifier.ShiftModifier and self.chosen_anchor is not None:
            a, b = sorted((self.chosen_anchor, track))
            self.chosen |= set(range(a, b + 1))
        elif modifiers & Qt.KeyboardModifier.ControlModifier:
            self.chosen ^= {track}
            self.chosen_anchor = track
        else:
            self.chosen = set() if self.chosen == {track} else {track}
            self.chosen_anchor = track
        self.view_changed()

    def choose_all_tracks(self):
        if self.store is not None:
            self.chosen = set(range(self.store.nch))
            self.view_changed()

    # ------------------------------------------------------------ readouts

    def cursor_rows(self):
        """(A, B) rows; either may be None."""
        view = self.view
        if view.selection:
            return view.selection
        return view.cursor, None

    def hover(self, x, y):
        """Status bar readout of the time and sample under the pointer."""
        store = self.store
        if store is None or x is None or x < PANEL_W:
            self.hover_text = None
        else:
            row = self.row_of(x)
            text = "t %s" % fmt_time(((store.base or 0) + row) / store.rate)
            track = int(y // self.view.track_h)
            i = min(int(row), store.length - 1)
            if track < store.nch and i >= 0:
                gap = any(a <= i < b for a, b in store.missing)
                text += " · Mic %d %s" % (store.channels[track], "missing" if gap else
                                          "%+.5f FS" % (store.data[i, track] / store.full_scale))
            self.hover_text = text
        self.update_position()

    def update_position(self):
        store, (a, b) = self.store, self.cursor_rows()
        if self.hover_text:
            text = self.hover_text
        elif store is None or a is None:
            text = ""
        else:
            base, rate = store.base or 0, store.rate
            text = "A %s" % fmt_time((base + a) / rate)
            if b is not None:
                text += " · B %s · B − A %s" % (fmt_time((base + b) / rate), fmt_span((b - a) / rate))
        self.position_label.setText(text + "   ")

    def update_labels(self):
        store = self.store
        self.update_position()
        self.update_measure()
        if store is None:
            self.stats_label.setText("")
            self.play_info.setText("Nothing to play yet.")
            return
        errors = error_count(self.capture)
        self.stats_label.setText("%s frames · %s · %d gap%s · %d error%s   " % (
            "{:,}".format(store.delivered), fmt_time(store.length / store.rate, 1e-3),
            len(store.missing), "" if len(store.missing) == 1 else "s",
            errors, "" if errors == 1 else "s"))
        tracks = self.playing_tracks()
        mics = pc.mic_ranges(sorted(store.channels[t] for t in tracks))
        if not self.chosen:
            text = "Plays all mics (%s). Click a channel's name to choose." % mics
        else:
            text = "Plays mic%s %s. Esc goes back to all." % ("s" if len(tracks) > 1 else "", mics)
        self.play_info.setText(text)

    def update_measure(self):
        store = self.store
        cursors, info = self.cursor_fields, self.capture_fields
        if store is None:
            for value in list(cursors.values()) + list(info.values()):
                value.setText("–")
            self.levels_note.setText("")
            self.level_table.setRowCount(0)
            self.levels_key = None
            return
        base, rate = store.base or 0, store.rate
        a, b = self.cursor_rows()
        cursors["A"].setText(fmt_time((base + a) / rate) if a is not None else "–")
        cursors["B"].setText(fmt_time((base + b) / rate) if b is not None else "–")
        span = (b - a) / rate if b is not None else 0
        cursors["B − A"].setText(fmt_span(span) if b is not None else "–")
        cursors["1 / (B − A)"].setText(fmt_hz(1 / span) if span > 0 else "–")
        cursors["Frames"].setText("{:,}".format(int(round(b - a))) if b is not None else "–")
        header = store.header
        end = self.capture.end if self.capture and self.capture.end else {}
        events = self.capture.gain_events if self.capture else []
        mute = next((e["mute"] for e in reversed(events) if "mute" in e), header.get("mute", 0))
        applied = next((e["apply_frame"] for e in reversed(events) if "apply_frame" in e), "-")
        clipped = sorted(m for s, m in zip(store.slots, store.channels)
                         if end.get("clip_mask", 0) >> s & 1)
        missing = sum(b - a for a, b in store.missing)
        errors = error_count(self.capture)
        values = {
            "Mode": {"ram": "RAM snapshot", "stream": "Stream"}.get(header.get("mode"), "–"),
            "Rate": "%d kHz" % (rate // 1000),
            "Format": pc.FORMAT_NAMES.get(header.get("format"), "–"),
            "Mics": pc.mic_ranges(sorted(store.channels)),
            "Disconnected": pc.disconnected_text(header),
            "DC blocker": dc_label(store.dc_block),
            "Map": "Custom" if store.remapped else "1:1",
            "Calibration": header.get("cal", "off"),
            "Invert": hex(header.get("invert", 0)),
            "Mute mask": hex(mute),
            "Limiter": str(header.get("limit") or "Off"),
            "RX R/L": hex(header["phase"]) if "phase" in header else "-",
            "Epoch ticks": str(end.get("epoch_ticks", "-")),
            "Apply frame": str(end.get("apply_frame", applied)),
            "Frames": "{:,}".format(store.delivered),
            "Length": fmt_time(store.length / rate, 1e-3),
            "Missing": "⚠ %s in %d gap%s" % ("{:,}".format(missing), len(store.missing),
                                             "" if len(store.missing) == 1 else "s")
                       if missing else "none",
            "Errors": "⚠ %d" % errors if errors else "none",
            "Clipped mics": "⚠ " + pc.mic_ranges(clipped) if clipped else
                            ("none" if "clip_mask" in end else "–"),
            "FPGA drops": "⚠ %d" % end["hw_drops"] if end.get("hw_drops") else
                          ("0" if "hw_drops" in end else "–"),
            "FIFO peak": "%d of %d" % (end.get("fifo_peak", end.get("max_level")), header.get("depth", 0))
                         if "fifo_peak" in end or "max_level" in end else "–",
            "Overrun": ("⚠ yes" if end.get("overrun") else "no") if "overrun" in end else "–",
            "USB": link_text(self.capture),
        }
        for name, text in values.items():
            if name in ("Calibration", "Clipped mics"):
                info[name].setToolTip(text)
                if len(text) > 18:
                    text = text[:6] + "..." + text[-8:]
            info[name].setText(text)
            bad = text.startswith("⚠") or (name == "Disconnected" and header.get("disconnected", 0))
            info[name].setStyleSheet("color: %s" % self.palette_colors["critical"].name()
                                     if bad else "")
        self.update_levels()

    def update_levels(self):
        """Each mic's peak, RMS and DC from A to B, or over the whole capture."""
        store, view = self.store, self.view
        if not store.length:
            self.level_table.setRowCount(0)
            return
        span = view.selection if view.selection and view.selection[1] - view.selection[0] >= 1 \
            else None
        a, b = (int(span[0]), int(math.ceil(span[1]))) if span else (0, store.length)
        meters = (self.capture.end or self.capture.status or {}) if self.capture else {}
        spikes = meters.get("spikes", [])
        key = (a, b, store.length, store.nch, self.dark, tuple(spikes))
        if key == self.levels_key or (self.recorder is not None and
                                      time.monotonic() - self.levels_time < 0.5):
            return
        self.levels_key, self.levels_time = key, time.monotonic()
        stats = store.stats(a, b)
        if stats is None:
            return
        mn, mx, s1, s2, count = stats
        self.levels_note.setText("%s · %s frames%s" % (
            "From A to B" if span else "Whole capture", "{:,}".format(count),
            " · gaps count as silence" if store.missing else ""))
        # Items are made once and their text changed in place: making all of
        # them and sizing every row again cost about 50 ms each time.
        table, fs = self.level_table, store.full_scale
        peaks = ((self.capture.end or {}).get("peak16", []) if self.capture else [])
        new_rows = table.rowCount() != store.nch
        if new_rows:
            table.setRowCount(store.nch)
        numbers = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for t, mic in enumerate(store.channels):
            mean = s1[t] / count
            rms = math.sqrt(max(s2[t] / count - mean * mean, 0.0))
            peak = max(abs(float(mn[t])), abs(float(mx[t])))
            texts = (str(mic), fmt_db(peak / fs), fmt_db(rms / fs), "%+.2f%%" % (100 * mean / fs))
            slot = store.slots[t]
            texts += (str(spikes[slot]) if slot < len(spikes) else "-",)
            for column, text in enumerate(texts):
                item = table.item(t, column)
                if item is None:
                    item = QTableWidgetItem()
                    if column:
                        item.setTextAlignment(numbers)
                    table.setItem(t, column, item)
                    new_rows = True
                if item.text() != text:
                    item.setText(text)
            name, color = table.item(t, 0), self.mic_color(mic)
            table.item(t, 1).setToolTip("FPGA peak, whole capture: %d (16-bit units)" % peaks[slot]
                                        if slot < len(peaks) else "")
            if name.data(Qt.ItemDataRole.DecorationRole) != color:
                name.setData(Qt.ItemDataRole.DecorationRole, color)
        if new_rows:
            table.resizeRowsToContents()

    # ------------------------------------------------------------ data

    def show_capture(self, capture, path):
        self.player.stop()
        self.capture, self.path = capture, path
        self.store, self.runs_done = store_from_capture(capture)
        self.chosen, self.chosen_anchor = set(), None
        self.view.cursor = self.view.selection = self.view.playhead = None
        self.levels_key = None
        self.layout_tracks()
        self.setWindowTitle("PDM Capture — %s" % (os.path.basename(path) if path else "demo"))
        self.fit()

    def save_folder(self):
        """Where recordings go: build/capture under the current directory
        unless chosen. On Windows, a folder on the host rather than the WSL
        share (\\\\wsl.localhost) spares the share's slow closes."""
        return self.prefs.value("save_folder", "", str) or os.path.abspath(CAPTURE_DIR)

    def show_save_folder(self):
        self.folder_act.setStatusTip("Recordings go to " + self.save_folder())

    def choose_save_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Save recordings to", self.save_folder())
        if folder:
            self.prefs.setValue("save_folder", os.path.abspath(folder))
            self.show_save_folder()
            self.statusBar().showMessage("Recordings go to " + self.save_folder(), 8000)

    def recent_files(self):
        raw = self.prefs.value("recent_files", [])
        if isinstance(raw, str):
            raw = [raw] if raw else []
        elif not isinstance(raw, (list, tuple)):
            raw = []
        seen, items = set(), []
        for entry in raw:
            if not entry:
                continue
            path = os.path.abspath(str(entry))
            key = os.path.normcase(path)
            if key not in seen:
                seen.add(key)
                items.append(path)
                if len(items) >= MAX_RECENT:
                    break
        return items

    def record_recent(self, path):
        if not path:
            return
        path = os.path.abspath(path)
        key = os.path.normcase(path)
        items = [path] + [p for p in self.recent_files() if os.path.normcase(p) != key]
        self.prefs.setValue("recent_files", items[:MAX_RECENT])
        self.rebuild_recent_menu()

    def clear_recent(self):
        self.prefs.setValue("recent_files", [])
        self.rebuild_recent_menu()

    def open_recent(self, path):
        if self.recorder is not None:
            self.statusBar().showMessage("Stop the capture before opening a file", 4000)
            return
        if not os.path.exists(path):
            key = os.path.normcase(os.path.abspath(path))
            items = [p for p in self.recent_files() if os.path.normcase(p) != key]
            self.prefs.setValue("recent_files", items)
            self.rebuild_recent_menu()
            QMessageBox.warning(self, "Open Recent", "Capture file no longer exists:\n%s" % path)
            return
        self.open_path(path)

    def rebuild_recent_menu(self):
        self.recent_menu.clear()
        items = self.recent_files()
        if not items:
            empty = self.recent_menu.addAction("No Recent Captures")
            empty.setEnabled(False)
            self.clear_recent_act = None
            return
        for idx, path in enumerate(items, 1):
            label = os.path.basename(path).replace("&", "&&")
            act = self.recent_menu.addAction(f"&{idx}  {label}")
            act.setToolTip(path)
            act.setStatusTip(path)
            act.setData(path)
            act.triggered.connect(lambda _checked=False, p=path: self.open_recent(p))
        self.recent_menu.addSeparator()
        self.clear_recent_act = self.recent_menu.addAction("&Clear Recent Captures")
        self.clear_recent_act.triggered.connect(self.clear_recent)

    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open capture", self.save_folder(),
                                              "PDM captures (*.pdmcap)")
        if path:
            self.open_path(path)

    def open_path(self, path):
        try:
            capture = pc.Capture.load(path)
        except (OSError, ValueError, pc.ProtocolError) as error:
            QMessageBox.warning(self, "Open capture", str(error))
            return
        self.show_capture(capture, path)
        self.record_recent(path)
        self.statusBar().showMessage("Opened %s%s" % (
            path, " (the file ends early: the recording did not finish)"
            if capture.truncated is not None else ""), 8000)

    def save_as(self):
        if not self.path or self.recorder or self.writer_busy():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save capture as", self.path,
                                              "PDM captures (*.pdmcap)")
        if not path or os.path.abspath(path) == os.path.abspath(self.path):
            return
        source, capture = self.path, self.capture

        def saved():
            if self.capture is capture and self.path == source:
                self.path = path
                self.setWindowTitle("PDM Capture — %s" % os.path.basename(path))
            self.record_recent(path)

        self.start_writer(lambda progress: shutil.copyfile(source, path), "Saving capture",
                          "Saved %s" % path, saved)

    def export(self, each):
        if self.capture is None or self.store is None or self.recorder or self.writer_busy():
            return
        tracks = self.playing_tracks()
        base = self.store.base or 0
        # A selection is in rows from the store's first; without one, the
        # whole capture from START, frames lost at either end as silence.
        if self.view.selection:
            a = base + int(self.view.selection[0])
            b = base + int(math.ceil(self.view.selection[1]))
        else:
            a, b = self.capture.span()
        stem = os.path.splitext(self.path)[0] if self.path else os.path.abspath(os.path.join("build", "demo"))
        if each:
            folder = QFileDialog.getExistingDirectory(self, "Export each channel to", os.path.dirname(stem))
            if not folder:
                return
            outputs = [(os.path.join(folder, "%s_mic%02d.wav" % (
                os.path.basename(stem), self.store.channels[t])), [t]) for t in tracks]
            message = "Wrote %d WAV files to %s" % (len(tracks), folder)
        else:
            path, _ = QFileDialog.getSaveFileName(self, "Export WAV", stem + ".wav", "WAV (*.wav)")
            if not path:
                return
            outputs = [(path, tracks)]
            message = "Wrote %s: %d channels" % (path, len(tracks))
        message += " (A to B)" if self.view.selection else ""
        capture = self.capture
        self.start_writer(lambda progress: pc.write_wavs(capture, outputs, a, b, progress),
                          "Exporting WAV", message, total=len(outputs))

    def export_mix(self):
        if self.store is None or self.recorder or self.writer_busy():
            return
        store = self.store
        a, b = 0, store.length
        if self.view.selection:
            a, b = int(self.view.selection[0]), math.ceil(self.view.selection[1])
        if b <= a:
            return
        mode, gain = self.playback_mode.currentData(), self.playback_gain.value()
        tracks = self.playing_tracks()
        stem = os.path.splitext(self.path)[0] if self.path else "demo"
        path, _ = QFileDialog.getSaveFileName(self, "Export Playback Mix", stem + "_" + mode + ".wav",
                                               "WAV (*.wav)")
        if not path:
            return
        if self.path and os.path.abspath(path) == os.path.abspath(self.path):
            QMessageBox.warning(self, "Export Playback Mix", "Choose a file other than the capture.")
            return
        self.start_writer(lambda progress: Player.write_mix(path, store, a, b, tracks, mode, gain),
                          "Exporting playback mix", "Wrote stereo playback mix: " + path)

    def writer_busy(self):
        """One Save As or export at a time."""
        if self.writer is not None:
            self.statusBar().showMessage("Still busy: %s" % self.writer.busy.lower(), 4000)
        return self.writer is not None

    def start_writer(self, work, busy, message, done=None, total=1):
        self.writer = Writer(work, busy, message, done)
        self.writer.progress.connect(self.writer_progress)
        self.writer.finished.connect(self.writer_done)
        self.writer_progress(0, total)
        self.writer.start()

    def writer_progress(self, done, total):
        self.writer_text = self.writer.busy + (" · %d of %d files" % (done, total) if total > 1 else "")
        if self.recorder is None and not self.player.playing():
            self.show_idle()

    def show_idle(self):
        """State shown when not recording or playing: a Writer may be running."""
        if self.writer is not None:
            self.set_state(self.writer_text, "warning")
        else:
            self.set_state("Idle", "text2")

    def writer_done(self):
        writer, self.writer = self.writer, None
        if self.recorder is None and not self.player.playing():
            self.show_idle()
        if writer.error:
            QMessageBox.warning(self, writer.busy, writer.error)
            return
        if writer.done is not None:
            writer.done()
        self.statusBar().showMessage(writer.message, 8000)

    # ------------------------------------------------------------ device

    def query_info(self):
        port = self.port_box.currentData()
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            link = (self.link_factory or pc.open_port)(port)
            try:
                info = pc.read_info(link)
            finally:
                link.close()
        except Exception as error:
            QMessageBox.warning(self, "Device info", str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.port_info[port] = info
        self.update_bandwidth()
        self.update_input_controls()
        return info

    def device_info(self):
        info = self.query_info()
        if info:
            QMessageBox.information(self, "Device info", json.dumps(info, indent=2))

    def toggle_run(self):
        if self.recorder is not None:
            self.stop()
        else:
            self.record()

    def record(self):
        if self.recorder is not None:
            return
        port = self.port_box.currentData()
        if port is None and self.link_factory is None:
            self.refresh_ports()
            port = self.port_box.currentData()
            if port is None:
                QMessageBox.warning(self, "Start", "No capturer found. Connect a K230 running "
                                    "pdm_array_usb.elf and press ⟳.")
                return
        try:
            ram, rate, pcm_format, _, frames = self.settings()
        except ValueError as error:
            QMessageBox.warning(self, "Start", str(error))
            return
        self.player.stop()
        self.play_done()
        try:
            path = pc.reserve_capture_path(self.save_folder(), "snapshot" if ram else "stream")
        except OSError as error:
            QMessageBox.warning(self, "Start", "Cannot record into %s: %s" % (self.save_folder(), error))
            return
        # The mic list is resolved once the capturer says how many it has.
        self.recorder = Recorder(port, (ram, rate, pcm_format, self.mics_edit.text().strip(), frames),
                                 path, self.link_factory, self.gains, self.dc_block, self.channel_map,
                                 self.exclude_disconnected, self.polarity, self.calibration, self.delay,
                                 self.fir, self.spike, self.agc, self.mute, self.limit, self.phase)
        self.recorder.finished.connect(self.recording_done)
        self.capture, self.path, self.store = None, path, None
        self.runs_done = 0
        self.status_seen = None
        self.chosen, self.chosen_anchor = set(), None
        self.view.cursor = self.view.selection = self.view.playhead = None
        self.view.follow = True
        self.view.t0 = 0
        self.view.spp = 5 * pc.RATES_HZ[rate] / self.plot_width()
        self.levels_key = None
        self.canvas.resize_for_tracks()
        self.view_changed()
        self.set_recording(True)
        self.set_state("Capturing into RAM" if ram else "Recording", "critical")
        self.recorder.start()
        self.timer.start()

    def set_recording(self, on):
        self.run_act.setText("Stop" if on else "Start")
        self.run_act.setToolTip("Stop capturing (R)" if on else
                                "Start capturing (R); press again to stop")
        for act in (self.open_act, self.play_act, self.save_act, self.export_act,
                    self.export_each_act, self.export_mix_act, self.refresh_act):
            act.setEnabled(not on)
        self.recent_menu.setEnabled(not on)
        for widget in (self.mode_box, self.rate_box, self.format_box, self.mics_edit,
                       self.duration_box, self.port_box, self.refresh_button):
            widget.setEnabled(not on)
        self.update_input_controls()
        self.refresh_icons()

    def stop(self):
        if self.recorder is not None:
            self.recorder.request_stop()
            if self.gain_editor is not None:
                self.gain_editor.reject()
            self.update_input_controls()
            self.set_state("Stopping", "warning")
        elif self.player.playing():
            self.player.stop()
            self.play_done()

    def ingest(self, capture):
        if capture is None or capture.header is None:
            return False
        if self.store is None:
            self.capture = capture
            self.store = TrackStore(capture.header)
            self.update_input_controls()
            self.layout_tracks()
            self.setWindowTitle("PDM Capture — %s" % os.path.basename(self.path))
        before = self.runs_done
        events = self.store.gain_events_seen
        self.store, self.runs_done = store_from_capture(capture, self.store, self.runs_done)
        self.store.gain_live = self.recorder is not None
        self.check_live_gain(capture, finished=self.recorder is None)
        if events != self.store.gain_events_seen:
            self.canvas.update()
        return self.runs_done != before

    def tick(self):
        """Timer: pull new data from the recorder, or move the playhead."""
        if self.recorder is not None:
            capture = self.recorder.capture
            if self.ingest(capture):
                if self.store.header.get("mode") == "ram" and self.state[0] != "Stopping":
                    if self.gain_editor is not None:
                        self.gain_editor.reject()
                    self.update_input_controls()
                    self.set_state("Uploading from RAM", "warning")
                self.view_changed()
            status = capture.status if capture is not None else None
            if status is not None and status is not self.status_seen:
                self.status_seen = status
                if self.state[0] != "Stopping" and not self.state[0].startswith("Uploading"):
                    self.set_state(status_text(capture.header, status), "critical")
                if self.store is not None:
                    self.update_measure()
        elif self.player.playing():
            self.view.playhead = self.player.position()
            if self.view.playhead is not None and not \
                    PANEL_W <= self.x_of(self.view.playhead) <= PANEL_W + self.plot_width():
                self.view.t0 = self.view.playhead
            self.view_changed()
        else:
            self.timer.stop()

    def recording_done(self):
        recorder, self.recorder = self.recorder, None
        if self.gain_editor is not None:
            self.gain_editor.reject()
        self.closing = recorder.closing  # The capture file may still be closing.
        if recorder.info is not None:
            self.port_info[recorder.port] = recorder.info
            self.update_bandwidth()
        self.ingest(recorder.capture)
        self.timer.stop()
        self.set_recording(False)
        self.show_idle()
        self.view.follow = False
        self.capture = recorder.capture
        error = recorder.error
        if self.capture is None or self.capture.header is None:
            if self.closing is not None:
                self.closing.join()  # Windows refuses to delete an open file.
            if os.path.exists(self.path) and os.path.getsize(self.path) == 0:
                os.remove(self.path)
            self.path = None
            QMessageBox.warning(self, "Capture", error or "The capturer sent no capture.")
            self.statusBar().clearMessage()
            return
        end = self.capture.end or {}
        if self.store is None:
            self.store, self.runs_done = store_from_capture(self.capture)
            self.canvas.resize_for_tracks()
        elif self.capture.frame_range()[0] < (self.store.base or 0):
            # Frames resent from before the live store's first row.
            self.store, self.runs_done = store_from_capture(self.capture)
        self.levels_key = None
        self.fit()
        self.record_recent(self.path)
        self.statusBar().showMessage("Saved %s (stopped: %s)%s" % (
            self.path, end.get("stop", "?"),
            "".join("; " + line for line in pc.usb_loss_lines(self.capture))))
        if error:
            QMessageBox.warning(self, "Capture", error)

    # ------------------------------------------------------------ playback

    def set_playback_gain(self, value):
        mode = self.playback_mode.currentData()
        if mode in self.playback_gains:
            self.playback_gains[mode] = value

    def update_playback_mode(self):
        if self.player.playing():
            self.stop()
        index = self.playback_mode.currentIndex()
        self.playback_group.actions()[index].setChecked(True)
        self.playback_mode.setToolTip(self.playback_mode.itemData(index, Qt.ItemDataRole.ToolTipRole))
        mode = self.playback_mode.currentData()
        self.playback_gain.setEnabled(mode in self.playback_gains)
        self.playback_gain.setValue(self.playback_gains.get(mode, 0))

    def toggle_play(self):
        if self.recorder is not None or self.store is None:
            return
        if self.player.playing():
            self.player.stop()
            self.play_done()
            return
        view = self.view
        if view.selection and view.selection[1] - view.selection[0] >= 2:
            a, b = int(view.selection[0]), int(math.ceil(view.selection[1]))
        else:
            a = int(view.cursor) if view.cursor is not None else int(view.t0)
            b = self.store.length
            if b - a < 2:
                a = 0
        tracks = self.playing_tracks()
        try:
            started = self.player.play(self.store, a, b, tracks, self.playback_mode.currentData(),
                                       self.play_done, self.playback_gain.value())
        except ImportError as error:
            QMessageBox.warning(self, "Playback", "Install the GUI requirements: %s" % error)
            return
        except ValueError as error:
            QMessageBox.warning(self, "Playback", str(error))
            return
        if started:
            self.play_act.setText("Stop")
            self.refresh_icons()
            self.set_state("Playing", "accent")
            self.timer.start()

    def play_done(self):
        self.view.playhead = None
        self.play_act.setText("Play")
        self.refresh_icons()
        if self.recorder is None:
            self.show_idle()
        self.view_changed()

    def closeEvent(self, event):
        if self.recorder is not None:
            self.recorder.request_stop()
            self.recorder.wait(5000)
        if self.writer is not None:
            self.writer.wait()  # A file cut short is worse than a wait.
        self.player.stop()
        super().closeEvent(event)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    app = QApplication(sys.argv[:1])
    app.setApplicationName("PDM Capture")
    app.setStyle("Fusion")
    window = MainWindow()
    if argv and argv[0] == "--demo":
        window.show_capture(make_demo_capture(), None)
    elif argv:
        window.open_path(argv[0])
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
