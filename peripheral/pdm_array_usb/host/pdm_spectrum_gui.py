"""Live spectrum and array comparison dock for pdm_capture_gui."""

import weakref

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, QSignalBlocker, Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDockWidget,
                             QHBoxLayout, QHeaderView, QLabel, QPushButton, QSpinBox,
                             QTabBar, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

import pdm_spectrum as dsp


class SpectrumDock(QDockWidget):
    def __init__(self, window):
        super().__init__("Spectrum", window)
        self.setObjectName("spectrum")
        self.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.TopDockWidgetArea)
        self.host = window
        self.source = None
        self.mics = []
        self.first_show = True
        self.key = self.result = None
        self.span = (0, 0)
        body = QWidget()
        self.setWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(10, 0, 10, 6)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.mic, self.ref, self.window_ms = QComboBox(), QComboBox(), QComboBox()
        for ms in (20, 50, 100, 200):
            self.window_ms.addItem("%d ms" % ms, ms)
        self.window_ms.setCurrentIndex(1)
        self.probe = QSpinBox()
        self.probe.setRange(1, 24000)
        self.probe.setSuffix(" Hz")
        self.probe.setValue(1000)
        self.probe.setKeyboardTracking(False)
        for name, widget in (("Mic", self.mic), ("Ref", self.ref), ("Window", self.window_ms),
                             ("Probe", self.probe)):
            widget.setAccessibleName("Spectrum " + name)
            controls.addWidget(QLabel(name))
            controls.addWidget(widget)
        self.peak = QPushButton("Peak")
        self.peak.setToolTip("Move probe to the strongest bin of the selected mic")
        self.hold = QCheckBox("Hold")
        self.hold.setToolTip("Freeze the analysis interval without stopping recording")
        controls.addWidget(self.peak)
        controls.addWidget(self.hold)
        controls.addStretch()
        self.stats = QLabel()
        controls.addWidget(self.stats)

        charts = QHBoxLayout()
        layout.addLayout(charts, 1)
        left = QVBoxLayout()
        charts.addLayout(left, 1)
        self.tabs = QTabBar()
        for title in ("Spectrum", "Waterfall", "Phase", "Coherence"):
            self.tabs.addTab(title)
        left.addWidget(self.tabs)
        self.plot = pg.PlotWidget(enableMenu=False)
        self.plot.setMinimumHeight(155)
        self.plot.setLabel("bottom", "Frequency", units="Hz")
        self.plot.setMouseEnabled(x=True, y=False)
        self.plot.hideButtons()
        self.plot.showGrid(x=True, y=True, alpha=0.16)
        self.plot.disableAutoRange()
        self.reference = self.plot.plot()
        self.trace = self.plot.plot()
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setLookupTable(pg.colormap.get("viridis").getLookupTable(nPts=256))
        self.plot.addItem(self.image)
        self.marker = pg.InfiniteLine(angle=90, movable=False)
        self.plot.addItem(self.marker)
        self.plot.scene().sigMouseClicked.connect(self.clicked)
        left.addWidget(self.plot, 1)
        self.readout = QLabel()
        left.addWidget(self.readout)

        self.table = table = QTableWidget(0, 5)
        table.setHorizontalHeaderLabels(["Mic", "dBFS", "Rel dB", "Phase", "Coh."])
        table.horizontalHeaderItem(1).setToolTip("Peak amplitude at the probe bin, PDM full scale")
        table.horizontalHeaderItem(3).setToolTip("Mic minus reference; hidden below 0.80 coherence")
        table.horizontalHeaderItem(4).setToolTip("Magnitude-squared coherence; at least 4 valid windows")
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(22)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setShowGrid(False)
        table.setWordWrap(False)
        table.setFixedWidth(5 * (table.fontMetrics().horizontalAdvance("-180.0") + 18) + 24)
        charts.addWidget(table)

        self.timer = QTimer(self)
        self.timer.setInterval(125)
        self.timer.timeout.connect(self.refresh)
        self.visibilityChanged.connect(self.visible_changed)
        self.mic.currentIndexChanged.connect(self.channel_changed)
        self.ref.currentIndexChanged.connect(self.channel_changed)
        self.window_ms.currentIndexChanged.connect(self.refresh)
        self.tabs.currentChanged.connect(self.refresh)
        self.table.cellClicked.connect(lambda row, col: self.mic.setCurrentIndex(row))
        self.peak.clicked.connect(self.find_peak)
        self.probe.valueChanged.connect(self.read_probe)
        self.hold.toggled.connect(self.refresh)
        self.reset(None)

    def visible_changed(self, visible):
        if visible:
            if self.first_show:
                self.host.resizeDocks([self], [max(300, self.host.height() * 2 // 5)], Qt.Orientation.Vertical)
                self.first_show = False
            self.timer.start()
            self.refresh()
        else:
            self.timer.stop()

    def apply_theme(self):
        c = self.host.palette_colors
        self.plot.setBackground(c["surface"])
        for name in ("bottom", "left"):
            axis = self.plot.getAxis(name)
            axis.setPen(c["baseline"])
            axis.setTextPen(c["text2"])
        self.marker.setPen(pg.mkPen(c["warning"], style=Qt.PenStyle.DashLine))
        self.key = None

    def reset(self, store):
        self.source = weakref.ref(store) if store else None
        self.key = self.result = None
        self.mics = dsp.connected(store) if store else []
        with QSignalBlocker(self.hold):
            self.hold.setChecked(False)
        for box, default in ((self.ref, 0), (self.mic, 1)):
            selected = box.currentData()
            with QSignalBlocker(box):
                box.clear()
                for m in self.mics:
                    box.addItem(str(m), m)
                if self.mics:
                    idx = self.mics.index(selected) if selected in self.mics else min(default, len(self.mics) - 1)
                    box.setCurrentIndex(idx)
                box.setEnabled(len(self.mics) > 1)
        pair = len(self.mics) > 1
        if pair and self.ref.currentIndex() == self.mic.currentIndex():
            with QSignalBlocker(self.mic):
                self.mic.setCurrentIndex(int(self.ref.currentIndex() == 0))
        with QSignalBlocker(self.tabs):
            if not pair and self.tabs.currentIndex() >= 2:
                self.tabs.setCurrentIndex(0)
            for tab in (2, 3):
                self.tabs.setTabEnabled(tab, pair)
        self.table.setRowCount(len(self.mics))
        for i, m in enumerate(self.mics):
            for j in range(5):
                item = QTableWidgetItem(str(m) if j == 0 else "-")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, j, item)
        if store:
            high = store.rate // 2
            self.probe.setMaximum(high)
            self.plot.setLimits(xMin=0, xMax=high)
            self.plot.setXRange(0, high, padding=0)
        self.clear_data("No connected microphones" if store else "No capture")

    def channel_changed(self, index):
        # Selecting the other member of the pair swaps them.
        if index == self.ref.currentIndex() == self.mic.currentIndex() and len(self.mics) > 1:
            other = self.ref if self.sender() is self.mic else self.mic
            with QSignalBlocker(other):
                other.setCurrentIndex(self.last_ref if other is self.mic else self.last_mic)
        self.refresh()

    def clear_data(self, message):
        self.trace.clear()
        self.reference.clear()
        self.image.hide()
        self.marker.hide()
        self.stats.clear()
        self.readout.setText(message)
        self.peak.setEnabled(False)
        self.hold.setEnabled(self.hold.isChecked())
        for row in range(self.table.rowCount()):
            for col in range(1, 5):
                self.table.item(row, col).setText("-")

    def interval(self, store):
        view = self.host.view
        if view.playhead is not None:
            start = int(view.selection[0]) if view.selection else 0
            return start, min(store.length, int(view.playhead))
        if view.selection:
            a, b = view.selection
            return int(a), min(store.length, int(np.ceil(b)))
        if view.cursor is not None:
            return 0, min(store.length, int(view.cursor))
        return 0, store.length

    def refresh(self):
        store = self.host.store
        if (self.source is None) != (store is None) or (self.source and self.source() is not store):
            self.reset(store)
        if not self.mics:
            return
        self.last_mic, self.last_ref = self.mic.currentIndex(), self.ref.currentIndex()
        if not self.hold.isChecked():
            self.span = self.interval(store)
        a, b = self.span
        ms, tab = self.window_ms.currentData(), self.tabs.currentIndex()
        key = (a, b, store.length - store.delivered, self.last_mic, self.last_ref, ms, tab)
        if self.key == key:
            return
        self.key = key
        self.result = r = dsp.analyze(store, a, b, self.mic.currentData(), self.ref.currentData(),
                                      ms, waterfall=tab == 1)
        if r is None:
            self.clear_data("Need %d ms of audio" % ms)
            return
        self.hold.setEnabled(True)
        self.peak.setEnabled(bool(r.valid and np.isfinite(r.dbfs[self.last_mic]).any()))
        self.stats.setText("%.3f s   |   %d/%d windows" % (((store.base or 0) + b) / store.rate,
                                                          r.valid, r.total))
        with QSignalBlocker(self.probe):
            self.probe.setMinimum(int(r.hz[1]))
            self.probe.setSingleStep(int(r.hz[1]))
        self.draw_plot(r, tab, ms)
        self.read_probe()

    def draw_plot(self, r, tab, ms):
        i, ref = self.last_mic, self.last_ref
        c = self.host.palette_colors
        self.trace.clear()
        self.reference.clear()
        self.image.setVisible(tab == 1)
        self.marker.show()
        self.plot.setLabel("left", ("Peak dBFS", "Time (s)", "Phase (deg)", "Coherence")[tab])
        if tab == 1:
            hop = ms / 2000
            # Keep narrow peaks visible when the image is wider than the plot.
            step = max(1, int(np.ceil(len(r.hz) / max(1, self.plot.width() - 80))))
            pixels = np.maximum.reduceat(r.history, np.arange(0, len(r.hz), step), axis=1)
            self.image.setImage(np.clip(pixels, -120, 0), levels=(-120, 0), autoLevels=False)
            width = r.hz[1] * step
            self.image.setRect(QRectF(-r.hz[1] / 2, -hop * len(pixels), width * pixels.shape[1],
                                       hop * len(pixels)))
            self.plot.setYRange(-hop * len(pixels), 0, padding=0)
            return
        lo, hi = {0: (-130, 6), 2: (-180, 180), 3: (0, 1.02)}[tab]
        self.plot.setYRange(lo, hi, padding=0)
        pen = pg.mkPen(c["accent"], width=1.4)
        if tab == 0:
            if ref != i:
                self.reference.setData(r.hz, np.maximum(r.dbfs[ref], lo), pen=c["good"], connect="finite")
            self.trace.setData(r.hz, np.maximum(r.dbfs[i], lo), pen=pen, symbol=None, connect="finite")
        elif tab == 2:
            good = np.isfinite(r.phase[i])
            self.trace.setData(r.hz[good], r.phase[i, good], pen=None, symbol="o", symbolSize=4,
                               symbolPen=None, symbolBrush=c["accent"])
        else:
            self.trace.setData(r.hz, r.coherence[i], pen=pen, symbol=None, connect="finite")

    def clicked(self, event):
        view = self.plot.getViewBox()
        if event.button() == Qt.MouseButton.LeftButton and view.sceneBoundingRect().contains(event.scenePos()):
            self.probe.setValue(round(view.mapSceneToView(event.scenePos()).x()))

    def find_peak(self):
        if self.result is not None and self.peak.isEnabled():
            levels = self.result.dbfs[self.last_mic]
            self.probe.setValue(round(self.result.hz[np.argmax(levels)]))

    def read_probe(self):
        r = self.result
        if r is None:
            return
        k = round(self.probe.value() / r.hz[1])
        self.marker.setValue(r.hz[k])
        ref, mic = self.last_ref, self.last_mic
        c = self.host.palette_colors
        for i, m in enumerate(self.mics):
            level, base = r.dbfs[i, k], r.dbfs[ref, k]
            rel = level - base if np.isfinite(base) else np.nan
            values = (level, rel, r.phase[i, k], r.coherence[i, k])
            for j, (value, fmt) in enumerate(zip(values, ("%.1f", "%+.1f", "%+.1f", "%.2f")), 1):
                text = fmt % value if np.isfinite(value) else "-"
                self.table.item(i, j).setText(text)
            self.table.item(i, 0).setForeground(c["accent" if i == mic else "good" if i == ref else "text"])
        info = "%g Hz   |   Mic %d: %s dBFS" % (r.hz[k], self.mics[mic], self.table.item(mic, 1).text())
        if self.tabs.currentIndex() == 1:
            info += "   |   -120 to 0 dBFS"
        elif not r.valid:
            info += "   |   Missing frames"
        elif ref != mic:
            if r.valid < dsp.MIN_WINDOWS:
                info += "   |   Need 4 windows for phase"
            elif not np.isfinite(r.phase[mic, k]):
                info += "   |   No reliable phase"
            else:
                info += "   |   %+.1f deg   |   Coh. %.2f" % (r.phase[mic, k], r.coherence[mic, k])
        self.readout.setText(info)
