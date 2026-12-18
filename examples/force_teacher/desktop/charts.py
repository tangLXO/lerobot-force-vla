"""Bounded display data; these samples never enter recording or control decisions."""

from collections import deque
from itertools import takewhile
from operator import itemgetter

import numpy as np

from lerobot.utils.import_utils import _pyqtgraph_available, _pyside6_available, require_package

if _pyqtgraph_available:
    import pyqtgraph as pg
if _pyside6_available:
    from PySide6 import QtWidgets

require_package("PySide6", "force-teacher-ui")
require_package("pyqtgraph", "force-teacher-ui")


class TelemetryCharts:
    live_seconds = 30

    def __init__(self, seconds=20):
        self.seconds = seconds
        self.points = deque(maxlen=12000)
        self.last_anchor = None
        self._capture = False
        self._live = False
        self._keys = set()
        self._columns = {}
        self._times = None
        self.revision = 0
        self._rendered = {}
        self._plots = []
        self._curves = {}

    def create(self, title, fields, *, minimum_height=150, legend_columns=1):
        plot = pg.PlotWidget(background="w")
        plot.setMinimumHeight(minimum_height)
        plot.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        plot.setTitle(title, color="#334155", size="11pt")
        plot.showGrid(x=True, y=True, alpha=0.12)
        plot.addLegend(offset=(12, 4), labelTextColor="#475569", labelTextSize="9pt", colCount=legend_columns)
        plot.setLabel("bottom", "相对时间", units="s")
        plot.setMouseEnabled(x=True, y=True)
        plot.setMenuEnabled(False)
        plot.setClipToView(True)
        plot.setDownsampling(auto=True, mode="peak")
        plot.setXRange(-self.seconds, 0, padding=0)
        curves = []
        for key, label, color in fields:
            if key not in self._keys:
                self._keys.add(key)
                for row in self.points:
                    row[key] = self._number(row.get(key))
                self._times = None
            curve = plot.plot(name=label, pen=pg.mkPen(color, width=1.5), connect="finite")
            curve.setClipToView(True)
            curve.setDownsampling(auto=True, method="peak")
            curves.append((key, curve))
        self._plots.append(plot)
        self._curves[plot] = curves
        return plot

    def append(self, row, *, capture=False):
        anchor = row.get("display_ns", row.get("decision_anchor_ns"))
        if type(anchor) is not int:
            return
        if self._capture != capture:
            self.clear(capture=capture)
        if self.last_anchor is not None and anchor <= self.last_anchor:
            if capture or anchor == self.last_anchor:
                return
            self.points.clear()
        if self.points:
            new_owner = row.get("run_uid") and row["run_uid"] != self.points[-1].get("run_uid")
            # During 01-A, the force stream spans Owners. Only a real gap breaks its line.
            if (not capture and new_owner) or (capture and anchor - self.last_anchor > 50_000_000):
                self.points.append({"plot_ns": self.last_anchor, **dict.fromkeys(self._keys, np.nan)})
        self.last_anchor = anchor
        display_row = {k: self._number(row.get(k)) for k in self._keys}
        display_row.update(plot_ns=anchor, run_uid=row.get("run_uid"))
        if row.get("force_valid") is False:
            for key in ("force_left_N", "force_right_N", "force_mean_N"):
                display_row[key] = np.nan
        self.points.append(display_row)
        self._times = None
        self.revision += 1
        if not capture:
            oldest = anchor - int(self.seconds * 1e9)
            while self.points[0]["plot_ns"] < oldest:
                self.points.popleft()

    def arrays(self):
        """Materialize each column once for both the plots and their visible extrema."""
        if self._times is None:
            points = self.points
            if self._live and points:
                # Only the visible tail is repainted at 50 Hz, regardless of batch length.
                cutoff = points[-1]["plot_ns"] - self.live_seconds * 1_000_000_000
                points = list(takewhile(lambda r: r["plot_ns"] >= cutoff, reversed(points)))
                points.reverse()
            self._times = np.fromiter(map(itemgetter("plot_ns"), points), dtype=np.int64)
            self._columns = {
                key: np.fromiter(map(itemgetter(key), points), dtype=float) for key in self._keys
            }
        return (self._times - (self._times[-1] if self._times.size else 0)) / 1e9, self._columns

    def clear(self, *, capture=False):
        self.points = deque(maxlen=15000 if capture else 12000)
        self._capture = self._live = capture
        self.last_anchor = None
        self._times = None
        self._columns.clear()
        self.revision += 1
        for curves in self._curves.values():
            for _, curve in curves:
                curve.clear()
                if capture:
                    curve.setPen(pg.mkPen(curve.opts["pen"].color(), width=1))
        for plot in self._plots:
            plot.setXRange(-self.live_seconds if capture else -self.seconds, 0, padding=0)

    def finish_capture(self):
        """Expose the retained history once, after the last live frame."""
        self._live = False
        for curves in self._curves.values():
            for _, curve in curves:
                curve.setPen(pg.mkPen(curve.opts["pen"].color(), width=1.5))
        if not self.points:
            return
        self._times = None
        self.revision += 1
        duration = (self.points[-1]["plot_ns"] - self.points[0]["plot_ns"]) / 1e9
        for plot in self._plots:
            if plot.isVisible():
                plot.setXRange(-max(self.live_seconds, duration), 0, padding=0)
        self.render()

    def render(self):
        if not self.points:
            return
        visible = [p for p in self._plots if p.isVisible() and self._rendered.get(p) != self.revision]
        if not visible:
            return
        x, columns = self.arrays()
        for plot in visible:
            for key, curve in self._curves[plot]:
                curve.setData(x=x, y=columns[key], connect="finite")
            self._rendered[plot] = self.revision

    @staticmethod
    def _number(value):
        if isinstance(value, bool) or value is None:
            return np.nan
        try:
            value = float(value)
            return value if np.isfinite(value) else np.nan
        except (TypeError, ValueError):
            return np.nan
