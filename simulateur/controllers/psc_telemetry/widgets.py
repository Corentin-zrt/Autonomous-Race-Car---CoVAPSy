"""Petits éléments partagés par les onglets du dashboard."""
from __future__ import annotations

import numpy as np
from pyqtgraph.Qt import QtCore, QtWidgets

from . import theme


def fmt_time(s):
    s = max(0.0, float(s))
    return f"{int(s // 60):02d}:{s % 60:04.1f}"


class Ring:
    """Tampon circulaire numpy (une ligne par mesure, colonne 0 = temps)."""

    def __init__(self, cap=4000, cols=7):
        self.cap, self.data, self.n = cap, np.zeros((2 * cap, cols)), 0

    def clear(self):
        self.n = 0

    def append(self, row):
        if self.n == 2 * self.cap:
            self.data[:self.cap] = self.data[self.cap:]
            self.n = self.cap
        self.data[self.n] = row
        self.n += 1

    def view(self):
        return self.data[max(0, self.n - self.cap):self.n]


class Tile(QtWidgets.QFrame):
    """Grosse valeur numérique façon écran de pit-wall, avec une ligne de détail facultative."""

    def __init__(self, caption, unit="", detail=False):
        super().__init__()
        self.setObjectName("panel")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(0)
        cap = QtWidgets.QLabel(caption.upper())
        cap.setObjectName("cap")
        self.val = QtWidgets.QLabel("—")
        self.val.setObjectName("val")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.val)
        u = QtWidgets.QLabel(unit)
        u.setObjectName("unit")
        row.addWidget(u, 0, QtCore.Qt.AlignmentFlag.AlignBottom)
        row.addStretch(1)
        lay.addWidget(cap)
        lay.addLayout(row)
        self.sub = None
        if detail:
            self.sub = QtWidgets.QLabel("")
            self.sub.setObjectName("key")
            lay.addWidget(self.sub)
        self._last = None

    def set(self, text, color=theme.TEXT, detail=None):
        if detail is not None and self.sub is not None and detail != self.sub.text():
            self.sub.setText(detail)
        if (text, color) != self._last:
            self._last = (text, color)
            self.val.setText(text)
            self.val.setStyleSheet(f"color: {color};")


class Led(QtWidgets.QLabel):
    def __init__(self, text):
        super().__init__(f"● {text}")
        self._c = None
        self.set(theme.MUTED)

    def set(self, color):
        if color != self._c:
            self._c = color
            self.setStyleSheet(f"color: {color}; font-weight: 700;")


def panel(layout):
    f = QtWidgets.QFrame()
    f.setObjectName("panel")
    f.setLayout(layout)
    return f
