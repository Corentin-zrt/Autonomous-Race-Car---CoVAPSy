"""Charte graphique « télémétrie F1 » : fond sombre, accents rouge / cyan."""

BG = "#0b0d12"
PANEL = "#11141b"
BORDER = "#1e2330"
TEXT = "#e6e8ee"
MUTED = "#7b8497"
RED = "#e10600"
CYAN = "#00d2be"
AMBER = "#ffb400"
GREEN = "#22d36b"
AX, AY, AZ = "#ff4d4d", "#00d2be", "#ffd60a"

STYLESHEET = f"""
QMainWindow, QWidget {{ background: {BG}; color: {TEXT};
    font-family: "Bahnschrift", "Segoe UI", "Roboto", "Arial"; font-size: 12px; }}
QFrame#panel {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px; }}
QFrame#header {{ background: {PANEL}; border: 1px solid {BORDER}; border-left: 5px solid {RED};
    border-radius: 6px; }}
QLabel {{ background: transparent; }}
QLabel#title {{ font-size: 16px; font-weight: 700; }}
QLabel#cap {{ color: {MUTED}; font-size: 10px; font-weight: 600; }}
QLabel#val {{ font-size: 30px; font-weight: 700; font-family: "Consolas", "Bahnschrift", monospace; }}
QLabel#unit {{ color: {MUTED}; font-size: 11px; }}
QLabel#key {{ color: {MUTED}; font-size: 11px; }}
QLabel#num {{ font-size: 13px; font-weight: 700; font-family: "Consolas", monospace; }}
QLabel#chip {{ border: 1px solid {BORDER}; border-radius: 10px; padding: 2px 10px; font-weight: 700; }}
QPushButton {{ background: #1a1f2b; border: 1px solid #2a3142; padding: 6px 12px; border-radius: 4px; }}
QPushButton:hover {{ border-color: {RED}; }}
QPushButton:disabled {{ color: #4a5163; border-color: {BORDER}; }}
QComboBox {{ background: #1a1f2b; border: 1px solid #2a3142; padding: 4px 8px; border-radius: 4px; }}
QComboBox QAbstractItemView {{ background: #1a1f2b; selection-background-color: {RED}; }}
QSlider::groove:horizontal {{ height: 4px; background: #232a3a; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {RED}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 12px; margin: -5px 0; border-radius: 6px; }}
"""
