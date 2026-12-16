"""Dashboard PyQtGraph (style télémétrie F1) : live Webots / Pi, enregistrement et replay."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from . import theme
from .messages import Carte, Etat, Imu, Reset, Scan, Trajectoire
from .recorder import Recorder
from .sources import HISTORY_S, MAX_DT, ReplaySource, ZmqSource
from .vue_conduite import VueConduite
from .widgets import Led, Ring, Tile, fmt_time, panel

TICK_MS = 33                    # rafraîchissement d'affichage (~30 images/s)
RING_RADII = (1, 2, 5, 10, 20, 30)
DANGER_M = 1.0                  # points plus proches que ça en rouge
CAR_X = (-0.30, 0.02)           # silhouette TT-02 : le LiDAR est à l'avant, x vers l'avant
CAR_Y = (-0.095, 0.095)
FLUX = ("etat", "scan", "imu")  # flux surveillés (voyant, fréquence, pertes)


class RateMeter:
    """Fréquence estimée sur 1 s de temps source (indépendante de la vitesse de replay)."""

    def __init__(self):
        self.ts = deque()

    def clear(self):
        self.ts.clear()

    def add(self, t):
        self.ts.append(t)
        while self.ts and t - self.ts[0] > 1.0:
            self.ts.popleft()

    def hz(self):
        if len(self.ts) < 2 or self.ts[-1] <= self.ts[0]:
            return None
        return (len(self.ts) - 1) / (self.ts[-1] - self.ts[0])


class Dashboard(QtWidgets.QMainWindow):
    def __init__(self, endpoint="tcp://127.0.0.1:5555", replay_path=None, runs_dir="runs"):
        super().__init__()
        self.setWindowTitle("PSC CoVAPSy — Télémétrie")
        ecran = QtGui.QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(1500, int(0.95 * ecran.width())), min(900, int(0.92 * ecran.height())))
        self.endpoint = endpoint
        self.recorder = Recorder(runs_dir)
        self.runs_dir = runs_dir
        self.source = None
        self.ring = Ring(cap=4000, cols=7)      # t, ax, ay, az, gx, gy, gz
        self.yaw = 0.0
        self._prev_imu_t = None
        self.rate = {k: RateMeter() for k in FLUX}
        self.last_seq = dict.fromkeys(FLUX)
        self.lost = 0
        self.latency = deque(maxlen=60)
        self.last_rx = dict.fromkeys(FLUX, 0.0)
        self.t_src = 0.0
        self._build_ui()
        if replay_path:
            self.enter_replay(replay_path)
        else:
            self.enter_live()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(TICK_MS)

    # ------------------------------------------------------------------ interface
    def _build_ui(self):
        pg.setConfigOptions(antialias=True, background=theme.PANEL, foreground=theme.MUTED)
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # bandeau
        hb = QtWidgets.QHBoxLayout()
        hb.setContentsMargins(14, 8, 14, 8)
        title = QtWidgets.QLabel("PSC · CoVAPSy — TÉLÉMÉTRIE")
        title.setObjectName("title")
        self.chip = QtWidgets.QLabel("EN ATTENTE")
        self.chip.setObjectName("chip")
        self.chip_phase, self.chip_conduite = QtWidgets.QLabel(), QtWidgets.QLabel()
        for c in (self.chip_phase, self.chip_conduite):
            c.setObjectName("chip")
            c.hide()
        self.led = {"etat": Led("VOITURE"), "scan": Led("LIDAR"), "imu": Led("IMU")}
        self.lbl_src = QtWidgets.QLabel("")
        self.lbl_src.setObjectName("key")
        self.lbl_clock = QtWidgets.QLabel("T+ 00:00.0")
        self.lbl_clock.setObjectName("num")
        for w in (title, self.chip, self.chip_phase, self.chip_conduite, *self.led.values(), self.lbl_src):
            hb.addWidget(w)
            hb.addSpacing(10)
        hb.addStretch(1)
        hb.addWidget(self.lbl_clock)
        header = QtWidgets.QFrame()
        header.setObjectName("header")
        header.setLayout(hb)
        root.addWidget(header)

        # corps : un onglet pour la conduite, un pour les capteurs bruts
        self.conduite = VueConduite()
        capteurs = QtWidgets.QWidget()
        body = QtWidgets.QHBoxLayout(capteurs)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(8)
        body.addWidget(self._build_lidar_panel(), 3)
        body.addLayout(self._build_right_column(), 2)
        self.onglets = QtWidgets.QTabWidget()
        self.onglets.addTab(self.conduite, "CONDUITE")
        self.onglets.addTab(capteurs, "CAPTEURS")
        root.addWidget(self.onglets, 1)

        # barre du bas
        root.addWidget(self._build_bottom_bar())
        self.setStyleSheet(theme.STYLESHEET)

        for key, slot in (("Space", self.toggle_play), ("R", self.toggle_record)):
            sc_cls = getattr(QtGui, "QShortcut", None) or QtWidgets.QShortcut
            sc_cls(QtGui.QKeySequence(key), self, activated=slot)

    def _build_lidar_panel(self):
        lay = QtWidgets.QVBoxLayout()
        top = QtWidgets.QHBoxLayout()
        cap = QtWidgets.QLabel("LIDAR 2D — VUE DU DESSUS (avant = haut)")
        cap.setObjectName("cap")
        self.combo_range = QtWidgets.QComboBox()
        for r in (5, 10, 20, 30):
            self.combo_range.addItem(f"{r} m", r)
        self.combo_range.setCurrentIndex(1)
        self.combo_range.currentIndexChanged.connect(self._apply_range)
        top.addWidget(cap)
        top.addStretch(1)
        top.addWidget(QtWidgets.QLabel("Portée :"))
        top.addWidget(self.combo_range)
        lay.addLayout(top)

        self.plot_lidar = pg.PlotWidget()
        p = self.plot_lidar
        p.setAspectLocked(True)
        p.hideAxis("bottom")
        p.hideAxis("left")
        p.setMenuEnabled(False)
        # anneaux de distance
        th = np.linspace(0, 2 * np.pi, 181)
        pen = pg.mkPen("#2a3142", width=1, style=QtCore.Qt.PenStyle.DashLine)
        for r in RING_RADII:
            p.addItem(pg.PlotCurveItem(r * np.cos(th), r * np.sin(th), pen=pen))
            lab = pg.TextItem(f"{r} m", color=theme.MUTED, anchor=(0.5, 1.0))
            lab.setPos(0, r)
            p.addItem(lab)
        p.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen("#2a3142")))
        p.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#2a3142")))
        # points LiDAR (cyan) et zone de danger (rouge)
        self.pts_far = pg.PlotDataItem(pen=None, symbol="o", symbolSize=3,
                                       symbolBrush=theme.CYAN, symbolPen=None)
        self.pts_near = pg.PlotDataItem(pen=None, symbol="o", symbolSize=4,
                                        symbolBrush=theme.RED, symbolPen=None)
        p.addItem(self.pts_far)
        p.addItem(self.pts_near)
        # voiture : écran (sx, sy) = (-y, x)
        cx = [CAR_X[0], CAR_X[0], CAR_X[1], CAR_X[1], CAR_X[0]]
        cy = [CAR_Y[0], CAR_Y[1], CAR_Y[1], CAR_Y[0], CAR_Y[0]]
        p.addItem(pg.PlotCurveItem([-v for v in cy], cx, pen=pg.mkPen(theme.TEXT, width=2)))
        p.addItem(pg.PlotCurveItem([0.0, -0.05, 0.05, 0.0], [0.12, 0.02, 0.02, 0.12],
                                   pen=pg.mkPen(theme.RED, width=2)))
        lay.addWidget(p, 1)
        self._apply_range()
        return panel(lay)

    def _build_right_column(self):
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(8)
        row1 = QtWidgets.QHBoxLayout()
        self.t_front = Tile("Distance avant", "m")
        self.t_left = Tile("Gauche", "m")
        self.t_right = Tile("Droite", "m")
        for t in (self.t_front, self.t_left, self.t_right):
            row1.addWidget(t)
        row2 = QtWidgets.QHBoxLayout()
        self.t_yaw = Tile("Cap (gyro intégré)", "°")
        self.t_rate = Tile("Vitesse de lacet", "°/s")
        self.t_acc = Tile("|Accélération|", "m/s²")
        for t in (self.t_yaw, self.t_rate, self.t_acc):
            row2.addWidget(t)
        col.addLayout(row1)
        col.addLayout(row2)

        # courbes IMU
        lay = QtWidgets.QVBoxLayout()
        top = QtWidgets.QHBoxLayout()
        cap = QtWidgets.QLabel(f"IMU — {int(HISTORY_S['imu'])} DERNIÈRES SECONDES")
        cap.setObjectName("cap")
        btn = QtWidgets.QPushButton("Zéro cap")
        btn.clicked.connect(lambda: setattr(self, "yaw", 0.0))
        top.addWidget(cap)
        top.addStretch(1)
        top.addWidget(btn)
        lay.addLayout(top)
        self.plot_acc = self._imu_plot("m/s²")
        self.plot_gyr = self._imu_plot("°/s")
        self.curves_acc = [self.plot_acc.plot(pen=pg.mkPen(c, width=1.6), name=n)
                           for c, n in ((theme.AX, "ax"), (theme.AY, "ay"), (theme.AZ, "az"))]
        self.curves_gyr = [self.plot_gyr.plot(pen=pg.mkPen(c, width=1.6), name=n)
                           for c, n in ((theme.AX, "gx"), (theme.AY, "gy"), (theme.AZ, "gz"))]
        lay.addWidget(self.plot_acc, 1)
        lay.addWidget(self.plot_gyr, 1)
        col.addWidget(panel(lay), 1)

        # « timing tower » : état de la chaîne d'acquisition
        grid = QtWidgets.QGridLayout()
        self.stat = {}
        rows = (("etat_hz", "VOITURE"), ("scan_hz", "LIDAR"), ("imu_hz", "IMU"), ("lat", "LATENCE"),
                ("valid", "POINTS VALIDES"), ("lost", "PAQUETS PERDUS"))
        for i, (k, name) in enumerate(rows):
            key = QtWidgets.QLabel(name)
            key.setObjectName("key")
            val = QtWidgets.QLabel("—")
            val.setObjectName("num")
            val.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
            grid.addWidget(key, i, 0)
            grid.addWidget(val, i, 1)
            self.stat[k] = val
        col.addWidget(panel(grid))
        return col

    def _imu_plot(self, ylabel):
        p = pg.PlotWidget()
        p.showGrid(x=True, y=True, alpha=0.15)
        p.setLabel("left", ylabel)
        p.setXRange(-HISTORY_S["imu"], 0, padding=0)
        p.enableAutoRange(axis="y")
        p.setMouseEnabled(x=False, y=False)
        p.setMenuEnabled(False)
        p.addLegend(offset=(10, 5), labelTextColor=theme.TEXT)
        return p

    def _build_bottom_bar(self):
        hb = QtWidgets.QHBoxLayout()
        hb.setContentsMargins(10, 6, 10, 6)
        self.btn_rec = QtWidgets.QPushButton("● REC")
        self.btn_rec.clicked.connect(self.toggle_record)
        self.lbl_rec = QtWidgets.QLabel("")
        self.lbl_rec.setObjectName("key")
        self.btn_load = QtWidgets.QPushButton("Charger un run…")
        self.btn_load.clicked.connect(self.load_run_dialog)
        self.btn_live = QtWidgets.QPushButton("Retour au live")
        self.btn_live.clicked.connect(self.enter_live)
        self.btn_play = QtWidgets.QPushButton("▶")
        self.btn_play.setFixedWidth(44)
        self.btn_play.clicked.connect(self.toggle_play)
        self.combo_speed = QtWidgets.QComboBox()
        for s in (0.25, 0.5, 1.0, 2.0, 4.0):
            self.combo_speed.addItem(f"{s:g}×", s)
        self.combo_speed.setCurrentIndex(2)
        self.combo_speed.currentIndexChanged.connect(
            lambda: self.source and not self.source.live
            and self.source.set_speed(self.combo_speed.currentData()))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.sliderMoved.connect(self._on_slider)
        self.lbl_pos = QtWidgets.QLabel("")
        self.lbl_pos.setObjectName("num")
        for w in (self.btn_rec, self.lbl_rec, self.btn_load, self.btn_live, self.btn_play):
            hb.addWidget(w)
        hb.addWidget(self.slider, 1)
        hb.addWidget(self.lbl_pos)
        hb.addWidget(self.combo_speed)
        return panel(hb)

    def _apply_range(self):
        r = self.combo_range.currentData()
        self.plot_lidar.setRange(xRange=(-r, r), yRange=(-0.75 * r, r), padding=0.02)

    # ------------------------------------------------------------------ modes
    def _reset_state(self):
        self.ring.clear()
        self.yaw, self._prev_imu_t = 0.0, None
        for m in self.rate.values():
            m.clear()
        self.last_seq = dict.fromkeys(FLUX)
        self.lost = 0
        self.latency.clear()
        self.last_rx = dict.fromkeys(FLUX, 0.0)
        self._valid = None
        self.carte = self.traj = None           # dernières reçues (pour un enregistrement lancé ensuite)
        self._onglet_choisi = False
        self.conduite.reset()
        self.chip_phase.hide()
        self.chip_conduite.hide()
        self.pts_far.setData([], [])
        self.pts_near.setData([], [])

    def _swap_source(self, new):
        if self.recorder.active:
            self.toggle_record()
        if self.source is not None:
            self.source.close()
        self.source = new
        self._reset_state()

    def enter_live(self):
        self._swap_source(ZmqSource(self.endpoint))
        self.lbl_src.setText(self.endpoint)
        self._update_mode_ui()

    def enter_replay(self, path):
        try:
            src = ReplaySource(path)
        except Exception as e:  # fichier illisible ou vide
            QtWidgets.QMessageBox.warning(self, "Replay", f"Impossible de charger {path}\n{e}")
            return
        self._swap_source(src)
        src.set_speed(self.combo_speed.currentData())
        self.lbl_src.setText(src.name)
        self._update_mode_ui()

    def load_run_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Charger un run", self.runs_dir, "Runs (*.npz)")
        if path:
            self.enter_replay(path)

    def _update_mode_ui(self):
        live = self.source.live
        self.btn_rec.setEnabled(live)
        self.btn_live.setEnabled(not live)
        for w in (self.btn_play, self.slider, self.combo_speed):
            w.setEnabled(not live)
        self.btn_play.setText("▶")
        self.lbl_pos.setText("")
        self.slider.setValue(0)

    # ------------------------------------------------------------------ actions
    def toggle_record(self):
        if not self.source.live:
            return
        if not self.recorder.active:
            self.recorder.start()
            for m in (self.carte, self.traj):   # déjà affichées : à inclure dans le run
                if m is not None:
                    self.recorder.add(replace(m, t=self.t_src))
            self.btn_rec.setText("■ STOP")
            self.btn_rec.setStyleSheet(f"background: {theme.RED}; font-weight: 700;")
        else:
            path = self.recorder.stop(source=self.endpoint)
            self.btn_rec.setText("● REC")
            self.btn_rec.setStyleSheet("")
            self.lbl_rec.setText(f"Enregistré : {path}" if path else "Rien reçu, rien enregistré.")

    def toggle_play(self):
        if self.source.live:
            return
        if self.source.playing:
            self.source.pause()
        else:
            self.source.play()

    def _on_slider(self, v):
        if not self.source.live:
            self.source.seek(v / 1000.0 * self.source.duration)

    # ------------------------------------------------------------------ boucle
    def tick(self):
        now = time.time()
        msgs = self.source.poll()
        last_scan, imu_changed, etat_changed = None, False, False
        for m in msgs:
            if self._nouveau_lancement(m):
                last_scan, imu_changed, etat_changed = None, False, False
            if isinstance(m, Scan):
                self._on_stream("scan", m, now)
                self.conduite.ajouter_scan(m)
                last_scan = m
            elif isinstance(m, Imu):
                self._on_stream("imu", m, now)
                self._on_imu(m)
                imu_changed = True
            elif isinstance(m, Etat):
                self._on_stream("etat", m, now)
                self.conduite.ajouter_etat(m)
                etat_changed = True
            elif isinstance(m, Carte):
                self.carte = m
                self.conduite.ajouter_carte(m)
            elif isinstance(m, Trajectoire):
                # renvoyée à tous quand un autre dashboard se connecte : ne rien effacer pour rien
                if self.traj is None or (m.t, m.seq) != (self.traj.t, self.traj.seq):
                    self.traj = m
                    self.conduite.ajouter_traj(m)
            elif isinstance(m, Reset):
                self.ring.clear()
                self.yaw, self._prev_imu_t = m.yaw, None
                self.carte = self.traj = None
                self.conduite.reset()
                imu_changed = True
            if self.recorder.active:
                self.recorder.add(m)
        if not self._onglet_choisi and any(isinstance(m, (Imu, Etat)) for m in msgs):
            # source sans données de conduite (psc_bridge, ancien run) : ouvrir l'onglet des capteurs
            self._onglet_choisi = True
            self.onglets.setCurrentIndex(0 if any(isinstance(m, Etat) for m in msgs) else 1)
        if last_scan is not None:
            self._draw_scan(last_scan)
        if imu_changed:
            self._draw_imu()
        if etat_changed:
            self.conduite.dessiner()
        self._update_status(now)

    def _nouveau_lancement(self, m):
        """La simulation a été relancée (numérotation repartie de zéro) : tout remettre à zéro."""
        flux = {Scan: "scan", Imu: "imu", Etat: "etat"}.get(type(m))
        if flux is None or not self.source.live or self.last_seq[flux] is None \
                or m.seq >= self.last_seq[flux]:
            return False
        if self.recorder.active:
            self.toggle_record()                # termine et sauvegarde le run précédent
        carte, traj = self.carte, self.traj
        self._reset_state()
        # carte ou trajectoire du nouveau lancement arrivée juste avant ce message : la garder
        if carte is not None and carte.t <= m.t:
            self.carte = carte
            self.conduite.ajouter_carte(carte)
        if traj is not None and traj.t <= m.t:
            self.traj = traj
            self.conduite.ajouter_traj(traj)
        return True

    def _on_stream(self, kind, m, now):
        self.t_src = m.t
        self.rate[kind].add(m.t)
        self.last_rx[kind] = now
        if self.source.live:
            self.latency.append((now - m.tw) * 1000.0)
            prev = self.last_seq[kind]
            if prev is not None and m.seq > prev + 1:
                self.lost += m.seq - prev - 1
            self.last_seq[kind] = m.seq

    def _on_imu(self, m):
        if self._prev_imu_t is not None:
            dt = m.t - self._prev_imu_t
            if 0 < dt < MAX_DT:
                self.yaw += m.gyr[2] * dt
        self._prev_imu_t = m.t
        self.ring.append((m.t, *m.acc, *m.gyr))

    # ------------------------------------------------------------------ affichage
    def _draw_scan(self, s):
        ang = np.deg2rad(s.angles)
        r = s.ranges
        ok = np.isfinite(r)
        x, y = r[ok] * np.cos(ang[ok]), r[ok] * np.sin(ang[ok])
        near = r[ok] < DANGER_M
        sx, sy = -y, x  # écran : droite = -y, haut = +x
        self.pts_far.setData(sx[~near], sy[~near])
        self.pts_near.setData(sx[near], sy[near])

        def dmin(lo, hi):
            sel = r[(s.angles >= lo) & (s.angles <= hi) & ok]
            return float(sel.min()) if sel.size else None

        for tile, val in ((self.t_front, dmin(-10, 10)), (self.t_left, dmin(80, 100)),
                          (self.t_right, dmin(-100, -80))):
            if val is None:
                tile.set("—", theme.MUTED)
            else:
                color = theme.RED if val < 0.5 else theme.AMBER if val < DANGER_M else theme.TEXT
                tile.set(f"{val:5.2f}", color)
        self._valid = float(ok.mean()) * 100.0

    def _draw_imu(self):
        v = self.ring.view()
        if v.shape[0] == 0:
            for c in self.curves_acc + self.curves_gyr:
                c.setData([], [])
            return
        tt = v[:, 0]
        i0 = int(np.searchsorted(tt, tt[-1] - HISTORY_S["imu"]))
        x = tt[i0:] - tt[-1]
        for k in range(3):
            self.curves_acc[k].setData(x, v[i0:, 1 + k])
            self.curves_gyr[k].setData(x, v[i0:, 4 + k])
        last = v[-1]
        self.t_acc.set(f"{np.linalg.norm(last[1:4]):5.2f}")
        self.t_rate.set(f"{last[6]:+7.1f}")

    def _update_status(self, now):
        live = self.source.live
        yaw = (self.yaw + 180.0) % 360.0 - 180.0
        self.t_yaw.set(f"{yaw:+7.1f}")
        self.lbl_clock.setText(f"T+ {fmt_time(self.t_src)}")

        etat = self.conduite.etat
        if live:
            ok = {k: now - self.last_rx[k] < 1.0 for k in FLUX}
            for k, led in self.led.items():     # gris : flux jamais reçu, rouge : flux interrompu
                led.set(theme.GREEN if ok[k] else theme.RED if self.last_rx[k] else theme.MUTED)
            if any(ok.values()):
                state = ("LIVE", theme.GREEN)
            elif etat is not None and etat.phase == "CALCUL":
                state = ("CALCUL DE LA TRAJECTOIRE…", theme.CYAN)
            else:
                state = ("EN PAUSE" if any(self.last_rx.values()) else "EN ATTENTE", theme.AMBER)
        else:
            for k, led in self.led.items():
                led.set(theme.CYAN if self.source.contient(k) else theme.MUTED)
            state = ("REPLAY", theme.CYAN)
            self.btn_play.setText("⏸" if self.source.playing else "▶")
            if not self.slider.isSliderDown():
                self.slider.setValue(int(1000 * self.source.position / max(self.source.duration, 1e-9)))
            self.lbl_pos.setText(f"{fmt_time(self.source.position)} / {fmt_time(self.source.duration)}")
        if etat is not None:
            self.chip_phase.setText(f"PHASE : {etat.phase}")
            self.chip_conduite.setText(f"CONDUITE : {etat.conduite}")
            self.chip_phase.setStyleSheet(
                f"color: {theme.RED if etat.phase == 'SECOURS' else theme.TEXT};")
            self.chip_phase.show()
            self.chip_conduite.show()
        self.chip.setText(state[0])
        self.chip.setStyleSheet(f"color: {state[1]}; border-color: {state[1]};")

        for k, name in (("etat", "etat_hz"), ("scan", "scan_hz"), ("imu", "imu_hz")):
            hz = self.rate[k].hz()
            self.stat[name].setText("—" if hz is None else f"{hz:6.1f} Hz")
        if live and self.latency:
            self.stat["lat"].setText(f"{np.mean(self.latency):6.1f} ms")
            self.stat["lost"].setText(str(self.lost))
        else:
            self.stat["lat"].setText("—")
            self.stat["lost"].setText("—")
        v = self._valid
        self.stat["valid"].setText("—" if v is None else f"{v:5.1f} %")

        if self.recorder.active:
            n_s, n_i, n_e = self.recorder.counts
            self.lbl_rec.setText(f"REC {fmt_time(self.recorder.elapsed)} — {n_e} états, {n_s} scans, {n_i} IMU")

    def closeEvent(self, e):
        self.timer.stop()  # plus aucun poll() après la fermeture de la source
        if self.recorder.active:
            self.toggle_record()
        self.source.close()
        super().closeEvent(e)


def run(endpoint, replay_path=None, runs_dir="runs", auto=False):
    """auto : lancé par le contrôleur ; quitte aussitôt si une fenêtre écoute déjà cette source."""
    import sys
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    nom = "psc_telemetry_" + "".join(c if c.isalnum() else "_" for c in endpoint) + ".lock"
    verrou = QtCore.QLockFile(QtCore.QDir(QtCore.QDir.tempPath()).filePath(nom))
    verrou.setStaleLockTime(0)          # seul un processus mort libère le verrou
    if not replay_path and not verrou.tryLock(0) and auto:
        return 0
    win = Dashboard(endpoint, replay_path, runs_dir)
    win.show()
    return app.exec()
