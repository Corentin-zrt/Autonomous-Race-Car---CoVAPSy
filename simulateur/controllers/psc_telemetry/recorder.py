"""Enregistrement d'un run : un seul fichier .npz (numpy, aucune dépendance en plus).

Contenu du fichier :
    scan_t       (N,)    temps source de chaque scan [s]
    scan_angles  (M,)    angles [deg]
    scan_ranges  (N, M)  distances [m], NaN = pas d'écho
    imu_t        (K,)    temps source de chaque mesure IMU [s]
    imu          (K, 6)  ax ay az [m/s²], gx gy gz [deg/s]
    meta         texte JSON (date, source, ...)

Lecture : d = np.load("runs/run_xxx.npz"); d["scan_ranges"] ...
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .messages import Imu, Scan


class Recorder:
    def __init__(self, folder="runs"):
        self.folder = Path(folder)
        self.active = False
        self._reset()

    def _reset(self):
        self._scan_t, self._scan_r, self._angles = [], [], None
        self._imu_t, self._imu = [], []
        self._t_start_wall = None

    @property
    def elapsed(self):
        return 0.0 if not self.active else time.time() - self._t_start_wall

    @property
    def counts(self):
        return len(self._scan_t), len(self._imu_t)

    def start(self):
        self._reset()
        self._t_start_wall = time.time()
        self.active = True

    def add(self, msg):
        if not self.active:
            return
        if isinstance(msg, Scan):
            if self._angles is None:
                self._angles = msg.angles.copy()
            if msg.ranges.size == self._angles.size:  # on ignore un scan de taille différente
                self._scan_t.append(msg.t)
                self._scan_r.append(msg.ranges)
        elif isinstance(msg, Imu):
            self._imu_t.append(msg.t)
            self._imu.append((*msg.acc, *msg.gyr))

    def stop(self, source="live"):
        """Arrête et écrit le fichier. Retourne le chemin, ou None si rien n'a été reçu."""
        self.active = False
        if not self._scan_t and not self._imu_t:
            self._reset()
            return None
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / time.strftime("run_%Y%m%d_%H%M%S.npz")
        n_ang = 0 if self._angles is None else self._angles.size
        meta = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "source": source,
                "duree_enregistrement_s": round(time.time() - self._t_start_wall, 2)}
        np.savez_compressed(
            path,
            scan_t=np.asarray(self._scan_t, dtype=np.float64),
            scan_angles=self._angles if self._angles is not None else np.zeros(0, np.float32),
            scan_ranges=(np.stack(self._scan_r).astype(np.float32) if self._scan_r
                         else np.zeros((0, n_ang), np.float32)),
            imu_t=np.asarray(self._imu_t, dtype=np.float64),
            imu=np.asarray(self._imu, dtype=np.float32).reshape(-1, 6),
            meta=np.array(json.dumps(meta)),
        )
        self._reset()
        return path
