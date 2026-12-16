"""Enregistrement d'un run : un seul fichier .npz (numpy, aucune dépendance en plus).

Contenu du fichier :
    scan_t        (N,)    temps source de chaque scan [s]
    scan_angles   (M,)    angles [deg]
    scan_ranges   (N, M)  distances [m], NaN = pas d'écho
    imu_t         (K,)    temps source de chaque mesure IMU [s]
    imu           (K, 6)  ax ay az [m/s²], gx gy gz [deg/s]
    etat_t        (E,)    temps source de chaque état de la voiture [s]
    etat_champs   (F,)    noms des colonnes de `etat` (voir CHAMPS_ETAT dans messages.py)
    etat          (E, F)  grandeurs de conduite, NaN = inconnue
    etat_auto, etat_phase, etat_conduite (E,)
    etat_extra    (E,)    métriques libres, texte JSON
    traj_t, traj_info (J, 3) [n, longueur, temps], traj_pts (somme des n, 5) s x y v courbure
    carte_t, carte_info (C, 5) [h, w, res, ox, oy], carte_pix : cartes uint8 bout à bout
    meta          texte JSON (date, source, ...)

Lecture : d = np.load("runs/run_xxx.npz")
          v = d["etat"][:, list(d["etat_champs"]).index("v")]
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .messages import CHAMPS_ETAT, Carte, Etat, Imu, Scan, Trajectoire


class Recorder:
    def __init__(self, folder="runs"):
        self.folder = Path(folder)
        self.active = False
        self._reset()

    def _reset(self):
        self._scan_t, self._scan_r, self._angles = [], [], None
        self._imu_t, self._imu = [], []
        self._etats, self._trajs, self._cartes = [], [], []
        self._t_start_wall = None

    @property
    def elapsed(self):
        return 0.0 if not self.active else time.time() - self._t_start_wall

    @property
    def counts(self):
        return len(self._scan_t), len(self._imu_t), len(self._etats)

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
        elif isinstance(msg, Etat):
            self._etats.append(msg)
        elif isinstance(msg, Trajectoire):
            self._trajs.append(msg)
        elif isinstance(msg, Carte):
            self._cartes.append(msg)

    def stop(self, source="live"):
        """Arrête et écrit le fichier. Retourne le chemin, ou None si rien n'a été reçu."""
        self.active = False
        if not self._scan_t and not self._imu_t and not self._etats:
            self._reset()
            return None
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / time.strftime("run_%Y%m%d_%H%M%S.npz")
        n_ang = 0 if self._angles is None else self._angles.size
        meta = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "source": source,
                "duree_enregistrement_s": round(time.time() - self._t_start_wall, 2)}
        champs = list(CHAMPS_ETAT)
        E, J, C = self._etats, self._trajs, self._cartes
        np.savez_compressed(
            path,
            scan_t=np.asarray(self._scan_t, dtype=np.float64),
            scan_angles=self._angles if self._angles is not None else np.zeros(0, np.float32),
            scan_ranges=(np.stack(self._scan_r).astype(np.float32) if self._scan_r
                         else np.zeros((0, n_ang), np.float32)),
            imu_t=np.asarray(self._imu_t, dtype=np.float64),
            imu=np.asarray(self._imu, dtype=np.float32).reshape(-1, 6),
            etat_t=np.array([m.t for m in E], dtype=np.float64),
            etat_champs=np.array(champs),
            etat=np.array([[m[c] for c in champs] for m in E],
                          dtype=np.float32).reshape(-1, len(champs)),
            etat_auto=np.array([m.auto for m in E], dtype=bool),
            etat_phase=np.array([m.phase for m in E], dtype=str),
            etat_conduite=np.array([m.conduite for m in E], dtype=str),
            etat_extra=np.array([json.dumps({k: v if math.isfinite(v) else None
                                             for k, v in m.extra.items()}) for m in E], dtype=str),
            traj_t=np.array([m.t for m in J], dtype=np.float64),
            traj_info=np.array([(len(m.pts), m.longueur, m.temps) for m in J],
                               dtype=np.float64).reshape(-1, 3),
            traj_pts=np.concatenate([np.zeros((0, 5), np.float32)] + [m.pts for m in J]),
            carte_t=np.array([m.t for m in C], dtype=np.float64),
            carte_info=np.array([(*m.img.shape, m.res, m.ox, m.oy) for m in C],
                                dtype=np.float64).reshape(-1, 5),
            carte_pix=np.concatenate([np.zeros(0, np.uint8)] + [m.img.ravel() for m in C]),
            meta=np.array(json.dumps(meta)),
        )
        self._reset()
        return path
