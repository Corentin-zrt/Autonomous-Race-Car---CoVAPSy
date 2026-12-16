"""Sources de données du dashboard : même interface `poll()` pour le live et le replay.

    ZmqSource    : écoute le flux publié par le pont Webots (ou, plus tard, par le Pi)
    ReplaySource : rejoue un run .npz avec lecture / pause / vitesse / saut dans le temps
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import zmq

from .messages import Carte, Etat, Imu, Reset, Scan, Trajectoire, decode

HISTORY_S = {"imu": 10.0, "etat": 20.0}  # durée des courbes [s] (aussi relue après un saut en replay)
MAX_DT = 0.5      # un écart > MAX_DT entre deux mesures IMU n'est pas intégré (yaw)


class ZmqSource:
    live = True

    def __init__(self, endpoint="tcp://127.0.0.1:5555"):
        self.name = endpoint
        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.SUB)
        self._sock.setsockopt(zmq.RCVHWM, 5000)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.setsockopt(zmq.SUBSCRIBE, b"")
        self._sock.connect(endpoint)
        self._closed = False

    def poll(self, max_msgs=3000):
        out = []
        if self._closed:
            return out
        for _ in range(max_msgs):
            try:
                frames = self._sock.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            except zmq.ZMQError:  # socket fermé ou erreur de transport : on ne plante pas l'affichage
                break
            m = decode(frames)
            if m is not None:
                out.append(m)
        return out

    def close(self):
        if not self._closed:
            self._closed = True
            self._sock.close(0)


class ReplaySource:
    live = False

    def __init__(self, path):
        path = Path(path)
        self.name = path.name
        d = np.load(path, allow_pickle=False)

        def lire(cle, defaut):      # les runs enregistrés avant l'onglet Conduite n'ont que scan et imu
            return d[cle] if cle in d else defaut

        vide = np.zeros(0)
        self.scan_ranges = d["scan_ranges"]
        self.scan_angles = d["scan_angles"].astype(np.float32)
        self.imu = d["imu"]
        self.champs = [str(c) for c in lire("etat_champs", vide)]
        self.etat = lire("etat", np.zeros((0, 0)))
        self.etat_auto = lire("etat_auto", vide)
        self.etat_phase = lire("etat_phase", vide)
        self.etat_conduite = lire("etat_conduite", vide)
        self.etat_extra = lire("etat_extra", vide)
        self.traj_info = lire("traj_info", np.zeros((0, 3)))
        self.traj_pts = lire("traj_pts", np.zeros((0, 5), np.float32))
        self.traj_deb = np.r_[0, np.cumsum(self.traj_info[:, 0])].astype(int)
        self.carte_info = lire("carte_info", np.zeros((0, 5)))
        self.carte_pix = lire("carte_pix", np.zeros(0, np.uint8))
        self.carte_deb = np.r_[0, np.cumsum(self.carte_info[:, 0] * self.carte_info[:, 1])].astype(int)

        temps = {"traj": lire("traj_t", vide), "carte": lire("carte_t", vide), "imu": d["imu_t"],
                 "scan": d["scan_t"], "etat": lire("etat_t", vide)}
        temps = {k: v.astype(np.float64) for k, v in temps.items()}
        mesures = [temps[k] for k in ("scan", "imu", "etat") if temps[k].size]
        if not mesures:
            raise ValueError("run vide")
        self.t0 = float(min(v[0] for v in mesures))
        self.duration = float(max(v[-1] for v in mesures)) - self.t0
        self.t = {k: v - self.t0 for k, v in temps.items()}
        self._msg = {"traj": self._traj_msg, "carte": self._carte_msg, "imu": self._imu_msg,
                     "scan": self._scan_msg, "etat": self._etat_msg}
        self._i = dict.fromkeys(self.t, 0)      # prochain message de chaque flux

        # yaw cumulé précalculé (même schéma d'intégration que le dashboard)
        imu_t = self.t["imu"]
        self._yaw_cum = np.zeros(imu_t.size)
        if imu_t.size > 1:
            dt = np.diff(imu_t)
            dt = np.where((dt > 0) & (dt < MAX_DT), dt, 0.0)
            self._yaw_cum[1:] = np.cumsum(self.imu[1:, 5] * dt)

        self.playing = False
        self.speed = 1.0
        self.position = 0.0
        self._last_wall = time.perf_counter()
        self._pending_seek = 0.0  # force l'état initial au premier poll

    def contient(self, flux):
        return self.t[flux].size > 0

    # --- commandes -----------------------------------------------------------------
    def play(self):
        if self.position >= self.duration:
            self._pending_seek = 0.0
        self._last_wall = time.perf_counter()
        self.playing = True

    def pause(self):
        self.playing = False

    def set_speed(self, speed):
        self.speed = float(speed)

    def seek(self, t):
        self._pending_seek = float(np.clip(t, 0.0, self.duration))

    # --- lecture ---------------------------------------------------------------------
    def poll(self):
        out = []
        now = time.perf_counter()
        if self._pending_seek is not None:
            out += self._do_seek(self._pending_seek)
            self._pending_seek = None
            self._last_wall = now
        if self.playing:
            self.position = min(self.duration, self.position + (now - self._last_wall) * self.speed)
            for flux in self.t:
                j = self._jusqu_a(flux, self.position)
                out += [self._msg[flux](k) for k in range(self._i[flux], j)]
                self._i[flux] = max(self._i[flux], j)
            if self.position >= self.duration:
                self.playing = False
        self._last_wall = now
        return out

    def _jusqu_a(self, flux, pos):
        return int(np.searchsorted(self.t[flux], pos, side="right"))

    def _do_seek(self, pos):
        """État complet à l'instant pos : dernière carte, trajectoire et scan, historique des courbes."""
        self.position = pos
        fin = {flux: self._jusqu_a(flux, pos) for flux in self.t}
        debut = {flux: max(fin[flux] - 1, 0) for flux in self.t}
        for flux in ("imu", "etat"):
            i = int(np.searchsorted(self.t[flux], pos - HISTORY_S[flux], side="left"))
            debut[flux] = min(i, debut[flux])
        if fin["etat"] and "tour" in self.champs:   # tour en cours et tour précédent en entier
            tour = self.etat[:fin["etat"], self.champs.index("tour")]
            if np.isfinite(tour[-1]):
                debut["etat"] = min(debut["etat"], int(np.argmax(tour >= tour[-1] - 1)))
        i0 = debut["imu"]
        out = [Reset(float(self._yaw_cum[i0]) if self._yaw_cum.size else 0.0)]
        for flux in self.t:
            out += [self._msg[flux](k) for k in range(debut[flux], fin[flux])]
            self._i[flux] = fin[flux]
        return out

    def _imu_msg(self, k):
        r = self.imu[k]
        return Imu(float(self.t["imu"][k]), 0.0, k, tuple(float(v) for v in r[:3]),
                   tuple(float(v) for v in r[3:]))

    def _scan_msg(self, k):
        return Scan(float(self.t["scan"][k]), 0.0, k, self.scan_angles, self.scan_ranges[k])

    def _etat_msg(self, k):
        extra = {n: float("nan") if v is None else v for n, v in json.loads(str(self.etat_extra[k])).items()}
        return Etat(float(self.t["etat"][k]), 0.0, k, bool(self.etat_auto[k]), str(self.etat_phase[k]),
                    str(self.etat_conduite[k]), dict(zip(self.champs, self.etat[k].tolist())), extra)

    def _traj_msg(self, k):
        _, longueur, temps = self.traj_info[k]
        return Trajectoire(float(self.t["traj"][k]), 0.0, k, float(longueur), float(temps),
                           self.traj_pts[self.traj_deb[k]:self.traj_deb[k + 1]])

    def _carte_msg(self, k):
        h, w, res, ox, oy = self.carte_info[k]
        img = self.carte_pix[self.carte_deb[k]:self.carte_deb[k + 1]].reshape(int(h), int(w))
        return Carte(float(self.t["carte"][k]), 0.0, k, float(res), float(ox), float(oy), img)

    def close(self):
        pass
