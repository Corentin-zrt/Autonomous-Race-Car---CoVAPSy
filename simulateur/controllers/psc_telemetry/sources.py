"""Sources de données du dashboard : même interface `poll()` pour le live et le replay.

    ZmqSource    : écoute le flux publié par le pont Webots (ou, plus tard, par le Pi)
    ReplaySource : rejoue un run .npz avec lecture / pause / vitesse / saut dans le temps
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import zmq

from .messages import Imu, Reset, Scan, decode

HISTORY_S = 10.0  # durée d'historique IMU affichée (utilisée aussi pour le saut en replay)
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
        self.scan_t = d["scan_t"].astype(np.float64)
        self.scan_ranges = d["scan_ranges"]
        self.scan_angles = d["scan_angles"].astype(np.float32)
        self.imu_t = d["imu_t"].astype(np.float64)
        self.imu = d["imu"]
        starts = [a[0] for a in (self.scan_t, self.imu_t) if a.size]
        ends = [a[-1] for a in (self.scan_t, self.imu_t) if a.size]
        if not starts:
            raise ValueError("run vide")
        self.t0 = float(min(starts))
        self.duration = float(max(ends)) - self.t0
        self.scan_t = self.scan_t - self.t0
        self.imu_t = self.imu_t - self.t0

        # yaw cumulé précalculé (même schéma d'intégration que le dashboard)
        self._yaw_cum = np.zeros(self.imu_t.size)
        if self.imu_t.size > 1:
            dt = np.diff(self.imu_t)
            dt = np.where((dt > 0) & (dt < MAX_DT), dt, 0.0)
            self._yaw_cum[1:] = np.cumsum(self.imu[1:, 5] * dt)

        self.playing = False
        self.speed = 1.0
        self.position = 0.0
        self._i_scan = 0
        self._i_imu = 0
        self._last_wall = time.perf_counter()
        self._pending_seek = 0.0  # force l'état initial au premier poll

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
            j = np.searchsorted(self.imu_t, self.position, side="right")
            for k in range(self._i_imu, j):
                out.append(self._imu_msg(k))
            self._i_imu = max(self._i_imu, j)
            j = np.searchsorted(self.scan_t, self.position, side="right")
            for k in range(self._i_scan, j):
                out.append(self._scan_msg(k))
            self._i_scan = max(self._i_scan, j)
            if self.position >= self.duration:
                self.playing = False
        self._last_wall = now
        return out

    def _do_seek(self, pos):
        self.position = pos
        out = []
        i_imu = int(np.searchsorted(self.imu_t, pos, side="right"))
        start = int(np.searchsorted(self.imu_t, pos - HISTORY_S, side="left"))
        start = min(start, max(i_imu - 1, 0))
        out.append(Reset(float(self._yaw_cum[start]) if self._yaw_cum.size else 0.0))
        for k in range(start, i_imu):
            out.append(self._imu_msg(k))
        self._i_imu = i_imu
        i_scan = int(np.searchsorted(self.scan_t, pos, side="right"))
        if i_scan > 0:
            out.append(self._scan_msg(i_scan - 1))
        self._i_scan = i_scan
        return out

    def _imu_msg(self, k):
        r = self.imu[k]
        return Imu(float(self.imu_t[k]), 0.0, k, tuple(float(v) for v in r[:3]),
                   tuple(float(v) for v in r[3:]))

    def _scan_msg(self, k):
        return Scan(float(self.scan_t[k]), 0.0, k, self.scan_angles, self.scan_ranges[k])

    def close(self):
        pass
