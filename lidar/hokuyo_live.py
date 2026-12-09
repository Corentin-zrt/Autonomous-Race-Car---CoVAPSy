#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Affichage en direct d'un lidar Hokuyo UTM-30LX-EW connecté en Ethernet.

Protocole : SCIP 2.0 sur TCP (IP par défaut 192.168.0.10, port 10940).
Dépendances : numpy, matplotlib  (pip install numpy matplotlib)
Une 2e fenêtre affiche le SLAM par scan matching (carte + position du lidar),
voir slam2d.py (doit être dans le même dossier).

Exemples :
    python hokuyo_live.py
    python hokuyo_live.py --ip 192.168.0.10 --port 10940 --max-range 10
    python hokuyo_live.py --polar
    python hokuyo_live.py --no-rays            # sans les rayons verts
    python hokuyo_live.py --no-slam            # sans la fenêtre SLAM
    python hokuyo_live.py --map-resolution 0.03 --map-size 60
    python hokuyo_live.py --save scans.csv     # enregistre aussi les scans
"""

import argparse
import math
import socket
import threading
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection

from slam2d import ScanMatchingSLAM, SlamView


# --------------------------------------------------------------------------
#  Driver SCIP 2.0 minimal (socket brute)
# --------------------------------------------------------------------------
class ScipError(Exception):
    pass


class HokuyoSCIP:
    def __init__(self, ip="192.168.0.10", port=10940, timeout=3.0):
        self.ip, self.port = ip, port
        self.sock = socket.create_connection((ip, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self._buf = b""
        # Paramètres par défaut d'un UTM-30LX (écrasés par la commande PP)
        self.params = {"DMIN": 23, "DMAX": 60000, "ARES": 1440,
                       "AMIN": 0, "AMAX": 1080, "AFRT": 540, "SCAN": 2400}

    # ---- bas niveau -------------------------------------------------------
    @staticmethod
    def _checksum(data: bytes) -> int:
        return (sum(data) & 0x3F) + 0x30

    def _send(self, cmd: str):
        self.sock.sendall(cmd.encode("ascii") + b"\n")

    def _read_block(self) -> list:
        """Lit une réponse complète (terminée par une ligne vide)."""
        while b"\n\n" not in self._buf:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("Connexion fermée par le lidar")
            self._buf += chunk
        block, self._buf = self._buf.split(b"\n\n", 1)
        return block.split(b"\n")

    def _command(self, cmd: str) -> list:
        self._send(cmd)
        lines = self._read_block()
        if len(lines) < 2:
            raise ScipError(f"Réponse invalide à {cmd}: {lines}")
        status = lines[1][:2].decode()
        if status not in ("00", "02"):   # 02 = laser déjà allumé, sans gravité
            raise ScipError(f"{cmd} -> statut {status}")
        return lines

    @staticmethod
    def _decode(data: bytes, nbytes: int) -> np.ndarray:
        """Décodage SCIP : chaque caractère porte 6 bits (valeur - 0x30)."""
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64) - 0x30
        n = len(arr) // nbytes
        arr = arr[: n * nbytes].reshape(n, nbytes)
        out = np.zeros(n, dtype=np.int64)
        for k in range(nbytes):
            out = (out << 6) | arr[:, k]
        return out

    # ---- haut niveau ------------------------------------------------------
    def setup(self):
        # Arrête une éventuelle acquisition laissée en cours, vide le tampon
        self._send("QT")
        time.sleep(0.2)
        self.sock.settimeout(0.3)
        try:
            while self.sock.recv(65536):
                pass
        except socket.timeout:
            pass
        self.sock.settimeout(3.0)
        self._buf = b""
        # Lecture des paramètres du capteur
        for line in self._command("PP")[2:]:
            txt = line.decode(errors="ignore")
            if ":" in txt and ";" in txt:
                key, val = txt.split(":", 1)
                val = val.split(";", 1)[0]
                if val.isdigit():
                    self.params[key] = int(val)
        self._command("BM")   # allume le laser

    def start_continuous(self, cluster=1):
        """MD : mesures en continu (00 = scans infinis)."""
        p = self.params
        self._cluster = cluster
        cmd = f"MD{p['AMIN']:04d}{p['AMAX']:04d}{cluster:02d}000"
        self._command(cmd)   # premier accusé « 00 »

    def read_scan(self):
        """Renvoie (timestamp_ms, angles_rad, distances_mm) pour un scan."""
        while True:
            lines = self._read_block()
            if len(lines) >= 3 and lines[1][:2] == b"99":
                break
            if len(lines) >= 2 and lines[1][:2] not in (b"00", b"99"):
                raise ScipError(f"Statut inattendu : {lines[1]!r}")
        ts = int(self._decode(lines[2][:4], 4)[0])
        data = b""
        for line in lines[3:]:
            payload, csum = line[:-1], line[-1]
            if self._checksum(payload) != csum:
                raise ScipError("Checksum invalide")
            data += payload
        dist = self._decode(data, 3)
        p = self.params
        steps = p["AMIN"] + np.arange(len(dist)) * self._cluster
        angles = (steps - p["AFRT"]) * 2 * math.pi / p["ARES"]
        return ts, angles, dist

    def close(self):
        try:
            self._send("QT")
            time.sleep(0.05)
        except OSError:
            pass
        self.sock.close()


# --------------------------------------------------------------------------
#  Thread d'acquisition
# --------------------------------------------------------------------------
class Acquisition(threading.Thread):
    def __init__(self, lidar, save_path=None):
        super().__init__(daemon=True)
        self.lidar = lidar
        self.latest = None
        self.lock = threading.Lock()
        self.running = True
        self.error = None
        self.count = 0
        self.save = open(save_path, "w") if save_path else None

    def run(self):
        try:
            while self.running:
                ts, ang, dist = self.lidar.read_scan()
                with self.lock:
                    self.latest = (ts, ang, dist)
                    self.count += 1
                if self.save:
                    self.save.write(f"{ts}," + ",".join(map(str, dist)) + "\n")
        except Exception as e:   # noqa: BLE001
            if self.running:
                self.error = e
        finally:
            if self.save:
                self.save.close()


class SlamThread(threading.Thread):
    """Passe chaque nouveau scan au SLAM (saute des scans s'il est en retard)."""

    def __init__(self, acq, slam, min_dist_mm):
        super().__init__(daemon=True)
        self.acq, self.slam, self.min_dist = acq, slam, min_dist_mm
        self.lock = threading.Lock()
        self.running = True
        self.last_count = 0
        self.processed = 0
        self.pts = None
        self.error = None

    def run(self):
        try:
            while self.running:
                with self.acq.lock:
                    scan, n = self.acq.latest, self.acq.count
                if scan is None or n == self.last_count:
                    time.sleep(0.002)
                    continue
                self.last_count = n
                _, ang, dist = scan
                with self.lock:
                    self.slam.process(ang, dist)
                    d = dist / 1000.0
                    ok = dist >= self.min_dist
                    self.pts = np.stack([d[ok] * np.cos(ang[ok]),
                                         d[ok] * np.sin(ang[ok])], 1)
                    self.processed += 1
        except Exception as e:   # noqa: BLE001
            self.error = e


# --------------------------------------------------------------------------
#  Affichage
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Affichage live Hokuyo UTM-30LX-EW")
    ap.add_argument("--ip", default="192.168.0.10", help="IP du lidar")
    ap.add_argument("--port", type=int, default=10940, help="port TCP")
    ap.add_argument("--max-range", type=float, default=10.0,
                    help="portée affichée en mètres (le capteur va jusqu'à 30 m)")
    ap.add_argument("--polar", action="store_true", help="vue polaire")
    ap.add_argument("--cluster", type=int, default=1,
                    help="regroupe N pas angulaires (1 = résolution max 0,25°)")
    ap.add_argument("--save", help="fichier CSV où enregistrer les scans")
    ap.add_argument("--no-rays", action="store_true",
                    help="n'affiche pas les rayons lidar -> point")
    ap.add_argument("--ray-alpha", type=float, default=0.15,
                    help="transparence des rayons (0 à 1)")
    ap.add_argument("--no-slam", action="store_true",
                    help="désactive la fenêtre SLAM")
    ap.add_argument("--map-resolution", type=float, default=0.05,
                    help="taille d'une cellule de la carte SLAM (m)")
    ap.add_argument("--map-size", type=float, default=40.0,
                    help="côté de la carte SLAM (m), lidar au centre au départ")
    args = ap.parse_args()

    print(f"Connexion à {args.ip}:{args.port} ...")
    lidar = HokuyoSCIP(args.ip, args.port)
    lidar.setup()
    print("Paramètres capteur :", lidar.params)
    lidar.start_continuous(cluster=args.cluster)

    acq = Acquisition(lidar, args.save)
    acq.start()

    fig = plt.figure("Lidar - scan en direct", figsize=(8, 8))
    if args.polar:
        ax = fig.add_subplot(111, projection="polar")
        ax.set_theta_zero_location("N")      # avant du lidar vers le haut
        ax.set_rlim(0, args.max_range)
        pts, = ax.plot([], [], ".", ms=2, color="tab:red")
    else:
        ax = fig.add_subplot(111)
        ax.set_aspect("equal")
        r = args.max_range
        ax.set_xlim(-r, r)
        ax.set_ylim(-r, r)
        ax.set_xlabel("Y gauche ← → droite (m)")
        ax.set_ylabel("X avant (m)")
        ax.grid(True, alpha=0.3)
        ax.plot(0, 0, "k^", ms=10)            # position du lidar
        pts, = ax.plot([], [], ".", ms=2, color="tab:red")
    # Rayons verts transparents du lidar vers chaque point mesuré
    rays = LineCollection([], colors="green", alpha=args.ray_alpha,
                          linewidths=0.5, zorder=1)
    ax.add_collection(rays)
    rays.set_visible(not args.no_rays)
    pts.set_zorder(2)
    title = ax.set_title("En attente de données...")

    t0 = time.time()

    def update(_):
        if acq.error:
            title.set_text(f"Erreur : {acq.error}")
            return pts, rays, title
        with acq.lock:
            scan, n = acq.latest, acq.count
        if scan is None:
            return pts, rays, title
        ts, ang, dist = scan
        valid = dist >= lidar.params["DMIN"]   # < 23 mm = code d'erreur
        a = ang[valid]
        d = dist[valid] / 1000.0               # mm -> m
        if args.polar:
            pts.set_data(a, d)
            if not args.no_rays:
                rays.set_segments(np.stack(
                    [np.stack([a, np.zeros_like(d)], 1), np.stack([a, d], 1)], 1))
        else:
            # repère : X vers l'avant, Y vers la gauche ; affiché avant = haut
            x = d * np.cos(a)
            y = d * np.sin(a)
            pts.set_data(-y, x)
            if not args.no_rays:
                rays.set_segments(np.stack(
                    [np.zeros((len(x), 2)), np.stack([-y, x], 1)], 1))
        fps = n / max(time.time() - t0, 1e-6)
        title.set_text(f"Hokuyo {args.ip}  |  scan #{n}  |  {fps:.1f} Hz  |  "
                       f"{valid.sum()} points")
        return pts, rays, title

    anim = FuncAnimation(fig, update, interval=30, blit=False,
                         cache_frame_data=False)

    # ---- 2e fenêtre : SLAM ----
    slam_th = None
    if not args.no_slam:
        slam = ScanMatchingSLAM(resolution=args.map_resolution,
                                map_size=args.map_size)
        slam_th = SlamThread(acq, slam, lidar.params["DMIN"])
        slam_th.start()
        view = SlamView(slam, view_size=min(args.map_size / 2, 15))
        frame = [0]

        def update_slam(_):
            if slam_th.error:
                view.title.set_text(f"Erreur SLAM : {slam_th.error}")
                return (view.title,)
            with slam_th.lock:
                pose = slam.pose.copy()
                pts = slam_th.pts
                prob = slam.maps[0].probability() if frame[0] % 3 == 0 else None
                k = slam_th.processed
            frame[0] += 1
            return view.draw(pose, pts, prob,
                             f"|  {k} scans traités ({acq.count - k} sautés)")

        anim_slam = FuncAnimation(view.fig, update_slam, interval=100,
                                  blit=False, cache_frame_data=False)
    try:
        plt.show()
    finally:
        if slam_th:
            slam_th.running = False
        acq.running = False
        lidar.close()
        print("Lidar arrêté.")
    del anim


if __name__ == "__main__":
    main()
