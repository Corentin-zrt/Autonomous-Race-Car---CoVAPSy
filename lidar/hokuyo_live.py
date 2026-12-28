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

import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

from covapsy.capteurs.hokuyo import HokuyoSCIP, ScipError  # noqa: E402
from slam2d import ScanMatchingSLAM, SlamView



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
