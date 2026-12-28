#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SLAM 2D par scan matching (scan -> carte), dans l'esprit de Hector SLAM.

Principe
--------
* La carte est une grille d'occupation en log-odds, gardée à 3 résolutions
  (ex. 5 cm, 10 cm, 20 cm).
* Pour chaque nouveau scan, on cherche la pose (x, y, theta) qui place au mieux
  les points du scan sur les cellules occupées de la carte : on minimise
  sum_i (1 - M(S_i(pose)))^2 par Gauss-Newton, où M est la carte interpolée
  de façon bilinéaire (ce qui donne aussi son gradient).
  On commence sur la grille grossière (grand bassin de convergence) puis on
  affine sur les grilles plus fines.
* Une fois la pose trouvée, on met à jour la carte (rayons libres + impacts
  occupés) dès que le lidar a assez bougé.

Aucune odométrie n'est nécessaire : la prédiction utilise un modèle à vitesse
constante. Le lidar doit rester à peu près horizontal (déplacement plan).

Utilisation seule (rejouer un enregistrement fait avec hokuyo_live.py --save) :
    python slam2d.py scans.csv
"""

import math
import numpy as np

from ..capteurs.scan import points_depuis_polaire


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class GridMap:
    """Grille d'occupation log-odds carrée, centrée sur l'origine du monde."""

    L_OCC, L_FREE, L_MIN, L_MAX = 0.9, -0.4, -4.0, 4.0

    def __init__(self, resolution, size_m):
        self.res = resolution
        self.n = int(math.ceil(size_m / resolution))
        self.origin = -self.n * resolution / 2.0      # coin bas-gauche (m)
        self.L = np.zeros((self.n, self.n), dtype=np.float32)   # [iy, ix]

    # -- interpolation bilinéaire de la probabilité d'occupation + gradient --
    def interp(self, pts):
        u = (pts[:, 0] - self.origin) / self.res - 0.5
        v = (pts[:, 1] - self.origin) / self.res - 0.5
        x0 = np.floor(u).astype(np.int64)
        y0 = np.floor(v).astype(np.int64)
        ok = (x0 >= 0) & (y0 >= 0) & (x0 < self.n - 1) & (y0 < self.n - 1)
        x0c = np.clip(x0, 0, self.n - 2)
        y0c = np.clip(y0, 0, self.n - 2)
        fx = u - x0
        fy = v - y0
        P = 1.0 / (1.0 + np.exp(-self.L[[y0c, y0c, y0c + 1, y0c + 1],
                                        [x0c, x0c + 1, x0c, x0c + 1]]))
        m00, m10, m01, m11 = P
        M = (1 - fy) * ((1 - fx) * m00 + fx * m10) + fy * ((1 - fx) * m01 + fx * m11)
        dMx = ((1 - fy) * (m10 - m00) + fy * (m11 - m01)) / self.res
        dMy = ((1 - fx) * (m01 - m00) + fx * (m11 - m10)) / self.res
        M[~ok] = 0.0
        dMx[~ok] = 0.0
        dMy[~ok] = 0.0
        return M, dMx, dMy

    def _cells(self, pts):
        ix = np.floor((pts[:, 0] - self.origin) / self.res).astype(np.int64)
        iy = np.floor((pts[:, 1] - self.origin) / self.res).astype(np.int64)
        ok = (ix >= 0) & (iy >= 0) & (ix < self.n) & (iy < self.n)
        return iy[ok] * self.n + ix[ok]

    # -- mise à jour de la carte avec un scan placé dans le monde --
    def update(self, sensor_xy, hits_world, free_world):
        occ = np.unique(self._cells(hits_world))
        free = np.setdiff1d(np.unique(self._cells(free_world)), occ,
                            assume_unique=True)
        flat = self.L.reshape(-1)
        flat[free] += self.L_FREE
        flat[occ] += self.L_OCC
        np.clip(flat, self.L_MIN, self.L_MAX, out=flat)

    def probability(self):
        return 1.0 / (1.0 + np.exp(-self.L))

    def extent(self):
        a = self.origin
        b = self.origin + self.n * self.res
        return (a, b, a, b)


class ScanMatchingSLAM:
    def __init__(self, resolution=0.05, map_size=40.0, levels=3,
                 iterations=(4, 4, 6), min_range=0.1, max_range=30.0,
                 update_dist=0.10, update_angle=math.radians(3),
                 score_min=0.15, max_dxy=0.5, max_dth_deg=25.0):
        # levels[0] = la plus fine
        self.maps = [GridMap(resolution * 2 ** k, map_size) for k in range(levels)]
        self.iterations = iterations
        self.min_range, self.max_range = min_range, max_range
        self.update_dist, self.update_angle = update_dist, update_angle
        self.pose = np.array([0.0, 0.0, math.pi / 2])   # avant du lidar = haut
        self.prev_pose = self.pose.copy()
        self.last_update_pose = None
        self.trajectory = [self.pose[:2].copy()]
        self.n_scans = 0
        self.score = 1.0
        self.dernier_score = 1.0
        self.scans_rejetes = 0
        self.dernier_infos = {}
        self.score_min = score_min
        self.max_dxy = max_dxy
        self.max_dth = math.radians(max_dth_deg)

    # -------------------------------------------------------------------
    @staticmethod
    def _transform(pose, pts):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        x = c * pts[:, 0] - s * pts[:, 1] + pose[0]
        y = s * pts[:, 0] + c * pts[:, 1] + pose[1]
        return np.stack([x, y], 1)

    def _match(self, gmap, pts, pose, iters):
        pose = pose.copy()
        for _ in range(iters):
            w = self._transform(pose, pts)
            M, dMx, dMy = gmap.interp(w)
            c, s = math.cos(pose[2]), math.sin(pose[2])
            dth_x = -s * pts[:, 0] - c * pts[:, 1]
            dth_y = c * pts[:, 0] - s * pts[:, 1]
            J = np.stack([dMx, dMy, dMx * dth_x + dMy * dth_y], 1)
            r = 1.0 - M
            H = J.T @ J + np.diag([1e-3, 1e-3, 1e-3])
            g = J.T @ r
            if not np.all(np.isfinite(H)):
                break
            try:
                delta = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            # limite le pas pour éviter les sauts aberrants
            delta[:2] = np.clip(delta[:2], -0.3, 0.3)
            delta[2] = np.clip(delta[2], -0.2, 0.2)
            pose += delta
            if abs(delta[0]) < 1e-4 and abs(delta[1]) < 1e-4 and abs(delta[2]) < 1e-4:
                break
        pose[2] = _wrap(pose[2])
        return pose

    def _update_map(self, pose, pts):
        sensor = pose[:2]
        hits = self._transform(pose, pts)
        d = np.hypot(pts[:, 0], pts[:, 1])
        for gmap in self.maps:
            step = gmap.res
            n_s = int(math.ceil(d.max() / step)) if len(d) else 0
            if n_s == 0:
                continue
            t = np.arange(n_s) * step
            frac = t[None, :] / d[:, None]                  # (rayons, échantillons)
            mask = t[None, :] < (d[:, None] - gmap.res)
            fx = sensor[0] + (hits[:, 0:1] - sensor[0]) * frac
            fy = sensor[1] + (hits[:, 1:2] - sensor[1]) * frac
            free = np.stack([fx[mask], fy[mask]], 1)
            gmap.update(sensor, hits, free)

    # -------------------------------------------------------------------
    def score_scan(self, pose, pts, gmap=None):
        """Moyenne et fraction d'inliers du champ d'occupation pour une pose."""
        gmap = self.maps[0] if gmap is None else gmap
        if not len(pts):
            return 0.0, 0.0
        M, _, _ = gmap.interp(self._transform(pose, pts))
        return float(np.mean(M)), float(np.mean(M > 0.5))

    def process(self, angles, dist_mm):
        """Intègre un scan (angles en rad, distances en mm). Renvoie la pose."""
        d = np.asarray(dist_mm, float) / 1000.0
        pts = points_depuis_polaire(angles, d, self.min_range, self.max_range)
        if len(pts) < 20:
            self.dernier_infos = dict(accepte=False, raison="trop_peu_de_points",
                                      score=0.0)
            return self.pose

        if self.n_scans == 0:
            self._update_map(self.pose, pts)
            self.last_update_pose = self.pose.copy()
            self.n_scans = 1
            self.score = self.dernier_score = 1.0
            self.dernier_infos = dict(accepte=True, score=1.0, inliers=1.0)
            return self.pose

        # Prédiction à vitesse constante
        vel = self.pose - self.prev_pose
        vel[2] = _wrap(vel[2])
        ancienne = self.pose.copy()
        guess = self.pose + vel
        # Scan matching grossier -> fin
        pose = guess.copy()
        for lvl in reversed(range(len(self.maps))):
            pose = self._match(self.maps[lvl], pts, pose,
                               self.iterations[min(lvl, len(self.iterations) - 1)])
        sc, inl = self.score_scan(pose, pts)
        dxy = float(np.hypot(*(pose[:2] - guess[:2])))
        dth = abs(_wrap(pose[2] - guess[2]))
        accepte = (sc >= self.score_min and dxy <= self.max_dxy
                   and dth <= self.max_dth)
        self.dernier_score = sc
        if accepte:
            self.score = sc
            self.prev_pose = self.pose
            self.pose = pose
            self.dernier_infos = dict(accepte=True, score=sc, inliers=inl,
                                      raison="", dxy=dxy, dth=dth)
            lu = self.last_update_pose
            if (np.hypot(*(self.pose[:2] - lu[:2])) > self.update_dist
                    or abs(_wrap(self.pose[2] - lu[2])) > self.update_angle):
                self._update_map(self.pose, pts)
                self.last_update_pose = self.pose.copy()
        else:
            self.score = 0.0
            self.scans_rejetes += 1
            self.pose = ancienne
            self.dernier_infos = dict(accepte=False, score=sc, inliers=inl,
                                      raison="score_faible" if sc < self.score_min
                                      else "deplacement_aberrant",
                                      dxy=dxy, dth=dth)
        self.trajectory.append(self.pose[:2].copy())
        self.n_scans += 1
        return self.pose


def rejouer_scans_csv(path, resolution=0.05, map_size=40.0, **kw):
    """Rejoue un CSV enregistré par hokuyo_live.py --save, sans interface.

    Renvoie (slam, poses, rejets).
    """
    rows = [np.array(l.strip().split(","), dtype=np.float64)
            for l in open(path, encoding="utf-8") if l.strip()]
    slam = ScanMatchingSLAM(resolution=resolution, map_size=map_size, **kw)
    poses = []
    for row in rows:
        dist = row[1:]
        cluster = max(1, round(1080 / max(len(dist) - 1, 1)))
        steps = np.arange(len(dist)) * cluster
        ang = (steps - 540) * 2 * math.pi / 1440
        poses.append(slam.process(ang, dist).copy())
    return slam, np.asarray(poses), slam.scans_rejetes


# --------------------------------------------------------------------------
#  Fenêtre graphique SLAM (utilisée par hokuyo_live.py et par le mode rejeu)
# --------------------------------------------------------------------------
class SlamView:
    def __init__(self, slam, view_size=None):
        import matplotlib.pyplot as plt
        self.slam = slam
        self.fig, self.ax = plt.subplots(figsize=(8, 8), num="SLAM - carte")
        g = slam.maps[0]
        self.img = self.ax.imshow(g.probability(), cmap="gray_r", origin="lower",
                                  extent=g.extent(), vmin=0, vmax=1,
                                  interpolation="nearest")
        self.traj, = self.ax.plot([], [], "-", color="tab:blue", lw=1.2)
        self.scan, = self.ax.plot([], [], ".", ms=1.5, color="tab:red")
        self.robot, = self.ax.plot([], [], "o", color="tab:green", ms=8)
        self.heading, = self.ax.plot([], [], "-", color="tab:green", lw=2.5)
        self.ax.set_aspect("equal")
        self.ax.set_xlabel("x (m)")
        self.ax.set_ylabel("y (m)")
        self.title = self.ax.set_title("SLAM")
        self.view_size = view_size
        if view_size:
            self.ax.set_xlim(-view_size, view_size)
            self.ax.set_ylim(-view_size, view_size)

    def draw(self, pose, pts_sensor=None, map_prob=None, info=""):
        if map_prob is not None:
            self.img.set_data(map_prob)
        tr = np.array(self.slam.trajectory)
        self.traj.set_data(tr[:, 0], tr[:, 1])
        x, y, th = pose
        self.robot.set_data([x], [y])
        self.heading.set_data([x, x + 0.5 * math.cos(th)], [y, y + 0.5 * math.sin(th)])
        if pts_sensor is not None and len(pts_sensor):
            w = ScanMatchingSLAM._transform(pose, pts_sensor)
            self.scan.set_data(w[:, 0], w[:, 1])
        self.title.set_text(f"SLAM  |  x={x:+.2f} m  y={y:+.2f} m  "
                            f"θ={math.degrees(th):+.1f}°  {info}")
        return self.img, self.traj, self.scan, self.robot, self.heading, self.title


# --------------------------------------------------------------------------
#  Rejeu d'un fichier CSV enregistré par hokuyo_live.py --save
# --------------------------------------------------------------------------
def _replay(path, resolution, map_size):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    rows = [np.array(l.strip().split(","), dtype=np.int64)
            for l in open(path) if l.strip()]
    slam = ScanMatchingSLAM(resolution=resolution, map_size=map_size)
    view = SlamView(slam, view_size=15)
    it = iter(rows)

    def update(_):
        try:
            row = next(it)
        except StopIteration:
            return ()
        dist = row[1:]
        cluster = max(1, round(1080 / max(len(dist) - 1, 1)))
        steps = np.arange(len(dist)) * cluster
        ang = (steps - 540) * 2 * math.pi / 1440
        pose = slam.process(ang, dist)
        d = dist / 1000.0
        ok = d > 0.1
        pts = np.stack([d[ok] * np.cos(ang[ok]), d[ok] * np.sin(ang[ok])], 1)
        prob = slam.maps[0].probability() if slam.n_scans % 5 == 0 else None
        return view.draw(pose, pts, prob, f"scan {slam.n_scans}/{len(rows)}")

    anim = FuncAnimation(view.fig, update, interval=10, cache_frame_data=False)
    plt.show()
    del anim


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Rejoue un CSV de scans dans le SLAM")
    ap.add_argument("csv")
    ap.add_argument("--resolution", type=float, default=0.05)
    ap.add_argument("--map-size", type=float, default=40.0)
    a = ap.parse_args()
    _replay(a.csv, a.resolution, a.map_size)
