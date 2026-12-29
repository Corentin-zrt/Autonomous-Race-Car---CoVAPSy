# -*- coding: utf-8 -*-
"""
Recomposition des scans du lidar "tournant" de Webots (RpLidarA2).

Ce que renvoie Webots
---------------------
Dans le simulateur CoVAPSy (pas de temps 32 ms, tete a 12 tr/s), la tete du
lidar tourne de ~138 deg a chaque pas, mais la camera de profondeur interne ne
voit que ~90 deg : l'image renvoyee par getRangeImage() est une MOSAIQUE de
secteurs de 90 deg pris a des pas differents (et des colonnes pas mises a jour
depuis plusieurs pas). Voiture en mouvement, ces secteurs ne se raccordent pas :
le scan est deforme, et le recalage du SLAM se trompe surtout en cap
(la carte "tourne" et se dedouble).

Correction
----------
On lit l'image a CHAQUE pas (lidar.enable(basicTimeStep)). Une colonne dont la
valeur a change vient d'etre mesuree : on lui associe la pose odometrique du
lidar a ce pas. Pour fournir un scan au SLAM, chaque impact est replace dans
le repere du lidar a l'instant present grace a l'odometrie (deplacement
relatif sur quelques pas seulement, donc tres precis). Les colonnes trop
anciennes sont ignorees.
"""

import math

import numpy as np


class LidarTournant:
    def __init__(self, n, angles, empattement=0.257, avance_lidar=0.20,
                 age_max=8, r_min=0.12, r_max=11.5):
        self.n = n
        self.cos_a, self.sin_a = np.cos(angles), np.sin(angles)
        self.L = empattement
        self.avance = avance_lidar
        self.age_max = age_max                 # en pas de simulation
        self.r_min, self.r_max = r_min, r_max
        self.k = 0                             # numero du pas courant
        self.precedent = None
        self.r = np.full(n, np.inf)
        self.pas_mesure = np.full(n, -10 ** 9, dtype=np.int64)
        H = age_max + 2
        self.H = H
        self.poses = np.zeros((H, 3))          # pose odometrique du lidar par pas
        self.arr = np.zeros(3)                 # pose odometrique essieu arriere
        self.fraction_neuve = 1.0              # diagnostic

    def redefinir_angles(self, angles):
        """Met à jour la convention angulaire après calibration/auto-détection."""
        self.cos_a, self.sin_a = np.cos(angles), np.sin(angles)

    def odometrie(self, v, braquage_rad, dt):
        """Modele bicyclette (braquage > 0 = gauche), a appeler a chaque pas."""
        if not (np.isfinite(v) and np.isfinite(braquage_rad)) or dt <= 0:
            return
        x, y, th = self.arr
        ds = v * dt
        dth = ds * math.tan(braquage_rad) / self.L
        thm = th + dth / 2
        self.arr = np.array([x + ds * math.cos(thm), y + ds * math.sin(thm), th + dth])

    def _pose_lidar(self):
        x, y, th = self.arr
        return np.array([x + self.avance * math.cos(th), y + self.avance * math.sin(th), th])

    def mesure(self, brut):
        """A appeler a chaque pas avec lidar.getRangeImage()."""
        self.k += 1
        r = np.asarray(brut[:self.n], dtype=float)
        self.poses[self.k % self.H] = self._pose_lidar()
        if self.precedent is None:
            neuf = np.ones(self.n, bool)
        else:
            neuf = ~((r == self.precedent) | (np.isnan(r) & np.isnan(self.precedent)))
        self.precedent = r.copy()
        self.r[neuf] = r[neuf]
        self.pas_mesure[neuf] = self.k
        self.fraction_neuve = float(neuf.mean())

    def points(self):
        """Impacts (N,2) dans le repere du lidar au pas courant (x avant, y gauche),
        chaque colonne corrigee du deplacement depuis sa mesure."""
        r = self.r
        age = self.k - self.pas_mesure
        ok = (age <= self.age_max) & np.isfinite(r) & (r > self.r_min) & (r < self.r_max)
        px, py = r[ok] * self.cos_a[ok], r[ok] * self.sin_a[ok]
        # carrosserie (repere du lidar, avant la correction)
        carr = (px > -0.35) & (px < 0.20) & (np.abs(py) < 0.13)
        px, py = px[~carr], py[~carr]
        k_mes = self.pas_mesure[ok][~carr]
        P = self.poses[k_mes % self.H]                 # pose lidar a la mesure
        c, s = np.cos(P[:, 2]), np.sin(P[:, 2])
        wx = P[:, 0] + c * px - s * py                 # repere odometrique
        wy = P[:, 1] + s * px + c * py
        x0, y0, th0 = self.poses[self.k % self.H]
        c0, s0 = math.cos(th0), math.sin(th0)
        dx, dy = wx - x0, wy - y0
        return np.column_stack([c0 * dx + s0 * dy, -s0 * dx + c0 * dy])
