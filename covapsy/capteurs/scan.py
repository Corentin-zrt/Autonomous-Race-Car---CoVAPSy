# -*- coding: utf-8 -*-
"""Traitement commun des scans lidar (Webots recomposé ou Hokuyo réel)."""

import numpy as np


def points_depuis_polaire(angles, ranges_m, r_min=0.12, r_max=11.5,
                          carrosserie=False):
    """Convertit (angles rad, distances m) en points (N,2) dans le repère lidar.

    Les mesures hors bornes/non finies sont écartées. Si `carrosserie` est vrai,
    retire la zone d'auto-réflexion du proto TT-02 (x avant, y gauche).
    """
    angles = np.asarray(angles, float)
    ranges = np.asarray(ranges_m, float)
    ok = (np.isfinite(ranges) & np.isfinite(angles)
          & (ranges > r_min) & (ranges < r_max))
    a, r = angles[ok], ranges[ok]
    pts = np.column_stack([r * np.cos(a), r * np.sin(a)])
    if carrosserie and len(pts):
        p = pts
        auto = (p[:, 0] > -0.35) & (p[:, 0] < 0.20) & (np.abs(p[:, 1]) < 0.13)
        pts = p[~auto]
    return pts
