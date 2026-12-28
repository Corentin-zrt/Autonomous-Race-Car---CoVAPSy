# -*- coding: utf-8 -*-
"""Outils géométriques communs pour les chemins fermés (version scipy)."""

import math

import numpy as np
from scipy.interpolate import splprep, splev


def aire_signee(p):
    """Aire signée d'un polygone fermé (positive = sens trigonométrique)."""
    p = np.asarray(p, float)
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1)
                             - np.roll(p[:, 0], -1) * p[:, 1]))


def reechantillonner_periodique(pts, pas, lissage=0.0):
    """Spline périodique et points espacés de `pas` (abscisse curviligne).

    `lissage` est la tolérance de splprep (somme des carrés des résidus).
    """
    pts = np.asarray(pts, float)
    garde = np.r_[True, np.hypot(*np.diff(pts, axis=0).T) > 1e-6]
    pts = pts[garde]
    if len(pts) < 3:
        raise ValueError("au moins 3 points distincts requis")
    if np.hypot(*(pts[0] - pts[-1])) < 1e-6:
        pts = pts[:-1]
    pts = np.vstack([pts, pts[:1]])                 # fermeture explicite
    tck, _ = splprep([pts[:, 0], pts[:, 1]], s=lissage, per=1)
    u = np.linspace(0, 1, 4000, endpoint=False)
    x, y = splev(u, tck)
    seg = np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))
    s = np.r_[0, np.cumsum(seg)]
    L = s[-1]
    n = max(int(round(L / pas)), 10)
    uu = np.interp(np.linspace(0, L, n, endpoint=False), s, np.r_[u, 1.0])
    x, y = splev(uu, tck)
    return np.stack([x, y], 1), tck
