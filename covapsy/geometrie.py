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


def courbure_triplet(p0, p1, p2):
    """Courbure signée (1/m) au sommet p1 connaissant p0, p1, p2."""
    a = p1 - p0
    b = p2 - p1
    la, lb = math.hypot(a[0], a[1]), math.hypot(b[0], b[1])
    cross = a[0] * b[1] - a[1] * b[0]
    dot = a[0] * b[0] + a[1] * b[1]
    ds = 0.5 * (la + lb)
    return math.atan2(cross, dot) / max(ds, 1e-9)


def courbure_locale(P, i):
    """Courbure signée (1/m) au sommet i d'un polygone fermé."""
    P = np.asarray(P, float)
    n = len(P)
    return courbure_triplet(P[(i - 1) % n], P[i], P[(i + 1) % n])


def courbure_arc(P):
    """Courbure signée (1/m) par abscisse curviligne sur un chemin fermé."""
    P = np.asarray(P, float)
    n = len(P)
    e = np.roll(P, -1, 0) - P                    # segment i -> i+1
    ep = np.roll(e, 1, 0)                        # segment i-1 -> i
    le = np.hypot(e[:, 0], e[:, 1])
    lp = np.hypot(ep[:, 0], ep[:, 1])
    cross = ep[:, 0] * e[:, 1] - ep[:, 1] * e[:, 0]
    dot = ep[:, 0] * e[:, 0] + ep[:, 1] * e[:, 1]
    dpsi = np.arctan2(cross, dot)
    ds = 0.5 * (lp + le)
    return dpsi / np.maximum(ds, 1e-9)
