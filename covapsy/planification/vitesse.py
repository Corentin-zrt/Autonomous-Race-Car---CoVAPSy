# -*- coding: utf-8 -*-
"""Profil de vitesse réaliste d'une trajectoire fermée (numpy seul).

Le profil est calculé par une méthode avant/arrière itérée jusqu'à
convergence sur un tour périodique :
- adhérence latérale : v <= sqrt(a_lat_max / |k|) ;
- accélération moteur décroissante avec la vitesse ;
- freinage maximal ;
- ellipse d'adhérence : a_long² / a_max² + a_lat² / a_lat_max² <= 1 ;
- vitesse de braquage : |d(delta)/dt| <= vitesse_braquage_rad_s.

Le même calcul est utilisé par la planification PC (`trajectoire.py`) et
par la version embarquée Webots (`trajectoire_np.py`).
"""

import math

import numpy as np


def _a_dispo(v, k_abs, a_max, a_lat_max):
    """Accélération longitudinale disponible sur l'ellipse d'adhérence."""
    if a_max <= 0.0:
        return 0.0
    r = (v * v * k_abs) / max(a_lat_max, 1e-9)
    if r >= 1.0:
        return 0.0
    return a_max * math.sqrt(max(0.0, 1.0 - r * r))


def _accel_moteur(v, voiture):
    """Accélération moteur : décroît linéairement avec la vitesse."""
    return voiture.a_acc_max * max(0.0, 1.0 - v / max(voiture.v_max, 1e-9))


def _vitesses_limites(k, ds, voiture):
    n = len(k)
    kk = np.abs(k)
    v_lim = np.minimum(voiture.v_max,
                       np.sqrt(voiture.a_lat_max / np.maximum(kk, 1e-9)))
    # limitation par la vitesse de braquage (d(delta)/dt)
    if getattr(voiture, "vitesse_braquage_rad_s", 0.0) > 0.0 and n > 2:
        delta = np.arctan(voiture.empattement * k)
        ddelta_ds = (np.roll(delta, -1) - np.roll(delta, 1)) / \
            np.maximum(np.roll(ds, 1) + ds, 1e-9)
        v_lim_braq = voiture.vitesse_braquage_rad_s / \
            np.maximum(np.abs(ddelta_ds), 1e-9)
        v_lim = np.minimum(v_lim, v_lim_braq)
    # repli explicite pour une trajectoire qui dépasse la butée de braquage
    if getattr(voiture, "v_braquage_sature", None) is not None:
        v_lim = np.where(kk > voiture.courbure_max,
                         np.minimum(v_lim, voiture.v_braquage_sature), v_lim)
    return np.maximum(v_lim, 0.05)


def profil_vitesse(k, ds, v_car, tours=None, max_iter=100, tol=1e-9):
    """Profil de vitesse périodique convergé et grandeurs associées.

    Renvoie (v, a_long, a_lat, t, temps_tour).
    """
    k = np.asarray(k, float)
    ds = np.asarray(ds, float)
    n = len(k)
    kk = np.abs(k)
    v = _vitesses_limites(k, ds, v_car).copy()

    # Passes avant/arrière répétées jusqu'à convergence du cycle fermé.
    for _ in range(max_iter):
        v_avant = v.copy()
        for i in range(n):
            j = (i + 1) % n
            a = _a_dispo(v[i], kk[i], _accel_moteur(v[i], v_car),
                         v_car.a_lat_max)
            v[j] = min(v[j], math.sqrt(max(v[i] * v[i] + 2.0 * a * ds[i], 0.0)))
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            a = _a_dispo(v[i], kk[i], v_car.a_frein_max, v_car.a_lat_max)
            v[i] = min(v[i], math.sqrt(max(v[j] * v[j] + 2.0 * a * ds[i], 0.0)))
        v = np.maximum(v, 0.05)
        if np.max(np.abs(v - v_avant)) < tol:
            break

    v_suiv = np.roll(v, -1)
    a_long = (v_suiv ** 2 - v ** 2) / (2.0 * np.maximum(ds, 1e-9))
    a_lat = v * v * k
    dt = 2.0 * ds / np.maximum(v + v_suiv, 1e-9)
    t = np.r_[0.0, np.cumsum(dt)[:-1]]
    return v, a_long, a_lat, t, float(np.sum(dt))


def verifier_profil_vitesse(k, ds, v, a_long, a_lat, voiture, tol=2e-3):
    """Contrôle des limites physiques du profil (pour diagnostics/tests)."""
    k = np.asarray(k, float)
    ds = np.asarray(ds, float)
    v = np.asarray(v, float)
    a_long = np.asarray(a_long, float)
    a_lat = np.asarray(a_lat, float)
    n = len(v)
    v_suiv = np.roll(v, -1)
    kk = np.abs(k)
    v_max_lim = np.minimum(voiture.v_max,
                           np.sqrt(voiture.a_lat_max / np.maximum(kk, 1e-9)))
    # tolérance sur la vitesse limite latérale (pas sur le repli braquage)
    v_ok = bool(np.all(np.isfinite(v)) and np.min(v) > 0.0
                and np.max(v) <= voiture.v_max + tol
                and np.max(v - v_max_lim) <= tol)
    a_lat_ok = bool(np.max(np.abs(a_lat)) <= voiture.a_lat_max + tol)
    # accélération : borne moteur pour a_long > 0, frein pour a_long < 0
    ratio = np.abs(a_lat) / max(voiture.a_lat_max, 1e-9)
    facteur = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(ratio, 1.0) ** 2))
    a_max_avant = voiture.a_acc_max * np.maximum(0.0, 1.0 - v / voiture.v_max) * facteur
    a_max_arriere = voiture.a_frein_max * facteur
    a_ok = bool(np.all(a_long <= a_max_avant + tol)
                and np.all(-a_long <= a_max_arriere + tol))
    a_nominal = np.where(
        a_long >= 0.0,
        voiture.a_acc_max * np.maximum(0.0, 1.0 - v / voiture.v_max),
        voiture.a_frein_max)
    ellipse = (np.abs(a_lat) / max(voiture.a_lat_max, 1e-9)) ** 2 + \
        (a_long / np.maximum(a_nominal, 1e-9)) ** 2
    return dict(
        ok=bool(v_ok and a_lat_ok and a_ok),
        v_ok=v_ok, a_lat_ok=a_lat_ok, a_long_ok=a_ok,
        v_max=float(np.max(v)),
        a_lat_max=float(np.max(np.abs(a_lat))),
        a_long_min=float(np.min(a_long)),
        a_long_max=float(np.max(a_long)),
        ratio_ellipse_max=float(np.max(ellipse)),
    )
