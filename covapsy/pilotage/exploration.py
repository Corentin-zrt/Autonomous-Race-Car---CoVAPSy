# -*- coding: utf-8 -*-
"""Exploration locale sûre : recherche de gap (Follow The Gap robuste).

Entrée : distances lidar (m) indexées par angle en degrés, 0 = devant,
indices croissants = gauche (convention du contrôleur CoVAPSy).
Sortie : couloir libre choisi et vitesse conseillée.
"""

import math

import numpy as np


def _angles_indices(n):
    idx = np.arange(n, dtype=float)
    return np.where(idx <= n / 2, idx, idx - n)      # 0..180, -179..-1


def choisir_gap(donnees_lidar, largeur_voiture=0.20, marge=0.18,
                portee_max=12.0, vitesse_max=1.2, seuil_libre=0.6,
                dilatation_deg=0.0, braquage_max_deg=18.0):
    """Choisit le gap frontal et la vitesse d'exploration.

    Seuls les obstacles à moins de `seuil_libre` ferment un passage (élargis
    de la demi-voiture + marge). Dans le gap retenu, on vise la moyenne des
    angles pondérée par la distance² ; sans obstacle proche, c'est le Follow
    The Gap simple, qui suit bien les virages. La vitesse est proportionnelle
    à la distance libre devant et réduite de moitié en butée de braquage.

    Appelé à chaque pas de simulation (4 ms) : tout est vectorisé.
    Retourne (angle_deg, vitesse_m_s, infos). L'angle est positif à gauche.
    """
    d = np.asarray(donnees_lidar, float).copy()
    n = len(d)
    if n == 0:
        return 0.0, 0.3, dict(gap=None)
    # 0 / non fini = pas d'écho : traité comme libre jusqu'à portée max
    d[(~np.isfinite(d)) | (d <= 0.0)] = portee_max
    d = np.clip(d, 0.0, portee_max)
    angles = _angles_indices(n)
    ordre = np.argsort(angles)
    ordre = ordre[np.abs(angles[ordre]) <= 90.0]      # de -90° à +90°
    a, r = angles[ordre], d[ordre]

    # obstacles proches, dilatés de la largeur de la voiture
    proches = r < seuil_libre
    demi = np.degrees(np.arctan2(largeur_voiture / 2.0 + marge,
                                 np.maximum(r[proches], 0.25)))
    demi = np.maximum(demi, dilatation_deg)
    libre = ~np.any(np.abs(a[:, None] - a[proches][None, :]) <= demi[None, :],
                    axis=1)

    d_front = float(np.percentile(d[np.abs(angles) <= 10.0], 15))

    # composantes contiguës de rayons libres
    bords = np.flatnonzero(np.diff(np.r_[0, libre.astype(int), 0]))
    gaps = []
    for i, j in zip(bords[::2], bords[1::2]):
        w = np.maximum(r[i:j], 0.05) ** 2
        centre = float(np.sum(a[i:j] * w) / np.sum(w))
        largeur = float(a[j - 1] - a[i])
        # gap large et profond, proche de l'axe
        score = float(np.mean(r[i:j])) + 0.015 * largeur - 0.004 * abs(centre)
        gaps.append(dict(centre=centre, d_min=float(r[i:j].min()),
                         d_max=float(r[i:j].max()), largeur=largeur,
                         score=score, indices=ordre[i:j]))
    if not gaps:
        # tout est bloqué : tourner vers la direction la plus dégagée
        k = int(np.argmax(r))
        return float(a[k]), max(0.25, 0.25 * float(r[k])), dict(
            gap=None, d_min=float(r[k]), d_max=float(r[k]), d_front=d_front)
    meilleur = max(gaps, key=lambda g: g["score"])
    angle = meilleur["centre"]
    vitesse = min(0.9 * d_front, vitesse_max)
    vitesse *= 1.0 - 0.5 * min(abs(angle) / braquage_max_deg, 1.0)
    vitesse = max(0.15, vitesse)
    infos = dict(gap=meilleur, d_min=meilleur["d_min"],
                 d_max=meilleur["d_max"], d_front=d_front)
    return angle, vitesse, infos


def follow_the_gap_simple(donnees_lidar, **kw):
    """Compatibilité : renvoie seulement (angle_deg, vitesse_m_s)."""
    angle, vitesse, _ = choisir_gap(donnees_lidar, **kw)
    return angle, vitesse
