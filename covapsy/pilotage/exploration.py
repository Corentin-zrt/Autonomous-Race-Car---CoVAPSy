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
                portee_max=12.0, vitesse_max=1.2, seuil_libre=None,
                dilatation_deg=0.0):
    """Choisit le gap frontal le plus sûr.

    Retourne (angle_deg, vitesse_m_s, infos). L'angle est positif à gauche.
    """
    d = np.asarray(donnees_lidar, float).copy()
    n = len(d)
    if n == 0:
        return 0.0, 0.3, dict(gap=None)
    # 0 / non fini = pas d'écho : traité comme libre jusqu'à portée max
    invalide = (~np.isfinite(d)) | (d <= 0.0)
    d[invalide] = portee_max
    d = np.clip(d, 0.0, portee_max)
    if seuil_libre is None:
        # Un rayon est considéré comme « libre » s'il voit plus loin que ce
        # seuil : on cherche ainsi un couloir de visibilité, pas seulement
        # l'absence d'obstacle à courte distance.
        seuil_libre = 1.2
    angles = _angles_indices(n)
    frontal = np.abs(angles) <= 90.0
    # obstacles proches : dilatation angulaire pour tenir compte de la largeur
    bloque = np.zeros(n, bool)
    proches = frontal & (d < seuil_libre)
    for i in np.nonzero(proches)[0]:
        # demi-largeur angulaire occupée par la voiture à cette distance
        demi = math.degrees(math.atan2(largeur_voiture / 2.0 + marge,
                                       max(d[i], 0.25)))
        demi = max(dilatation_deg, demi)
        idx = np.arange(n)
        ecart = (angles - angles[i] + 180.0) % 360.0 - 180.0
        bloque |= (np.abs(ecart) <= demi) & frontal
    libre = frontal & ~bloque

    # chercher les composantes contiguës dans l'ordre croissant des angles
    ordre = np.argsort(angles)
    a_sorted = angles[ordre]
    l_sorted = libre[ordre]
    gaps = []
    i = 0
    while i < len(ordre):
        if not l_sorted[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(ordre) and l_sorted[j + 1]:
            j += 1
        idx_gap = ordre[i:j + 1]
        ang_gap = angles[idx_gap]
        # centre pondéré par la distance (ou centre géométrique si égal)
        w = np.maximum(d[idx_gap], 0.05) ** 2
        centre = float(np.sum(ang_gap * w) / np.sum(w))
        d_min = float(np.min(d[idx_gap]))
        d_max = float(np.max(d[idx_gap]))
        largeur = float(ang_gap[-1] - ang_gap[0])
        # privilégier un gap large, profond et proche de l'axe
        score = d_min + 0.015 * largeur - 0.004 * abs(centre)
        gaps.append(dict(centre=centre, d_min=d_min, d_max=d_max,
                         largeur=largeur, score=score, indices=idx_gap))
        i = j + 1
    if not gaps:
        # tout est bloqué : tourner vers la direction la plus dégagée
        i_max = int(np.argmax(np.where(frontal, d, -1.0)))
        angle = float(angles[i_max])
        infos = dict(gap=None, d_min=float(d[i_max]), d_max=float(d[i_max]))
        return angle, max(0.25, 0.25 * d[i_max]), infos
    meilleur = max(gaps, key=lambda g: g["score"])
    angle = meilleur["centre"]
    # vitesse : distance libre dans un couloir central autour du gap choisi
    proche_centre = np.abs(angles - angle) <= 12.0
    d_avant = float(np.min(d[proche_centre])) if proche_centre.any() \
        else meilleur["d_min"]
    # distance au premier obstacle dans le couloir central ±10°
    front = np.abs(angles) <= 10.0
    d_front = float(np.percentile(d[front], 15)) if front.any() else d_avant
    d_secu = min(d_avant, d_front)
    # Loi de vitesse : base prudente près des murs, avec un gain sur les
    # lignes droites dégagées (clearance suffisante et faible braquage).
    base = min(vitesse_max, 0.70 * d_secu - 0.60)
    # La demande de braquage ralentit les virages serrés ; sur les lignes
    # droites (angle faible) la vitesse de base est conservée.
    f_angle = max(0.55, 1.0 - 0.45 * min(abs(angle) / 45.0, 1.0))
    vitesse = max(0.15, min(vitesse_max, base * f_angle))
    infos = dict(gap=meilleur, d_min=meilleur["d_min"],
                 d_max=meilleur["d_max"], d_front=d_front)
    return angle, vitesse, infos


def follow_the_gap_simple(donnees_lidar, **kw):
    """Compatibilité : renvoie seulement (angle_deg, vitesse_m_s)."""
    angle, vitesse, _ = choisir_gap(donnees_lidar, **kw)
    return angle, vitesse
