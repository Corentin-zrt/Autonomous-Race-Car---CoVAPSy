# -*- coding: utf-8 -*-
"""Fonctions de sécurité : distance frontale, TTC et obstacles dans le couloir."""

import numpy as np

PARE_CHOCS_M = 0.14


def distance_frontale(donnees_lidar_m, demi_angle_deg=12,
                      d_min=0.1, d_max=12.0, percentile=20):
    """Distance robuste (m) dans un secteur frontal ±demi_angle_deg."""
    donnees = np.asarray(donnees_lidar_m, float)
    if len(donnees) == 0:
        return float("inf")
    k = int(demi_angle_deg)
    secteur = np.r_[donnees[:k + 1], donnees[-k:]]
    valides = secteur[np.isfinite(secteur) & (secteur > d_min) & (secteur < d_max)]
    if not len(valides):
        return float("inf")
    return float(np.percentile(valides, percentile))


def temps_avant_collision(distance_m, vitesse_m_s, pare_chocs_m=PARE_CHOCS_M):
    """TTC (s) pour un obstacle fixe ; inf si arrêté ou distance infinie."""
    if not np.isfinite(distance_m) or vitesse_m_s <= 0.1:
        return float("inf")
    return max(float(distance_m) - pare_chocs_m, 0.0) / float(vitesse_m_s)


def masque_couloir(pts, vitesse_m_s, portee_base=0.5, portee_vitesse=0.8,
                   demi_largeur=0.20, x_min=0.10):
    """Masque des points lidar dans le couloir frontal de sécurité."""
    if pts is None or not len(pts):
        return np.zeros(0, bool)
    pts = np.asarray(pts, float)
    portee = portee_base + portee_vitesse * max(float(vitesse_m_s), 0.0)
    return ((pts[:, 0] > x_min) & (pts[:, 0] < portee)
            & (np.abs(pts[:, 1]) < demi_largeur))
