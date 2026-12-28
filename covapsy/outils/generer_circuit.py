#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Génère la carte d'un circuit pour voiture télécommandée, au même format que
la carte du SLAM (grille d'occupation, noir = mur, blanc = libre, gris =
inconnu ; grille carrée centrée sur l'origine, 5 cm par cellule par défaut).

La carte imite ce que verrait le lidar : la piste est libre (blanche), les
bordures sont des murs fins (noirs), tout ce qui est derrière les murs est
inconnu (gris). Option --bruit pour ajouter des imperfections type SLAM.

    python generer_circuit.py                       # -> circuit.png + circuit.yaml
    python generer_circuit.py --largeur 1.2 --bruit --sortie mon_circuit
"""

import argparse
import math
import os
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt

from ..cartographie.carte_io import sauver_carte
from ..config import RACINE

# Points de contrôle de la ligne centrale (m), parcourus dans le sens
# trigonométrique : longue ligne droite, épingle, chicane, courbes rapides.
POINTS_CONTROLE = np.array([
    [-6.0, -3.6], [-2.0, -3.7], [2.0, -3.7], [5.6, -3.6],   # ligne droite
    [7.3, -2.8], [7.6, -1.2], [6.6, -0.3],                   # virage 1
    [4.6, -0.2], [3.4, 0.6], [3.6, 1.8], [5.0, 2.2],         # chicane
    [6.8, 2.6], [7.4, 3.9], [6.6, 5.0], [5.4, 4.9],          # épingle
    [4.4, 4.0], [3.0, 3.4], [1.6, 4.0], [0.6, 5.2],          # enchaînement
    [-1.0, 5.8], [-3.6, 5.6], [-6.0, 5.2], [-7.2, 3.8],      # grande courbe
    [-6.4, 2.2], [-4.6, 1.2], [-4.2, -0.4], [-5.8, -1.2],    # S
    [-7.4, -2.0], [-7.2, -3.2],
])

# Autres tracés de test (points de contrôle dans le sens trigonométrique).
POINTS_OVALE = np.array([
    [-5.0, -2.8], [-2.5, -3.0], [0.0, -3.1], [2.5, -3.0], [5.0, -2.8],
    [6.0, -1.5], [6.0, 1.5], [5.0, 2.8],
    [2.5, 3.0], [0.0, 3.1], [-2.5, 3.0], [-5.0, 2.8],
    [-6.0, 1.5], [-6.0, -1.5],
])
POINTS_SINUEUX = np.array([
    [-6.0, -2.8], [-4.0, -2.2], [-2.5, -3.0], [-0.5, -2.2],
    [1.0, -2.9], [2.8, -2.1], [4.2, -2.7], [6.2, -1.8],
    [6.8, 0.0], [5.8, 1.4], [6.2, 2.6], [4.3, 3.1],
    [2.5, 2.3], [0.7, 3.1], [-1.0, 2.3], [-2.8, 3.0],
    [-4.5, 2.2], [-6.2, 2.7], [-7.0, 1.0], [-5.9, -0.4],
    [-6.6, -1.8],
])
POINTS_SERRE = np.array([
    [-4.5, -3.0], [-1.5, -3.0], [1.5, -3.0], [4.5, -3.0],
    [5.8, -1.8], [6.0, 0.0], [5.0, 1.3], [3.3, 1.2],
    [2.6, 0.2], [1.6, 0.8], [1.4, 2.2], [2.8, 3.0],
    [4.3, 3.2], [2.0, 3.5], [-0.8, 3.2], [-2.5, 2.2],
    [-1.6, 1.0], [-3.2, 0.3], [-4.8, 1.0], [-5.9, 0.0],
    [-5.8, -1.8],
])
VARIANTES = {
    "circuit": POINTS_CONTROLE,
    "ovale": POINTS_OVALE,
    "sinueux": POINTS_SINUEUX,
    "serre": POINTS_SERRE,
}


def ligne_centrale(points, pas=0.01):
    """Spline cubique périodique passant par les points, échantillonnée."""
    p = np.vstack([points, points[:1]])
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    cs = CubicSpline(d, p, bc_type="periodic")
    t = np.arange(0, d[-1], pas)
    return cs(t), d[-1]


def generer(largeur=1.0, epaisseur_mur=0.10, resolution=0.05, taille=20.0,
            bruit=False, graine=0, variante="circuit"):
    if variante not in VARIANTES:
        raise ValueError(f"variante de circuit inconnue : {variante}")
    c, longueur = ligne_centrale(VARIANTES[variante])
    n = int(math.ceil(taille / resolution))
    origine = -n * resolution / 2.0

    # Rasterise la ligne centrale puis distance de chaque cellule à elle
    masque = np.ones((n, n), dtype=bool)
    ix = np.floor((c[:, 0] - origine) / resolution).astype(int)
    iy = np.floor((c[:, 1] - origine) / resolution).astype(int)
    masque[iy, ix] = False
    dist = distance_transform_edt(masque) * resolution

    P = np.full((n, n), 0.5)                                   # inconnu
    P[dist < largeur / 2] = 0.0                                # piste libre
    P[(dist >= largeur / 2) & (dist < largeur / 2 + epaisseur_mur)] = 1.0  # murs

    if bruit:
        rng = np.random.default_rng(graine)
        libre = P == 0.0
        mur = P == 1.0
        # probabilités pas parfaitement saturées, quelques trous dans les murs
        P[libre] = rng.uniform(0.02, 0.15, libre.sum())
        P[mur] = rng.uniform(0.75, 0.98, mur.sum())
        trous = mur & (rng.random(P.shape) < 0.03)
        P[trous] = 0.5
    return P, resolution, (origine, origine), longueur


def main():
    ap = argparse.ArgumentParser(description="Génère une carte de circuit RC")
    ap.add_argument("--sortie",
                    default=os.path.join(RACINE, "trajectoire", "resultats", "circuit"),
                    help="nom de base (png+yaml)")
    ap.add_argument("--largeur", type=float, default=1.0, help="largeur de piste (m)")
    ap.add_argument("--resolution", type=float, default=0.05, help="m / cellule")
    ap.add_argument("--taille", type=float, default=20.0, help="côté de la carte (m)")
    ap.add_argument("--bruit", action="store_true", help="imperfections type SLAM")
    ap.add_argument("--afficher", action="store_true")
    ap.add_argument("--circuit", choices=sorted(VARIANTES), default="circuit",
                    help="tracé prédéfini (circuit, ovale, sinueux, serre)")
    a = ap.parse_args()

    P, res, orig, L = generer(a.largeur, resolution=a.resolution,
                              taille=a.taille, bruit=a.bruit,
                              variante=a.circuit)
    png, yml = sauver_carte(a.sortie, P, res, orig)
    print(f"Circuit {a.circuit} : longueur ligne centrale {L:.1f} m, largeur {a.largeur} m")
    print(f"Carte {P.shape[1]}x{P.shape[0]} cellules de {res*100:.0f} cm -> {png}, {yml}")

    if a.afficher:
        import matplotlib.pyplot as plt
        from ..cartographie.carte_io import extent
        plt.figure(figsize=(8, 8), num="Circuit")
        plt.imshow(P, cmap="gray_r", origin="lower", extent=extent(P, res, orig),
                   vmin=0, vmax=1, interpolation="nearest")
        plt.gca().set_aspect("equal")
        plt.xlabel("x (m)")
        plt.ylabel("y (m)")
        plt.show()


if __name__ == "__main__":
    main()
