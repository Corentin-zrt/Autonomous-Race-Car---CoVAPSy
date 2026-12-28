#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnostic d'une carte : ligne centrale, largeurs, clearance et courbure.

Usage :
    python -m covapsy.outils.diagnostic_carte carte.yaml --png diagnostic.png
"""

import argparse

import numpy as np

from ..cartographie.carte import analyser_carte, clearance_carrosserie
from ..cartographie.carte_io import charger_carte, extent
from ..config import charger_voiture
from ..planification.trajectoire import geometrie


def diagnostiquer(chemin_carte, voiture=None, pas=0.10):
    P, res, origine = charger_carte(chemin_carte)
    voiture = voiture or charger_voiture()
    infos = analyser_carte(P, res, origine, voiture, pas=pas)
    chemin, s, ds, cap, k = geometrie(infos["C"], pas)
    infos["chemin"] = chemin
    infos["s"], infos["ds"], infos["cap"], infos["k"] = s, ds, cap, k
    infos["longueur"] = float(s[-1] + ds[-1])
    infos["clearance_carrosserie"] = clearance_carrosserie(
        chemin, cap, infos["piste"], res, origine, voiture)
    infos["P"], infos["res"], infos["origine"] = P, res, origine
    return infos


def afficher(infos, voiture, sortie=None):
    import matplotlib
    if sortie:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P, res, origine = infos["P"], infos["res"], infos["origine"]
    C, N = infos["C"], infos["N"]
    wg, wd = infos["w_g"], infos["w_d"]
    s, k = infos["s"], infos["k"]
    fig = plt.figure(figsize=(13, 6.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 1], hspace=0.3)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(P, cmap="gray_r", origin="lower", extent=extent(P, res, origine),
              vmin=0, vmax=1, interpolation="nearest")
    ax.plot(C[:, 0], C[:, 1], color="#1f77b4", lw=2, label="ligne centrale")
    gauche, droite = C + wg[:, None] * N, C - wd[:, None] * N
    ax.plot(gauche[:, 0], gauche[:, 1], "--", color="#2ca02c", lw=1,
            label="limites roulables")
    ax.plot(droite[:, 0], droite[:, 1], "--", color="#2ca02c", lw=1)
    sc = ax.scatter(C[:, 0], C[:, 1], c=infos["clearance"], s=8,
                    cmap="viridis", zorder=4)
    fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02,
                 label="clearance au mur (m)")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(
        f"Ligne centrale | L={infos['longueur']:.1f} m | "
        f"R_min={1 / np.abs(k).max():.2f} m | "
        f"clearance min={infos['clearance'].min():.2f} m | "
        f"carrosserie min={infos['clearance_carrosserie']:.2f} m")

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(s, infos["clearance"], color="#1f77b4", lw=1.8, label="centre")
    ax1.axhline(voiture.largeur / 2 + voiture.marge, color="#d62728", ls="--",
                lw=1, label="seuil roulable")
    ax1.set_ylabel("clearance (m)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7)

    ax2 = fig.add_subplot(gs[1, 1], sharex=ax1)
    ax2.plot(s, wg + wd, color="#2ca02c", lw=1.8)
    ax2.set_xlabel("abscisse curviligne s (m)")
    ax2.set_ylabel("largeur roulable (m)")
    ax2.grid(True, alpha=0.3)

    if sortie:
        fig.savefig(sortie, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print("Figure ->", sortie)
    else:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description="Diagnostic carte / ligne centrale")
    ap.add_argument("carte", help="carte .yaml")
    ap.add_argument("--pas", type=float, default=0.10)
    ap.add_argument("--png", help="enregistrer la figure au lieu de l'afficher")
    ap.add_argument("--marge", type=float, default=None,
                    help="surcharger la marge voiture (m)")
    a = ap.parse_args()
    voiture = charger_voiture(**({"marge": a.marge} if a.marge is not None else {}))
    infos = diagnostiquer(a.carte, voiture, pas=a.pas)
    print(f"Longueur ligne centrale : {infos['longueur']:.2f} m")
    print(f"R_min centre {1 / np.abs(infos['k']).max():.2f} m")
    print(f"Clearance centre min/méd : {infos['clearance'].min():.2f} / "
          f"{np.median(infos['clearance']):.2f} m")
    print(f"Clearance carrosserie min : {infos['clearance_carrosserie']:.2f} m")
    print(f"Largeur roulable min/méd : {(infos['w_g'] + infos['w_d']).min():.2f} / "
          f"{np.median(infos['w_g'] + infos['w_d']):.2f} m")
    afficher(infos, voiture, a.png)


if __name__ == "__main__":
    main()
