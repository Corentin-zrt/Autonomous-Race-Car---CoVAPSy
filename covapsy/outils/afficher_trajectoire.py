#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Affiche la trajectoire optimale et son profil de vitesse sur la carte.

    python afficher_trajectoire.py circuit.yaml trajectoire.csv
    python afficher_trajectoire.py circuit.yaml trajectoire.csv --png resultat.png

Gauche : carte (même rendu que la fenêtre SLAM : noir = mur, blanc = libre,
gris = inconnu) + trajectoire colorée par la vitesse, départ et sens.
Droite : vitesse et angle de braquage en fonction de l'abscisse curviligne.
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from ..cartographie.carte_io import charger_carte, extent
from ..config import RACINE

# rampe séquentielle à une teinte (bleu clair -> bleu foncé) : lisible sur
# fond blanc/gris et sans arc-en-ciel
CMAP_V = LinearSegmentedColormap.from_list(
    "vitesse", plt.get_cmap("Blues")(np.linspace(0.35, 1.0, 256)))


def lire_csv(chemin):
    entete = open(chemin, encoding="utf-8").readline().lstrip("# ").strip()
    meta = dict(t.split("=", 1) for t in entete.split())
    d = np.genfromtxt(chemin, delimiter=",", names=True, skip_header=1)
    return d, meta


def main():
    ap = argparse.ArgumentParser(description="Trajectoire + vitesse sur la carte")
    ap.add_argument("carte")
    ap.add_argument("csv", nargs="?",
                    default=os.path.join(RACINE, "trajectoire", "resultats",
                                         "trajectoire.csv"))
    ap.add_argument("--png", help="enregistrer la figure dans ce fichier")
    a = ap.parse_args()

    P, res, origine = charger_carte(a.carte)
    d, meta = lire_csv(a.csv)
    x, y, v, s = d["x_m"], d["y_m"], d["v_mps"], d["s_m"]
    T = float(meta["temps_tour_s"])

    fig = plt.figure(figsize=(15, 7.5), num="Trajectoire optimale")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.3, wspace=0.18)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(P, cmap="gray_r", origin="lower", extent=extent(P, res, origine),
              vmin=0, vmax=1, interpolation="nearest")

    xy = np.column_stack([np.r_[x, x[0]], np.r_[y, y[0]]])
    segs = np.stack([xy[:-1], xy[1:]], 1)
    lc = LineCollection(segs, cmap=CMAP_V, linewidths=3, capstyle="round")
    lc.set_array(v)
    lc.set_clim(v.min(), v.max())
    ax.add_collection(lc)
    cb = fig.colorbar(lc, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("vitesse (m/s)")

    # départ + sens de parcours, points de vitesse mini (sommets de virage)
    ax.plot(x[0], y[0], "o", ms=9, mfc="white", mec="black", zorder=5)
    ax.annotate("", xy=(x[5], y[5]), xytext=(x[0], y[0]),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5), zorder=6)
    n = len(v)
    w = 10                                   # minimum local sur +/- 10 points
    mins = [i for i in range(n)
            if (i + np.argmin(v[[(i + j) % n for j in range(-w, w + 1)]]) - w) % n == i
            and v[i] < v.max() - 0.3]
    for i in mins:
        ax.annotate(f"{v[i]:.1f}", (x[i], y[i]), xytext=(6, 6),
                    textcoords="offset points", fontsize=8, color="#222222",
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    ax.plot(x[mins], y[mins], "o", ms=4, color="#333333", zorder=5)

    m = 1.0
    ax.set_xlim(x.min() - m, x.max() + m)
    ax.set_ylim(y.min() - m, y.max() + m)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Trajectoire optimale  |  tour {T:.2f} s, "
                 f"{s[-1]:.1f} m, v moy {s[-1] / T:.2f} m/s")

    gris = "#9a9a9a"
    ax_v = fig.add_subplot(gs[0, 1])
    ax_v.plot(s, v, color="#1f5fa8", lw=2)
    ax_v.set_ylabel("vitesse (m/s)")
    ax_v.set_title("Profil de vitesse")
    ax_v.set_ylim(0, v.max() * 1.1)

    ax_b = fig.add_subplot(gs[1, 1], sharex=ax_v)
    ax_b.plot(s, d["braquage_deg"], color="#1f5fa8", lw=2)
    bm = float(meta.get("braquage_max_deg", 25))
    for b in (bm, -bm):
        ax_b.axhline(b, color=gris, lw=1, ls="--")
    ax_b.text(s[-1], bm, " limite", va="center", fontsize=8, color="#555555")
    ax_b.set_ylabel("braquage (°)")
    ax_b.set_xlabel("abscisse curviligne s (m)")
    ax_b.set_title("Angle de braquage (gauche > 0)")

    for axx in (ax_v, ax_b):
        axx.grid(True, color="#e5e5e5", lw=0.8)
        axx.spines[["top", "right"]].set_visible(False)
        axx.set_xlim(0, s[-1])

    if a.png:
        fig.savefig(a.png, dpi=130, bbox_inches="tight")
        print("Figure ->", a.png)
    else:
        plt.show()


if __name__ == "__main__":
    main()
