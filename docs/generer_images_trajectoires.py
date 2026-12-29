#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Génère une image « ligne centrale + trajectoire optimale » par circuit.

    python docs/generer_images_trajectoires.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from covapsy.cartographie.carte_io import charger_carte, extent
from covapsy.config import charger_voiture
from covapsy.planification.trajectoire import calculer

VOITURE = charger_voiture()
IMG = os.path.join(ROOT, "docs", "images")
os.makedirs(IMG, exist_ok=True)

CIRCUITS = [
    ("circuit", os.path.join(ROOT, "trajectoire", "exemples", "circuit.yaml")),
    ("circuit_ovale", os.path.join(ROOT, "trajectoire", "exemples", "circuit_ovale.yaml")),
    ("circuit_sinueux", os.path.join(ROOT, "trajectoire", "exemples", "circuit_sinueux.yaml")),
    ("circuit_serre", os.path.join(ROOT, "trajectoire", "exemples", "circuit_serre.yaml")),
    ("circuit_ovale_bruit", os.path.join(ROOT, "trajectoire", "exemples", "circuit_ovale_bruit.yaml")),
    ("piste_webots", os.path.join(ROOT, "simulateur", "controllers", "controller_jaune",
                                  "piste_webots.yaml")),
]


def generer_une(nom, chemin):
    P, res, origine = charger_carte(chemin)
    r = calculer(chemin, VOITURE, pas=0.10, maxiter=80)
    C, xy = r["centre"], r["xy"]
    # les tableaux peuvent avoir un nombre de points légèrement différent
    # (repli / rééchantillonnage) : on affiche chacun tel quel.
    d = np.hypot(*(xy - C).T) if xy.shape == C.shape else None
    fig, ax = plt.subplots(figsize=(8.5, 8.0))
    ax.imshow(P, cmap="gray_r", origin="lower", extent=extent(P, res, origine),
              vmin=0, vmax=1, interpolation="nearest")
    ax.plot(C[:, 0], C[:, 1], "--", color="#1f77b4", lw=2.2,
            label="ligne centrale")
    ax.plot(xy[:, 0], xy[:, 1], "-", color="#d62728", lw=2.4,
            label="trajectoire optimale")
    # départ et sens de parcours
    ax.plot(xy[0, 0], xy[0, 1], "o", ms=8, mfc="white", mec="#d62728",
            zorder=5, label="départ")
    c = r["contraintes"]
    titre = (f"{nom} — centre et trajectoire optimale\n"
             f"L={r['longueur']:.1f} m, T={r['temps_tour']:.2f} s, "
             f"R_min={c['R_min_observe']:.2f} m, "
             f"clearance carrosserie={r['clearance_carrosserie']:.2f} m")
    if d is not None:
        titre += f"\nécart max centre/trajectoire = {d.max():.3f} m"
    if not c["courbure_ok"]:
        titre += f" — courbure dépassée sur {c['points_hors_courbure']} points"
    ax.set_title(titre, fontsize=10)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    sortie = os.path.join(IMG, f"centre_optimal_{nom}.png")
    fig.savefig(sortie, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"{nom:20s} L={r['longueur']:.2f} m T={r['temps_tour']:.2f} s "
          f"dmax={d.max() if d is not None else float('nan'):.3f} m "
          f"courbure_ok={c['courbure_ok']} -> {sortie}")
    return dict(nom=nom, P=P, res=res, origine=origine, r=r)


def main():
    donnes = []
    for nom, chemin in CIRCUITS:
        if os.path.exists(chemin):
            donnes.append(generer_une(nom, chemin))
        else:
            print("absent :", chemin)
    # figure comparative des variantes (hors base et webots)
    variantes = [d for d in donnes if d["nom"] in ("circuit_ovale", "circuit_sinueux", "circuit_serre")]
    if variantes:
        fig, axs = plt.subplots(1, len(variantes), figsize=(5 * len(variantes), 5))
        if len(variantes) == 1:
            axs = [axs]
        for ax, d in zip(axs, variantes):
            P, res, o, r = d["P"], d["res"], d["origine"], d["r"]
            ax.imshow(P, cmap="gray_r", origin="lower", extent=extent(P, res, o),
                      vmin=0, vmax=1, interpolation="nearest")
            ax.plot(r["centre"][:, 0], r["centre"][:, 1], "--", color="#1f77b4",
                    lw=1.8, label="centre")
            ax.plot(r["xy"][:, 0], r["xy"][:, 1], "-", color="#d62728",
                    lw=1.8, label="optimal")
            ax.set_aspect("equal")
            ax.set_title(f"{d['nom']}\nL={r['longueur']:.1f} m, "
                         f"T={r['temps_tour']:.2f} s")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.legend(fontsize=7)
        fig.suptitle("Ligne centrale et trajectoire optimale — circuits variantes",
                     fontsize=13)
        fig.tight_layout()
        sortie = os.path.join(IMG, "variantes_trajectoires.png")
        fig.savefig(sortie, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("image ->", sortie)


if __name__ == "__main__":
    main()
