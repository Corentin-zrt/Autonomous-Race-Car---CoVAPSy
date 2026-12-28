#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyse hors ligne d'un run enregistré (.npz) : métriques + figure.

    python -m covapsy.outils.analyser_run runs/run_xxx.npz --png resultat.png
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def _champ(d, nom):
    champs = [str(c) for c in d["etat_champs"]] if "etat_champs" in d else []
    if nom not in champs:
        return None
    return d["etat"][:, champs.index(nom)].astype(float)


def analyser_run(chemin):
    """Extrait les métriques principales d'un fichier .npz de run."""
    d = np.load(chemin, allow_pickle=False)
    t = d["etat_t"].astype(float) if "etat_t" in d else np.zeros(0)
    v = _champ(d, "v")
    v_prof = _champ(d, "v_prof")
    e_lat = _champ(d, "e_lat")
    e_cap = _champ(d, "e_cap")
    score = _champ(d, "score")
    ttc = _champ(d, "ttc")
    braq = _champ(d, "braq")
    braq_cons = _champ(d, "braq_cons")
    tour = _champ(d, "tour")
    t_dernier = _champ(d, "t_dernier")
    t_meilleur = _champ(d, "t_meilleur")
    phase = [str(x) for x in d["etat_phase"]] if "etat_phase" in d else []
    conduite = [str(x) for x in d["etat_conduite"]] if "etat_conduite" in d else []
    scans_rejetes = _champ(d, "scans_rejetes")
    calcul_en_cours = _champ(d, "calcul_en_cours")

    def stat(a, fn, defaut=None):
        if a is None or not len(a):
            return defaut
        fini = a[np.isfinite(a)]
        if not len(fini):
            return defaut
        return float(fn(fini))

    tours = []
    if t_dernier is not None:
        vals = []
        for x in t_dernier:
            if np.isfinite(x) and (not vals or x != vals[-1]):
                vals.append(float(x))
        tours = vals
    if not tours and tour is not None and len(tour):
        # reconstruire les changements de tour
        change = np.flatnonzero(np.diff(tour[np.isfinite(tour)]) != 0)
        if len(change):
            tours = list(np.diff(t[np.isfinite(tour)])[change])
    durees_phase = {}
    if t.size > 1:
        dt = float(np.median(np.diff(t)))
        phases = np.array(phase)
        for ph in sorted(set(phase)):
            if ph:
                durees_phase[ph] = float(np.sum(phases == ph)) * dt
    resume = dict(
        fichier=str(chemin), n_etats=int(len(t)),
        duree_s=float(t[-1] - t[0]) if len(t) > 1 else 0.0,
        v_moy=stat(v, np.mean), v_max=stat(v, np.max),
        a_lat_max=stat(_champ(d, "a_lat"), lambda a: np.max(np.abs(a))),
        a_long_max=stat(_champ(d, "a_long"), lambda a: np.max(np.abs(a))),
        e_lat_max=stat(e_lat, lambda a: np.max(np.abs(a))),
        e_lat_rms=stat(e_lat, lambda a: float(np.sqrt(np.mean(a * a)))),
        e_cap_max=stat(e_cap, lambda a: np.max(np.abs(a))),
        score_min=stat(score, np.min), score_moy=stat(score, np.mean),
        ttc_min=stat(ttc, np.min),
        temps_tour_dernier=tours[-1] if tours else None,
        temps_tour_meilleur=stat(t_meilleur, np.min),
        scans_rejetes_max=stat(scans_rejetes, np.max, 0.0),
        calcul_en_cours=bool(stat(calcul_en_cours, np.max, 0.0) or 0.0 > 0.5),
        phases=durees_phase,
        conduites=sorted(set(c for c in conduite if c)),
    )
    return resume, d


def figure_run(d, resume, sortie=None):
    import matplotlib
    if sortie:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(resume["fichier"], allow_pickle=False)
    t = d["etat_t"].astype(float) if "etat_t" in d else np.zeros(0)
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axs[0].plot(t, _champ(d, "v"), label="v réelle")
    if _champ(d, "v_prof") is not None:
        axs[0].plot(t, _champ(d, "v_prof"), "--", label="v profil")
    if _champ(d, "v_cons") is not None:
        axs[0].plot(t, _champ(d, "v_cons"), ":", label="v consigne")
    axs[0].set_ylabel("v (m/s)")
    axs[0].legend(fontsize=8)
    axs[0].grid(True, alpha=0.3)
    if _champ(d, "e_lat") is not None:
        axs[1].plot(t, _champ(d, "e_lat"), label="écart latéral (m)")
    if _champ(d, "e_cap") is not None:
        axs[1].plot(t, _champ(d, "e_cap"), label="écart de cap (deg)")
    axs[1].set_ylabel("suivi")
    axs[1].legend(fontsize=8)
    axs[1].grid(True, alpha=0.3)
    if _champ(d, "score") is not None:
        axs[2].plot(t, _champ(d, "score"), label="score SLAM")
    if _champ(d, "ttc") is not None:
        ttc = _champ(d, "ttc")
        axs[2].plot(t, np.clip(ttc, 0, 5), label="TTC (s, plafonné)")
    axs[2].set_xlabel("temps (s)")
    axs[2].set_ylabel("localisation / sécurité")
    axs[2].legend(fontsize=8)
    axs[2].grid(True, alpha=0.3)
    fig.suptitle(f"Analyse run — {Path(resume['fichier']).name}")
    fig.tight_layout()
    if sortie:
        Path(sortie).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(sortie, dpi=130, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description="Analyse hors ligne d'un run .npz")
    ap.add_argument("run", help="fichier .npz enregistré")
    ap.add_argument("--png", help="enregistrer la figure dans ce fichier")
    a = ap.parse_args()
    resume, d = analyser_run(a.run)
    for k, v in resume.items():
        print(f"{k:22s}: {v}")
    if a.png:
        figure_run(d, resume, a.png)
        print("Figure ->", a.png)
    elif not os.environ.get("PSC_ANALYSE_SANS_FIGURE"):
        figure_run(d, resume, None)


if __name__ == "__main__":
    main()
