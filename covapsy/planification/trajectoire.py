#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trajectoire optimale + profil de vitesse d'une voiture RC sur une carte
d'occupation (format de carte_io.py / slam2d.py).

Étapes
------
1. Carte -> zone roulable : cellules libres (P < seuil), puis érosion de la
   demi-largeur de la voiture + marge (le CENTRE de la voiture doit y rester).
2. Ligne centrale : squelette (axe médian) de la zone libre, boucle fermée
   robuste (gère les circuits à plusieurs îlots). Largeurs disponibles à
   gauche/droite mesurées dans la zone roulable.
3. Trajectoire : P_i = C_i + a_i * N_i, a_i dans [-w_droite, w_gauche].
   On minimise   sum |P''|^2  +  lambda * sum |P'|^2
   (courbure + longueur) par moindres carrés bornés (scipy lsq_linear).
   lambda = 0 donne la trajectoire à courbure minimale ; on balaie lambda et on
   garde la trajectoire au temps au tour minimal qui respecte le braquage
   (|courbure| <= tan(braquage_max) / empattement).
4. Profil de vitesse (modèle "g-g", ellipse d'adhérence) :
   - v <= sqrt(a_lat_max / |k|)  (adhérence latérale) et v <= v_max ;
   - passe avant : accélération moteur a_acc(v) = a_acc_max (1 - v / v_max),
     réduite par l'ellipse sqrt(1 - (a_lat / a_lat_max)^2) ;
   - passe arrière : freinage a_frein_max, même ellipse ;
   - circuit fermé : on enchaîne plusieurs tours et on garde celui du milieu.
5. Sortie CSV : s, x, y, cap, courbure, braquage, v, a_long, a_lat, t.

    python trajectoire_optimale.py circuit.yaml
    python trajectoire_optimale.py circuit.yaml --braquage-max 22 --a-lat-max 6
"""

import argparse
import math
from dataclasses import asdict

import numpy as np
from scipy.interpolate import splev
from scipy.optimize import lsq_linear

from ..cartographie.carte import analyser_carte, clearance_carrosserie
from ..cartographie.carte_io import charger_carte
from ..config import Voiture
from ..geometrie import reechantillonner_periodique as _reechantillonner


# --------------------------------------------------------------------------
# 3. Optimisation de la trajectoire
# --------------------------------------------------------------------------
def optimiser_trajectoire(C, N, w_g, w_d, lam=0.0, mu=0.05):
    """Moindres carrés bornés sur les décalages latéraux a_i.
    mu : petite régularisation sur la variation de a (trajectoire lisse)."""
    n = len(C)
    I = np.eye(n)
    D2 = np.roll(I, 1, 1) - 2 * I + np.roll(I, -1, 1)   # dérivée 2nde périodique
    D1 = np.roll(I, -1, 1) - I                           # dérivée 1ère
    blocs_A, blocs_b = [], []
    for D, w in ((D2, 1.0), (D1, math.sqrt(lam))):
        if w == 0:
            continue
        for k in range(2):
            blocs_A.append(w * D * N[:, k][None, :])
            blocs_b.append(-w * D @ C[:, k])
    blocs_A.append(math.sqrt(mu) * D1)
    blocs_b.append(np.zeros(n))
    A = np.vstack(blocs_A)
    b = np.concatenate(blocs_b)
    lo = -np.maximum(w_d, 1e-6)
    hi = np.maximum(w_g, 1e-6)
    lo = np.minimum(lo, hi - 2e-6)
    res = lsq_linear(A, b, bounds=(lo, hi), method="trf", tol=1e-10,
                     max_iter=2000)
    return C + res.x[:, None] * N, res.x


def geometrie(chemin, pas):
    """Rééchantillonne le chemin fermé et calcule s, cap, courbure."""
    # lissage : tolérance ~5 mm par point
    P, tck = _reechantillonner(chemin, pas, lissage=len(chemin) * 0.005 ** 2)
    n = len(P)
    u = np.linspace(0, 1, 4000, endpoint=False)
    # paramètres u des points P : recalcul par plus proche voisin (fin)
    x, y = splev(u, tck)
    d = (x[None, :] - P[:, :1]) ** 2 + (y[None, :] - P[:, 1:]) ** 2
    up = u[np.argmin(d, axis=1)]
    dx, dy = splev(up, tck, der=1)
    ddx, ddy = splev(up, tck, der=2)
    k = (dx * ddy - dy * ddx) / np.power(dx * dx + dy * dy, 1.5)
    cap = np.arctan2(dy, dx)
    ds = np.hypot(*np.diff(np.vstack([P, P[:1]]), axis=0).T)
    s = np.r_[0, np.cumsum(ds)[:-1]]
    return P, s, ds, cap, k


# --------------------------------------------------------------------------
# 4. Profil de vitesse
# --------------------------------------------------------------------------
def profil_vitesse(k, ds, v_car: Voiture, tours=3):
    n = len(k)
    kk = np.tile(np.abs(k), tours)
    dd = np.tile(ds, tours)
    v_lim = np.minimum(v_car.v_max, np.sqrt(v_car.a_lat_max / np.maximum(kk, 1e-9)))

    def a_dispo(v, ki, a_max):
        r = (v * v * ki) / v_car.a_lat_max
        return a_max * math.sqrt(max(0.0, 1.0 - min(r, 1.0) ** 2))

    v = v_lim.copy()
    # passe avant (accélération)
    for i in range(len(v) - 1):
        a = a_dispo(v[i], kk[i], v_car.a_acc_max * (1 - v[i] / v_car.v_max))
        v[i + 1] = min(v[i + 1], math.sqrt(v[i] ** 2 + 2 * a * dd[i]))
    # passe arrière (freinage)
    for i in range(len(v) - 1, 0, -1):
        a = a_dispo(v[i], kk[i], v_car.a_frein_max)
        v[i - 1] = min(v[i - 1], math.sqrt(v[i] ** 2 + 2 * a * dd[i - 1]))
    m = tours // 2
    v = v[m * n:(m + 1) * n]
    v_suiv = np.roll(v, -1)
    a_long = (v_suiv ** 2 - v ** 2) / (2 * ds)
    a_lat = v * v * k
    dt = 2 * ds / (v + v_suiv)
    t = np.r_[0, np.cumsum(dt)[:-1]]
    return v, a_long, a_lat, t, float(dt.sum())


# --------------------------------------------------------------------------
def calculer(chemin_carte, voiture=Voiture(), pas=0.10,
             lambdas=(0.0, 0.005, 0.01, 0.02, 0.05, 0.1)):
    P, res, origine = charger_carte(chemin_carte)
    infos = analyser_carte(P, res, origine, voiture, pas=pas)
    C, N, w_g, w_d = infos["C"], infos["N"], infos["w_g"], infos["w_d"]
    if np.any(w_g + w_d <= 0):
        print("ATTENTION : piste trop étroite par endroits pour la voiture + marge")

    k_max = voiture.courbure_max
    meilleur = None
    for lam in lambdas:
        chemin, a = optimiser_trajectoire(C, N, w_g, w_d, lam)
        Pt, s, ds, cap, k = geometrie(chemin, pas)
        v, a_long, a_lat, t, T = profil_vitesse(k, ds, voiture)
        ok = np.abs(k).max() <= k_max
        print(f"  lambda={lam:<6g} temps au tour {T:6.2f} s   "
              f"R_min {1/np.abs(k).max():.2f} m   {'ok' if ok else 'braquage dépassé'}")
        if ok and (meilleur is None or T < meilleur["temps_tour"]):
            meilleur = dict(lam=lam, xy=Pt, s=s, cap=cap, k=k, v=v,
                            a_long=a_long, a_lat=a_lat, t=t, temps_tour=T)
    if meilleur is None:
        raise RuntimeError(
            f"Aucune trajectoire ne respecte le rayon de braquage minimal "
            f"({1/k_max:.2f} m) : circuit trop serré pour cette voiture.")
    meilleur["braquage"] = np.arctan(voiture.empattement * meilleur["k"])
    meilleur["centre"] = C
    meilleur["bords"] = (C + w_g[:, None] * N, C - w_d[:, None] * N)
    meilleur["clearance"] = infos["clearance"]
    meilleur["clearance_carrosserie"] = clearance_carrosserie(
        meilleur["xy"], meilleur["cap"], infos["piste"], res, origine, voiture)
    return meilleur


def sauver_csv(chemin, r, voiture):
    entete = ("# temps_tour_s={:.3f} lambda={} {}\n".format(
        r["temps_tour"], r["lam"],
        " ".join(f"{k}={v}" for k, v in asdict(voiture).items())))
    cols = np.column_stack([r["s"], r["xy"][:, 0], r["xy"][:, 1], r["cap"],
                            r["k"], np.degrees(r["braquage"]), r["v"],
                            r["a_long"], r["a_lat"], r["t"]])
    with open(chemin, "w", encoding="utf-8") as f:
        f.write(entete)
        f.write("s_m,x_m,y_m,cap_rad,courbure_1pm,braquage_deg,v_mps,"
                "a_long_mps2,a_lat_mps2,t_s\n")
        np.savetxt(f, cols, delimiter=",", fmt="%.5f")


def main():
    ap = argparse.ArgumentParser(description="Trajectoire et vitesse optimales")
    ap.add_argument("carte", help="carte .yaml (ou .png à côté d'un .yaml)")
    ap.add_argument("--sortie", default="trajectoire.csv")
    ap.add_argument("--pas", type=float, default=0.10, help="pas de discrétisation (m)")
    d = Voiture()
    for nom, val in asdict(d).items():
        ap.add_argument("--" + nom.replace("_", "-"), type=float, default=val)
    a = ap.parse_args()
    voiture = Voiture(**{k: getattr(a, k) for k in asdict(d)})

    print(f"Voiture : rayon de braquage min {1/voiture.courbure_max:.2f} m, "
          f"v_max {voiture.v_max} m/s, a_lat_max {voiture.a_lat_max} m/s²")
    r = calculer(a.carte, voiture, pas=a.pas)
    sauver_csv(a.sortie, r, voiture)
    print(f"Meilleure trajectoire : lambda={r['lam']}, temps au tour "
          f"{r['temps_tour']:.2f} s, longueur {r['s'][-1]:.1f} m, "
          f"v moy {r['s'][-1]/r['temps_tour']:.2f} m/s, "
          f"v min/max {r['v'].min():.2f}/{r['v'].max():.2f} m/s -> {a.sortie}")


if __name__ == "__main__":
    main()
