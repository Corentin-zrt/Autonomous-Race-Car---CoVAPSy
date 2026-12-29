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
   On minimise la courbure + longueur + lissage du décalage sous la contrainte
   explicite |κ_i| <= tan(braquage_max) / empattement (SLSQP, courbure et
   gradient évalués par abscisse curviligne). Si la piste est trop serrée pour
   la voiture, la meilleure solution est renvoyée avec un diagnostic.
4. Profil de vitesse (modèle "g-g", ellipse d'adhérence, boucle fermée) :
   - v <= sqrt(a_lat_max / |k|) et v <= v_max ;
   - limitation par la vitesse de braquage |d(delta)/dt| <= omega_braquage ;
   - passes avant/arrière itérées jusqu'à convergence périodique ;
   - ellipse d'adhérence sur accélération moteur décroissante et freinage ;
   - contrôle final des limites physiques.
5. Sortie CSV : s, x, y, cap, courbure, braquage, v, a_long, a_lat, t.

    python trajectoire_optimale.py exemples/circuit.yaml
    python trajectoire_optimale.py exemples/circuit.yaml --braquage-max 22 --a-lat-max 6
"""

import argparse
import math
import os
from dataclasses import asdict

import numpy as np
from scipy.optimize import lsq_linear, minimize

from ..cartographie.carte import (analyser_carte, clearance_carrosserie,
                                  echantillonner_champ)
from ..cartographie.carte_io import charger_carte
from ..config import RACINE, Voiture
from ..geometrie import aire_signee, courbure_arc, courbure_triplet
from .vitesse import profil_vitesse, verifier_profil_vitesse


# --------------------------------------------------------------------------
# 3. Optimisation de la trajectoire
# --------------------------------------------------------------------------
def _operateurs(n):
    I = np.eye(n)
    D2 = np.roll(I, 1, 1) - 2 * I + np.roll(I, -1, 1)
    D1 = np.roll(I, -1, 1) - I
    return D1, D2


def _solution_lsq(C, N, w_g, w_d, lam, mu):
    """Solution initiale rapide : moindres carrés bornés sans contrainte de courbure."""
    n = len(C)
    D1, D2 = _operateurs(n)
    blocs_A, blocs_b = [], []
    for D, w in ((D2, 1.0), (D1, math.sqrt(lam))):
        if w == 0:
            continue
        for k in range(2):
            blocs_A.append(w * D * N[:, k][None, :])
            blocs_b.append(-w * (D @ C[:, k]))
    blocs_A.append(math.sqrt(mu) * D1)
    blocs_b.append(np.zeros(n))
    lo = np.minimum(-np.maximum(w_d, 1e-6), np.maximum(w_g, 1e-6) - 2e-6)
    hi = np.maximum(w_g, 1e-6)
    res = lsq_linear(np.vstack(blocs_A), np.concatenate(blocs_b),
                     bounds=(lo, hi), method="trf", tol=1e-10, max_iter=2000)
    return res.x


def _objectif(C, N, a, lam, mu, D1, D2):
    """Objectif quadratique de la trajectoire (courbure + longueur + lissage)."""
    n = len(C)
    P = C + a[:, None] * N
    D2P = D2 @ P
    D1P = D1 @ P
    D1a = D1 @ a
    return float((np.sum(D2P * D2P) + lam * np.sum(D1P * D1P)
                  + mu * np.sum(D1a * D1a)) / n)


def _gradient_objectif(C, N, a, lam, mu, D1, D2):
    """Gradient exact de l'objectif par rapport aux décalages a."""
    n = len(C)
    g = np.zeros(n)
    for k in range(2):
        ak = a * N[:, k]
        P = C + a[:, None] * N
        r2 = D2 @ (D2 @ P[:, k])
        r1 = D1.T @ (D1 @ P[:, k])
        g += 2.0 * N[:, k] * (r2 + lam * r1)
    g += 2.0 * mu * (D1.T @ (D1 @ a))
    return g / n


def optimiser_trajectoire(C, N, w_g, w_d, lam=0.01, mu=0.05, voiture=None,
                          maxiter=80, retour_infos=False):
    """Optimise les décalages latéraux sous contrainte |κ| <= κ_max.

    Le problème est résolu par SLSQP : objectif quadratique (courbure +
    longueur + lissage du décalage), bornes -w_d <= a <= w_g, contraintes
    non linéaires κ_max² - κ_i² >= 0. La courbure et son gradient sont
    évalués par différences finies locales en abscisse curviligne.
    """
    voiture = voiture or Voiture()
    C = np.asarray(C, float)
    N = np.asarray(N, float)
    n = len(C)
    kmax = voiture.courbure_max
    # petite marge numérique pour que la contrainte SLSQP reste strictement
    # sous la butée de braquage malgré la tolérance du solveur
    kmax_eff = kmax * (1.0 - 1e-4)
    D1, D2 = _operateurs(n)
    lo = np.minimum(-np.maximum(w_d, 1e-6), np.maximum(w_g, 1e-6) - 2e-6)
    hi = np.maximum(w_g, 1e-6)

    def chemin(a):
        return C + a[:, None] * N

    def objectif(a):
        return _objectif(C, N, a, lam, mu, D1, D2)

    def gradient(a):
        return _gradient_objectif(C, N, a, lam, mu, D1, D2)

    def contraintes(a):
        k = courbure_arc(chemin(a))
        return (kmax_eff * kmax_eff - k * k) / (kmax_eff * kmax_eff)

    def jac_contraintes(a):
        P = chemin(a)
        k = courbure_arc(P)
        J = np.zeros((n, n))
        eps = 1e-5
        for i in range(n):
            im, ip = (i - 1) % n, (i + 1) % n
            p_m, p_0, p_p = P[im], P[i], P[ip]
            for j, (d_m, d_0, d_p) in (
                    (im, (eps * N[im], 0.0, 0.0)),
                    (i, (0.0, eps * N[i], 0.0)),
                    (ip, (0.0, 0.0, eps * N[ip]))):
                kp = courbure_triplet(p_m + d_m, p_0 + d_0, p_p + d_p)
                J[i, j] = -2.0 * k[i] * ((kp - k[i]) / eps) / (kmax_eff * kmax_eff)
        return J

    # La solution moindres carrés est l'optimum exact de l'objectif sous les
    # seules bornes latérales. Si elle respecte aussi la courbure, c'est
    # l'optimum contraint : il ne faut pas revenir à la ligne centrale.
    a_zero = np.zeros(n)
    k_zero = courbure_arc(C)
    a_lsq = _solution_lsq(C, N, w_g, w_d, lam, mu)
    k_lsq = courbure_arc(chemin(a_lsq))
    if np.abs(k_lsq).max() <= kmax:
        a_final, k_final = a_lsq, k_lsq
        infos = dict(ok=True, iter=0, methode="lsq",
                     max_courbure=float(np.abs(k_final).max()),
                     message="optimum moindres carrés faisable")
    else:
        # Initialisation : la solution moindres carrés est un bon point de
        # départ quand elle n'est pas trop infaisable ; sinon la ligne centrale.
        if np.abs(k_lsq).max() <= 2.0 * kmax:
            a0 = a_lsq
        else:
            a0 = a_zero
        # SLSQP est sensible à l'échelle de l'objectif : on normalise par
        # l'échelle de l'objectif pour que les pas ne soient pas minuscules.
        echelle = 100.0
        def objectif_scaled(a):
            return echelle * objectif(a)
        def gradient_scaled(a):
            return echelle * gradient(a)
        res = minimize(
            objectif_scaled, a0, jac=gradient_scaled, method="SLSQP",
            bounds=list(zip(lo, hi)),
            constraints=[{"type": "ineq", "fun": contraintes,
                          "jac": jac_contraintes}],
            options={"maxiter": maxiter, "ftol": 1e-9, "disp": False})
        # Choisir entre la ligne centrale et le résultat SLSQP :
        # - si au moins un candidat est faisable, le meilleur objectif faisable ;
        # - sinon, le moins courbé (cas piste trop serrée).
        candidats = [("slsqp", res.x), ("initial", a_zero)]
        if np.abs(k_lsq).max() <= 2.0 * kmax:
            candidats.append(("lsq", a_lsq))
        evals = []
        for nom, a in candidats:
            kk = courbure_arc(chemin(a))
            evals.append((nom, a, kk, abs(kk).max(), objectif(a)))
        faisables = [e for e in evals if e[3] <= kmax * (1.0 + 1e-4)]
        if faisables:
            nom, a_final, k_final, _, _ = min(faisables, key=lambda e: e[4])
        else:
            nom, a_final, k_final, _, _ = min(evals, key=lambda e: e[3])
        infos = dict(ok=bool(np.abs(k_final).max() <= kmax * (1 + 1e-4)),
                     iter=int(getattr(res, "nit", 0)), methode=nom,
                     max_courbure=float(np.abs(k_final).max()),
                     message=str(getattr(res, "message", "")))
    chemin_final = chemin(a_final)
    if retour_infos:
        return chemin_final, a_final, infos
    return chemin_final, a_final


def geometrie(chemin, pas=None):
    """Géométrie d'un chemin fermé : s, ds, cap et courbure par abscisse curviligne.

    Le paramètre `pas` est conservé pour compatibilité ; le chemin fourni est
    déjà discrétisé et n'est pas rééchantillonné ici.
    """
    P = np.asarray(chemin, float)
    n = len(P)
    if n < 3:
        raise ValueError("chemin fermé de moins de 3 points")
    Q = np.vstack([P, P[:1]])
    d = np.hypot(*np.diff(Q, axis=0).T)
    s = np.r_[0.0, np.cumsum(d)[:-1]]
    # cap au sommet : tangente centrée
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    cap = np.arctan2(T[:, 1], T[:, 0])
    k = courbure_arc(P)
    return P, s, d, cap, k


# --------------------------------------------------------------------------
def verifier_trajectoire(Pt, cap, k, infos, res, origine, voiture,
                         tol_courbure=1e-4, C=None, a=None):
    """Contrôles de faisabilité de la trajectoire finale."""
    kmax = voiture.courbure_max
    kmax_obs = float(np.abs(k).max())
    points_hors = int(np.sum(np.abs(k) > kmax * (1.0 + tol_courbure)))
    clear_car = clearance_carrosserie(Pt, cap, infos["piste"], res, origine,
                                      voiture)
    clear_centre = echantillonner_champ(infos["distance_murs"], res,
                                        origine, Pt)
    d = np.hypot(*np.diff(np.vstack([Pt, Pt[:1]]), axis=0).T)
    median = float(np.median(d)) if len(d) else 0.0
    ferme = bool(np.all(np.isfinite(d)) and np.all(d > 1e-6)
                 and median > 0 and np.max(d) < 2.5 * median)
    if C is not None and a is not None:
        facteur = 1.0 - np.asarray(a) * courbure_arc(C)
        repliement_ok = bool(np.min(facteur) > 0.05)
    else:
        repliement_ok = True
    return dict(
        courbure_max=float(kmax),
        courbure_observee=kmax_obs,
        R_min_theorique=float(1.0 / kmax),
        R_min_observe=float(1.0 / max(kmax_obs, 1e-9)),
        points_hors_courbure=points_hors,
        courbure_ok=points_hors == 0,
        clearance_carrosserie=float(clear_car),
        clearance_centre_min=float(np.min(clear_centre)),
        clearance_ok=bool(clear_car > 0.0),
        orientation_ok=bool(aire_signee(Pt) > 0.0),
        repliement_ok=repliement_ok,
        ferme=ferme,
    )


def calculer(chemin_carte, voiture=Voiture(), pas=0.10, lam=0.01,
             maxiter=80):
    """Carte -> trajectoire faisable (si possible) et profil de vitesse."""
    P, res, origine = charger_carte(chemin_carte)
    infos = analyser_carte(P, res, origine, voiture, pas=pas)
    C, N, w_g, w_d = infos["C"], infos["N"], infos["w_g"], infos["w_d"]
    if np.any(w_g + w_d <= 0):
        print("ATTENTION : piste trop étroite par endroits pour la voiture + marge")

    chemin, a, opt = optimiser_trajectoire(
        C, N, w_g, w_d, lam=lam, mu=0.05, voiture=voiture,
        maxiter=maxiter, retour_infos=True)
    Pt, s, ds, cap, k = geometrie(chemin, pas)
    v, a_long, a_lat, t, T = profil_vitesse(k, ds, voiture)
    controles = verifier_trajectoire(Pt, cap, k, infos, res, origine, voiture,
                                     C=C, a=a)
    controles["optimisation"] = opt
    controles["profil_vitesse"] = verifier_profil_vitesse(
        k, ds, v, a_long, a_lat, voiture)

    print(f"  contrainte courbure |k| <= {controles['courbure_max']:.3f} 1/m "
          f"(R_min >= {controles['R_min_theorique']:.2f} m) : "
          f"observé max {controles['courbure_observee']:.3f} 1/m "
          f"(R_min {controles['R_min_observe']:.2f} m) -> "
          f"{'OK' if controles['courbure_ok'] else 'DÉPASSÉE'}")
    print(f"  clearance carrosserie min {controles['clearance_carrosserie']:.2f} m, "
          f"clearance centre min {controles['clearance_centre_min']:.2f} m "
          f"({'OK' if controles['clearance_ok'] else 'CONTACT'})")
    if not controles["courbure_ok"]:
        print(f"ATTENTION : rayon de braquage dépassé sur "
              f"{controles['points_hors_courbure']} points "
              f"(piste plus serrée que la voiture ou marge trop grande) ; "
              f"la trajectoire reste utilisable en réduisant la vitesse dans ces zones.")
    if not controles["orientation_ok"]:
        print("ATTENTION : orientation de la trajectoire inversée")
    if not controles["repliement_ok"]:
        print("ATTENTION : la trajectoire se replie (décalage trop grand dans un virage)")
    if not controles["ferme"]:
        print("ATTENTION : interruption ou trou anormal dans la trajectoire")
    pv = controles["profil_vitesse"]
    print(f"  profil vitesse : v max {pv['v_max']:.2f} m/s, "
          f"|a_lat| max {pv['a_lat_max']:.2f} m/s², "
          f"a_long [{pv['a_long_min']:+.2f}, {pv['a_long_max']:+.2f}] m/s² -> "
          f"{'OK' if pv['ok'] else 'LIMITES DÉPASSÉES'}")

    total = float(s[-1] + ds[-1])
    return dict(
        lam=lam, xy=Pt, s=s, ds=ds, cap=cap, k=k, v=v, a_long=a_long,
        a_lat=a_lat, t=t, temps_tour=T, longueur=total,
        braquage=np.arctan(voiture.empattement * k),
        centre=C, bords=(C + w_g[:, None] * N, C - w_d[:, None] * N),
        clearance=echantillonner_champ(infos["distance_murs"], res, origine, Pt),
        clearance_carrosserie=controles["clearance_carrosserie"],
        contraintes=controles,
    )


def _preparer_dossier(chemin):
    dossier = os.path.dirname(os.path.abspath(chemin))
    if dossier:
        os.makedirs(dossier, exist_ok=True)


def sauver_csv(chemin, r, voiture):
    _preparer_dossier(chemin)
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


def sauver_ligne_centrale(chemin, r):
    """Sauvegarde la ligne centrale (trajectoire du milieu) en CSV."""
    _preparer_dossier(chemin)
    C = np.asarray(r["centre"], float)
    Q = np.vstack([C, C[:1]])
    ds = np.hypot(*np.diff(Q, axis=0).T)
    s = np.r_[0.0, np.cumsum(ds)[:-1]]
    with open(chemin, "w", encoding="utf-8") as f:
        f.write("s_m,x_m,y_m\n")
        np.savetxt(f, np.column_stack([s, C[:, 0], C[:, 1]]),
                   delimiter=",", fmt="%.5f")


def main():
    dossier_resultats = os.path.join(RACINE, "trajectoire", "resultats")
    ap = argparse.ArgumentParser(description="Trajectoire et vitesse optimales")
    ap.add_argument("carte", help="carte .yaml (ou .png à côté d'un .yaml)")
    ap.add_argument("--sortie",
                    default=os.path.join(dossier_resultats, "trajectoire.csv"))
    ap.add_argument("--sortie-centre",
                    default=os.path.join(dossier_resultats, "ligne_centrale.csv"),
                    help="CSV de la ligne centrale (trajectoire du milieu)")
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
    sauver_ligne_centrale(a.sortie_centre, r)
    print(f"Meilleure trajectoire : lambda={r['lam']}, temps au tour "
          f"{r['temps_tour']:.2f} s, longueur {r['longueur']:.1f} m, "
          f"v moy {r['longueur']/r['temps_tour']:.2f} m/s, "
          f"v min/max {r['v'].min():.2f}/{r['v'].max():.2f} m/s -> {a.sortie}")
    print(f"Ligne centrale -> {a.sortie_centre}")


if __name__ == "__main__":
    main()
