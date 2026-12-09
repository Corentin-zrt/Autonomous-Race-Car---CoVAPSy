#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trajectoire optimale + profil de vitesse d'une voiture RC sur une carte
d'occupation (format de carte_io.py / slam2d.py).

Étapes
------
1. Carte -> zone roulable : cellules libres (P < seuil), puis érosion de la
   demi-largeur de la voiture + marge (le CENTRE de la voiture doit y rester).
2. Ligne centrale : équidistante du bord intérieur et du bord extérieur
   (iso-ligne 0 de d_int - d_ext, distances euclidiennes à chaque bord).
   Largeurs disponibles à gauche/droite mesurées le long de la normale.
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
from dataclasses import dataclass, asdict

import numpy as np
from scipy import ndimage
from scipy.interpolate import splprep, splev
from scipy.optimize import lsq_linear

from carte_io import charger_carte


@dataclass
class Voiture:
    """Paramètres par défaut : voiture RC 1/10 typique."""
    empattement: float = 0.26      # m
    largeur: float = 0.20          # m
    braquage_max_deg: float = 25.0 # angle de braquage max des roues
    v_max: float = 8.0             # m/s (vitesse de pointe)
    a_lat_max: float = 7.0         # m/s^2 (adhérence latérale, ~0.7 g)
    a_acc_max: float = 4.0         # m/s^2 (accélération moteur à v = 0)
    a_frein_max: float = 6.0       # m/s^2
    marge: float = 0.05            # m, marge de sécurité aux murs

    @property
    def courbure_max(self):
        return math.tan(math.radians(self.braquage_max_deg)) / self.empattement


# --------------------------------------------------------------------------
# 1-2. Analyse de la carte
# --------------------------------------------------------------------------
def analyser_piste(P, res, origine, voiture, seuil_libre=0.35, pas=0.10):
    """Renvoie ligne centrale C (N,2), normales N (N,2) vers la gauche,
    largeurs w_g, w_d (m) dans la zone roulable, et le masque roulable."""
    libre = P < seuil_libre
    # plus grande composante libre = la piste
    lab, n = ndimage.label(libre)
    if n == 0:
        raise ValueError("aucune cellule libre dans la carte")
    tailles = ndimage.sum(libre, lab, range(1, n + 1))
    piste = lab == (1 + int(np.argmax(tailles)))
    # zone roulable pour le centre de la voiture
    d_bord = ndimage.distance_transform_edt(piste) * res
    roulable = d_bord > voiture.largeur / 2 + voiture.marge

    # le complément de la piste = extérieur (touche le bord) + intérieur (trou)
    hors = ~piste
    lab_h, nh = ndimage.label(hors)
    bords = set(np.unique(np.r_[lab_h[0], lab_h[-1], lab_h[:, 0], lab_h[:, -1]])) - {0}
    if not bords:
        raise ValueError("la piste touche le bord de la carte partout")
    exterieur = np.isin(lab_h, list(bords))
    interieur = hors & ~exterieur
    if not interieur.any():
        raise ValueError("pas de circuit fermé détecté (aucun îlot intérieur)")
    d_int = ndimage.distance_transform_edt(~interieur)
    d_ext = ndimage.distance_transform_edt(~exterieur)
    f = (d_int - d_ext).astype(float)

    # iso-ligne f = 0 (la plus longue)
    import contourpy
    ny, nx = P.shape
    xs = origine[0] + (np.arange(nx) + 0.5) * res
    ys = origine[1] + (np.arange(ny) + 0.5) * res
    lignes = contourpy.contour_generator(xs, ys, f).lines(0.0)
    c = max(lignes, key=len)
    if np.hypot(*(c[0] - c[-1])) < 1e-9:
        c = c[:-1]
    # sens trigonométrique
    aire = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
    if aire < 0:
        c = c[::-1]

    C, _ = _reechantillonner(c, pas, lissage=len(c) * (0.5 * res) ** 2)
    T = np.gradient(C, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.stack([-T[:, 1], T[:, 0]], 1)               # normale à gauche

    def largeur(signe):
        w = np.zeros(len(C))
        for i in range(len(C)):
            for t in np.arange(0.0, 5.0, res / 4):
                p = C[i] + signe * t * N[i]
                jx = int((p[0] - origine[0]) / res)
                jy = int((p[1] - origine[1]) / res)
                if not (0 <= jx < nx and 0 <= jy < ny) or not roulable[jy, jx]:
                    break
                w[i] = t
        return w

    return C, N, _lisser_largeur(largeur(+1)), _lisser_largeur(largeur(-1)), roulable


def _lisser_largeur(w, demi=4):
    """Les largeurs mesurées sur la grille sont en escalier (pas = résolution) :
    minimum glissant (prudent) puis moyenne glissante (circulaire)."""
    n = len(w)
    idx = (np.arange(n)[:, None] + np.arange(-demi, demi + 1)[None, :]) % n
    wm = w[idx].min(axis=1)
    return wm[idx].mean(axis=1)


def _reechantillonner(pts, pas, lissage=0.0):
    """Spline périodique et points espacés de `pas` (abscisse curviligne)."""
    garde = np.r_[True, np.hypot(*np.diff(pts, axis=0).T) > 1e-6]
    pts = pts[garde]
    if np.hypot(*(pts[0] - pts[-1])) < 1e-6:
        pts = pts[:-1]
    pts = np.vstack([pts, pts[:1]])                 # fermeture explicite
    tck, _ = splprep([pts[:, 0], pts[:, 1]], s=lissage, per=1)
    u = np.linspace(0, 1, 4000, endpoint=False)
    x, y = splev(u, tck)
    seg = np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))
    s = np.r_[0, np.cumsum(seg)]
    L = s[-1]
    n = max(int(round(L / pas)), 10)
    uu = np.interp(np.linspace(0, L, n, endpoint=False), s, np.r_[u, 1.0])
    x, y = splev(uu, tck)
    return np.stack([x, y], 1), tck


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
    C, N, w_g, w_d, roulable = analyser_piste(P, res, origine, voiture, pas=pas)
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
