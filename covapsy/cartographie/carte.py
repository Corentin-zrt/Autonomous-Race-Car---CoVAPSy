# -*- coding: utf-8 -*-
"""Analyse robuste d'une carte d'occupation pour en extraire une piste.

Étapes :
1. seuillage occupation/libre et nettoyage morphologique ;
2. champ de distance aux murs (EDT) et masque roulable pour le centre voiture ;
3. squelette (axe médian) de la piste par amincissement Zhang-Suen ;
4. extraction du cycle fermé principal, orientation, lissage et rééchantillonnage ;
5. largeurs disponibles de part et d'autre et clearance réelle.

Contrairement à l'ancienne méthode « iso-ligne des distances intérieur/extérieur »,
le squelette gère les circuits à plusieurs îlots et les zones de largeur variable.
"""

import math
from collections import deque

import numpy as np
from scipy import ndimage

from ..geometrie import aire_signee, reechantillonner_periodique


# --------------------------------------------------------------------------
# Masque de piste et distances
# --------------------------------------------------------------------------
def nettoyer_masque(P, seuil_libre=0.35, fermeture=True):
    """Masque binaire de la plus grande composante libre, nettoyé."""
    libre = np.asarray(P) < seuil_libre
    lab, n = ndimage.label(libre)
    if n == 0:
        raise ValueError("aucune cellule libre dans la carte")
    tailles = ndimage.sum(libre, lab, range(1, n + 1))
    piste = lab == (1 + int(np.argmax(tailles)))
    if fermeture:
        structure = np.ones((3, 3), bool)
        piste = ndimage.binary_closing(piste, structure=structure)
        piste = ndimage.binary_opening(piste, structure=structure)
    return piste


def distance_aux_murs(masque, res):
    """Distance euclidienne (m) du centre de chaque cellule au mur le plus proche."""
    return ndimage.distance_transform_edt(masque).astype(float) * res


def masque_roulable(masque, res, voiture):
    """Zone où le centre de la voiture peut se trouver (demi-largeur + marge)."""
    rayon = voiture.largeur / 2.0 + voiture.marge
    return distance_aux_murs(masque, res) > rayon


def echantillonner_champ(champ, res, origine, pts):
    """Échantillonne un champ cartésien (iy, ix) par interpolation bilinéaire."""
    pts = np.atleast_2d(np.asarray(pts, float))
    u = (pts[:, 0] - origine[0]) / res - 0.5
    v = (pts[:, 1] - origine[1]) / res - 0.5
    return ndimage.map_coordinates(champ, [v, u], order=1, mode="nearest")


def champ_clearance_signee(masque, res):
    """Clearance signée (m) : positive dans le libre, négative dans l'obstacle."""
    int_ = ndimage.distance_transform_edt(masque).astype(float) * res
    ext = ndimage.distance_transform_edt(~masque).astype(float) * res
    return int_ - ext


def clearance_carrosserie(chemin, cap, masque, res, origine, voiture,
                          n_long=7, n_lat=3):
    """Clearance minimale (m) du rectangle voiture le long du chemin.

    Le chemin est celui de l'essieu arrière (convention Webots/PSC) ; le
    rectangle s'étend de -porte_a_faux_arriere à +porte_a_faux_avant.
    Une valeur négative signale une partie de la voiture hors du libre.
    """
    champ = champ_clearance_signee(masque, res)
    chemin = np.asarray(chemin, float)
    cap = np.asarray(cap, float)
    xs = np.linspace(-voiture.porte_a_faux_arriere,
                     voiture.porte_a_faux_avant, n_long)
    ys = np.linspace(-voiture.largeur / 2.0, voiture.largeur / 2.0, n_lat)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    X, Y = X.ravel(), Y.ravel()
    mini = float("inf")
    for (x, y), th in zip(chemin, cap):
        c, s = math.cos(th), math.sin(th)
        wx = x + c * X - s * Y
        wy = y + s * X + c * Y
        val = echantillonner_champ(champ, res, origine,
                                   np.column_stack([wx, wy]))
        mini = min(mini, float(val.min()))
    return mini


# --------------------------------------------------------------------------
# Squelette par amincissement Zhang-Suen (numpy seul)
# --------------------------------------------------------------------------
def _zhang_suen(masque, max_iter=300):
    img = np.asarray(masque, dtype=np.uint8).copy()
    change = True
    it = 0
    while change and it < max_iter:
        change = False
        it += 1
        for etape in (0, 1):
            p = np.pad(img, 1, mode="constant")
            P2, P3, P4 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:]
            P5, P6, P7 = p[2:, 2:], p[2:, 1:-1], p[2:, :-2]
            P8, P9 = p[1:-1, :-2], p[:-2, :-2]
            B = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
            A = (((P2 == 0) & (P3 == 1)).astype(np.uint8)
                 + ((P3 == 0) & (P4 == 1)) + ((P4 == 0) & (P5 == 1))
                 + ((P5 == 0) & (P6 == 1)) + ((P6 == 0) & (P7 == 1))
                 + ((P7 == 0) & (P8 == 1)) + ((P8 == 0) & (P9 == 1))
                 + ((P9 == 0) & (P2 == 1)))
            if etape == 0:
                cond = ((img == 1) & (B >= 2) & (B <= 6) & (A == 1)
                        & ((P2 * P4 * P6) == 0) & ((P4 * P6 * P8) == 0))
            else:
                cond = ((img == 1) & (B >= 2) & (B <= 6) & (A == 1)
                        & ((P2 * P4 * P8) == 0) & ((P2 * P6 * P8) == 0))
            if cond.any():
                img[cond] = 0
                change = True
    return img.astype(bool)


def _voisins_squelette(sk):
    """Graphe des pixels du squelette, sans arêtes diagonales redondantes."""
    ys, xs = np.where(sk)
    idx = {(int(y), int(x)): k for k, (y, x) in enumerate(zip(ys, xs))}
    adj = [set() for _ in range(len(ys))]
    for k, (y, x) in enumerate(zip(ys, xs)):
        y, x = int(y), int(x)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                j = idx.get((y + dy, x + dx))
                if j is None:
                    continue
                if dy != 0 and dx != 0 and ((y + dy, x) in idx or (y, x + dx) in idx):
                    continue
                adj[k].add(j)
                adj[j].add(k)
    return ys, xs, adj


def _ordonner_cycle(sk):
    """Extrait le plus grand cycle du squelette, dans l'ordre de parcours."""
    ys, xs, adj = _voisins_squelette(sk)
    # élagage des branches mortes (feuilles)
    alive = np.ones(len(ys), bool)
    file = deque(k for k in range(len(ys)) if len(adj[k]) <= 1)
    while file:
        k = file.popleft()
        if not alive[k]:
            continue
        alive[k] = False
        for j in list(adj[k]):
            adj[j].discard(k)
            if alive[j] and len(adj[j]) <= 1:
                file.append(j)
        adj[k].clear()

    noeuds = [k for k in range(len(ys)) if alive[k]]
    if not noeuds:
        raise ValueError("squelette sans cycle détectable")
    vus, composantes = set(), []
    for k in noeuds:
        if k in vus:
            continue
        pile, comp = [k], []
        vus.add(k)
        while pile:
            u = pile.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in vus:
                    vus.add(v)
                    pile.append(v)
        composantes.append(comp)
    composantes.sort(key=len, reverse=True)
    comp = set(composantes[0])
    if len(comp) < 10:
        raise ValueError("cycle trop court dans le squelette")
    start = next((k for k in comp if len(adj[k]) == 2), next(iter(comp)))
    ordre, precedent, courant = [start], None, start
    for _ in range(len(comp) + 5):
        candidats = [v for v in adj[courant] if v in comp and v != precedent]
        if not candidats:
            break
        if precedent is not None and len(candidats) > 1:
            dy0, dx0 = ys[courant] - ys[precedent], xs[courant] - xs[precedent]
            def score(v):
                dy1, dx1 = ys[v] - ys[courant], xs[v] - xs[courant]
                n0 = math.hypot(dy0, dx0)
                n1 = math.hypot(dy1, dx1)
                return (dy0 * dy1 + dx0 * dx1) / max(1e-9, n0 * n1)
            suivant = max(candidats, key=score)
        else:
            suivant = candidats[0]
        if suivant == start:
            break
        ordre.append(suivant)
        precedent, courant = courant, suivant
    if len(ordre) < 0.5 * len(comp):
        raise ValueError("cycle du squelette incomplet")
    return np.column_stack([xs[ordre], ys[ordre]]).astype(float)


def extraire_ligne_centrale(masque, res, origine, pas=0.10,
                            tolerance_lissage=0.02):
    """Ligne centrale fermée (N,2) en coordonnées monde, sens trigonométrique."""
    sk = _zhang_suen(masque)
    pts_px = _ordonner_cycle(sk)
    pts = np.column_stack([origine[0] + (pts_px[:, 0] + 0.5) * res,
                           origine[1] + (pts_px[:, 1] + 0.5) * res])
    C, _ = reechantillonner_periodique(
        pts, pas, lissage=len(pts) * tolerance_lissage ** 2)
    if aire_signee(C) < 0:
        C = C[::-1]
        C, _ = reechantillonner_periodique(C, pas, lissage=0.0)
    return C


# --------------------------------------------------------------------------
# Largeurs le long de la normale
# --------------------------------------------------------------------------
def _lisser_largeur(w, demi=4):
    n = len(w)
    idx = (np.arange(n)[:, None] + np.arange(-demi, demi + 1)[None, :]) % n
    return w[idx].min(axis=1)[idx].mean(axis=1)


def _distance_le_long(masque, res, origine, p, n, signe, d_max=5.0):
    """Distance parcourue depuis p le long de signe*n avant de sortir du masque."""
    ny, nx = masque.shape
    t = np.arange(0.0, d_max, res / 3.0)
    q = p[:, None, :] + signe * t[None, :, None] * n[:, None, :]
    jx = np.floor((q[..., 0] - origine[0]) / res).astype(int)
    jy = np.floor((q[..., 1] - origine[1]) / res).astype(int)
    dedans = (jx >= 0) & (jy >= 0) & (jx < nx) & (jy < ny)
    ok = np.zeros_like(dedans)
    ok[dedans] = masque[jy[dedans], jx[dedans]]
    sortie = np.argmin(ok, axis=1)
    sortie[ok.all(axis=1)] = len(t)
    return t[np.maximum(sortie - 1, 0)] * (sortie > 0)


def normales(C):
    T = np.gradient(C, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    return np.stack([-T[:, 1], T[:, 0]], 1)


def analyser_carte(P, res, origine, voiture, pas=0.10, seuil_libre=0.35,
                   tolerance_lissage=0.02):
    """Analyse complète de la carte : centreline, largeurs et diagnostics."""
    piste = nettoyer_masque(P, seuil_libre=seuil_libre)
    d_murs = distance_aux_murs(piste, res)
    roulable = masque_roulable(piste, res, voiture)
    if not roulable.any():
        raise ValueError("piste trop étroite pour la voiture et sa marge")
    C = extraire_ligne_centrale(piste, res, origine, pas=pas,
                                tolerance_lissage=tolerance_lissage)
    N = normales(C)
    w_g = _lisser_largeur(_distance_le_long(roulable, res, origine, C, N, +1, d_max=5.0))
    w_d = _lisser_largeur(_distance_le_long(roulable, res, origine, C, N, -1, d_max=5.0))
    clearance = echantillonner_champ(d_murs, res, origine, C)
    return dict(C=C, N=N, w_g=w_g, w_d=w_d, roulable=roulable,
                piste=piste, clearance=clearance, distance_murs=d_murs)


def analyser_piste(P, res, origine, voiture, seuil_libre=0.35, pas=0.10,
                   **kw):
    """Compatibilité : renvoie (C, N, w_g, w_d, roulable)."""
    r = analyser_carte(P, res, origine, voiture, pas=pas,
                       seuil_libre=seuil_libre, **kw)
    return r["C"], r["N"], r["w_g"], r["w_d"], r["roulable"]
