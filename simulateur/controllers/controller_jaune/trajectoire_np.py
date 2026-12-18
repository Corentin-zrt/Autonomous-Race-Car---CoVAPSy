# -*- coding: utf-8 -*-
"""
Trajectoire optimale + profil de vitesse (version numpy seul, pour Webots).

Même méthode que PSC/trajectoire/trajectoire_optimale.py, mais sans scipy :
* la ligne de référence est la trajectoire du tour de cartographie, recentrée
  entre les murs (au lieu de l'iso-ligne de distance) ;
* le problème "courbure + longueur" en moindres carrés bornés est résolu par
  ADMM (au lieu de scipy.optimize.lsq_linear) ;
* les splines sont remplacées par un rééchantillonnage linéaire + lissage.

Fonction principale : calculer(P, res, origine, chemin_reference, voiture)
"""

import math
from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class Voiture:
    """Paramètres TT-02 (voiture du simulateur CoVAPSy)."""
    empattement: float = 0.257     # m (proto TT02_2023b)
    largeur: float = 0.20          # m
    braquage_max_deg: float = 17.0 # butée réelle 18,2° (braquage_max_ackermann_deg)
    v_max: float = 6.0             # m/s (maxSpeed contrôleur = 28 km/h = 7,8)
    a_lat_max: float = 4.0         # m/s^2
    a_acc_max: float = 2.5         # m/s^2
    a_frein_max: float = 3.5       # m/s^2
    marge: float = 0.07            # m, marge de sécurité aux murs
    # Vitesse max là où la courbure dépasse courbure_max (épingles plus serrées
    # que le braquage) : dans Webots, la direction n'atteint son butée qu'à
    # basse vitesse (~18,5° sous 0,7 m/s, ~10° à 1 m/s, ~5° à 1,4 m/s).
    v_braquage_sature: float = 0.6 # m/s

    @property
    def courbure_max(self):
        return math.tan(math.radians(self.braquage_max_deg)) / self.empattement


def braquage_max_ackermann_deg(voie=0.15, empattement=0.257, roue_max_rad=0.35,
                               marge_deg=0.1):
    """Plus grand angle « bicyclette » (celui de Driver.setSteeringAngle) que la
    voiture Webots peut réellement prendre.

    Le Car de Webots braque les deux roues avant en Ackermann : pour un angle
    delta, la roue intérieure tourne de atan(1 / (cot(delta) - voie / (2 L))),
    plus que delta. Les moteurs de direction sont bornés à maxSteeringAngle
    (0,35 rad dans TT02_2023b.proto) : au-delà, Webots écrête la roue et
    affiche « too big requested position » à chaque pas. On inverse la formule
    pour que la roue intérieure reste sous la butée (18,26° pour la TT-02).
    """
    cot = 1.0 / math.tan(roue_max_rad) + voie / (2.0 * empattement)
    return math.degrees(math.atan(1.0 / cot)) - marge_deg


def angle_roue_interieure(delta, voie=0.15, empattement=0.257):
    """Angle (rad, >= 0) de la roue avant intérieure pour un braquage delta
    (rad), formule de wbu_driver_set_steering_angle (Webots R2023b)."""
    if delta == 0:
        return 0.0
    cot = 1.0 / math.tan(abs(delta))
    return math.atan(1.0 / (cot - voie / (2.0 * empattement)))


# --------------------------------------------------------------------------
# Outils géométriques (chemins fermés)
# --------------------------------------------------------------------------
def reechantillonner(chemin, pas):
    """Points espacés de `pas` le long d'un chemin fermé (interp. linéaire)."""
    p = np.asarray(chemin, float)
    garde = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-9]
    p = p[garde]
    q = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    n = max(int(round(s[-1] / pas)), 10)
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], 1)


def lisser(p, sigma_pts):
    """Lissage gaussien circulaire (sigma en nombre de points)."""
    if sigma_pts <= 0:
        return p.copy()
    h = int(math.ceil(3 * sigma_pts))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) / sigma_pts) ** 2)
    k /= k.sum()
    n = len(p)
    idx = (np.arange(n)[:, None] + np.arange(-h, h + 1)[None, :]) % n
    return np.tensordot(p[idx], k, axes=([1], [0])) if p.ndim == 2 \
        else p[idx] @ k


def normales(p):
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return np.stack([-t[:, 1], t[:, 0]], 1)            # vers la gauche


def courbure(p):
    """Courbure signée (gauche > 0) par différences centrées périodiques."""
    d1 = (np.roll(p, -1, 0) - np.roll(p, 1, 0)) / 2
    d2 = np.roll(p, -1, 0) - 2 * p + np.roll(p, 1, 0)
    num = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    return num / np.power(np.sum(d1 * d1, 1), 1.5)


def aire_signee(p):
    return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])


# --------------------------------------------------------------------------
# Carte
# --------------------------------------------------------------------------
def eroder(masque, rayon_cellules):
    """Érosion binaire par un disque (numpy seul)."""
    r = int(math.ceil(rayon_cellules))
    out = masque.copy()
    ny, nx = masque.shape
    pad = np.zeros((ny + 2 * r, nx + 2 * r), bool)
    pad[r:r + ny, r:r + nx] = masque
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= rayon_cellules ** 2 + 1e-9:
                out &= pad[r + dy:r + dy + ny, r + dx:r + dx + nx]
    return out


def _distance_le_long(masque, res, origine, p, n, signe, d_max=3.0):
    """Distance parcourue depuis p le long de signe*n avant de sortir du masque."""
    ny, nx = masque.shape
    t = np.arange(0.0, d_max, res / 3)
    q = p[:, None, :] + signe * t[None, :, None] * n[:, None, :]
    jx = np.floor((q[..., 0] - origine[0]) / res).astype(int)
    jy = np.floor((q[..., 1] - origine[1]) / res).astype(int)
    dedans = (jx >= 0) & (jy >= 0) & (jx < nx) & (jy < ny)
    ok = np.zeros_like(dedans)
    ok[dedans] = masque[jy[dedans], jx[dedans]]
    sortie = np.argmin(ok, axis=1)                     # 1er False
    sortie[ok.all(axis=1)] = len(t)
    return t[np.maximum(sortie - 1, 0)] * (sortie > 0)


def ligne_centrale(libre, res, origine, chemin_ref, pas, iterations=4):
    """Recentre le chemin de référence entre les deux murs."""
    c = reechantillonner(chemin_ref, pas)
    c = lisser(c, 0.5 / pas)
    for _ in range(iterations):
        n = normales(c)
        wg = _distance_le_long(libre, res, origine, c, n, +1)
        wd = _distance_le_long(libre, res, origine, c, n, -1)
        c = c + 0.5 * (wg - wd)[:, None] * n
        c = reechantillonner(lisser(c, 0.3 / pas), pas)
    return c


def _lisser_largeur(w, demi=4):
    n = len(w)
    idx = (np.arange(n)[:, None] + np.arange(-demi, demi + 1)[None, :]) % n
    return w[idx].min(axis=1)[idx].mean(axis=1)


# --------------------------------------------------------------------------
# Optimisation (moindres carrés bornés, ADMM)
# --------------------------------------------------------------------------
def optimiser_trajectoire(C, N, w_g, w_d, lam=0.0, mu=0.05, iters=2000,
                          poids=None):
    """poids : (n,) pondération de la courbure point par point (None = 1)."""
    n = len(C)
    I = np.eye(n)
    D2 = np.roll(I, 1, 1) - 2 * I + np.roll(I, -1, 1)
    D1 = np.roll(I, -1, 1) - I
    W2 = np.ones(n) if poids is None else np.asarray(poids, float)
    H = np.zeros((n, n))
    g = np.zeros(n)
    for D, w, Wp in ((D2, 1.0, W2), (D1, lam, np.ones(n))):
        if w == 0:
            continue
        for k in range(2):
            A = D * N[:, k][None, :]
            H += w * A.T @ (Wp[:, None] * A)
            g += w * A.T @ (Wp * (D @ C[:, k]))
    H += mu * D1.T @ D1
    lo = -np.maximum(w_d, 1e-6)
    hi = np.maximum(w_g, 1e-6)
    lo = np.minimum(lo, hi - 2e-6)
    # min 1/2 a'Ha + g'a  s.c.  lo <= a <= hi
    # rho petit : le problème est très mal conditionné (D2'D2)
    rho = max(1e-3 * float(np.mean(np.diag(H))), 1e-9)
    M = np.linalg.inv(H + rho * I)
    z = np.clip(np.zeros(n), lo, hi)
    u = np.zeros(n)
    for it in range(iters):
        a = M @ (rho * (z - u) - g)
        z_old = z
        z = np.clip(a + u, lo, hi)
        u += a - z
        if it > 200 and it % 50 == 0 and np.abs(a - z).max() < 1e-7 and \
                np.abs(z - z_old).max() < 1e-8:
            break
    return C + z[:, None] * N, z


# --------------------------------------------------------------------------
# Profil de vitesse
# --------------------------------------------------------------------------
def profil_vitesse(k, ds, vc: Voiture, tours=3):
    n = len(k)
    kk = np.tile(np.abs(k), tours)
    dd = np.tile(ds, tours)
    v = np.minimum(vc.v_max, np.sqrt(vc.a_lat_max / np.maximum(kk, 1e-9)))
    # épingles plus serrées que le braquage de planification : on passe lentement
    # pour que la direction atteigne sa butée (et on y arrive déjà lent)
    v = np.where(kk > vc.courbure_max, np.minimum(v, vc.v_braquage_sature), v)

    def a_dispo(vi, ki, a_max):
        r = (vi * vi * ki) / vc.a_lat_max
        return a_max * math.sqrt(max(0.0, 1.0 - min(r, 1.0) ** 2))

    for i in range(len(v) - 1):
        a = a_dispo(v[i], kk[i], vc.a_acc_max * max(0.0, 1 - v[i] / vc.v_max))
        v[i + 1] = min(v[i + 1], math.sqrt(v[i] ** 2 + 2 * a * dd[i]))
    for i in range(len(v) - 1, 0, -1):
        a = a_dispo(v[i], kk[i], vc.a_frein_max)
        v[i - 1] = min(v[i - 1], math.sqrt(v[i] ** 2 + 2 * a * dd[i - 1]))
    m = tours // 2
    v = v[m * n:(m + 1) * n]
    v2 = np.roll(v, -1)
    dt = 2 * ds / (v + v2)
    return v, (v2 ** 2 - v ** 2) / (2 * ds), v * v * k, \
        np.r_[0, np.cumsum(dt)[:-1]], float(dt.sum())


def geometrie(chemin, pas):
    p = reechantillonner(lisser(reechantillonner(chemin, pas / 2), 1.0), pas)
    k = lisser(courbure(p), 1.0)
    ds = np.hypot(*(np.roll(p, -1, 0) - p).T)
    s = np.r_[0, np.cumsum(ds)[:-1]]
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    cap = np.arctan2(t[:, 1], t[:, 0])
    return p, s, ds, cap, k


# --------------------------------------------------------------------------
def calculer(P, res, origine, chemin_ref, voiture=Voiture(), pas=0.10,
             lambdas=(0.0, 0.005, 0.01, 0.02, 0.05), seuil_libre=0.35,
             verbeux=True):
    """chemin_ref : (N,2) tour fermé parcouru DANS LE SENS de la course."""
    libre = P < seuil_libre
    roulable = eroder(libre, (voiture.largeur / 2 + voiture.marge) / res)
    C = ligne_centrale(libre, res, origine, chemin_ref, pas)
    N = normales(C)
    w_g = _lisser_largeur(_distance_le_long(roulable, res, origine, C, N, +1))
    w_d = _lisser_largeur(_distance_le_long(roulable, res, origine, C, N, -1))
    if np.any(w_g + w_d <= 0.01) and verbeux:
        print("[trajectoire] ATTENTION : piste trop étroite par endroits")

    def optimiser_borne(lam, passes=6):
        """Courbure minimale, puis repondération (IRLS) des points où la
        courbure dépasse 0,8 x courbure_max : la ligne élargit les épingles
        autant que la piste le permet."""
        poids = np.ones(len(C))
        kmax = voiture.courbure_max
        best = None
        for _ in range(passes):
            chemin, _ = optimiser_trajectoire(C, N, w_g, w_d, lam, poids=poids)
            geo = geometrie(chemin, pas)
            kabs = np.abs(geo[4])
            if best is None or kabs.max() < best[1]:
                best = (geo, kabs.max())
            if kabs.max() <= kmax:
                break
            u = np.linspace(0, 1, len(C), endpoint=False)
            kc = np.interp(u, np.linspace(0, 1, len(kabs), endpoint=False), kabs)
            poids = poids * np.where(kc > 0.8 * kmax, (kc / (0.8 * kmax)) ** 2, 1.0)
            poids = np.convolve(np.r_[poids[-5:], poids, poids[:5]],
                                np.ones(11) / 11, "valid")
        return best[0]

    meilleur = None
    for lam in lambdas:
        p, s, ds, cap, k = optimiser_borne(lam)
        v, a_long, a_lat, t, T = profil_vitesse(k, ds, voiture)
        ok = np.abs(k).max() <= voiture.courbure_max
        if verbeux:
            print(f"[trajectoire] lambda={lam:<6g} tour {T:6.2f} s  "
                  f"R_min {1 / np.abs(k).max():.2f} m  "
                  f"{'ok' if ok else 'braquage dépassé'}")
        if ok and (meilleur is None or T < meilleur["temps_tour"]):
            meilleur = dict(lam=lam, xy=p, s=s, cap=cap, k=k, v=v, a_long=a_long,
                            a_lat=a_lat, t=t, temps_tour=T)
    if meilleur is None:
        # rien ne respecte le braquage : on garde la courbure minimale,
        # le suivi saturera la direction dans les virages les plus serrés
        # -> ligne la moins courbée trouvée, épingles passées à v_braquage_sature
        lam = 0.0
        p, s, ds, cap, k = optimiser_borne(lam, passes=10)
        v, a_long, a_lat, t, T = profil_vitesse(k, ds, voiture)
        meilleur = dict(lam=lam, xy=p, s=s, cap=cap, k=k, v=v, a_long=a_long,
                        a_lat=a_lat, t=t, temps_tour=T)
        print(f"[trajectoire] ATTENTION : rayon de braquage dépassé quelque part "
              f"(R_min {1 / np.abs(k).max():.2f} m < {1 / voiture.courbure_max:.2f} m) : "
              f"{int(np.sum(np.abs(k) > voiture.courbure_max))} points passés à "
              f"{voiture.v_braquage_sature:.1f} m/s")
    meilleur["braquage"] = np.arctan(voiture.empattement * meilleur["k"])
    meilleur["centre"] = C
    meilleur["bords"] = (C + w_g[:, None] * N, C - w_d[:, None] * N)
    return meilleur


def sauver_csv(chemin, r, voiture):
    """Même format que PSC/trajectoire/trajectoire_optimale.py."""
    entete = "# temps_tour_s={:.3f} lambda={} {}\n".format(
        r["temps_tour"], r["lam"],
        " ".join(f"{k}={v}" for k, v in asdict(voiture).items()))
    cols = np.column_stack([r["s"], r["xy"][:, 0], r["xy"][:, 1], r["cap"],
                            r["k"], np.degrees(r["braquage"]), r["v"],
                            r["a_long"], r["a_lat"], r["t"]])
    with open(chemin, "w", encoding="utf-8") as f:
        f.write(entete)
        f.write("s_m,x_m,y_m,cap_rad,courbure_1pm,braquage_deg,v_mps,"
                "a_long_mps2,a_lat_mps2,t_s\n")
        np.savetxt(f, cols, delimiter=",", fmt="%.5f")
