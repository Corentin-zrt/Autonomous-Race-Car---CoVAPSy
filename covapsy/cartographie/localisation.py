# -*- coding: utf-8 -*-
"""Localisation sur carte figée : champ de vraisemblance lissé et scan matching.

Cette couche est distincte du SLAM de cartographie (`slam2d.py`) : elle ne
modifie jamais la carte, rejette les scans incohérents et fournit un score de
confiance ainsi qu'une recherche multi-départs pour la relocalisation.
"""

import math

import numpy as np

from .slam2d import _wrap


def flou(a, sigma=1.0):
    """Flou gaussien séparable (numpy seul)."""
    h = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(a, h)
    t = sum(k[i] * p[i:i + a.shape[0], :] for i in range(2 * h + 1))
    return sum(k[i] * t[:, i:i + a.shape[1]] for i in range(2 * h + 1)), k[h]


class CarteLisse:
    """Champ de vraisemblance lissé d'une GridMap, même interface interp()."""

    def __init__(self, g, sigma=1.0):
        from .slam2d import ScanMatchingSLAM
        self.res, self.n, self.origin = g.res, g.n, g.origin
        occ = np.clip((g.probability() - 0.5) * 2.0, 0.0, 1.0)
        b, c0 = flou(occ, sigma)
        self.M = np.clip(b / c0, 0.0, 1.0)      # un mur continu vaut ~1
        # Masque des cellules connues (L != 0) : indispensable pour ne pas
        # confondre une zone inconnue avec un obstacle.
        self.K = (np.abs(g.L.astype(float)) > 0.05).astype(float)
        self._transform = ScanMatchingSLAM._transform

    def interp(self, pts):
        u = (pts[:, 0] - self.origin) / self.res - 0.5
        v = (pts[:, 1] - self.origin) / self.res - 0.5
        x0 = np.floor(u).astype(np.int64)
        y0 = np.floor(v).astype(np.int64)
        ok = (x0 >= 0) & (y0 >= 0) & (x0 < self.n - 1) & (y0 < self.n - 1)
        x0 = np.clip(x0, 0, self.n - 2)
        y0 = np.clip(y0, 0, self.n - 2)
        fx, fy = u - x0, v - y0
        m00, m10 = self.M[y0, x0], self.M[y0, x0 + 1]
        m01, m11 = self.M[y0 + 1, x0], self.M[y0 + 1, x0 + 1]
        M = (1 - fy) * ((1 - fx) * m00 + fx * m10) + fy * ((1 - fx) * m01 + fx * m11)
        dMx = ((1 - fy) * (m10 - m00) + fy * (m11 - m01)) / self.res
        dMy = ((1 - fx) * (m01 - m00) + fx * (m11 - m10)) / self.res
        M[~ok] = 0.0
        dMx[~ok] = 0.0
        dMy[~ok] = 0.0
        return M, dMx, dMy

    def interp_connu(self, pts):
        """Interpolation bilinéaire du masque de cellules connues (0..1)."""
        pts = np.atleast_2d(np.asarray(pts, float))
        if not len(pts):
            return np.zeros(0)
        u = (pts[:, 0] - self.origin) / self.res - 0.5
        v = (pts[:, 1] - self.origin) / self.res - 0.5
        x0 = np.floor(u).astype(np.int64)
        y0 = np.floor(v).astype(np.int64)
        ok = (x0 >= 0) & (y0 >= 0) & (x0 < self.n - 1) & (y0 < self.n - 1)
        x0 = np.clip(x0, 0, self.n - 2)
        y0 = np.clip(y0, 0, self.n - 2)
        fx, fy = u - x0, v - y0
        m00, m10 = self.K[y0, x0], self.K[y0, x0 + 1]
        m01, m11 = self.K[y0 + 1, x0], self.K[y0 + 1, x0 + 1]
        K = (1 - fy) * ((1 - fx) * m00 + fx * m10) + fy * ((1 - fx) * m01 + fx * m11)
        K[~ok] = 0.0
        return K


class Localisateur:
    """Recalage d'un scan sur une carte existante, sans modification de carte."""

    def __init__(self, maps, poids_odo=(2.0, 2.0, 0.5),
                 n_min=20, max_dxy=0.4, max_dth_deg=20.0,
                 score_min=0.20, score_min_reloc=0.60):
        self.maps = maps
        self.poids_odo = tuple(poids_odo)
        self.n_min = n_min
        self.max_dxy = max_dxy
        self.max_dth = math.radians(max_dth_deg)
        self.score_min = score_min
        self.score_min_reloc = score_min_reloc
        self._lisses = None
        self._transform = __import__(
            "covapsy.cartographie.slam2d", fromlist=["ScanMatchingSLAM"]
        ).ScanMatchingSLAM._transform

    # ------------------------------------------------------------ champs
    def invalider(self):
        self._lisses = None

    def lisse(self):
        if self._lisses is None:
            self._lisses = [CarteLisse(g) for g in self.maps]
        return self._lisses

    def score(self, pts, pose):
        """Score [0,1] : moyenne de vraisemblance et fraction d'inliers."""
        if not len(pts):
            return dict(score=0.0, inliers=0.0, nb_points=0)
        M, _, _ = self.lisse()[0].interp(self._transform(pose, pts))
        return dict(score=float(np.mean(M)),
                    inliers=float(np.mean(M > 0.5)),
                    nb_points=int(len(pts)))

    # ------------------------------------------------------------ matching
    def _match_prior(self, gmap, pts, pose, prior, iters):
        """Levenberg-Marquardt : sum (1-M)^2 + (pose-prior)' W (pose-prior)."""
        W = len(pts) * np.diag(self.poids_odo)

        def cout(p):
            M, dMx, dMy = gmap.interp(self._transform(p, pts))
            e = prior - p
            e[2] = _wrap(e[2])
            return float(np.sum((1 - M) ** 2) + e @ W @ e), M, dMx, dMy, e

        pose = np.asarray(pose, float).copy()
        f, M, dMx, dMy, e = cout(pose)
        mu = None
        for _ in range(iters):
            c, s = math.cos(pose[2]), math.sin(pose[2])
            dth_x = -s * pts[:, 0] - c * pts[:, 1]
            dth_y = c * pts[:, 0] - s * pts[:, 1]
            J = np.stack([dMx, dMy, dMx * dth_x + dMy * dth_y], 1)
            H = J.T @ J + W
            g = J.T @ (1.0 - M) + W @ e
            if mu is None:
                mu = 1e-2 * np.trace(H) / 3 + 1e-6
            accepte = False
            for _ in range(6):
                try:
                    delta = np.linalg.solve(H + mu * np.diag(np.diag(H) + 1e-6), g)
                except np.linalg.LinAlgError:
                    break
                delta[:2] = np.clip(delta[:2], -0.2, 0.2)
                delta[2] = np.clip(delta[2], -0.15, 0.15)
                p2 = pose + delta
                f2, M2, dMx2, dMy2, e2 = cout(p2)
                if f2 < f:
                    pose, f, M, dMx, dMy, e = p2, f2, M2, dMx2, dMy2, e2
                    mu = max(mu / 3, 1e-9)
                    accepte = True
                    break
                mu *= 4
            if not accepte or np.all(np.abs(delta) < 1e-4):
                break
        pose[2] = _wrap(pose[2])
        return pose

    def recaler(self, pts, guess, prior=None, exiger_score=True, score_min=None):
        """Recale depuis `guess` ; renvoie (pose, infos). Ne modifie pas la carte."""
        guess = np.asarray(guess, float)
        prior = guess if prior is None else np.asarray(prior, float)
        if len(pts) < self.n_min:
            return guess.copy(), dict(accepte=False, score=0.0, inliers=0.0,
                                      nb_points=len(pts) if pts is not None else 0,
                                      raison="trop_peu_de_points")
        pose = guess.copy()
        cartes = self.lisse()
        for lvl in reversed(range(len(cartes))):
            pose = self._match_prior(cartes[lvl], pts, pose, prior, 6)
        sc = self.score(pts, pose)
        dxy = float(np.hypot(*(pose[:2] - guess[:2])))
        dth = abs(_wrap(pose[2] - guess[2]))
        garde = (dxy <= self.max_dxy and dth <= self.max_dth)
        seuil = self.score_min if score_min is None else score_min
        accepte = bool(garde and (not exiger_score or sc["score"] >= seuil))
        if not accepte:
            pose = guess.copy()
            raison = "deplacement_aberrant" if not garde else "score_faible"
        else:
            raison = ""
        infos = dict(sc, accepte=accepte, raison=raison,
                     dxy=dxy, dth=dth)
        return pose, infos

    def recherche_large(self, pts, centre, dxy=0.6, dth_deg=20.0):
        """Recalage multi-départs sur la grille grossière (position/cap)."""
        grossiere = self.lisse()[-1]
        meilleur, pose = -1.0, np.asarray(centre, float).copy()
        for dth in np.radians(np.arange(-dth_deg, dth_deg + 1, 5)):
            for dx in np.linspace(-dxy, dxy, 5):
                for dy in np.linspace(-dxy, dxy, 5):
                    g = centre + (dx, dy, dth)
                    g = self._match_prior(grossiere, pts, g, g, 4)
                    sc = float(np.mean(grossiere.interp(self._transform(g, pts))[0]))
                    if sc > meilleur:
                        meilleur, pose = sc, g
        return pose

    def relocaliser(self, pts, centre, dxy=0.8, dth_deg=30.0):
        """Recherche large puis affinage ; renvoie (pose, infos) accepté ou non."""
        if len(pts) < self.n_min:
            return np.asarray(centre, float).copy(), dict(
                accepte=False, score=0.0, inliers=0.0, nb_points=0,
                raison="trop_peu_de_points")
        pose = self.recherche_large(pts, np.asarray(centre, float),
                                    dxy=dxy, dth_deg=dth_deg)
        cartes = self.lisse()
        for lvl in reversed(range(len(cartes))):
            pose = self._match_prior(cartes[lvl], pts, pose, pose, 6)
        sc = self.score(pts, pose)
        accepte = sc["score"] >= self.score_min_reloc
        if not accepte:
            pose = np.asarray(centre, float).copy()
        infos = dict(sc, accepte=bool(accepte),
                     raison="" if accepte else "score_faible")
        return pose, infos
