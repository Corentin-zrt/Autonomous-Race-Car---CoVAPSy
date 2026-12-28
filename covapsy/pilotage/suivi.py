# -*- coding: utf-8 -*-
"""Suivi de trajectoire : projection locale et progression en abscisse curviligne.

La recherche du point le plus proche est limitée à une fenêtre en `s` autour
de la progression précédente. Cela évite de sauter sur la branche voisine d'une
épingle ou d'un tronçon proche spatialement mais éloigné en `s`.
"""

import math

import numpy as np


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class SuiviTrajectoire:
    """Projette la voiture sur une trajectoire fermée et garde sa progression."""

    def __init__(self, xy, s=None, cap=None, k=None):
        self.xy = np.asarray(xy, float)
        self.n = len(self.xy)
        if s is None:
            Q = np.vstack([self.xy, self.xy[:1]])
            ds = np.hypot(*np.diff(Q, axis=0).T)
            s = np.r_[0.0, np.cumsum(ds)[:-1]]
        self.s = np.asarray(s, float)
        if cap is None:
            T = np.roll(self.xy, -1, 0) - np.roll(self.xy, 1, 0)
            cap = np.arctan2(T[:, 1], T[:, 0])
        self.cap = np.asarray(cap, float)
        self.k = None if k is None else np.asarray(k, float)
        self.seg = np.roll(self.xy, -1, 0) - self.xy
        self.ds = np.hypot(self.seg[:, 0], self.seg[:, 1])
        self.longueur = float(self.s[-1] + self.ds[-1])
        self.i = None

    def reinitialiser(self, x=None, y=None):
        self.i = None
        if x is not None and y is not None:
            d = np.hypot(self.xy[:, 0] - x, self.xy[:, 1] - y)
            self.i = int(np.argmin(d))

    def _indice_suivant(self, i):
        return (i + 1) % self.n

    def _pente_s(self, i, f):
        j = self._indice_suivant(i)
        return float(self.s[i] + f * self.ds[i])

    def projeter(self, x, y, cap, avant_m=2.5, arriere_m=0.6,
                 distance_perdue_m=0.9):
        """Projette (x, y, cap) ; renvoie un dictionnaire de résultats.

        Clés : i, s, e_lat (>0 à gauche), e_cap, d, cap_t, k_t, v_indices.
        """
        p = np.array([x, y], float)
        n = self.n
        if self.i is None:
            candidats = np.arange(n)
        else:
            ds = (self.s - self.s[self.i] + self.longueur / 2.0) % self.longueur \
                - self.longueur / 2.0
            masque = (ds >= -arriere_m) & (ds <= avant_m)
            candidats = np.nonzero(masque)[0]
            if len(candidats) == 0:
                candidats = np.arange(n)

        # projection sur les segments candidats
        meilleur = None
        for i in candidats:
            i = int(i)
            seg = self.seg[i]
            ds2 = float(seg @ seg)
            if ds2 < 1e-12:
                continue
            f = float(np.clip((p - self.xy[i]) @ seg / ds2, 0.0, 1.0))
            proj = self.xy[i] + f * seg
            e = p - proj
            d = float(np.hypot(*e))
            if meilleur is None or d < meilleur[0]:
                meilleur = (d, i, f, e)
        if meilleur is None:
            self.i = 0
            return self.projeter(x, y, cap)
        d, i, f, e = meilleur
        # si la voiture est très loin du couloir local, autoriser une recherche
        # globale (perte de localisation / reprise après secours)
        if self.i is not None and d > distance_perdue_m:
            sauve = self.i
            self.i = None
            res = self.projeter(x, y, cap, avant_m, arriere_m, distance_perdue_m)
            if res["d"] < d:
                return res
            self.i = sauve
        j = self._indice_suivant(i)
        seg = self.seg[i]
        tx, ty = seg / max(self.ds[i], 1e-9)
        e_lat = math.copysign(d, tx * e[1] - ty * e[0])
        cap_t = math.atan2(ty, tx)
        e_cap = _wrap(cap - cap_t)
        s_proj = float((self.s[i] + f * self.ds[i]) % self.longueur)
        k_val = 0.0 if self.k is None else float((1 - f) * self.k[i] + f * self.k[j])
        self.i = i
        return dict(i=i, j=j, f=f, s=s_proj, e_lat=e_lat, e_cap=e_cap,
                    d=d, cap_t=cap_t, k_t=k_val)
