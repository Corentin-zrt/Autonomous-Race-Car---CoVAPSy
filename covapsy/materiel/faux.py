# -*- coding: utf-8 -*-
"""Faux matériel déterministe pour tester le contrôleur sans Webots."""

import math

import numpy as np

from .base import Commande, MaterielBase


class FauxMateriel(MaterielBase):
    def __init__(self, pas_s=0.032, duree_scan=360):
        self._pas = pas_s
        self._t = 0.0
        self.vitesse = 0.0
        self.braquage = 0.0
        self.commandes = []
        self.duree_scan = duree_scan
        self.ferme = False

    def pas_s(self):
        return self._pas

    def temps(self):
        return self._t

    def avancer(self, dt=None):
        dt = self._pas if dt is None else dt
        self._t += dt

    def lire_scan(self):
        # mur à 2 m devant, sinon inf
        r = np.full(self.duree_scan, np.inf, dtype=float)
        r[0] = 2.0
        return r

    def lire_vitesse(self):
        return self.vitesse

    def lire_braquage(self):
        return self.braquage

    def envoyer(self, commande: Commande):
        self.vitesse = float(commande.vitesse_m_s)
        self.braquage = float(commande.braquage_deg)
        self.commandes.append((self._t, self.vitesse, self.braquage))

    def fermer(self):
        self.ferme = True
        self.vitesse = 0.0
        self.braquage = 0.0
