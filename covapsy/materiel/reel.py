# -*- coding: utf-8 -*-
"""Adaptateur matériel réel : lidar Hokuyo + callbacks moteur/encodeurs/IMU."""

import math

import numpy as np

from .base import Commande, MaterielBase


class MaterielReel(MaterielBase):
    """Assemble un lidar réel et les callbacks du châssis réel.

    Callbacks attendus (injectés par le pilote embarqué) :
      `lire_vitesse() -> m/s`, `lire_braquage() -> degrés (>0 gauche)`,
      `commander(vitesse_m_s, braquage_deg)`, `horloge() -> s`,
      `fermer()` optionnel.
    """

    def __init__(self, lidar, lire_vitesse, lire_braquage, commander,
                 horloge, pas_s=0.02, fermer=None):
        self.lidar = lidar
        self._lire_vitesse = lire_vitesse
        self._lire_braquage = lire_braquage
        self._commander = commander
        self._horloge = horloge
        self._fermer = fermer
        self._pas = float(pas_s)

    def pas_s(self):
        return self._pas

    def temps(self):
        return float(self._horloge())

    def lire_scan(self):
        """Lit le prochain scan du lidar réel (mètres)."""
        if hasattr(self.lidar, "lire_scan"):
            return self.lidar.lire_scan()
        _, _, dist_mm = self.lidar.read_scan()
        return np.asarray(dist_mm, dtype=float) / 1000.0

    def lire_scan_complet(self):
        """Renvoie (angles_rad, distances_m) pour le pilote réel."""
        if hasattr(self.lidar, "lire_scan_complet"):
            return self.lidar.lire_scan_complet()
        if hasattr(self.lidar, "read_scan"):
            _, angles, dist_mm = self.lidar.read_scan()
            return np.asarray(angles, float), np.asarray(dist_mm, float) / 1000.0
        # faux lidar simple : angles réguliers sur [-pi, pi]
        r = np.asarray(self.lire_scan(), float)
        a = -np.arange(len(r)) * 2.0 * np.pi / max(len(r), 1)
        return a, r

    def lire_vitesse(self):
        return float(self._lire_vitesse())

    def lire_braquage(self):
        return float(self._lire_braquage())

    def envoyer(self, commande: Commande):
        self._commander(float(commande.vitesse_m_s), float(commande.braquage_deg))

    def fermer(self):
        try:
            self._commander(0.0, 0.0)
        finally:
            if self._fermer is not None:
                self._fermer()
