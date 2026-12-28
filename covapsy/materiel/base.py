# -*- coding: utf-8 -*-
"""Interfaces communes capteurs / actionneurs pour simulation -> réel."""

from dataclasses import dataclass


@dataclass
class Commande:
    vitesse_m_s: float = 0.0
    braquage_deg: float = 0.0       # > 0 = à gauche


class MaterielBase:
    """Interface minimale d'un véhicule (Webots, réel ou faux)."""

    def pas_s(self):
        raise NotImplementedError

    def temps(self):
        raise NotImplementedError

    def lire_scan(self):
        """Renvoie un tableau de distances (m) ou des points (N,2)."""
        raise NotImplementedError

    def lire_vitesse(self):
        """Vitesse mesurée (m/s, signe positif en marche avant)."""
        raise NotImplementedError

    def lire_braquage(self):
        """Braquage mesuré (degrés, > 0 à gauche)."""
        raise NotImplementedError

    def envoyer(self, commande: Commande):
        raise NotImplementedError

    def fermer(self):
        pass
