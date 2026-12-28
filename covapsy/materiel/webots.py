# -*- coding: utf-8 -*-
"""Adaptateur Webots (Driver + Lidar) derrière l'interface MaterielBase."""

import math

import numpy as np

from .base import Commande, MaterielBase


class MaterielWebots(MaterielBase):
    def __init__(self, driver, lidar=None):
        self.driver = driver
        self.lidar = lidar
        self._pas = float(driver.getBasicTimeStep()) / 1000.0

    def pas_s(self):
        return self._pas

    def temps(self):
        return float(self.driver.getTime())

    def lire_scan(self):
        if self.lidar is None:
            raise RuntimeError("aucun lidar Webots fourni")
        return np.asarray(self.lidar.getRangeImage(), dtype=float)

    def lire_vitesse(self):
        return float(self.driver.getCurrentSpeed()) / 3.6

    def lire_braquage(self):
        # Webots : > 0 tourne à droite ; convention projet : > 0 à gauche
        return -math.degrees(float(self.driver.getSteeringAngle()))

    def envoyer(self, commande: Commande):
        self.driver.setCruisingSpeed(max(0.0, float(commande.vitesse_m_s)) * 3.6)
        self.driver.setSteeringAngle(-math.radians(float(commande.braquage_deg)))

    def fermer(self):
        try:
            self.driver.setCruisingSpeed(0.0)
            self.driver.setSteeringAngle(0.0)
        except Exception:
            pass
