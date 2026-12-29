# -*- coding: utf-8 -*-
"""Boucle de contrôle pour la voiture réelle (et testable avec FauxMateriel).

Assemble :
- un matériel (`MaterielBase`) : capteurs + actionneurs ;
- un `PiloteCircuit` avec carte/trajectoire chargées ;
- un chien de garde (`ChienDeGarde`) ;
- une condition d'arrêt d'urgence externe ;
- une journalisation des commandes.
"""

import os
import time

import numpy as np

from ..capteurs.scan import points_depuis_polaire
from ..pilotage.securite import ChienDeGarde
from ..pilotage.trajectoire_csv import charger_trajectoire_csv
from .base import Commande


class BoucleReelle:
    def __init__(self, materiel, pilote, watchdog=None, angles=None,
                 periode_s=None, duree_max_s=None, arret_urgence=None,
                 journal=None):
        self.materiel = materiel
        self.pilote = pilote
        self.dt = float(periode_s if periode_s is not None else materiel.pas_s())
        self.angles = angles
        self.duree_max_s = duree_max_s
        self.arret_urgence = arret_urgence
        self.journal = journal if journal is not None else []
        self.watchdog = watchdog or ChienDeGarde(
            max(0.5, 5.0 * self.dt), self._arret_immediat)
        self._arret = False
        self._preparer_pilote()

    def _preparer_pilote(self):
        p = self.pilote
        if getattr(p, "traj", None) is None and hasattr(p, "_charger"):
            p._charger()
        if getattr(p, "traj", None) is None:
            dossier = getattr(p, "dossier", "")
            chemin = os.path.join(dossier, "trajectoire_course.csv")
            if os.path.exists(chemin):
                p._installer_traj(charger_trajectoire_csv(chemin))
            else:
                raise RuntimeError("aucune trajectoire chargée pour la voiture réelle")
        if hasattr(p, "machine"):
            p.machine.forcer("COURSE")
        elif hasattr(p, "phase"):
            p.phase = "COURSE"

    def _arret_immediat(self):
        self._arret = True
        try:
            self.materiel.envoyer(Commande(0.0, 0.0))
        except Exception:
            pass

    def arreter(self):
        self._arret = True

    def _lire_scan(self):
        if hasattr(self.materiel, "lire_scan_complet"):
            angles, ranges = self.materiel.lire_scan_complet()
            return np.asarray(angles, float), np.asarray(ranges, float)
        raw = self.materiel.lire_scan()
        raw = np.asarray(raw, float)
        if raw.ndim == 2:                     # déjà des points (N,2)
            return None, raw
        if self.angles is None:
            angles = -np.arange(len(raw)) * 2.0 * np.pi / max(len(raw), 1)
        else:
            angles = np.asarray(self.angles, float)
        return angles, raw

    def executer(self, duree_s=None):
        self._arret = False
        duree = self.duree_max_s if duree_s is None else duree_s
        t0 = float(self.materiel.temps())
        etapes = 0
        raison = "fin_duree"
        try:
            while not self._arret:
                t = float(self.materiel.temps())
                if duree is not None and t - t0 >= duree:
                    raison = "fin_duree"
                    break
                self.watchdog.alimenter()
                if self.arret_urgence is not None and self.arret_urgence():
                    raison = "arret_urgence"
                    break

                angles, ranges = self._lire_scan()
                if angles is None:
                    pts = ranges
                else:
                    pts = points_depuis_polaire(angles, ranges, 0.12, 11.5)
                if len(pts) >= 20:
                    self.pilote.nouveau_scan(pts)

                if getattr(self.pilote, "phase", "COURSE") != "COURSE":
                    self.materiel.envoyer(Commande(0.0, 0.0))
                    raison = "localisation_perdue"
                    break

                v_mes = float(self.materiel.lire_vitesse())
                v_cmd, braq = self.pilote.commande_course(v_mes)
                self.materiel.envoyer(Commande(v_cmd, braq))
                self.journal.append(dict(
                    t=t, v=v_mes, v_cmd=float(v_cmd), braquage=float(braq),
                    phase=str(getattr(self.pilote, "phase", "")),
                    score=float(getattr(getattr(self.pilote, "slam", None),
                                        "score", 0.0)),
                    x=float(getattr(self.pilote, "pose", [0, 0, 0])[0]),
                    y=float(getattr(self.pilote, "pose", [0, 0, 0])[1]),
                ))
                if not self.watchdog.verifier():
                    raison = "watchdog"
                    break

                if hasattr(self.materiel, "avancer"):
                    self.materiel.avancer(self.dt)
                elif hasattr(self.materiel, "attendre"):
                    self.materiel.attendre(self.dt)
                else:
                    time.sleep(self.dt)
                etapes += 1
        finally:
            try:
                self.materiel.envoyer(Commande(0.0, 0.0))
            except Exception:
                pass
            try:
                self.materiel.fermer()
            except Exception:
                pass
        return dict(raison=raison, etapes=etapes, journal=self.journal)
