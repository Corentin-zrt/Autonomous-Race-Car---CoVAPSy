# -*- coding: utf-8 -*-
"""Fonctions de sécurité : distance frontale, TTC et obstacles dans le couloir."""

import threading
import time

import numpy as np

PARE_CHOCS_M = 0.14


def distance_frontale(donnees_lidar_m, demi_angle_deg=12,
                      d_min=0.1, d_max=12.0, percentile=20):
    """Distance robuste (m) dans un secteur frontal ±demi_angle_deg."""
    donnees = np.asarray(donnees_lidar_m, float)
    if len(donnees) == 0:
        return float("inf")
    k = int(demi_angle_deg)
    secteur = np.r_[donnees[:k + 1], donnees[-k:]]
    valides = secteur[np.isfinite(secteur) & (secteur > d_min) & (secteur < d_max)]
    if not len(valides):
        return float("inf")
    return float(np.percentile(valides, percentile))


def temps_avant_collision(distance_m, vitesse_m_s, pare_chocs_m=PARE_CHOCS_M):
    """TTC (s) pour un obstacle fixe ; inf si arrêté ou distance infinie."""
    if not np.isfinite(distance_m) or vitesse_m_s <= 0.1:
        return float("inf")
    return max(float(distance_m) - pare_chocs_m, 0.0) / float(vitesse_m_s)


def masque_couloir(pts, vitesse_m_s, portee_base=0.5, portee_vitesse=0.8,
                   demi_largeur=0.20, x_min=0.10):
    """Masque des points lidar dans le couloir frontal de sécurité."""
    if pts is None or not len(pts):
        return np.zeros(0, bool)
    pts = np.asarray(pts, float)
    portee = portee_base + portee_vitesse * max(float(vitesse_m_s), 0.0)
    return ((pts[:, 0] > x_min) & (pts[:, 0] < portee)
            & (np.abs(pts[:, 1]) < demi_largeur))


def compter_obstacles_couloir(pts, pose, carte, vitesse_m_s,
                              seuil_vraisemblance=0.3,
                              seuil_connu=0.5, **kw):
    """Compte les impacts du couloir frontal qui sont des obstacles réels.

    Un impact n'est retenu que s'il tombe dans une cellule **connue** de la
    carte et hors d'un mur cartographié. Les cellules inconnues (bords de
    carte, zones non explorées, SLAM incomplet) sont ignorées : c'est ce qui
    provoquait les faux obstacles sur Piste_PSC_1.
    """
    if pts is None or not len(pts):
        return 0, np.zeros(0, bool)
    pts = np.asarray(pts, float)
    m = masque_couloir(pts, vitesse_m_s, **kw)
    if not m.any():
        return 0, m
    x, y, th = pose
    c, s_ = np.cos(th), np.sin(th)
    p = pts[m]
    w = np.column_stack([x + c * p[:, 0] - s_ * p[:, 1],
                         y + s_ * p[:, 0] + c * p[:, 1]])
    M, _, _ = carte.interp(w)
    if hasattr(carte, "interp_connu"):
        connu = carte.interp_connu(w)
    else:
        connu = np.ones(len(w), bool)
    obstacles = (M < seuil_vraisemblance) & (connu > seuil_connu)
    return int(np.sum(obstacles)), m


class DetecteurObstacle:
    """Filtre temporel : exige plusieurs détections rapprochées."""

    def __init__(self, seuil_points=4, nb_detections=2, fenetre_s=0.5):
        self.seuil_points = int(seuil_points)
        self.nb_detections = int(nb_detections)
        self.fenetre_s = float(fenetre_s)
        self.detections = []
        self.actif = False

    def maj(self, temps_s, n_points):
        self.detections = [t for t in self.detections
                           if temps_s - t <= self.fenetre_s]
        if n_points >= self.seuil_points:
            self.detections.append(float(temps_s))
        self.actif = len(self.detections) >= self.nb_detections
        return self.actif

    def reinitialiser(self):
        self.detections = []
        self.actif = False


class ChienDeGarde:
    """Watchdog : appelle une action d'arrêt si la boucle ne le nourrit plus.

    `demarrer()` lance une surveillance dans un thread séparé : l'arrêt part
    même si la boucle de contrôle est bloquée (lecture du lidar, calcul...).
    Une fois déclenché, il le reste jusqu'au prochain `demarrer()`.
    """

    def __init__(self, delai_s, action_arret, horloge=None):
        self.delai_s = float(delai_s)
        self.action_arret = action_arret
        self.horloge = horloge or time.monotonic
        self.dernier = self.horloge()
        self.arret_declenche = False
        self._verrou = threading.Lock()
        self._fin = threading.Event()
        self._thread = None

    def alimenter(self):
        self.dernier = self.horloge()

    def verifier(self):
        """Faux si le délai est dépassé ; déclenche l'arrêt une seule fois."""
        with self._verrou:
            if self.arret_declenche:
                return False
            if self.horloge() - self.dernier <= self.delai_s:
                return True
            self.arret_declenche = True
        self.action_arret()
        return False

    def demarrer(self):
        self.arreter()
        self.arret_declenche = False
        self.alimenter()
        self._fin = threading.Event()
        self._thread = threading.Thread(target=self._surveiller,
                                        args=(self._fin,), daemon=True)
        self._thread.start()

    def arreter(self):
        self._fin.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _surveiller(self, fin):
        while not fin.wait(self.delai_s / 10.0):
            if not self.verifier():
                return
