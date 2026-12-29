"""Bloc D : faux obstacles sur zones inconnues et filtrage temporel."""

import numpy as np

from covapsy.cartographie.localisation import CarteLisse
from covapsy.cartographie.slam2d import GridMap
from covapsy.pilotage.securite import (DetecteurObstacle,
                                       compter_obstacles_couloir)


def _carte_connue():
    # carte 8 m x 8 m : zone libre connue autour de l'origine, mur connu à x=1,
    # le reste (x > 2) est inconnu.
    g = GridMap(0.05, 8.0)
    n = g.n
    x = g.origin + (np.arange(n) + 0.5) * g.res
    X, Y = np.meshgrid(x, x)
    libre = (np.abs(X) < 0.5) & (np.abs(Y) < 1.0)
    mur = (X >= 0.9) & (X <= 1.1) & (np.abs(Y) < 1.0)
    g.L[libre] = -1.0
    g.L[mur] = 2.0
    return CarteLisse(g)


def test_obstacle_connu_mais_pas_mur_ni_inconnu():
    carte = _carte_connue()
    pose = np.array([0.0, 0.0, 0.0])       # x avant
    # 0.3 m devant = libre connu ; 1.0 m devant = mur connu ; 2.0 m = inconnu
    pts = np.array([[0.3, 0.0], [1.0, 0.0], [2.0, 0.0], [0.3, 0.5]])
    n, masque = compter_obstacles_couloir(pts, pose, carte, 1.0,
                                          portee_base=2.5, portee_vitesse=0.0)
    assert masque.tolist() == [True, True, True, False]
    # seul le point libre connu compte comme obstacle
    assert n == 1


def test_zone_inconnue_ignoree():
    carte = _carte_connue()
    pose = np.array([0.0, 0.0, 0.0])
    # point dans une zone entièrement inconnue (au-delà du mur / hors carte connue)
    pts = np.array([[2.5, 0.0]])
    n, _ = compter_obstacles_couloir(pts, pose, carte, 1.0,
                                     portee_base=3.0, portee_vitesse=0.0)
    assert n == 0


def test_filtrage_temporel_obstacle():
    d = DetecteurObstacle(seuil_points=4, nb_detections=2, fenetre_s=0.5)
    assert not d.maj(0.0, 5)       # une seule détection ne suffit pas
    assert d.maj(0.1, 5)           # deuxième détection rapprochée
    assert d.actif
    assert d.maj(0.2, 0)           # reste actif dans la fenêtre
    assert d.actif
    assert not d.maj(1.0, 0)       # expiré
    assert not d.actif
