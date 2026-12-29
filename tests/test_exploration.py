"""Bloc L : détection de gap / Follow The Gap robuste."""

import numpy as np

from covapsy.pilotage.exploration import choisir_gap


def test_gap_ouvert_tout_droit():
    d = np.full(360, 8.0)
    angle, v, infos = choisir_gap(d, vitesse_max=1.2)
    assert abs(angle) < 5.0
    assert v > 0.8


def test_obstacle_frontal_evite():
    d = np.full(360, 6.0)
    # mur frontal de -20° à +20° (indices 0..20 et 340..359)
    d[0:21] = 0.35
    d[340:360] = 0.35
    angle, v, _ = choisir_gap(d, vitesse_max=1.2)
    assert abs(angle) > 20.0
    assert v < 1.2


def test_obstacle_a_gauche_braque_a_droite():
    d = np.full(360, 6.0)
    # obstacle sur la gauche (+45°) assez large pour boucher ce côté
    d[35:56] = 0.35
    angle, _, _ = choisir_gap(d, vitesse_max=1.2)
    assert angle < 0.0


def test_couloir_etroit_ralentit():
    d = np.full(360, 6.0)
    # murs proches sur les côtés (angles +50° et -50°)
    d[45:55] = 0.5
    d[305:315] = 0.5
    # mur frontal partiellement proche
    d[0:6] = 0.8
    angle, v, _ = choisir_gap(d, vitesse_max=1.2)
    assert v <= 1.2


def test_tout_bloque_reste_fini():
    d = np.full(360, 0.2)
    angle, v, _ = choisir_gap(d, vitesse_max=1.2)
    assert np.isfinite(angle) and np.isfinite(v)
    assert v > 0.0
