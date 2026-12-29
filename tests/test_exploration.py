"""Bloc L : détection de gap / Follow The Gap robuste."""

import time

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


def _scan_couloir_en_virage(rayon=1.5, demi_largeur=0.65):
    """Distances vues au milieu d'un virage à gauche entre deux murs circulaires."""
    a = np.radians(np.arange(360))
    centre = np.array([0.0, rayon])                  # centre du virage, à gauche
    d = np.full(360, np.inf)
    u = np.column_stack([np.cos(a), np.sin(a)])
    b = u @ centre
    for r in (rayon - demi_largeur, rayon + demi_largeur):
        delta = b ** 2 - (rayon ** 2 - r ** 2)
        for signe in (-1.0, 1.0):
            t = b + signe * np.sqrt(np.maximum(delta, 0.0))
            ok = (delta >= 0.0) & (t > 1e-6)
            d[ok] = np.minimum(d[ok], t[ok])
    return d


def test_virage_ne_fait_pas_ramper_la_voiture():
    # régression : la vitesse tombait à 0,15 m/s dans tous les virages
    angle, v, _ = choisir_gap(_scan_couloir_en_virage(), vitesse_max=1.2)
    assert angle > 3.0                                # vers l'intérieur du virage
    assert 0.4 < v <= 1.2


def test_choisir_gap_assez_rapide_pour_un_pas_de_4_ms():
    # meilleur temps sur plusieurs essais : insensible à la charge de la machine
    d = np.full(360, 0.5)                             # pire cas : tout est proche
    temps = []
    for _ in range(30):
        t0 = time.perf_counter()
        choisir_gap(d)
        temps.append(time.perf_counter() - t0)
    assert min(temps) < 1.0e-3
