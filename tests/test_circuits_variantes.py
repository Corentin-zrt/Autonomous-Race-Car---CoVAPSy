"""Circuits variantes : génération, analyse et planification sur plusieurs tracés."""

import os

import numpy as np
import pytest

from covapsy.cartographie.carte import analyser_carte
from covapsy.cartographie.carte_io import charger_carte
from covapsy.config import Voiture
from covapsy.outils.generer_circuit import VARIANTES, generer
from covapsy.planification.trajectoire import calculer

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXEMPLES = os.path.join(RACINE, "trajectoire", "exemples")


@pytest.mark.parametrize("variante", sorted(VARIANTES))
def test_generation_et_analyse_variante(variante):
    P, res, origine, longueur = generer(largeur=1.25, resolution=0.05,
                                        variante=variante)
    assert P.ndim == 2 and longueur > 20.0
    info = analyser_carte(P, res, origine, Voiture(), pas=0.10)
    assert len(info["C"]) > 50
    assert np.all(np.isfinite(info["C"]))
    assert info["clearance"].min() > 0.3
    assert np.all(info["w_g"] + info["w_d"] > 0.2)


def test_exemples_variantes_presents_et_lisibles():
    for nom in ("circuit_ovale.yaml", "circuit_sinueux.yaml",
                "circuit_serre.yaml", "circuit_ovale_bruit.yaml"):
        chemin = os.path.join(EXEMPLES, nom)
        assert os.path.exists(chemin), chemin
        P, res, origine = charger_carte(chemin)
        info = analyser_carte(P, res, origine, Voiture(), pas=0.10)
        assert info["clearance"].min() > 0.3


def test_planification_ovale():
    chemin = os.path.join(EXEMPLES, "circuit_ovale.yaml")
    r = calculer(chemin, Voiture(), maxiter=60)
    assert r["temps_tour"] > 0
    assert r["contraintes"]["courbure_ok"]
    assert r["contraintes"]["profil_vitesse"]["ok"]
    assert r["clearance_carrosserie"] > 0.0
    # la trajectoire optimale ne doit pas être confondue avec la ligne centrale
    d = np.hypot(*(r["xy"] - r["centre"]).T)
    assert d.max() > 0.05


def test_variante_bruitee():
    P, res, origine, _ = generer(largeur=1.25, resolution=0.05,
                                 bruit=True, variante="ovale")
    info = analyser_carte(P, res, origine, Voiture(), pas=0.10)
    assert info["clearance"].min() > 0.3
    assert np.all(np.isfinite(info["C"]))
