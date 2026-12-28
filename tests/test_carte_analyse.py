"""Extraction robuste de la ligne centrale et diagnostics de carte (bloc 2)."""

import os

import numpy as np

from covapsy.cartographie.carte_io import charger_carte, sauver_carte
from covapsy.cartographie.carte import (analyser_carte, clearance_carrosserie,
                                        echantillonner_champ, nettoyer_masque)
from covapsy.config import Voiture
from covapsy.outils.generer_circuit import generer
from covapsy.planification.trajectoire import geometrie

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PISTE_WEBOTS = os.path.join(RACINE, "simulateur", "controllers",
                            "controller_jaune", "piste_webots.yaml")


def verifier_centreline(infos, res, origine):
    C, piste = infos["C"], infos["piste"]
    assert len(C) > 20 and np.all(np.isfinite(C))
    assert infos["clearance"].min() > 0.2
    assert np.all(infos["w_g"] >= 0) and np.all(infos["w_d"] >= 0)
    # tous les points de la ligne centrale sont dans la piste libre
    dedans = echantillonner_champ(piste.astype(float), res, origine, C)
    assert dedans.min() > 0.5


def test_ligne_centrale_circuit_synthetique(tmp_path):
    P, res, origine, longueur = generer(largeur=1.0, resolution=0.05)
    _, yaml = sauver_carte(str(tmp_path / "circuit"), P, res, origine)
    P2, res2, o2 = charger_carte(yaml)
    infos = analyser_carte(P2, res2, o2, Voiture(), pas=0.10)
    verifier_centreline(infos, res2, o2)
    p, s, ds, cap, k = geometrie(infos["C"], 0.10)
    assert 45 < s[-1] + ds[-1] < 65
    assert np.all(np.isfinite(k))
    # la clearance de la carrosserie reste positive sur la ligne centrale
    assert clearance_carrosserie(p, cap, infos["piste"], res2, o2,
                                 Voiture()) > 0.1


def test_ligne_centrale_carte_webots():
    P, res, origine = charger_carte(PISTE_WEBOTS)
    infos = analyser_carte(P, res, origine, Voiture(), pas=0.10)
    verifier_centreline(infos, res, origine)
    p, s, ds, cap, k = geometrie(infos["C"], 0.10)
    assert 30 < s[-1] + ds[-1] < 42
    assert np.all(np.isfinite(k))
    assert clearance_carrosserie(p, cap, infos["piste"], res, origine,
                                 Voiture()) > 0.05


def test_carte_bruitee():
    P, res, origine, _ = generer(largeur=1.0, resolution=0.05, bruit=True)
    infos = analyser_carte(P, res, origine, Voiture(), pas=0.10)
    verifier_centreline(infos, res, origine)
    assert np.isfinite(infos["clearance"]).all()


def test_plusieurs_ilots():
    """Piste rectangulaire avec deux îlots intérieurs : la boucle reste unique."""
    n, res, origine = 200, 0.05, (-5.0, -5.0)
    P = np.ones((n, n))
    j = np.arange(n)
    libre = ((j[:, None] > 20) & (j[:, None] < 180)
             & (j[None, :] > 20) & (j[None, :] < 180))
    P[libre] = 0.0
    for x0, x1, y0, y1 in [(-2.5, -0.5, -1.0, 1.0), (0.5, 2.5, -1.0, 1.0)]:
        ix0, ix1 = int((x0 - origine[0]) / res), int((x1 - origine[0]) / res)
        iy0, iy1 = int((y0 - origine[1]) / res), int((y1 - origine[1]) / res)
        P[iy0:iy1, ix0:ix1] = 1.0
    infos = analyser_carte(P, res, origine, Voiture(marge=0.05), pas=0.10)
    assert len(infos["C"]) > 50
    assert np.all(np.isfinite(infos["C"]))
    assert infos["clearance"].min() > 0.3
    # le masque nettoyé ne garde que la plus grande composante libre
    assert nettoyer_masque(P).sum() > 0
