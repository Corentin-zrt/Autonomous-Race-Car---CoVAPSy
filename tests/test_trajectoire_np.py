"""Bloc A : le recentrage Webots utilise la zone libre, pas la zone erodee."""

import os

import numpy as np

from covapsy.cartographie.carte import analyser_carte
from covapsy.cartographie.carte_io import charger_carte
from covapsy.config import Voiture
from covapsy.planification import trajectoire_np as tnp

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PISTE_WEBOTS = os.path.join(RACINE, "simulateur", "controllers",
                            "controller_jaune", "piste_webots.yaml")


def test_recentrage_sur_libre_et_non_roulable(monkeypatch):
    P, res, origine = charger_carte(PISTE_WEBOTS)
    voiture = Voiture()
    ref = analyser_carte(P, res, origine, voiture, pas=0.10)["C"]
    libre = P < 0.35
    roulable = tnp.eroder(libre, (voiture.largeur / 2 + voiture.marge) / res)
    appels = []
    original = tnp.ligne_centrale

    def espion(masque, *args, **kw):
        appels.append(masque)
        return original(masque, *args, **kw)

    monkeypatch.setattr(tnp, "ligne_centrale", espion)
    r = tnp.calculer(P, res, (origine[0], origine[1]), ref, voiture,
                     pas=0.10, verbeux=False)
    assert appels, "ligne_centrale n'a pas ete appelee"
    assert np.array_equal(appels[0], libre)
    assert not np.array_equal(appels[0], roulable)
    assert len(r["xy"]) > 50 and np.all(np.isfinite(r["xy"]))
