import numpy as np
import pytest

from carte_io import sauver_carte
from generer_circuit import generer
from trajectoire_optimale import Voiture, calculer, sauver_csv


@pytest.fixture(scope="module")
def resultat(tmp_path_factory):
    dossier = tmp_path_factory.mktemp("circuit")
    P, res, origine, _ = generer(largeur=1.0, resolution=0.05)
    _, yaml = sauver_carte(str(dossier / "circuit"), P, res, origine)
    voiture = Voiture()
    return calculer(yaml, voiture, lambdas=(0.0, 0.02)), voiture, dossier


def test_limites_physiques(resultat):
    r, v_car, _ = resultat
    assert r["temps_tour"] > 0
    assert np.all(r["v"] > 0) and r["v"].max() <= v_car.v_max + 1e-6
    assert np.abs(r["a_lat"]).max() <= v_car.a_lat_max + 1e-3
    assert np.abs(r["k"]).max() <= v_car.courbure_max + 1e-9


def test_trajectoire_reste_sur_la_piste(resultat):
    r, _, _ = resultat
    gauche, droite = r["bords"]
    largeur_min = np.hypot(*(gauche - droite).T).min()
    assert largeur_min > 0
    # chaque point est plus proche de la ligne centrale que la demi-largeur max
    d = np.hypot(*(r["xy"][:, None, :] - r["centre"][None, :, :]).transpose(2, 0, 1)).min(1)
    assert d.max() < 0.6


def test_export_csv(resultat):
    r, v_car, dossier = resultat
    chemin = dossier / "traj.csv"
    sauver_csv(str(chemin), r, v_car)
    donnees = np.loadtxt(chemin, delimiter=",", skiprows=2)
    assert donnees.shape == (len(r["s"]), 10)
