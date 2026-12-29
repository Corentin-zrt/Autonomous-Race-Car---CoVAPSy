import os

import numpy as np
import pytest

from covapsy.cartographie.carte_io import sauver_carte
from covapsy.planification import trajectoire as tr
from generer_circuit import generer
from trajectoire_optimale import Voiture, calculer, sauver_csv

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PISTE_WEBOTS = os.path.join(RACINE, "simulateur", "controllers",
                            "controller_jaune", "piste_webots.yaml")


@pytest.fixture(scope="module")
def resultat(tmp_path_factory):
    dossier = tmp_path_factory.mktemp("circuit")
    P, res, origine, _ = generer(largeur=1.0, resolution=0.05)
    _, yaml = sauver_carte(str(dossier / "circuit"), P, res, origine)
    voiture = Voiture()
    return calculer(yaml, voiture), voiture, dossier


def test_limites_physiques(resultat):
    r, v_car, _ = resultat
    assert r["temps_tour"] > 0
    assert np.all(r["v"] > 0) and r["v"].max() <= v_car.v_max + 1e-6
    assert np.abs(r["a_lat"]).max() <= v_car.a_lat_max + 2e-3
    assert np.abs(r["k"]).max() <= v_car.courbure_max + 1e-9
    assert r["contraintes"]["profil_vitesse"]["ok"]


def test_trajectoire_reste_sur_la_piste(resultat):
    r, _, _ = resultat
    gauche, droite = r["bords"]
    largeur_min = np.hypot(*(gauche - droite).T).min()
    assert largeur_min > 0
    # chaque point est plus proche de la ligne centrale que la demi-largeur max
    d = np.hypot(*(r["xy"][:, None, :] - r["centre"][None, :, :]).transpose(2, 0, 1)).min(1)
    assert d.max() < 0.6
    assert r["clearance_carrosserie"] > 0.0
    assert r["contraintes"]["courbure_ok"]
    assert r["contraintes"]["clearance_ok"]
    assert r["contraintes"]["orientation_ok"]
    assert r["contraintes"]["repliement_ok"]
    assert r["contraintes"]["ferme"]
    assert r["contraintes"]["profil_vitesse"]["ok"]


def test_optimisation_differe_de_la_ligne_centrale(resultat):
    r, _, _ = resultat
    d = np.hypot(*(r["xy"] - r["centre"]).T)
    assert d.max() > 0.10, d.max()


def test_gradient_objectif():
    rng = np.random.default_rng(0)
    n = 24
    C = np.column_stack([np.cos(np.linspace(0, 2 * np.pi, n, endpoint=False)),
                         np.sin(np.linspace(0, 2 * np.pi, n, endpoint=False))])
    T = np.roll(C, -1, 0) - np.roll(C, 1, 0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.column_stack([-T[:, 1], T[:, 0]])
    a = rng.normal(0, 0.02, n)
    D1, D2 = tr._operateurs(n)
    g = tr._gradient_objectif(C, N, a, 0.03, 0.07, D1, D2)
    eps = 1e-6
    g_num = np.zeros(n)
    for j in range(n):
        ap = a.copy(); ap[j] += eps
        am = a.copy(); am[j] -= eps
        g_num[j] = (tr._objectif(C, N, ap, 0.03, 0.07, D1, D2)
                    - tr._objectif(C, N, am, 0.03, 0.07, D1, D2)) / (2 * eps)
    np.testing.assert_allclose(g, g_num, rtol=1e-5, atol=1e-7)


def test_piste_webots_planifiable():
    r = calculer(PISTE_WEBOTS, Voiture())
    assert r["temps_tour"] > 0
    assert r["contraintes"]["courbure_ok"]
    assert r["contraintes"]["clearance_ok"]
    assert r["contraintes"]["orientation_ok"]
    assert r["contraintes"]["repliement_ok"]
    assert r["contraintes"]["ferme"]
    assert r["contraintes"]["profil_vitesse"]["ok"]
    assert np.all(np.isfinite(r["xy"]))
    assert np.abs(r["k"]).max() <= Voiture().courbure_max * (1 + 1e-4)


def test_export_csv(resultat):
    r, v_car, dossier = resultat
    chemin = dossier / "traj.csv"
    sauver_csv(str(chemin), r, v_car)
    donnees = np.loadtxt(chemin, delimiter=",", skiprows=2)
    assert donnees.shape == (len(r["s"]), 10)


def test_export_ligne_centrale(resultat, tmp_path):
    r, _, _ = resultat
    chemin = tmp_path / "centre.csv"
    tr.sauver_ligne_centrale(str(chemin), r)
    donnees = np.loadtxt(chemin, delimiter=",", skiprows=1)
    assert donnees.shape == (len(r["centre"]), 3)
    assert np.all(np.isfinite(donnees))
