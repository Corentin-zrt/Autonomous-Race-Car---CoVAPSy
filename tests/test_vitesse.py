"""Profil de vitesse réaliste (bloc 4) : convergence, ellipse, braquage."""

from dataclasses import replace

import numpy as np

from covapsy.config import charger_voiture
from covapsy.planification import trajectoire, trajectoire_np
from covapsy.planification.vitesse import (profil_vitesse,
                                            verifier_profil_vitesse)


def test_profil_partage_entre_planificateurs():
    assert trajectoire.profil_vitesse is trajectoire_np.profil_vitesse


def test_profil_converge_et_respecte_les_limites():
    voiture = charger_voiture()
    n = 120
    theta = 2.0 * np.pi * np.arange(n) / n
    k = 0.8 * np.sin(2.0 * theta) + 0.3 * np.cos(theta)
    ds = np.full(n, 0.10)
    v, a_long, a_lat, t, temps = profil_vitesse(k, ds, voiture)
    diag = verifier_profil_vitesse(k, ds, v, a_long, a_lat, voiture)
    assert diag["ok"], diag
    assert np.all(np.isfinite(v)) and np.all(v > 0.0)
    assert v.max() <= voiture.v_max + 1e-6
    assert np.abs(a_lat).max() <= voiture.a_lat_max + 2e-3
    assert np.all(np.diff(t) > 0.0)
    assert temps == np.sum(2.0 * ds / (v + np.roll(v, -1)))


def test_profil_limite_par_vitesse_de_braquage():
    voiture = charger_voiture()
    voiture_sans = replace(voiture, vitesse_braquage_rad_s=0.0)
    n = 60
    k = np.zeros(n)
    k[n // 4: 3 * n // 4] = 1.0          # virage constant + transitions raides
    ds = np.full(n, 0.05)
    v, al, alat, _, _ = profil_vitesse(k, ds, voiture)
    v0, al0, alat0, _, _ = profil_vitesse(k, ds, voiture_sans)
    assert np.min(v) < np.min(v0) - 1e-3
    assert verifier_profil_vitesse(k, ds, v, al, alat, voiture)["ok"]
    assert verifier_profil_vitesse(k, ds, v0, al0, alat0, voiture_sans)["ok"]
