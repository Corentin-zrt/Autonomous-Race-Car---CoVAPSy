"""Bloc 6 : machine à états, suivi, sécurité, calcul non bloquant."""

import math
import time

import numpy as np

from covapsy.pilotage.machine import (MachineEtats, CARTOGRAPHIE, CALCUL,
                                      COURSE, SECOURS)
from covapsy.pilotage.pilote_circuit import (PiloteCircuit,
                                             corrections_coherentes)
from covapsy.pilotage.securite import (distance_frontale, temps_avant_collision,
                                       masque_couloir)
from covapsy.pilotage.suivi import SuiviTrajectoire


def test_machine_etats_transitions():
    m = MachineEtats()
    assert m.phase == CARTOGRAPHIE
    assert not m.transition(COURSE)          # interdit
    assert m.transition(CALCUL)
    assert m.transition(COURSE)
    assert m.transition(SECOURS)
    assert m.transition(COURSE)
    assert m.historique == [CARTOGRAPHIE, CALCUL, COURSE, SECOURS, COURSE]
    assert m.transition(CARTOGRAPHIE)         # reset autorisé
    assert m.phase == CARTOGRAPHIE


def test_suivi_progression_sans_saut_epingle():
    top = np.column_stack([np.linspace(-3, 3, 61), np.full(61, 0.5)])
    droite = np.column_stack([np.full(6, 3.0), np.linspace(0.5, 0.0, 6)])
    bas = np.column_stack([np.linspace(3, -3, 61), np.zeros(61)])
    gauche = np.column_stack([np.full(6, -3.0), np.linspace(0.0, 0.5, 6)])
    xy = np.vstack([top, droite[1:], bas[1:], gauche[1:]])
    suivi = SuiviTrajectoire(xy)
    suivi.reinitialiser(1.5, 0.5)
    s_avant = suivi.s[suivi.i]
    assert s_avant < 5.5
    res = suivi.projeter(1.5, 0.1, 0.0)       # proche de l'autre branche en y
    # la branche locale (haut) reste choisie malgré la proximité du bas
    assert res["s"] < 7.0
    assert res["s"] > 3.0
    assert res["e_lat"] < 0.0                # point à droite de la branche +x


def test_securite_distance_ttc_couloir():
    d = np.full(360, 10.0)
    d[:13] = 1.0
    d[-12:] = 1.0
    assert distance_frontale(d, demi_angle_deg=12) == 1.0
    assert math.isclose(temps_avant_collision(1.0, 2.0, 0.14), 0.43)
    assert temps_avant_collision(float("inf"), 2.0) == float("inf")
    pts = np.array([[0.5, 0.0], [1.0, 0.0], [0.5, 0.5], [-0.5, 0.0]])
    m = masque_couloir(pts, 1.0, portee_base=0.5, portee_vitesse=0.8)
    assert m.tolist() == [True, True, False, False]


def test_calcul_non_bloquant(tmp_path, monkeypatch):
    p = PiloteCircuit(str(tmp_path), reutiliser=False)
    n = 40
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    xy = np.column_stack([2.0 * np.cos(a), 2.0 * np.sin(a)])
    ds = np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T)
    s = np.r_[0.0, np.cumsum(ds)[:-1]]
    fake = dict(
        xy=xy, v=np.full(n, 1.0), s=s, cap=a + math.pi / 2,
        k=np.full(n, 0.5), temps_tour=10.0,
    )
    monkeypatch.setattr(p, "_calculer_et_sauver", lambda *a, **k: fake)
    assert p.demarrer_calcul()
    assert p.phase == CALCUL
    fin = time.time() + 3.0
    while p.calcul_en_cours and time.time() < fin:
        time.sleep(0.01)
    assert not p.calcul_en_cours
    assert p.calcul_pret()
    assert p.phase == COURSE
    assert p.traj is not None
    assert len(p.traj["xy"]) == n
    assert p.suivi is not None


def test_calcul_synchrone_deterministe(tmp_path, monkeypatch):
    p = PiloteCircuit(str(tmp_path), reutiliser=False)
    n = 40
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    xy = np.column_stack([2.0 * np.cos(a), 2.0 * np.sin(a)])
    ds = np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T)
    s = np.r_[0.0, np.cumsum(ds)[:-1]]
    fake = dict(xy=xy, v=np.full(n, 1.0), s=s, cap=a + math.pi / 2,
                k=np.full(n, 0.5), temps_tour=10.0)
    monkeypatch.setenv("PSC_CALC_SYNC", "1")
    monkeypatch.setattr(p, "_calculer_et_sauver", lambda *a, **k: fake)
    assert p.demarrer_calcul()
    assert not p.calcul_en_cours          # le calcul a ete execute de facon bloquante
    assert p.calcul_pret()
    assert p.phase == COURSE
    assert p.traj is not None


def test_corrections_fermeture_coherentes():
    assert corrections_coherentes([0.1, 0.2, 0.05], [0.15, 0.15, 0.02])
    assert not corrections_coherentes([0.1, 0.2, 0.0], [0.5, 0.2, 0.0])
    assert not corrections_coherentes([0.1, 0.2, 0.0],
                                      [0.1, 0.2, math.radians(20.0)])
