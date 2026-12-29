"""Échec du calcul de trajectoire : phase de repli cohérente."""

import numpy as np

from covapsy.pilotage.pilote_circuit import CARTOGRAPHIE, COURSE, PiloteCircuit


def _echouer(p):
    def erreur(*_a, **_k):
        raise ValueError("carte illisible")
    p._calculer_et_sauver = erreur
    assert p.demarrer_calcul()
    if p._calcul_thread is not None:
        p._calcul_thread.join()
    assert p.calcul_pret()
    assert not p.calcul_reussi
    assert "échec" in p.message


def test_echec_en_course_garde_l_ancienne_trajectoire(tmp_path):
    p = PiloteCircuit(str(tmp_path), reutiliser=False)
    traj = p.traj = dict(xy=np.zeros((3, 2)))
    p.machine.forcer(COURSE)
    _echouer(p)
    assert p.phase == COURSE and p.traj is traj


def test_echec_initial_revient_en_cartographie(tmp_path):
    p = PiloteCircuit(str(tmp_path), reutiliser=False)
    _echouer(p)
    assert p.phase == CARTOGRAPHIE
