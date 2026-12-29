"""Bloc H : régression du scénario 2D complet (cartographie -> calcul -> course)."""

import json
import os
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CTRL = os.path.join(RACINE, "simulateur", "controllers", "controller_jaune")
CARTE = os.path.join(RACINE, "trajectoire", "exemples", "circuit_ovale.yaml")


def test_scenario_2d_cartographie_calcul_course(tmp_path):
    """Lance le mini-simulateur sur l'ovale avec calcul synchrone déterministe."""
    env = dict(os.environ, PSC_TELEMETRIE="0", PSC_CARTE="0", PSC_CALC_SYNC="1")
    r = subprocess.run(
        [sys.executable, "test_pilote_2d.py", CARTE,
         "--x0", "-2.0", "--y0", "-3.0", "--cap0", "0", "--duree", "48",
         "--png", str(tmp_path / "scenario.png"),
         "--json", str(tmp_path / "scenario.json")],
        cwd=CTRL, env=env, capture_output=True, text=True, timeout=180)
    sortie = r.stdout + r.stderr
    assert r.returncode == 0, sortie[-2000:]
    assert "phase : COURSE" in sortie
    assert "collisions (pas de temps en contact) : 0" in sortie
    assert (tmp_path / "scenario.png").exists()
    assert (tmp_path / "scenario.json").exists()
    resume = json.loads((tmp_path / "scenario.json").read_text(encoding="utf-8"))
    assert resume["collisions"] == 0
    assert "COURSE" in resume["phases"]
    assert resume["trajectoire_chargee"]
    assert "temps_tours_course_s" in resume
    assert "passages_depart_course_s" in resume
