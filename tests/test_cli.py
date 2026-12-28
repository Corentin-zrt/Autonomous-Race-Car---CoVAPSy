"""Bloc 9 : smoke tests des points d'entrée CLI et de la configuration."""

import os
import subprocess
import sys

from covapsy.config import charger_config, charger_voiture

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_config_tt02_coherente():
    cfg = charger_config()
    v = charger_voiture()
    assert cfg["voiture"]["empattement"] == v.empattement == 0.257
    assert v.braquage_max_deg <= 18.2
    assert v.marge > 0 and v.a_lat_max > 0 and v.v_max > 0
    # les paramètres de la voiture sont dans le fichier unique
    assert "lidar" in cfg and "slam" in cfg and "cartographie" in cfg
    assert "vitesse_braquage_rad_s" in cfg["voiture"]


def test_cli_help():
    scripts = [
        ["trajectoire/trajectoire_optimale.py", "--help"],
        ["trajectoire/generer_circuit.py", "--help"],
        ["trajectoire/afficher_trajectoire.py", "--help"],
        ["trajectoire/diagnostic_carte.py", "--help"],
        ["trajectoire/analyser_run.py", "--help"],
    ]
    for script, arg in scripts:
        r = subprocess.run([sys.executable, os.path.join(RACINE, script), arg],
                           cwd=RACINE, capture_output=True, text=True, timeout=30)
        assert r.returncode == 0, (script, r.stderr)
