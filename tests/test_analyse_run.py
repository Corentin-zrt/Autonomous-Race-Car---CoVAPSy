"""Bloc 8 : métriques de télémétrie et analyse hors ligne d'un run."""

import math
import os
import sys

import numpy as np

from covapsy.outils.analyser_run import analyser_run, figure_run
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(RACINE, "simulateur", "controllers"))
from psc_telemetry import messages as msg  # noqa: E402
from psc_telemetry.recorder import Recorder  # noqa: E402


def test_champs_planification_acceptes():
    frames = msg.encode_etat(1.0, 0, True, "COURSE", "PURE PURSUIT",
                             {"courbure_prof": 0.5, "longueur_traj": 36.0,
                              "temps_theorique": 15.0, "calcul_en_cours": 0.0,
                              "scans_rejetes": 2.0})
    m = msg.decode(frames)
    assert m["courbure_prof"] == 0.5 and m["scans_rejetes"] == 2.0


def test_analyse_run_npz(tmp_path):
    r = Recorder(tmp_path)
    r.start()
    for i in range(100):
        t = i * 0.1
        val = {"v": 1.0 + 0.01 * i, "v_prof": 2.0, "v_cons": 2.1,
               "e_lat": 0.05 * math.sin(i / 5), "e_cap": 1.0,
               "score": 0.8, "ttc": 1.5, "braq": 2.0, "braq_cons": 2.0,
               "a_lat": 1.0, "a_long": 0.5, "tour": 1.0,
               "t_dernier": 9.0 if i > 50 else math.nan,
               "t_meilleur": 9.0 if i > 50 else math.nan,
               "scans_rejetes": 1.0, "calcul_en_cours": 0.0}
        r.add(msg.decode(msg.encode_etat(t, i, True, "COURSE", "PURE PURSUIT", val)))
    f = r.stop()
    resume, d = analyser_run(f)
    assert resume["n_etats"] == 100
    assert resume["temps_tour_dernier"] == 9.0
    assert abs(resume["score_moy"] - 0.8) < 1e-5
    png = tmp_path / "analyse.png"
    figure_run(d, resume, str(png))
    assert png.exists() and png.stat().st_size > 1000
