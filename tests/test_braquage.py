"""La consigne de direction maximale du contrôleur jaune ne doit pas faire
dépasser aux roues avant la butée du proto (sinon Webots affiche
« too big requested position » à chaque pas)."""
import importlib.util
import math
import os
import re

import sys
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

from covapsy.planification import trajectoire_np as tnp  # noqa: E402

PROTO = os.path.join(os.path.dirname(__file__), "..", "simulateur", "protos",
                     "TT02_2023b.proto")


def _champ_proto(nom):
    texte = open(PROTO, encoding="utf-8").read()
    return float(re.search(rf"^\s*{nom}\s+(-?[\d.]+)", texte, re.M).group(1))


def test_roue_interieure_sous_la_butee_du_proto():
    voie = _champ_proto("trackFront")
    L = _champ_proto("wheelbase")
    butee = _champ_proto("maxSteeringAngle")
    delta_max = tnp.braquage_max_ackermann_deg(voie, L, butee)
    roue = tnp.angle_roue_interieure(math.radians(delta_max), voie, L)
    assert roue <= butee
    # la marge reste petite : on ne perd pas de braquage inutilement
    assert roue > butee - 0.005


def test_ancienne_limite_de_20_degres_depassait():
    assert tnp.angle_roue_interieure(math.radians(20.0)) > 0.35


def test_planification_sous_la_butee():
    assert tnp.Voiture().braquage_max_deg < tnp.braquage_max_ackermann_deg()
