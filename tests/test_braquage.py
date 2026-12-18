"""La consigne de direction maximale du contrôleur jaune ne doit pas faire
dépasser aux roues avant la butée du proto (sinon Webots affiche
« too big requested position » à chaque pas)."""
import importlib.util
import math
import os
import re

CONTROLEUR = os.path.join(os.path.dirname(__file__), "..", "simulateur",
                          "controllers", "controller_jaune")
# chargé par son chemin : ne pas mettre controller_jaune/ dans sys.path
# (son carte_io masquerait celui de trajectoire/)
_spec = importlib.util.spec_from_file_location(
    "trajectoire_np_jaune", os.path.join(CONTROLEUR, "trajectoire_np.py"))
tnp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tnp)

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
