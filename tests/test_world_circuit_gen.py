"""WorldCircuitGen : import / export de mondes Webots compatibles avec simulateur/."""

import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "WorldCircuitGen"))

import covapsy_track as ct  # noqa: E402

SIMU = os.path.join(RACINE, "simulateur")


def importer_monde():
    with open(os.path.join(SIMU, "worlds", "Piste_CoVAPSy_2023b.wbt"), encoding="utf-8") as f:
        return ct.import_webots(f.read())


def test_import_du_monde_actuel():
    briques, depart, _ = importer_monde()
    assert len(briques) > 100
    assert depart is not None                      # voiture TT02_2023b reconnue


def test_export_compatible_simulateur():
    briques, depart, _ = importer_monde()
    monde, _ = ct.export_webots(briques, depart)
    assert monde.startswith("#VRML_SIM R2023b utf8")
    assert "basicTimeStep 4\n" in monde
    assert "supervisor TRUE" in monde
    # tout ce que le monde reference existe dans simulateur/
    for proto in re.findall(r'EXTERNPROTO "(\.\./[^"]+)"', monde):
        assert os.path.exists(os.path.join(SIMU, "worlds", proto))
    for obj in set(re.findall(r'"([^"]+\.obj)"', monde)):
        assert os.path.exists(os.path.join(SIMU, "worlds", obj))
    controleur = re.search(r'controller "([^"]+)"', monde)[1]
    assert os.path.exists(os.path.join(SIMU, "controllers", controleur, controleur + ".py"))


def test_aller_retour():
    briques, depart, _ = importer_monde()
    monde, _ = ct.export_webots(briques, depart)
    briques2, depart2, rapport = ct.import_webots(monde)
    assert {ct.brick_key(b) for b in briques2} == {ct.brick_key(b) for b in briques}
    assert depart2 == depart
    assert not rapport["ignores"]


def test_carte_libre_seulement_sur_la_piste():
    briques, depart, _ = importer_monde()
    geo = ct.bricks_geometry(briques)
    libres = ct.rasterize(geo)["grid"].count(ct.FREE_GRAY)
    libres_piste = ct.rasterize(geo, depart)["grid"].count(ct.FREE_GRAY)
    assert 0 < libres_piste < libres               # interieur de l'ilot exclu


def test_piste_psc_1_presente_et_compatible():
    """La piste Piste_PSC_1 importee de WorldCircuitGen est utilisable par le simulateur."""
    chemin = os.path.join(SIMU, "worlds", "Piste_PSC_1.wbt")
    assert os.path.exists(chemin)
    monde = open(chemin, encoding="utf-8").read()
    assert "basicTimeStep 4" in monde
    assert 'controller "controller_jaune"' in monde
    assert os.path.exists(os.path.join(SIMU, "controllers", "controller_jaune",
                                       "controller_jaune.py"))
    for proto in re.findall(r'EXTERNPROTO "(\.\./[^"]+)"', monde):
        assert os.path.exists(os.path.join(SIMU, "worlds", proto))
    for obj in set(re.findall(r'"([^"]+\.obj)"', monde)):
        assert os.path.exists(os.path.join(SIMU, "worlds", obj))
