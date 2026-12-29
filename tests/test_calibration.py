"""Bloc G : validation des paramètres de calibration TT-02."""

from dataclasses import replace

from covapsy.config import charger_voiture, verifier_config


def test_config_tt02_valide():
    r = verifier_config()
    assert r["ok"], r["problemes"]
    assert r["voiture"]["empattement"] == 0.257


def test_config_invalide_detectee():
    v = charger_voiture()
    for mauvais_champ, valeur in (("braquage_max_deg", 0.0),
                                  ("a_lat_max", -1.0),
                                  ("marge", 5.0),
                                  ("porte_a_faux_avant", -0.1)):
        bad = replace(v, **{mauvais_champ: valeur})
        r = verifier_config(bad)
        assert not r["ok"], mauvais_champ
