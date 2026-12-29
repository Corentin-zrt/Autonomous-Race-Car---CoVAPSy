# -*- coding: utf-8 -*-
"""Configuration unique du projet (fichier YAML simple, sans dépendance).

Le chargement est volontairement sans PyYAML : les contrôleurs Webots
n'embarquent que numpy. Le sous-ensemble YAML lu ici couvre les sections
imbriquées et les scalaires (nombres, booléens, chaînes).
"""

import os
from dataclasses import dataclass, asdict

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DEFAUT = os.path.join(RACINE, "config", "tt02.yaml")


def _scalaire(v):
    v = v.strip()
    if not v:
        return ""
    if v.lower() in ("true", "oui", "yes"):
        return True
    if v.lower() in ("false", "non", "no"):
        return False
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v.strip('"').strip("'")


def lire_yaml_simple(texte):
    """Lit un YAML simple en dictionnaires imbriqués."""
    racine = {}
    pile = [(-1, racine)]
    for brute in texte.splitlines():
        ligne = brute.split("#", 1)[0].rstrip()
        if not ligne.strip():
            continue
        indent = len(ligne) - len(ligne.lstrip())
        if ":" not in ligne:
            continue
        cle, valeur = ligne.strip().split(":", 1)
        while len(pile) > 1 and indent <= pile[-1][0]:
            pile.pop()
        parent = pile[-1][1]
        if valeur.strip():
            parent[cle.strip()] = _scalaire(valeur)
        else:
            enfant = {}
            parent[cle.strip()] = enfant
            pile.append((indent, enfant))
    return racine


def charger_config(chemin=None):
    """Charge la configuration (COVAPSY_CONFIG, ou config/tt02.yaml)."""
    chemin = chemin or os.environ.get("COVAPSY_CONFIG") or CONFIG_DEFAUT
    with open(chemin, encoding="utf-8") as f:
        return lire_yaml_simple(f.read())


def _voiture_defaut():
    return dict(charger_config().get("voiture", {}))


_D = _voiture_defaut()


@dataclass
class Voiture:
    """Paramètres physiques et limites de la TT-02 (source : config/tt02.yaml)."""
    empattement: float = _D.get("empattement", 0.257)
    largeur: float = _D.get("largeur", 0.20)
    braquage_max_deg: float = _D.get("braquage_max_deg", 18.0)
    v_max: float = _D.get("v_max", 5.0)
    a_lat_max: float = _D.get("a_lat_max", 5.0)
    a_acc_max: float = _D.get("a_acc_max", 2.4)
    a_frein_max: float = _D.get("a_frein_max", 2.4)
    marge: float = _D.get("marge", 0.18)
    v_braquage_sature: float = _D.get("v_braquage_sature", 1.2)
    vitesse_braquage_rad_s: float = _D.get("vitesse_braquage_rad_s", 4.0)
    porte_a_faux_avant: float = _D.get("porte_a_faux_avant", 0.36)
    porte_a_faux_arriere: float = _D.get("porte_a_faux_arriere", 0.10)

    @property
    def courbure_max(self):
        import math
        return math.tan(math.radians(self.braquage_max_deg)) / self.empattement


def charger_voiture(**surcharges):
    """Voiture TT-02 avec les valeurs de config/tt02.yaml, surcharges possibles."""
    params = _voiture_defaut()
    params.update(surcharges)
    champs = set(Voiture.__dataclass_fields__)
    return Voiture(**{k: v for k, v in params.items() if k in champs})


def exporter_voiture(voiture):
    """Dictionnaire sérialisable d'une Voiture (en-tête CSV, logs)."""
    return asdict(voiture)


def verifier_config(voiture=None):
    """Contrôle de cohérence des paramètres TT-02 (calibration)."""
    v = voiture or charger_voiture()
    problemes = []
    if not (v.empattement > 0.05):
        problemes.append("empattement invalide")
    if not (v.largeur > 0.02):
        problemes.append("largeur invalide")
    if not (0.0 < v.braquage_max_deg <= 35.0):
        problemes.append("braquage_max_deg invalide")
    if not (v.v_max > 0.0):
        problemes.append("v_max invalide")
    for nom in ("a_lat_max", "a_acc_max", "a_frein_max"):
        if not (getattr(v, nom) > 0.0):
            problemes.append(f"{nom} invalide")
    if not (0.0 <= v.marge < 1.0):
        problemes.append("marge invalide")
    if v.marge >= v.largeur:
        problemes.append("marge >= largeur")
    if not (getattr(v, "vitesse_braquage_rad_s", 0.0) >= 0.0):
        problemes.append("vitesse_braquage_rad_s invalide")
    if not (v.porte_a_faux_avant > 0.0 and v.porte_a_faux_arriere >= 0.0):
        problemes.append("porte-a-faux invalide")
    return dict(ok=not problemes, problemes=problemes, voiture=asdict(v))
