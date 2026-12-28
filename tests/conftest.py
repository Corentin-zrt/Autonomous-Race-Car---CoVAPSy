"""Configuration pytest : rend importables les modules des dossiers du projet.

Les scripts de lidar/ et trajectoire/ s'importent entre eux par leur nom
(ex. `from carte_io import charger_carte`), comme quand on les lance
directement : on ajoute donc ces dossiers au chemin de recherche.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre pendant les tests

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for dossier in (".", "lidar", "trajectoire"):
    chemin = os.path.join(RACINE, dossier)
    if chemin not in sys.path:
        sys.path.insert(0, chemin)
