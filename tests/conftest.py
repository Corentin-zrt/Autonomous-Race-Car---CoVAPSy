"""Configuration pytest : rend importables le paquet covapsy et les wrappers
des dossiers lidar/ et trajectoire/ (points d'entrée historiques)."""

import os
import sys

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre pendant les tests

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for dossier in (".", "lidar", "trajectoire"):
    chemin = os.path.join(RACINE, dossier)
    if chemin not in sys.path:
        sys.path.insert(0, chemin)
