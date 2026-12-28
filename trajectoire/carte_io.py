# -*- coding: utf-8 -*-
"""Point d'entrée historique : le code vit dans covapsy.cartographie.carte_io."""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

from covapsy.cartographie.carte_io import *  # noqa: F401,F403,E402
