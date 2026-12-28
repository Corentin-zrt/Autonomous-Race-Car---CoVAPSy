# -*- coding: utf-8 -*-
"""Point d'entrée historique : le code vit dans covapsy.cartographie.slam2d."""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

from covapsy.cartographie.slam2d import *  # noqa: F401,F403,E402
from covapsy.cartographie.slam2d import _replay, _wrap  # noqa: F401,E402

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Rejoue un CSV de scans dans le SLAM")
    ap.add_argument("csv")
    ap.add_argument("--resolution", type=float, default=0.05)
    ap.add_argument("--map-size", type=float, default=40.0)
    a = ap.parse_args()
    _replay(a.csv, a.resolution, a.map_size)
