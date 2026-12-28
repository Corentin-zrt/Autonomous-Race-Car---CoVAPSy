#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Point d'entrée CLI : le code vit dans covapsy.planification.trajectoire."""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

from covapsy.planification.trajectoire import *  # noqa: F401,F403,E402
from covapsy.planification.trajectoire import main  # noqa: E402

if __name__ == "__main__":
    main()
