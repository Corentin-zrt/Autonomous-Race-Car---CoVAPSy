"""Recherche du plus court chemin sur une grille binaire.

Les coordonnées sont des couples ``(ligne, colonne)``. Les cases à 0 sont
libres et celles à 1 sont des obstacles.
"""

from heapq import heappop, heappush
from itertools import count
from math import sqrt
from typing import List, Optional, Sequence, Tuple

Position = Tuple[int, int]

def find_path(
	grid: Sequence[Sequence[int]],
	start: Position
) -> Optional[List[Position]]:
	
	return None
