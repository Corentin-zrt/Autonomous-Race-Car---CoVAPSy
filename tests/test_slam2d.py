import math

import numpy as np

from slam2d import ScanMatchingSLAM, _wrap

# Pièce rectangulaire de 8 m x 6 m avec un pilier, autour de l'origine.
MURS = [
    ((-4, -3), (4, -3)), ((4, -3), (4, 3)), ((4, 3), (-4, 3)), ((-4, 3), (-4, -3)),
    ((1, 0), (2, 0)), ((2, 0), (2, 1)), ((2, 1), (1, 1)), ((1, 1), (1, 0)),
    ((-3, 1.5), (-2, 2.5)),
]
ANGLES = np.radians(np.arange(-135, 135.01, 0.25))  # Hokuyo UTM-30LX : 1081 points


def lancer_rayons(pose):
    """Distances (mm) mesurées depuis `pose` (x, y, theta) par un lidar idéal."""
    x, y, th = pose
    dist = np.full(len(ANGLES), 30_000.0)
    d = np.stack([np.cos(ANGLES + th), np.sin(ANGLES + th)], 1)
    for (ax, ay), (bx, by) in MURS:
        e = np.array([bx - ax, by - ay])
        w = np.array([ax - x, ay - y])
        den = d[:, 0] * e[1] - d[:, 1] * e[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[0] * e[1] - w[1] * e[0]) / den
            u = (w[0] * d[:, 1] - w[1] * d[:, 0]) / den
        ok = (np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
        dist[ok] = np.minimum(dist[ok], t[ok] * 1000.0)
    return dist


def test_wrap():
    assert math.isclose(_wrap(3 * math.pi), math.pi) or math.isclose(_wrap(3 * math.pi), -math.pi)
    assert math.isclose(_wrap(0.5), 0.5)


def test_suit_un_deplacement_simule():
    slam = ScanMatchingSLAM(resolution=0.05, map_size=12.0)
    depart = slam.pose.copy()  # (0, 0, pi/2) : le lidar regarde vers +y
    vraies = []
    for i in range(30):
        vraie = depart + np.array([-0.02 * i, 0.03 * i, math.radians(0.5) * i])
        vraies.append(vraie)
        estimee = slam.process(ANGLES, lancer_rayons(vraie))

    erreur_xy = np.hypot(*(estimee[:2] - vraies[-1][:2]))
    erreur_cap = abs(_wrap(estimee[2] - vraies[-1][2]))
    # environ 1,1 m parcouru : quelques cm de dérive tolérés (grille de 5 cm)
    assert erreur_xy < 0.10, erreur_xy
    assert erreur_cap < math.radians(1.5), math.degrees(erreur_cap)


def test_carte_contient_les_murs():
    slam = ScanMatchingSLAM(resolution=0.05, map_size=12.0)
    slam.process(ANGLES, lancer_rayons(slam.pose))
    g = slam.maps[0]
    P = g.probability()
    # Un point sur le mur du haut (y = 3) est occupé, le centre de la pièce est libre.
    def valeur(x, y):
        ix = int((x - g.origin) / g.res)
        iy = int((y - g.origin) / g.res)
        return P[iy, ix]
    assert valeur(0.0, 3.0 + 0.02) > 0.6
    assert valeur(0.0, 1.5) < 0.5  # plus libre qu'une cellule inconnue
