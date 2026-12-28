"""Bloc 5 : localisation sur carte fixe, rejet de scans, rejeu CSV."""

import math
import os

import numpy as np

from covapsy.capteurs.scan import points_depuis_polaire
from covapsy.cartographie.localisation import Localisateur
from covapsy.cartographie.slam2d import GridMap, ScanMatchingSLAM, rejouer_scans_csv

ANGLES = np.radians(np.arange(-135.0, 135.01, 0.25))
MURS = [
    ((-4, -3), (4, -3)), ((4, -3), (4, 3)), ((4, 3), (-4, 3)), ((-4, 3), (-4, -3)),
    ((1, 0), (2, 0)), ((2, 0), (2, 1)), ((2, 1), (1, 1)), ((1, 1), (1, 0)),
    ((-3, 1.5), (-2, 2.5)),
]


def lancer_rayons(pose, angles=ANGLES):
    x, y, th = pose
    dist = np.full(len(angles), 30_000.0)
    d = np.stack([np.cos(angles + th), np.sin(angles + th)], 1)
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


def carte_rectangulaire(res=0.05, taille=12.0):
    g = GridMap(res, taille)
    n = g.n
    x = g.origin + (np.arange(n) + 0.5) * res
    y = g.origin + (np.arange(n) + 0.5) * res
    X, Y = np.meshgrid(x, y)
    dedans = (np.abs(X) <= 4.0) & (np.abs(Y) <= 3.0)
    bord = ((np.abs(X) <= 4.15) & (np.abs(Y) <= 3.15)
            & ~((np.abs(X) <= 3.85) & (np.abs(Y) <= 2.85)))
    g.L[dedans] = -1.0
    g.L[bord] = 2.0
    return g


def test_points_depuis_polaire_filtre_et_carrosserie():
    angles = np.radians(np.array([0.0, 90.0, 180.0, 270.0]))
    ranges = np.array([1.0, 0.05, np.nan, 20.0])
    pts = points_depuis_polaire(angles, ranges, 0.12, 11.5)
    assert pts.shape == (1, 2)
    assert np.allclose(pts[0], [1.0, 0.0], atol=1e-6)
    # un point dans la zone carrosserie est retiré
    pts2 = points_depuis_polaire(np.array([0.0]), np.array([0.15]),
                                 0.12, 11.5, carrosserie=True)
    assert len(pts2) == 0


def test_localisateur_recalage_et_rejet():
    g = carte_rectangulaire()
    loc = Localisateur([g])
    vraie = np.array([0.2, -0.1, 0.3])
    pts = points_depuis_polaire(ANGLES,
                                lancer_rayons(vraie) / 1000.0)
    guess = vraie + np.array([0.10, -0.08, math.radians(6.0)])
    pose, infos = loc.recaler(pts, guess, prior=guess)
    assert infos["accepte"], infos
    assert np.hypot(*(pose[:2] - vraie[:2])) < 0.15
    assert abs(math.atan2(math.sin(pose[2] - vraie[2]),
                          math.cos(pose[2] - vraie[2]))) < math.radians(6)
    assert infos["score"] > 0.5 and infos["inliers"] > 0.5

    # scan incohérent (bruit aléatoire) : refusé, pose inchangée
    rng = np.random.default_rng(3)
    mauvais = np.column_stack([rng.uniform(-3, 3, 200),
                               rng.uniform(-3, 3, 200)])
    pose2, infos2 = loc.recaler(mauvais, guess, prior=guess,
                                exiger_score=True, score_min=0.3)
    assert not infos2["accepte"]
    assert np.allclose(pose2, guess)


def test_relocalisation_multidepart():
    g = carte_rectangulaire()
    loc = Localisateur([g])
    vraie = np.array([0.2, -0.1, 0.3])
    pts = points_depuis_polaire(ANGLES,
                                lancer_rayons(vraie) / 1000.0)
    centre = vraie + np.array([0.25, 0.2, math.radians(12.0)])
    pose, infos = loc.relocaliser(pts, centre, dxy=0.4, dth_deg=15.0)
    assert infos["accepte"], infos
    assert np.hypot(*(pose[:2] - vraie[:2])) < 0.1


def test_slam_rejette_un_scan_aberrant():
    slam = ScanMatchingSLAM(resolution=0.05, map_size=12.0, score_min=0.15)
    depart = slam.pose.copy()
    for i in range(25):
        vraie = depart + np.array([-0.02 * i, 0.03 * i, math.radians(0.5) * i])
        slam.process(ANGLES, lancer_rayons(vraie))
    assert slam.scans_rejetes == 0
    pose_avant = slam.pose.copy()
    rng = np.random.default_rng(4)
    mauvais = rng.uniform(200.0, 3000.0, len(ANGLES))
    slam.process(ANGLES, mauvais)
    assert slam.scans_rejetes >= 1
    assert np.hypot(*(slam.pose[:2] - pose_avant[:2])) < 0.05
    # un scan valide suivant reste accepté et la carte se met à jour
    vraie = depart + np.array([-0.02 * 25, 0.03 * 25, math.radians(0.5) * 25])
    avant = slam.scans_rejetes
    slam.process(ANGLES, lancer_rayons(vraie))
    assert slam.scans_rejetes == avant
    assert slam.dernier_infos["accepte"]


def test_rejouer_scans_csv_sans_interface(tmp_path):
    depart = np.array([0.0, 0.0, math.pi / 2])
    lignes = []
    for i in range(10):
        vraie = depart + np.array([-0.02 * i, 0.03 * i, math.radians(0.5) * i])
        dist = lancer_rayons(vraie)
        lignes.append(f"{i * 100}," + ",".join(str(int(round(v))) for v in dist))
    f = tmp_path / "scans.csv"
    f.write_text("\n".join(lignes), encoding="utf-8")
    slam, poses, rejets = rejouer_scans_csv(str(f), resolution=0.05, map_size=12.0)
    assert len(poses) == len(lignes)
    assert np.all(np.isfinite(poses))
    assert slam.n_scans == len(lignes)
    assert rejets == 0
