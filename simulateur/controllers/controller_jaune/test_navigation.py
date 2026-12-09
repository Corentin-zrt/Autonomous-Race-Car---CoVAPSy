"""Regressions geometriques hors Webots : python -m unittest discover ..."""
import ast
import math
from pathlib import Path
import runpy
import types
import unittest
from unittest.mock import patch

import numpy as np


def charger_algorithmes():
    # Charger les fonctions sans lancer Driver ni la boucle de simulation.
    path = Path(__file__).with_name('controller_jaune.py')
    arbre = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    corps = []
    for node in arbre.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == 'driver' for t in node.targets):
            break
        if isinstance(node, ast.ImportFrom) and node.module in ('vehicle', 'controller'):
            continue
        corps.append(node)
    espace = {}
    exec(compile(ast.Module(body=corps, type_ignores=[]), str(path), 'exec'), espace)
    return espace


N = charger_algorithmes()


class NavigationTests(unittest.TestCase):
    def test_auto_reflexions_scan_reel_et_obstacles_exterieurs(self):
        # Impacts releves dans diagnostic_blocage.npz au demarrage Webots.
        coque = np.array([[.04394, -.07277], [.04328, -.07644],
                          [.06607, -.07121], [.05687, .06674], [.02983, .06532]])
        murs = np.array([[.36, 0], [-.13, 0], [.04, .12], [.33, .095]])
        points = np.vstack((coque, murs))
        masque = N['retours_carrosserie'](points)
        np.testing.assert_array_equal(masque, [True]*5 + [False]*4)
        self.assertEqual(N['distance_libre_arc'](points[~masque], 0), 0)
        self.assertEqual(N['distance_libre_arc'](coque[~N['retours_carrosserie'](coque)], 0),
                         N['HORIZON_TRAJECTOIRE_M'])

    def test_auto_reflexions_ne_vident_pas_la_carte(self):
        slam = N['SlamGrille']()
        point = np.array([[.04, -.07]])
        slam.integrer_scan(point, [False], [False])
        self.assertTrue(np.all(slam.grille == 0))
        slam.integrer_scan(np.array([[1., 0.]]), [True], [True])
        self.assertTrue(np.any(slam.grille > 0))
        self.assertTrue(np.any(slam.grille < 0))

    def test_odometrie_rejette_non_fini_sans_contaminer_pose(self):
        slam = N['SlamGrille']()
        slam.predire(.5, 0.0, .1)
        pose = (slam.x, slam.y, slam.cap)
        for vitesse, angle, dt in ((float('nan'), 0, .032),
                                    (float('inf'), 0, .032),
                                    (.5, float('nan'), .032),
                                    (.5, 0, float('nan'))):
            self.assertFalse(slam.predire(vitesse, angle, dt))
            self.assertEqual((slam.x, slam.y, slam.cap), pose)
        self.assertTrue(slam.predire(.5, 0, .1))
        self.assertAlmostEqual(slam.x, .1)

    def test_indices_invalides_sont_hors_carte(self):
        x = np.array([0, .1, float('nan'), float('inf'), 1e300, 0])
        y = np.array([0, -.1, 0, 0, 0, float('-inf')])
        with np.errstate(all='raise'):
            lignes, colonnes = N['indice_grille'](x, y)
        np.testing.assert_array_equal(lignes[:2], [200, 202])
        np.testing.assert_array_equal(colonnes[:2], [200, 202])
        self.assertTrue(np.all(lignes[2:] == -1))
        self.assertTrue(np.all(colonnes[2:] == -1))

    def test_pose_invalide_ne_modifie_pas_carte(self):
        slam = N['SlamGrille']()
        slam.x = float('nan')
        self.assertFalse(slam.integrer_scan(np.array([[1.0, 0]]), [True]))
        self.assertEqual(slam.nombre_mises_a_jour, 0)
        self.assertTrue(np.all(slam.grille == 0))

    def test_contact_carrosserie_immediat(self):
        for point in ([0.33, 0.09], [-0.09, -0.09]):
            self.assertEqual(N['distance_libre_arc'](np.array([point]), 0), 0)

    def test_distance_mur_depuis_pare_chocs(self):
        d = N['distance_libre_arc'](np.array([[1.0, 0.0]]), 0)
        self.assertGreater(d, 0.50)
        self.assertLess(d, 0.62)

    def test_coin_avant_exterieur_balaye(self):
        angle = N['ANGLE_DIRECTION_MAX_DEGRE']
        k = math.tan(math.radians(angle)) / N['EMPATTEMENT_M']
        s = 0.30
        theta = k*s
        x, y = math.sin(theta)/k, (1-math.cos(theta))/k
        # Coin avant droit dans un virage a gauche.
        coin = np.array([[x + .339*math.cos(theta) + .0975*math.sin(theta),
                          y + .339*math.sin(theta) - .0975*math.cos(theta)]])
        self.assertLessEqual(N['distance_libre_arc'](coin, angle), s)
        miroir = coin * np.array([1, -1])
        self.assertAlmostEqual(N['distance_libre_arc'](miroir, -angle),
                               N['distance_libre_arc'](coin, angle))

    def test_scan_conserve_obstacle_fin_et_arriere(self):
        scan = [float('inf')]*360
        scan[0], scan[180] = 0.6, 0.8
        angles, distances, valides, _ = N['lire_lidar'](scan)
        self.assertEqual(len(angles), 360)
        self.assertEqual(distances[angles == 0][0], .6)
        self.assertEqual(distances[angles == -180][0], .8)
        self.assertEqual(sum(valides), 2)
        scan[0] = 0.03
        self.assertEqual(N['lire_lidar'](scan)[1][angles == 0][0], .03)

    def test_scan_invalide_non_libre(self):
        for valeur in (float('nan'), -float('inf'), 0.0, -1.0):
            scan = [float('inf')]*360
            scan[5] = valeur
            with self.assertRaises(ValueError):
                N['lire_lidar'](scan)

    def test_enveloppe_freinage(self):
        f = N['limiter_vitesse']
        self.assertEqual(f(1.45, 1.45, .30, .128), (0.0, True))
        vitesse, urgence = f(1.45, .2, .60, .128)
        self.assertFalse(urgence)
        distance = vitesse*(.128+N['DELAI_DIRECTION_S']) + vitesse**2/(2*N['DECELERATION_SECURITE_M_S2'])
        self.assertLessEqual(distance, .60-N['DISTANCE_ARRET_M'])

    def test_espace_libre_choisit_tout_droit(self):
        angle, distance = N['choisir_arc_exploration'](np.empty((0, 2)), 0, 0)
        self.assertAlmostEqual(angle, 0)
        self.assertAlmostEqual(distance, N['HORIZON_TRAJECTOIRE_M'])

    def test_boucle_commande_avance_ou_freine(self):
        for mesure, mode_vitesse, doit_freiner in (
                (float('inf'), 'valide', False), (.15, 'valide', True),
                (float('nan'), 'valide', True), (float('inf'), 'nan', True),
                (float('inf'), 'nan_demarrage', False)):
            with self.subTest(mesure=mesure, vitesse=mode_vitesse):
                class Driver:
                    def __init__(self):
                        self.t = 0.0
                        self.vitesse = 0.0
                        self.frein = 0.0
                    def getBasicTimeStep(self): return 32
                    def getTime(self): return self.t
                    def getCurrentSpeed(self):
                        if mode_vitesse == 'nan' or (mode_vitesse == 'nan_demarrage' and self.t < .1):
                            return float('nan')
                        return 0.0
                    def setSteeringAngle(self, angle): pass
                    def setCruisingSpeed(self, vitesse): self.vitesse = vitesse
                    def setBrakeIntensity(self, frein): self.frein = frein
                    def step(self):
                        self.t += .032
                        return 0 if self.t < .4 else -1

                class Lidar:
                    def __init__(self, nom): pass
                    def enable(self, periode): pass
                    def getRangeImage(self): return [mesure]*360

                vehicle, controller = types.ModuleType('vehicle'), types.ModuleType('controller')
                vehicle.Driver, controller.Lidar = Driver, Lidar
                with patch.dict('sys.modules', vehicle=vehicle, controller=controller), patch('builtins.print'), patch('numpy.savez_compressed'):
                    resultat = runpy.run_path(str(Path(__file__).with_name('controller_jaune.py')))
                driver = resultat['driver']
                self.assertTrue(resultat['slam'].pose_valide())
                self.assertTrue(math.isfinite(resultat['distance_parcourue_m']))
                self.assertTrue(np.all(np.isfinite(resultat['slam'].grille)))
                if mode_vitesse == 'nan':
                    self.assertEqual(resultat['slam'].nombre_mises_a_jour, 0)
                if mode_vitesse == 'nan_demarrage':
                    self.assertGreater(resultat['slam'].nombre_mises_a_jour, 0)
                if doit_freiner:
                    self.assertEqual(driver.vitesse, 0)
                    self.assertEqual(driver.frein, 1)
                else:
                    self.assertGreater(driver.vitesse, 0)
                    self.assertEqual(driver.frein, 0)


if __name__ == '__main__':
    unittest.main()
