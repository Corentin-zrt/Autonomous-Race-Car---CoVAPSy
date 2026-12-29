"""Bloc F : boucle matériel réel avec faux matériel, watchdog et arrêt d'urgence."""

import math
import os
import time

import numpy as np

from covapsy.config import Voiture
from covapsy.materiel.boucle_reelle import BoucleReelle
from covapsy.materiel.faux import FauxMateriel
from covapsy.pilotage.pilote_circuit import PiloteCircuit


def _pilote_avec_trajectoire(tmp_path):
    p = PiloteCircuit(str(tmp_path), reutiliser=False)
    n = 80
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    xy = np.column_stack([2.0 * np.cos(a), 2.0 * np.sin(a)])
    ds = np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T)
    s = np.r_[0.0, np.cumsum(ds)[:-1]]
    p._installer_traj(dict(
        x_m=xy[:, 0], y_m=xy[:, 1], s_m=s,
        cap_rad=np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0])),
        courbure_1pm=np.full(n, 0.5), v_mps=np.full(n, 1.0),
        a_long_mps2=np.zeros(n), a_lat_mps2=np.full(n, 0.5)))
    # Carte connue synthétique : anneau de murs à 2 m autour de l'origine,
    # cohérent avec le scan du FauxMateriel.
    a360 = -np.arange(360) * 2.0 * math.pi / 360
    pts = np.column_stack([2.0 * np.cos(a360), 2.0 * np.sin(a360)])
    p.slam._update_map(p.pose, pts)
    p.slam.localisateur.invalider()
    p.slam.last_update_pose = p.pose.copy()
    p.machine.forcer("COURSE")
    return p


def test_boucle_nominale_faux_materiel(tmp_path):
    m = FauxMateriel(pas_s=0.05)
    p = _pilote_avec_trajectoire(tmp_path)
    b = BoucleReelle(m, p, periode_s=0.05, duree_max_s=0.5)
    res = b.executer()
    assert res["raison"] == "fin_duree"
    assert res["etapes"] > 5
    assert len(res["journal"]) == res["etapes"]
    assert m.ferme
    assert m.commandes[-1][1:] == (0.0, 0.0)
    assert all(math.isfinite(e["v_cmd"]) and math.isfinite(e["braquage"])
               for e in res["journal"])


def test_arret_urgence_externe(tmp_path):
    m = FauxMateriel(pas_s=0.05)
    p = _pilote_avec_trajectoire(tmp_path)
    appels = {"n": 0}
    def arret():
        appels["n"] += 1
        return appels["n"] >= 2
    b = BoucleReelle(m, p, periode_s=0.05, arret_urgence=arret)
    res = b.executer(duree_s=5.0)
    assert res["raison"] == "arret_urgence"
    assert res["etapes"] <= 2
    assert m.commandes[-1][1:] == (0.0, 0.0)
    assert m.ferme


def test_perte_heartbeat_watchdog(tmp_path):
    class WatchdogPerdu:
        def __init__(self): self.n = 0
        def alimenter(self): pass
        def verifier(self):
            self.n += 1
            return self.n < 2
    m = FauxMateriel(pas_s=0.05)
    p = _pilote_avec_trajectoire(tmp_path)
    w = WatchdogPerdu()
    b = BoucleReelle(m, p, watchdog=w, periode_s=0.05)
    res = b.executer(duree_s=5.0)
    assert res["raison"] == "watchdog"
    assert m.commandes[-1][1:] == (0.0, 0.0)
    assert m.ferme


def test_perte_localisation_arrete_la_voiture(tmp_path):
    m = FauxMateriel(pas_s=0.05)
    p = _pilote_avec_trajectoire(tmp_path)
    def perte(_pts):
        p.machine.forcer("SECOURS")
    p.nouveau_scan = perte
    b = BoucleReelle(m, p, periode_s=0.05)
    res = b.executer(duree_s=1.0)
    assert res["raison"] == "localisation_perdue"
    assert m.commandes[-1][1:] == (0.0, 0.0)
    assert m.ferme


def test_odometrie_transmise_au_pilote(tmp_path):
    """La vitesse et le braquage mesurés (degrés) doivent atteindre le pilote."""
    m = FauxMateriel(pas_s=0.05)
    m.lire_vitesse = lambda: 2.0
    m.lire_braquage = lambda: 10.0
    p = _pilote_avec_trajectoire(tmp_path)
    recu = []
    p.odometrie = lambda v, braquage_rad, dt: recu.append((v, braquage_rad, dt))
    BoucleReelle(m, p, periode_s=0.05).executer(duree_s=0.2)
    assert len(recu) >= 3
    v, braquage, dt = recu[-1]
    assert abs(v - 2.0 * p.echelle_v) < 1e-9
    assert abs(braquage - math.radians(10.0)) < 1e-9
    assert abs(dt - 0.05) < 1e-9


def test_watchdog_arrete_pendant_un_lidar_bloque(tmp_path):
    """L'arrêt doit partir PENDANT le blocage, et rien ne doit repartir après."""
    m = FauxMateriel(pas_s=0.02)
    p = _pilote_avec_trajectoire(tmp_path)
    lire, etat = m.lire_scan_complet, dict(n=0, pendant=None)

    def lire_bloque():
        etat["n"] += 1
        if etat["n"] == 3:
            time.sleep(1.0)
            etat["pendant"] = m.commandes[-1][1:]     # commande active avant le retour
            etat["nb"] = len(m.commandes)
        return lire()
    m.lire_scan_complet = lire_bloque
    res = BoucleReelle(m, p, periode_s=0.02).executer(duree_s=5.0)
    assert res["raison"] == "watchdog"
    assert etat["pendant"] == (0.0, 0.0)
    assert all(c[1:] == (0.0, 0.0) for c in m.commandes[etat["nb"]:])
