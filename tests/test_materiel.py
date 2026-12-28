"""Bloc 7 : interfaces matériel, adaptateurs, CSV, watchdog, Hokuyo."""

import math

import numpy as np

from covapsy.capteurs.hokuyo import HokuyoSCIP
from covapsy.materiel.base import Commande
from covapsy.materiel.faux import FauxMateriel
from covapsy.materiel.reel import MaterielReel
from covapsy.materiel.webots import MaterielWebots
from covapsy.pilotage.securite import ChienDeGarde
from covapsy.pilotage.trajectoire_csv import charger_trajectoire_csv


class FakeDriver:
    def __init__(self):
        self.speed = 0.0
        self.steer = 0.0
        self.t = 1.5
    def getBasicTimeStep(self): return 32
    def getTime(self): return self.t
    def setCruisingSpeed(self, v): self.speed = v
    def setSteeringAngle(self, a): self.steer = a
    def getCurrentSpeed(self): return self.speed
    def getSteeringAngle(self): return self.steer


class FakeLidar:
    def getRangeImage(self): return [2.0, 3.0, 4.0]


def test_faux_materiel_et_commande():
    m = FauxMateriel()
    m.envoyer(Commande(1.5, 12.0))
    assert m.lire_vitesse() == 1.5
    assert m.lire_braquage() == 12.0
    assert m.commandes[-1][1:] == (1.5, 12.0)
    m.fermer()
    assert m.ferme and m.lire_vitesse() == 0.0


def test_adaptateur_webots_conventions():
    d, l = FakeDriver(), FakeLidar()
    m = MaterielWebots(d, l)
    assert m.pas_s() == 0.032
    assert list(m.lire_scan()) == [2.0, 3.0, 4.0]
    m.envoyer(Commande(2.0, 10.0))
    assert math.isclose(d.speed, 7.2)
    assert math.isclose(d.steer, -math.radians(10.0))
    assert math.isclose(m.lire_braquage(), 10.0)
    assert math.isclose(m.lire_vitesse(), 2.0)


def test_materiel_reel_callbacks():
    etat = {"v": 0.0, "braq": 0.0, "t": 0.0, "ferme": False}
    m = MaterielReel(
        lidar=FakeLidar(),
        lire_vitesse=lambda: etat["v"],
        lire_braquage=lambda: etat["braq"],
        commander=lambda v, b: etat.update(v=v, braq=b),
        horloge=lambda: etat["t"],
        fermer=lambda: etat.update(ferme=True),
    )
    # Le lidar réel paie read_scan -> (t, angles, dist_mm)
    class LidarReel:
        def read_scan(self):
            return 0, np.zeros(3), np.array([1000, 2000, 3000])
    m.lidar = LidarReel()
    assert np.allclose(m.lire_scan(), [1.0, 2.0, 3.0])
    m.envoyer(Commande(0.8, -5.0))
    assert etat["v"] == 0.8 and etat["braq"] == -5.0
    m.fermer()
    assert etat["ferme"] and etat["v"] == 0.0


def test_charger_trajectoire_csv(tmp_path):
    f = tmp_path / "traj.csv"
    f.write_text(
        "# temps_tour_s=10.0 lambda=0.01\n"
        "s_m,x_m,y_m,cap_rad,courbure_1pm,braquage_deg,v_mps,a_long_mps2,a_lat_mps2,t_s\n"
        "0.0,0.0,0.0,0.1,0.2,3.0,1.0,0.1,0.2,0.0\n"
        "0.1,0.1,0.02,0.1,0.2,3.0,1.0,0.1,0.2,0.1\n",
        encoding="utf-8")
    d = charger_trajectoire_csv(str(f))
    assert len(d["xy"] if "xy" in d else d["x_m"]) == 2
    assert np.allclose(d["x_m"], [0.0, 0.1])
    assert d["meta"]["temps_tour_s"] == "10.0"


def test_chien_de_garde():
    horloge = [0.0]
    arrets = []
    w = ChienDeGarde(1.0, lambda: arrets.append(1), horloge=lambda: horloge[0])
    assert w.verifier()
    horloge[0] = 0.5
    w.alimenter()
    horloge[0] = 1.4
    assert w.verifier()
    horloge[0] = 1.6
    assert not w.verifier()
    assert arrets == [1]
    assert not w.verifier()          # déclenchement unique


def test_hokuyo_decode_scip():
    # deux valeurs sur 3 octets : 0x30 = 0, 0x30 0x30 0x31 = 1
    raw = bytes([0x30, 0x30, 0x31])
    assert HokuyoSCIP._decode(raw, 3).tolist() == [1]
