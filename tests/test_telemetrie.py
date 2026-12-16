"""Télémétrie : protocole, métriques de suivi, enregistrement / replay, envoi ZeroMQ (sans fenêtre)."""
import importlib.util
import math
import os
import sys
import time

import numpy as np
import pytest

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTROLEURS = os.path.join(RACINE, "simulateur", "controllers")
# à la fin du chemin : slam2d et carte_io doivent rester ceux de lidar/ et trajectoire/
sys.path += [CONTROLEURS, os.path.join(CONTROLEURS, "controller_jaune")]

from psc_telemetry import messages as msg  # noqa: E402
from telemetrie import Chrono, SuiviTrajectoire  # noqa: E402

RAYON, N = 3.0, 180


@pytest.fixture
def cercle():
    """Trajectoire circulaire parcourue dans le sens trigonométrique, à 2 m/s."""
    a = 2 * np.pi * np.arange(N) / N
    xy = RAYON * np.stack([np.cos(a), np.sin(a)], 1)
    corde = 2 * RAYON * math.sin(math.pi / N)
    return SuiviTrajectoire(xy, corde * np.arange(N), np.full(N, 2.0))


def test_etat_aller_retour():
    frames = msg.encode_etat(1.5, 3, True, "COURSE", "PURE PURSUIT",
                             {"v": 1.2, "ttc": math.inf, "s": math.nan}, {"marge (m)": 0.4})
    m = msg.decode(frames)
    assert (m.t, m.seq, m.auto, m.phase, m.conduite) == (1.5, 3, True, "COURSE", "PURE PURSUIT")
    assert m["v"] == 1.2 and m.extra == {"marge (m)": 0.4}
    assert math.isnan(m["ttc"]) and math.isnan(m["s"]) and math.isnan(m["cible_x"])


def test_etat_refuse_un_champ_inconnu():
    with pytest.raises(ValueError):
        msg.encode_etat(0, 0, True, "", "", {"vitese": 1.0})


def test_carte_et_trajectoire_aller_retour():
    img = np.arange(12, dtype=np.uint8).reshape(3, 4)
    c = msg.decode(msg.encode_carte(0, 0, 0.05, -1, -2, img))
    assert np.array_equal(c.img, img) and (c.res, c.ox, c.oy) == (0.05, -1, -2)
    pts = np.random.default_rng(0).random((7, 5)).astype(np.float32)
    j = msg.decode(msg.encode_traj(0, 0, pts, 12.0, 6.0))
    assert np.array_equal(j.pts, pts) and (j.longueur, j.temps) == (12.0, 6.0)
    assert len(msg.decode(msg.encode_traj(0, 1, np.zeros((0, 5)))).pts) == 0


def test_message_corrompu_ignore():
    assert msg.decode([b"carte", b'{"h": 3}', b"xx"]) is None


def test_suivi_signe_des_ecarts(cercle):
    # sens trigo : l'intérieur du cercle est à gauche
    s, e_lat, e_cap, v, k = cercle.projeter(RAYON - 0.2, 0.0, math.pi / 2 + 0.1)
    assert e_lat == pytest.approx(0.2, abs=2e-3)
    assert e_cap == pytest.approx(0.1, abs=0.03)
    assert v == pytest.approx(2.0)
    assert k == pytest.approx(1 / RAYON, rel=1e-3)
    assert cercle.projeter(RAYON + 0.3, 0.0, math.pi / 2)[1] == pytest.approx(-0.3, abs=2e-3)
    assert cercle.temps == pytest.approx(cercle.longueur / 2.0)


def test_chrono_compte_les_tours(cercle):
    """Départ au milieu de la trajectoire, vitesse constante : tours égaux, passage par s = 0 géré."""
    chrono, dt, v = Chrono(cercle.longueur), 0.032, 1.7
    t, tours = 0.0, []
    while chrono.tour < 4:
        a = 2.0 + v * t / RAYON
        s = cercle.projeter(RAYON * math.cos(a), RAYON * math.sin(a), a + math.pi / 2)[0]
        avant = chrono.tour
        chrono.maj(t, s)
        if chrono.tour > max(avant, 1):
            tours.append(chrono.dernier)
        t += dt
    assert tours == pytest.approx([2 * math.pi * RAYON / v] * 3, abs=0.01)
    assert chrono.meilleur == min(tours)


def test_enregistrement_et_replay(tmp_path):
    pytest.importorskip("zmq")
    from psc_telemetry import sources
    from psc_telemetry.recorder import Recorder

    r = Recorder(tmp_path)
    r.start()
    img = np.full((4, 5), 200, np.uint8)
    r.add(msg.decode(msg.encode_carte(10.0, 0, 0.05, 0, 0, img)))
    pts = np.ones((6, 5), np.float32)
    r.add(msg.decode(msg.encode_traj(10.0, 0, pts, 5.0, 2.5)))
    for i in range(100):
        t = 10.0 + 0.1 * i
        r.add(msg.decode(msg.encode_scan(t, i, -180, 1, np.full(360, 2.0))))
        r.add(msg.decode(msg.encode_etat(t, i, True, "COURSE", "FOLLOW THE GAP",
                                         {"v": 0.01 * i, "tour": 1 + i // 50}, {"m": i})))
    src = sources.ReplaySource(r.stop())
    assert src.duration == pytest.approx(9.9)
    src.seek(7.05)
    out = src.poll()
    etats = [m for m in out if isinstance(m, msg.Etat)]
    assert isinstance(out[0], msg.Reset)
    assert etats[-1]["v"] == pytest.approx(0.70) and etats[-1].extra == {"m": 70}
    assert etats[-1].phase == "COURSE" and math.isnan(etats[-1]["ttc"])
    assert [np.array_equal(m.img, img) for m in out if isinstance(m, msg.Carte)] == [True]
    assert [np.array_equal(m.pts, pts) for m in out if isinstance(m, msg.Trajectoire)] == [True]


def test_replay_ancien_format(tmp_path):
    """Les runs enregistrés avant l'onglet Conduite (scan + IMU seuls) restent lisibles."""
    pytest.importorskip("zmq")
    from psc_telemetry.sources import ReplaySource
    f = tmp_path / "ancien.npz"
    np.savez(f, scan_t=np.arange(3.0), scan_angles=np.zeros(4), scan_ranges=np.ones((3, 4)),
             imu_t=np.arange(0, 2, 0.1), imu=np.zeros((20, 6)), meta=np.array("{}"))
    src = ReplaySource(f)
    assert src.contient("scan") and src.contient("imu") and not src.contient("etat")
    assert len(src.poll()) == 3         # Reset, 1re mesure IMU, 1er scan


def test_emetteur_renvoie_la_carte_aux_nouveaux_abonnes():
    zmq = pytest.importorskip("zmq")
    from psc_telemetry.emetteur import Emetteur
    s = zmq.Context.instance().socket(zmq.PUB)
    port = s.bind_to_random_port("tcp://127.0.0.1")

    e = Emetteur(port)                  # port déjà pris : aucun blocage, aucune erreur
    e.publier(msg.encode_carte(0, 0, 0.05, 0, 0, np.zeros((2, 2))), retenir=True)
    s.close(0)
    e._prochain_essai = 0.0

    abonne = zmq.Context.instance().socket(zmq.SUB)
    abonne.setsockopt(zmq.SUBSCRIBE, b"")
    recus, fin = set(), time.monotonic() + 5
    i = 0
    while recus != {b"carte", b"etat"} and time.monotonic() < fin:
        e.publier(msg.encode_etat(i, i, False, "", "", {}))
        if i == 0:
            abonne.connect(e.adresse)   # se connecte après l'envoi de la carte
        i += 1
        if abonne.poll(20):
            recus.add(abonne.recv_multipart()[0])
    abonne.close(0)
    e.close()
    assert recus == {b"carte", b"etat"}


def test_environnement_du_dashboard_sans_webots():
    from psc_telemetry.emetteur import env_sans_webots
    w = os.path.join(os.sep, "opt", "webots")
    autre = os.path.join(os.sep, "opt", "webots-outils")
    env = env_sans_webots({"WEBOTS_HOME": w, "LD_LIBRARY_PATH": os.path.join(w, "lib", "controller"),
                           "Path": os.pathsep.join([os.path.join(w, "bin"), autre])})
    assert "LD_LIBRARY_PATH" not in env
    assert env["Path"] == autre


@pytest.mark.skipif(importlib.util.find_spec("PyQt6") is None
                    or importlib.util.find_spec("pyqtgraph") is None, reason="PyQt6 absent")
def test_fenetre_affiche_un_tour(tmp_path, monkeypatch):
    """Ouvre la fenêtre hors écran et lui fait afficher un tour, puis un redémarrage de la simulation."""
    pytest.importorskip("zmq")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from pyqtgraph.Qt import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from psc_telemetry.dashboard import Dashboard
    w = Dashboard("tcp://127.0.0.1:1", runs_dir=str(tmp_path))
    w.timer.stop()
    a = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    traj = np.column_stack([3 * a, 3 * np.cos(a), 3 * np.sin(a), 2 + np.cos(a), np.full(50, 1 / 3)])
    etat = {"v": 1.0, "v_prof": 2.0, "facteur": 0.8, "braq": 1.0, "braq_cons": 20.0, "braq_max": 20.0,
            "x": 3.0, "y": 0.0, "cap": 90.0, "lidar_x": 0.2, "s": 0.0, "e_lat": 0.1, "tour": 1,
            "t_tour": 1.0, "score": 0.1, "score_min": 0.25, "ttc": 0.3, "d_avant": 0.5}
    file = [msg.encode_carte(50, 0, 0.05, -4, -4, np.zeros((9, 9))), msg.encode_traj(50, 0, traj, 18.85, 9),
            msg.encode_scan(50, 100, -180, 1, np.full(360, 2.0)),
            msg.encode_etat(50, 400, True, "COURSE", "PURE PURSUIT", etat, {"libre": 1.0})]
    monkeypatch.setattr(w.source, "poll", lambda: [msg.decode(f) for f in file])
    w.tick()
    app.processEvents()
    assert w.conduite.traj is not None and "libre" in w.conduite.ligne
    assert w.chip_conduite.text() == "CONDUITE : PURE PURSUIT"
    file[:] = [msg.encode_etat(0.03, 0, False, "CARTOGRAPHIE", "ARRET", {"v": 0.0})]
    w.tick()
    assert w.conduite.traj is None and w.conduite.ring.n == 1 and w.t_src == 0.03
    w.close()
