# -*- coding: utf-8 -*-
"""
Test hors Webots du contrôleur jaune complet (cartographie -> calcul -> course)
dans un mini-simulateur 2D : faux modules `vehicle` / `controller`, lidar
360° simulé par lancer de rayons sur une carte de circuit, voiture modèle
bicyclette (vitesse et braquage du 1er ordre).

    python test_pilote_2d.py circuit.yaml [--duree 90] [--telemetrie]

--telemetrie ouvre l'interface (../psc_telemetry) et tourne en temps réel :
utile pour l'essayer ou la modifier sans Webots.

circuit.yaml : carte au format PSC/trajectoire (ex. generer_circuit.py).
Le départ est placé sur la ligne droite du bas, sens trigonométrique.
"""

import argparse
import json
import math
import os
import runpy
import sys
import time
import types

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(os.path.join(ICI, "..", "..", ".."))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)
PILOTES = []


def charger_carte(chemin):
    import matplotlib.image as mpimg
    base = os.path.splitext(chemin)[0]
    meta = {}
    for l in open(base + ".yaml"):
        if ":" in l:
            k, v = (s.strip() for s in l.split(":", 1))
            meta[k] = v
    img = mpimg.imread(os.path.join(os.path.dirname(base + ".yaml"), meta["image"]))
    if img.ndim == 3:
        img = img[..., 0]
    P = 1.0 - np.flipud(img).astype(float)
    o = [float(t) for t in meta["origin"].strip("[]").split(",")]
    return P, float(meta["resolution"]), (o[0], o[1])


class Monde:
    def __init__(self, carte, x0, y0, th0, dt=0.032, bruit=0.005, graine=0,
                 obstacles=()):
        P, self.res, self.o = charger_carte(carte)
        self.mur = P > 0.65
        # autres voitures (arrêtées) : rectangles 0.45 x 0.20 m, (x, y, cap_deg)
        for (ox, oy, oc) in obstacles:
            c, s = math.cos(math.radians(oc)), math.sin(math.radians(oc))
            u, v = np.meshgrid(np.arange(-0.1, 0.36, 0.01), np.arange(-0.1, 0.101, 0.01))
            X = ox + c * u - s * v
            Y = oy + s * u + c * v
            jx = ((X - self.o[0]) / self.res).astype(int)
            jy = ((Y - self.o[1]) / self.res).astype(int)
            self.mur[jy, jx] = True
            P[jy, jx] = 1.0
        self.libre = P < 0.35
        self.x, self.y, self.th = x0, y0, th0
        self.x0, self.y0, self.th0 = x0, y0, th0
        self.phases = []
        # erreurs d'odométrie simulées (glissement, étalonnage)
        self.err_vitesse = 1.02
        self.err_braquage = 0.96
        self.v = 0.0
        self.delta = 0.0          # convention Webots : > 0 = droite
        self.v_cons = 0.0
        self.delta_cons = 0.0
        self.t = 0.0
        self.dt = dt
        self.L = 0.257
        self.rng = np.random.default_rng(graine)
        self.bruit = bruit
        self.historique = []
        self.collisions = 0
        self.a_lat_max = 0.0
        self.angles = -np.arange(360) * 2 * np.pi / 360    # convention CoVAPSy
        self._scan = None
        # lidar "tournant" comme dans Webots : tete a 12 tr/s, camera de 90 deg,
        # un secteur rendu par pas -> image en mosaique (voir lidar_tournant.py)
        self.tournant = False
        self.tete_deg = 0.0

    def etape(self):
        dv = self.v_cons - self.v
        a = np.clip(dv / self.dt, -5.0, 3.0)
        self.v += a * self.dt
        dd = self.delta_cons - self.delta
        self.delta += np.clip(dd, -4.0 * self.dt, 4.0 * self.dt)
        k = math.tan(-self.delta) / self.L
        self.th += self.v * k * self.dt
        self.x += self.v * math.cos(self.th) * self.dt
        self.y += self.v * math.sin(self.th) * self.dt
        self.t += self.dt
        self.a_lat_max = max(self.a_lat_max, abs(self.v * self.v * k))
        # collision : coins de la voiture (essieu arrière -0.1..+0.36, +/-0.1)
        c, s = math.cos(self.th), math.sin(self.th)
        for px, py in ((-0.1, -0.1), (-0.1, 0.1), (0.36, -0.1), (0.36, 0.1), (0.13, 0.1), (0.13, -0.1)):
            X = self.x + c * px - s * py
            Y = self.y + s * px + c * py
            jx = int((X - self.o[0]) / self.res)
            jy = int((Y - self.o[1]) / self.res)
            if not (0 <= jx < self.libre.shape[1] and 0 <= jy < self.libre.shape[0]) \
                    or not self.libre[jy, jx]:
                self.collisions += 1
                break
        err = np.nan
        if PILOTES:
            p = PILOTES[0]
            ax_, ay_, ath = p.arriere()
            c0, s0 = math.cos(self.th0), math.sin(self.th0)
            lx, ly = self.x0 + 0.2 * c0, self.y0 + 0.2 * s0
            wx, wy = lx + c0 * ax_ - s0 * ay_, ly + s0 * ax_ + c0 * ay_
            err = math.hypot(wx - self.x, wy - self.y)
            self.err_cap = math.degrees((ath + self.th0 - self.th + math.pi) % (2 * math.pi) - math.pi)
            self.phases.append(p.phase)
        self.historique.append((self.t, self.x, self.y, self.v, err,
                                getattr(self, "err_cap", np.nan)))
        if self.tournant:
            if self._scan is None:
                self._scan = self._lancer_rayons()
            self.tete_deg = (self.tete_deg + 360 * 12 * self.dt) % 360
            ecart = (np.arange(360) - self.tete_deg + 180) % 360 - 180
            cols = np.nonzero(np.abs(ecart) <= 45)[0]
            self._scan[cols] = self._lancer_rayons(cols)
        elif int(round(self.t / self.dt)) % 4 == 0:
            self._scan = self._lancer_rayons()

    def _lancer_rayons(self, cols=None):
        lx = self.x + 0.2 * math.cos(self.th)
        ly = self.y + 0.2 * math.sin(self.th)
        r = np.arange(0.1, 12.0, 0.01)
        a = self.th + (self.angles if cols is None else self.angles[cols])
        X = lx + np.cos(a)[:, None] * r[None, :]
        Y = ly + np.sin(a)[:, None] * r[None, :]
        jx = np.clip(((X - self.o[0]) / self.res).astype(int), 0, self.mur.shape[1] - 1)
        jy = np.clip(((Y - self.o[1]) / self.res).astype(int), 0, self.mur.shape[0] - 1)
        touche = self.mur[jy, jx]
        i = np.argmax(touche, axis=1)
        d = np.where(touche.any(axis=1), r[i], np.inf)
        d = np.round(d + self.rng.normal(0, self.bruit, d.shape), 2)
        # carrosserie : quelques auto-réflexions à 5-8 cm comme dans Webots
        return d

    def scan(self):
        if self._scan is None:
            self._scan = self._lancer_rayons()
        return list(self._scan)


def installer_faux_webots(monde, duree, touches, temps_reel=False):
    debut_mur = time.perf_counter()

    class Keyboard:
        def enable(self, *_): pass

        def getKey(self):
            return touches.pop(0) if touches and monde.t > 0.1 else -1

    class Point:
        def __init__(self, x, y): self.x, self.y, self.z = x, y, 0.0

    class Lidar:
        def __init__(self, *_): pass
        def enable(self, *_): pass
        def enablePointCloud(self): pass
        def getHorizontalResolution(self): return 360
        def getRangeImage(self): return monde.scan()

        def getPointCloud(self):
            d = np.array(monde.scan())
            return [Point(r * math.cos(a), r * math.sin(a)) for r, a in zip(d, monde.angles)]
        def getMinFrequency(self): return 12.0
        def getMaxFrequency(self): return 12.0
        def setFrequency(self, f): pass

    class Driver:
        def getBasicTimeStep(self): return monde.dt * 1000
        def getKeyboard(self): return Keyboard()
        def setSteeringAngle(self, a): monde.delta_cons = a
        def setCruisingSpeed(self, kmh): monde.v_cons = kmh / 3.6
        def getCurrentSpeed(self): return monde.v * 3.6 * monde.err_vitesse
        def getSteeringAngle(self): return monde.delta * monde.err_braquage
        def getTime(self): return monde.t

        def step(self):
            if monde.t >= duree:
                return -1
            monde.etape()
            if temps_reel:
                time.sleep(max(0.0, debut_mur + monde.t - time.perf_counter()))
            return 0

    sys.modules["vehicle"] = types.SimpleNamespace(Driver=Driver)
    sys.modules["controller"] = types.SimpleNamespace(Lidar=Lidar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carte")
    ap.add_argument("--duree", type=float, default=90)
    ap.add_argument("--x0", type=float, default=-3.0)
    ap.add_argument("--y0", type=float, default=-3.65)
    ap.add_argument("--cap0", type=float, default=0.0, help="degrés")
    ap.add_argument("--png", default="test_pilote_2d.png")
    ap.add_argument("--obstacles", default="",
                    help="autres voitures arrêtées : 'x,y,cap;x,y,cap'")
    ap.add_argument("--ftg-seul", action="store_true",
                    help="désactive le SLAM (test rapide du Follow The Gap)")
    ap.add_argument("--lidar-tournant", action="store_true",
                    help="lidar en mosaique de secteurs, comme le RpLidarA2 de Webots")
    ap.add_argument("--garder-carte", action="store_true",
                    help="réutiliser carte_slam.npz / trajectoire_course.csv")
    ap.add_argument("--telemetrie", action="store_true",
                    help="ouvre l'interface et tourne en temps réel")
    ap.add_argument("--json", help="écrire un résumé chiffré JSON à ce chemin")
    a = ap.parse_args()
    if not a.telemetrie:
        os.environ.setdefault("PSC_TELEMETRIE", "0")

    obst = [tuple(float(v) for v in o.split(",")) for o in a.obstacles.split(";") if o]
    monde = Monde(a.carte, a.x0, a.y0, math.radians(a.cap0), obstacles=obst)
    monde.tournant = a.lidar_tournant
    installer_faux_webots(monde, a.duree, [ord("A")], a.telemetrie)
    for f in ("carte_slam.npz", "trajectoire_course.csv"):
        if not a.garder_carte and os.path.exists(os.path.join(ICI, f)):
            os.remove(os.path.join(ICI, f))
    sys.path.insert(0, ICI)
    from covapsy.pilotage import pilote_circuit
    init0 = pilote_circuit.PiloteCircuit.__init__

    def init(self, *aa, **kw):
        init0(self, *aa, **kw)
        PILOTES[:] = [self]
    pilote_circuit.PiloteCircuit.__init__ = init
    if a.ftg_seul:
        pilote_circuit.PiloteCircuit.nouveau_scan = lambda self, pts: None
    ns = runpy.run_path(os.path.join(ICI, "controller_jaune.py"), run_name="__main__")

    h = np.array(monde.historique)
    pilote = ns["pilote"]
    print(f"\ncollisions (pas de temps en contact) : {monde.collisions}")
    print(f"a_lat max réalisée : {monde.a_lat_max:.2f} m/s²")
    ph = np.array(monde.phases)
    for nom in ("CARTOGRAPHIE", "COURSE", "SECOURS"):
        m = ph == nom
        if m.any():
            e = h[-len(ph):, 4][m]
            ec = np.abs(h[-len(ph):, 5][m])
            print(f"erreur de localisation {nom:<12}: moy {np.nanmean(e):.3f} m, "
                  f"max {np.nanmax(e):.3f} m, cap moy {np.nanmean(ec):.1f} deg "
                  f"max {np.nanmax(ec):.1f} deg ({m.sum() * monde.dt:.1f} s)")
    # temps des tours en course (passage près du départ)
    pres = np.hypot(h[:, 1] - a.x0, h[:, 2] - a.y0) < 0.4
    t_pass = h[1:, 0][pres[1:] & ~pres[:-1]]
    temps_tours = np.diff(t_pass)
    # passages pendant la phase COURSE uniquement
    if len(ph) == len(h):
        en_course = ph == "COURSE"
    else:
        en_course = np.zeros(len(h), bool)
        en_course[-len(ph):] = ph == "COURSE"
    pres_course = pres & en_course
    t_pass_course = h[1:, 0][pres_course[1:] & ~pres_course[:-1]]
    temps_tours_course = np.diff(t_pass_course)
    print("passages au départ (s) :", np.round(t_pass, 2))
    print("temps des tours :", np.round(temps_tours, 2))
    print("passages en course (s) :", np.round(t_pass_course, 2))
    print("temps des tours en course :", np.round(temps_tours_course, 2))

    if a.json:
        loc = {}
        n_ph = len(ph)
        off = len(h) - n_ph
        for nom in sorted(set(str(x) for x in ph)):
            m = ph == nom
            e = h[off:, 4][m]
            ec = np.abs(h[off:, 5][m])
            fini_e = e[np.isfinite(e)]
            fini_ec = ec[np.isfinite(ec)]
            loc[nom] = dict(
                duree_s=float(m.sum() * monde.dt),
                erreur_moy_m=float(np.mean(fini_e)) if len(fini_e) else None,
                erreur_max_m=float(np.max(fini_e)) if len(fini_e) else None,
                cap_moy_deg=float(np.mean(fini_ec)) if len(fini_ec) else None,
                cap_max_deg=float(np.max(fini_ec)) if len(fini_ec) else None,
            )
        resume = dict(
            carte=a.carte, duree_simulee_s=float(a.duree),
            collisions=int(monde.collisions),
            a_lat_max_m_s2=float(monde.a_lat_max),
            phases=[str(x) for x in sorted(set(str(x) for x in ph))],
            localisation=loc,
            passages_depart_s=[float(x) for x in t_pass],
            temps_tours_s=[float(x) for x in temps_tours],
            passages_depart_course_s=[float(x) for x in t_pass_course],
            temps_tours_course_s=[float(x) for x in temps_tours_course],
            boucle_fermee=bool(getattr(pilote, "correction_boucle", None) is not None),
            trajectoire_chargee=bool(pilote.traj is not None),
        )
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(resume, f, ensure_ascii=False, indent=2)
        print("Résumé JSON ->", a.json)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        P, res, o = charger_carte(a.carte)
        fig, ax = plt.subplots(1, 2, figsize=(15, 6))
        ext = (o[0], o[0] + P.shape[1] * res, o[1], o[1] + P.shape[0] * res)
        ax[0].imshow(P, cmap="gray_r", origin="lower", extent=ext, vmin=0, vmax=1)
        sc = ax[0].scatter(h[:, 1], h[:, 2], c=h[:, 3], s=2, cmap="Blues")
        if pilote.traj is not None:
            # trajectoire dans le repère SLAM -> repère monde (départ = origine)
            c, s = math.cos(math.radians(a.cap0)), math.sin(math.radians(a.cap0))
            xy = pilote.traj["xy"]
            lx, ly = a.x0 + 0.2 * c, a.y0 + 0.2 * s       # lidar au départ
            ax[0].plot(lx + c * xy[:, 0] - s * xy[:, 1],
                       ly + s * xy[:, 0] + c * xy[:, 1], "-", color="#d62728", lw=0.8)
        fig.colorbar(sc, ax=ax[0], label="v (m/s)")
        ax[0].set_aspect("equal")
        ax[0].set_xlim(h[:, 1].min() - 1, h[:, 1].max() + 1)
        ax[0].set_ylim(h[:, 2].min() - 1, h[:, 2].max() + 1)
        ax[1].plot(h[:, 0], h[:, 3])
        ax[1].set_xlabel("t (s)")
        ax[1].set_ylabel("v (m/s)")
        fig.savefig(a.png, dpi=100, bbox_inches="tight")
        print("figure ->", a.png)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
