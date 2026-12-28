# -*- coding: utf-8 -*-
"""
Télémétrie de la voiture jaune : calcule les métriques de conduite et les
envoie au dashboard (../psc_telemetry), ouvert au lancement de la simulation.

Ce module ne fait que LIRE le pilote : il ne modifie jamais la conduite. Toute
erreur est affichée une fois puis coupe la télémétrie, pas la voiture.

Variable d'environnement PSC_TELEMETRIE :
    (absente)  envoi des données + ouverture de l'interface
    0          rien
    envoi      envoi des données seul (interface lancée à la main)

Ajouter une métrique (ex. pour les dépassements), depuis le contrôleur :
    telemetrie.metrique("Écart voiture devant (m)", 1.2)
Elle apparaît dans l'interface et dans les enregistrements.
"""

import math
import os
import sys
import time

import numpy as np

RACINE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)
from covapsy.planification import trajectoire_np as tnp  # noqa: E402

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from psc_telemetry import messages as msg                        # noqa: E402

PARE_CHOCS_M = 0.14      # le pare-chocs est 14 cm devant le lidar (proto TT02_2023b)
PERIODE_CARTE_S = 1.0    # envoi de la carte pendant la cartographie
NAN = math.nan


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class SuiviTrajectoire:
    """Position de la voiture par rapport à la trajectoire optimale (fermée)."""

    def __init__(self, xy, s, v):
        self.xy = np.asarray(xy, float)
        self.s = np.asarray(s, float)
        self.v = np.asarray(v, float)
        self.n = len(self.xy)
        self.seg = np.roll(self.xy, -1, 0) - self.xy
        self.ds = np.hypot(*self.seg.T)
        self.longueur = float(self.s[-1] + self.ds[-1])
        # même calcul que tnp.geometrie
        self.k = tnp.lisser(tnp.courbure(self.xy), 1.0)
        self.temps = float(np.sum(2 * self.ds / (self.v + np.roll(self.v, -1))))
        self.i = None

    def projeter(self, x, y, cap):
        """Renvoie (s, écart latéral > 0 à gauche, écart de cap, v du profil, courbure)."""
        p = np.array([x, y])
        # autour du point précédent, pour ne pas sauter sur une portion voisine
        # de la piste ; partout si on est perdu
        if self.i is not None:
            idx = (self.i + np.arange(-20, 61)) % self.n
            d = np.hypot(*(self.xy[idx] - p).T)
        if self.i is None or d.min() > 1.0:
            idx = np.arange(self.n)
            d = np.hypot(*(self.xy - p).T)
        self.i = int(idx[np.argmin(d)])
        # projection sur les deux segments voisins
        meilleur = None
        for i in ((self.i - 1) % self.n, self.i):
            f = float(np.clip((p - self.xy[i]) @ self.seg[i] / self.ds[i] ** 2, 0.0, 1.0))
            e = p - (self.xy[i] + f * self.seg[i])
            dist = math.hypot(*e)
            if meilleur is None or dist < meilleur[0]:
                meilleur = (dist, i, f, e)
        dist, i, f, e = meilleur
        j = (i + 1) % self.n
        tx, ty = self.seg[i] / self.ds[i]
        e_lat = math.copysign(dist, tx * e[1] - ty * e[0])
        return (float(self.s[i] + f * self.ds[i]) % self.longueur, e_lat,
                _wrap(cap - math.atan2(ty, tx)),
                float((1 - f) * self.v[i] + f * self.v[j]),
                float((1 - f) * self.k[i] + f * self.k[j]))


class Chrono:
    """Temps au tour. La ligne de départ est la position de la voiture quand
    elle commence à rouler en course (avec le pilote : là où la carte s'est fermée)."""

    def __init__(self, longueur):
        self.longueur = longueur
        self.tour = 0
        self.debut = self.dernier = self.meilleur = NAN
        self.progres = 0.0
        self._s = self._t = None

    def maj(self, t, s):
        if self._s is None:
            self.tour, self.debut = 1, t
        else:
            ds = (s - self._s + self.longueur / 2) % self.longueur - self.longueur / 2
            avant = self.progres
            self.progres += ds
            ligne = self.tour * self.longueur
            if self.progres >= ligne:
                passage = self._t + (t - self._t) * (ligne - avant) / ds
                self.dernier = passage - self.debut
                self.meilleur = min(self.dernier, self.meilleur) \
                    if math.isfinite(self.meilleur) else self.dernier
                self.debut = passage
                self.tour += 1
        self._s, self._t = s, t

    def temps(self, t):
        return t - self.debut


class Telemetrie:
    def __init__(self, pilote, pas_s, braquage_max_deg, port=msg.DEFAULT_PORT):
        self.pilote = pilote
        self.pas_s = pas_s
        self.braquage_max_deg = braquage_max_deg
        self.emetteur = None
        self.extra = {}
        self.seq = {}
        self.suivi = self.chrono = None
        self._traj = None                     # objet pilote.traj déjà envoyé
        self._t_carte = -math.inf
        self._carte_finale = False
        self._t = None
        self._v = NAN
        self._a_long = NAN
        self.dist = 0.0
        self._rtf_ref = None
        self._rtf = NAN
        mode = os.environ.get("PSC_TELEMETRIE", "").strip().lower()
        if mode in ("0", "non", "off"):
            return
        try:
            from psc_telemetry import emetteur
            self.emetteur = emetteur.Emetteur(port)
            if mode != "envoi":
                emetteur.lancer_dashboard(port)
        except ImportError as e:
            print(f"[telemetrie] désactivée ({e}) : pip install -r requirements.txt, "
                  "avec le Python réglé dans Webots")

    # ------------------------------------------------------------ appels du contrôleur
    def metrique(self, nom, valeur):
        """Métrique libre, affichée telle quelle (mettre l'unité dans le nom)."""
        self.extra[nom] = valeur

    def scan(self, t, pts, n_rayons):
        self._sans_risque(self._scan, t, pts, n_rayons)

    def etat(self, t, **mesures):
        self._sans_risque(self._etat, t, **mesures)

    def _sans_risque(self, f, *a, **k):
        if self.emetteur is None:
            return
        try:
            f(*a, **k)
        except Exception as e:                # jamais d'arrêt de la voiture
            print(f"[telemetrie] coupée après une erreur : {type(e).__name__}: {e}")
            self.emetteur.close()
            self.emetteur = None

    # ------------------------------------------------------------ envois
    def _seq(self, topic):
        self.seq[topic] = self.seq.get(topic, -1) + 1
        return self.seq[topic]

    def _scan(self, t, pts, n):
        """pts : impacts (N,2) dans le repère lidar, carrosserie déjà retirée."""
        da = 360.0 / n
        r = np.full(n, np.nan, np.float32)
        i = np.rint(np.degrees(np.arctan2(pts[:, 1], pts[:, 0])) / da).astype(int)
        r[(i + n // 2) % n] = np.hypot(pts[:, 0], pts[:, 1])
        self.emetteur.publier(msg.encode_scan(t, self._seq("scan"), -(n // 2) * da, da, r))

    def _envoyer_carte(self, t):
        g = self.pilote.slam.maps[0]
        connu = g.L != 0
        lignes, cols = np.flatnonzero(connu.any(1)), np.flatnonzero(connu.any(0))
        if not len(lignes):
            return
        j0, j1, i0, i1 = lignes[0], lignes[-1] + 1, cols[0], cols[-1] + 1
        P = 1.0 / (1.0 + np.exp(-g.L[j0:j1, i0:i1]))
        self.emetteur.publier(msg.encode_carte(
            t, self._seq("carte"), g.res, g.origin + i0 * g.res, g.origin + j0 * g.res,
            np.round(255 * P)), retenir=True)

    def _suivre_pilote(self, t):
        """Envoie la carte et la trajectoire quand elles changent."""
        p = self.pilote
        if p.traj is not self._traj:
            self._traj = p.traj
            if p.traj is None:                # cartographie relancée
                self.suivi = self.chrono = None
                pts, longueur, temps = np.zeros((0, 5)), 0.0, 0.0
            else:
                self.suivi = SuiviTrajectoire(p.traj["xy"], p.traj["s"], p.traj["v"])
                self.chrono = Chrono(self.suivi.longueur)
                longueur, temps = self.suivi.longueur, self.suivi.temps
                pts = np.column_stack([self.suivi.s, self.suivi.xy, self.suivi.v, self.suivi.k])
            self._carte_finale = False
            self.emetteur.publier(msg.encode_traj(t, self._seq("traj"), pts, longueur, temps),
                                  retenir=True)
        if p.phase == "CARTOGRAPHIE":
            self._carte_finale = False
            if p.slam.n_scans and not 0 <= t - self._t_carte < PERIODE_CARTE_S:
                self._t_carte = t
                self._envoyer_carte(t)
        elif not self._carte_finale and p.traj is not None:
            self._carte_finale = True         # carte figée : un seul envoi
            self._envoyer_carte(t)

    def _temps_reel(self, t):
        """Vitesse de la simulation par rapport au temps réel, sur ~1 s."""
        mur = time.perf_counter()
        if self._rtf_ref is None:
            self._rtf_ref = (t, mur)
        elif mur - self._rtf_ref[1] >= 1.0:
            self._rtf = (t - self._rtf_ref[0]) / (mur - self._rtf_ref[1])
            self._rtf_ref = (t, mur)
        return self._rtf

    def _etat(self, t, auto, conduite, v, v_cons, braq, braq_cons, d_avant, calcul_s=NAN):
        """v, v_cons en m/s ; braq (angle réel des roues) et braq_cons en degrés, > 0 à gauche ; d_avant en m."""
        p = self.pilote
        self._suivre_pilote(t)
        if math.isfinite(v) and t != self._t:   # deux envois au même pas : intégrer une fois
            self._t = t
            self.dist += abs(v) * self.pas_s
            if math.isfinite(self._v):        # dérivée filtrée (~0,15 s)
                a = (v - self._v) / self.pas_s
                f = self.pas_s / (0.15 + self.pas_s)
                self._a_long = a if not math.isfinite(self._a_long) \
                    else self._a_long + f * (a - self._a_long)
            self._v = v
        x, y, cap = p.arriere()
        val = dict(
            v=v, v_cons=v_cons, facteur=p.facteur_vitesse,
            braq=braq, braq_cons=braq_cons, braq_max=self.braquage_max_deg,
            x=x, y=y, cap=math.degrees(cap), lidar_x=p.avance_lidar,
            score=p.slam.score if p.slam.n_scans > 1 else NAN, score_min=p.SCORE_MIN,
            a_lat=v * v * math.tan(math.radians(braq)) / p.L, a_long=self._a_long,
            a_lat_max=p.voiture.a_lat_max, d_avant=d_avant,
            ttc=max(d_avant - PARE_CHOCS_M, 0.0) / v if v > 0.1 else NAN,
            dist=self.dist, calcul_ms=1000 * calcul_s, pas_ms=1000 * self.pas_s,
            temps_reel=self._temps_reel(t),
            calcul_en_cours=1.0 if getattr(p, "calcul_en_cours", False) else 0.0,
            scans_rejetes=float(getattr(p.slam, "scans_rejetes", 0)))
        if self.suivi is not None:
            s, e_lat, e_cap, v_prof, k = self.suivi.projeter(x, y, cap)
            val.update(s=s, e_lat=e_lat, e_cap=math.degrees(e_cap), v_prof=v_prof,
                       courbure_prof=k,
                       braq_prof=math.degrees(math.atan(p.L * k)),
                       longueur_traj=self.suivi.longueur,
                       temps_theorique=self.suivi.temps)
            c = self.chrono
            if c.tour or (auto and v > 0.05):
                c.maj(t, s)
                val.update(tour=c.tour, t_tour=c.temps(t), t_dernier=c.dernier,
                           t_meilleur=c.meilleur)
            if conduite == "PURE PURSUIT" and p.cible is not None:
                val.update(cible_x=p.cible[0], cible_y=p.cible[1])
        self.emetteur.publier(msg.encode_etat(t, self._seq("etat"), auto, p.phase, conduite,
                                              val, self.extra))
