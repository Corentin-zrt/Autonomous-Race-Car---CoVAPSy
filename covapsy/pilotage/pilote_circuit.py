# -*- coding: utf-8 -*-
"""
Pilote "trajectoire optimale" de la voiture jaune (indépendant de Webots).

Phases
------
1. CARTOGRAPHIE : la voiture roule avec le Follow The Gap du contrôleur
   pendant que le SLAM (slam2d.py, + odométrie vitesse/braquage) construit la
   carte et enregistre le chemin parcouru. Fin dès que la voiture revient
   près du point de départ, dans le même sens, après au moins DIST_TOUR_MIN.
2. CALCUL : carte SLAM -> trajectoire optimale + profil de vitesse
   (trajectoire_np.py). Sauvegarde carte (png/yaml/npz) et CSV.
3. COURSE : localisation par scan matching sur la carte figée (+ odométrie
   entre deux scans), suivi de la trajectoire par "pure pursuit", consigne de
   vitesse = profil optimal (anticipé) x facteur_vitesse.
   Si la localisation est perdue : retour au Follow The Gap.

Repères : voiture x avant, y gauche ; angle de braquage > 0 = à gauche.
La pose suivie par le SLAM est celle du lidar ; celle de l'essieu arrière
(utilisée pour le pure pursuit) s'en déduit (lidar 0,20 m devant).
"""

import math
import os
import threading
from collections import deque
import types

import numpy as np

from ..cartographie.localisation import CarteLisse, Localisateur
from ..cartographie.slam2d import ScanMatchingSLAM, _wrap
from ..cartographie.carte_io import sauver_carte
from ..planification import trajectoire_np as tnp
from .machine import (MachineEtats, CARTOGRAPHIE, CALCUL, COURSE, SECOURS,
                      PHASES)
from .suivi import SuiviTrajectoire
from .trajectoire_csv import charger_trajectoire_csv


def corrections_coherentes(e1, e2, tol_xy=0.25, tol_th_deg=8.0):
    """Vérifie que deux corrections de fermeture de boucle sont proches."""
    d = np.asarray(e1, float) - np.asarray(e2, float)
    d[2] = _wrap(d[2])
    return bool(np.hypot(d[0], d[1]) <= tol_xy
                and abs(math.degrees(d[2])) <= tol_th_deg)


class SlamOdometrie(ScanMatchingSLAM):
    """SLAM de slam2d.py avec :
    * prédiction par odométrie (au lieu de la vitesse constante) ;
    * recalage sur un champ de vraisemblance lissé (les murs vus par un lidar
      à 360 rayons sont "pointillés" : sur la grille brute, le recalage glisse) ;
    * a priori odométrique dans le Gauss-Newton (poids POIDS_ODO) ;
    * mode localisation seule (carte figée)."""

    # Poids de l'a priori odométrique, par point de scan : (x, y en 1/m², cap
    # en 1/rad²). Réglable par PSC_POIDS_ODO="x,y,cap" pour les essais.
    # Webots (Piste_CoVAPSy, pas de 4 ms) : (5, 5, 20) tourne en ~17,9 s sans
    # toucher la voiture violette garée près du départ ; (2, 2, 0.5), l'ancien
    # réglage, la percute au 2e tour. Le mini-simulateur 2D (erreur de braquage
    # simulée de 4 %, pas de 32 ms) préfère au contraire un poids de cap faible :
    # à revoir sur la vraie voiture, où l'odométrie sera moins fidèle.
    POIDS_ODO = (5.0, 5.0, 20.0)

    def __init__(self, **kw):
        super().__init__(**kw)
        self.pose = np.zeros(3)                  # départ = origine, cap 0
        self.prev_pose = self.pose.copy()
        self.trajectory = [self.pose[:2].copy()]
        self.score = 1.0
        poids = os.environ.get("PSC_POIDS_ODO")
        if poids:
            try:
                self.POIDS_ODO = tuple(float(x) for x in poids.split(","))
            except ValueError:
                pass
        self.localisateur = Localisateur(self.maps, poids_odo=self.POIDS_ODO,
                                         max_dxy=0.4, max_dth_deg=20.0,
                                         score_min=0.20)
        self._lisses = None

    def lisses(self):
        return self.localisateur.lisse()

    def _update_map(self, pose, pts):
        super()._update_map(pose, pts)
        if hasattr(self, "localisateur"):
            self.localisateur.invalider()

    def _match_prior(self, gmap, pts, pose, prior, iters):
        return self.localisateur._match_prior(gmap, pts, pose, prior, iters)

    def predire(self, pose, ds, dtheta):
        x, y, th = pose
        thm = th + dtheta / 2
        return np.array([x + ds * math.cos(thm), y + ds * math.sin(thm),
                         _wrap(th + dtheta)])

    def recaler(self, pts, guess, maj_carte=True):
        """Scan matching depuis `guess` ; renvoie la pose (lidar) retenue."""
        if len(pts) < 20:
            self.dernier_infos = dict(accepte=False, score=0.0,
                                      raison="trop_peu_de_points")
            return guess
        if self.n_scans == 0:
            self.pose = guess
            if maj_carte:
                self._update_map(self.pose, pts)
                self.last_update_pose = self.pose.copy()
            self.n_scans = 1
            self.dernier_infos = dict(accepte=True, score=1.0, inliers=1.0)
            return self.pose
        pose, infos = self.localisateur.recaler(
            pts, guess, prior=guess, exiger_score=not maj_carte,
            score_min=0.20)
        self.dernier_infos = infos
        self.score = float(infos["score"]) if infos["accepte"] else 0.0
        self.prev_pose = self.pose
        self.pose = pose
        self.trajectory.append(pose[:2].copy())
        self.n_scans += 1
        if maj_carte and infos["accepte"]:
            lu = self.last_update_pose
            if (np.hypot(*(pose[:2] - lu[:2])) > self.update_dist
                    or abs(_wrap(pose[2] - lu[2])) > self.update_angle):
                self._update_map(pose, pts)
                self.last_update_pose = pose.copy()
        return pose


class PiloteCircuit:
    def __init__(self, dossier, empattement=0.257, avance_lidar=0.20,
                 braquage_max_deg=None, voiture=None, resolution=0.05,
                 taille_carte=30.0, reutiliser=True):
        self.dossier = dossier
        self.L = empattement
        self.avance_lidar = avance_lidar
        if braquage_max_deg is None:       # butée réelle de la voiture Webots
            braquage_max_deg = tnp.braquage_max_ackermann_deg()
        self.braquage_max = math.radians(braquage_max_deg)
        self.voiture = voiture or tnp.Voiture(empattement=empattement)
        self.slam = SlamOdometrie(resolution=resolution, map_size=taille_carte,
                                  max_range=11.5, update_dist=0.08,
                                  update_angle=math.radians(3))
        self.pose = np.zeros(3)                  # pose lidar courante
        self.chemin = [self.arriere()[:2].copy()]   # essieu arrière, tous les 5 cm
        self.dist_parcourue = 0.0
        self.machine = MachineEtats(CARTOGRAPHIE)
        self.scans = []                          # (pose lidar, points, distance)
        self.carte_depart = None                 # copie des grilles après DIST_DEPART
        self.correction_boucle = None
        self.traj = None
        self.i_proche = 0
        self.facteur_vitesse = 0.8
        # suivi de trajectoire (commande_course)
        self.T_ANTICIPATION = 0.20               # s : retard direction + lacet
        self.T_REPONSE_VITESSE = 0.30            # s : retard de la vitesse
        self.ecart_lat = 0.0
        self.cible = None
        self.scans_mauvais = 0
        self.DIST_TOUR_MIN = 8.0
        self.RAYON_RETOUR = 3.0                  # m : zone de recherche de la fermeture
        self.carte_continue = False              # True : la carte se met encore à jour en COURSE
        # étalonnage en ligne de la vitesse odométrique : rapport entre le
        # déplacement recalé par le lidar et celui prévu par l'odométrie
        self.echelle_v = 1.0
        self._etal_odo = 0.0
        self._etal_corr = 0.0
        self._ds_scan = 0.0
        self._essais_reloc = 0
        self._essais_fermeture = 0
        self._candidats_fermeture = deque(maxlen=3)
        self.DIST_DEPART = 1.5                   # m cartographiés pour la carte de départ
        self.SCORE_MIN = 0.25
        self.message = ""
        self.suivi = None
        self.diagnostic_trajectoire = {}
        self._calcul_thread = None
        self._calcul_resultat = None
        self._calcul_erreur = None
        self.calcul_reussi = False
        if reutiliser:
            self._charger()

    @property
    def phase(self):
        return self.machine.phase

    @phase.setter
    def phase(self, nouvelle):
        if not self.machine.transition(nouvelle):
            self.machine.forcer(nouvelle)

    # ------------------------------------------------------------ fichiers
    def _f(self, nom):
        return os.path.join(self.dossier, nom)

    def _charger(self):
        try:
            d = np.load(self._f("carte_slam.npz"))
            data = charger_trajectoire_csv(self._f("trajectoire_course.csv"))
        except (OSError, ValueError, KeyError):
            return
        for k, g in enumerate(self.slam.maps):
            if f"L{k}" in d and d[f"L{k}"].shape == g.L.shape:
                g.L[:] = d[f"L{k}"]
            else:
                return
        self.slam.localisateur.invalider()
        self._installer_traj(data)
        self.slam.n_scans = 1
        self.machine.forcer(COURSE)
        self.message = ("carte et trajectoire rechargées (touche C pour "
                        "refaire la cartographie)")

    def _installer_traj(self, data):
        xy = np.column_stack([data["x_m"], data["y_m"]])
        try:
            cap, k = np.asarray(data["cap_rad"]), np.asarray(data["courbure_1pm"])
        except (KeyError, ValueError, IndexError):
            t = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
            cap = np.arctan2(t[:, 1], t[:, 0])
            ds = np.hypot(*(np.roll(xy, -1, 0) - xy).T)
            k = _wrap(np.roll(cap, -1) - cap) / np.maximum(ds, 1e-6)
        self.traj = dict(xy=xy, v=np.asarray(data["v_mps"]),
                         s=np.asarray(data["s_m"]), cap=cap, k=k)
        self.suivi = SuiviTrajectoire(xy, self.traj["s"], cap, k)
        self.suivi.reinitialiser(*self.arriere()[:2])
        self.i_proche = int(self.suivi.i if self.suivi.i is not None else 0)

    def reinitialiser_suivi(self):
        """Recale la progression sur la trajectoire (après secours/évitement)."""
        if self.suivi is None:
            return
        self.suivi.reinitialiser(*self.arriere()[:2])
        self.i_proche = int(self.suivi.i if self.suivi.i is not None else 0)

    def recommencer_cartographie(self):
        self.__init__(self.dossier, self.L, self.avance_lidar,
                      math.degrees(self.braquage_max), self.voiture,
                      self.slam.maps[0].res, self.slam.maps[0].n * self.slam.maps[0].res,
                      reutiliser=False)
        self.message = "nouvelle cartographie"

    # ------------------------------------------------------------ géométrie
    def arriere(self, pose=None):
        x, y, th = self.pose if pose is None else pose
        return np.array([x - self.avance_lidar * math.cos(th),
                         y - self.avance_lidar * math.sin(th), th])

    def odometrie(self, v, braquage_rad, dt):
        """Intègre le modèle bicyclette (essieu arrière) entre deux scans."""
        if not (np.isfinite(v) and np.isfinite(braquage_rad)) or dt <= 0:
            return
        ds = v * dt
        self._ds_scan += ds
        dth = ds * math.tan(braquage_rad) / self.L
        r = self.slam.predire(self.arriere(), ds, dth)
        self.pose = np.array([r[0] + self.avance_lidar * math.cos(r[2]),
                              r[1] + self.avance_lidar * math.sin(r[2]), r[2]])
        if self.phase == CARTOGRAPHIE:
            self.dist_parcourue += abs(ds)

    # ------------------------------------------------------------ scans
    def nouveau_scan(self, pts_lidar):
        """pts_lidar : (N,2) impacts dans le repère du lidar (x avant, y gauche)."""
        maj = (self.phase == CARTOGRAPHIE
               or (self.carte_continue and self.phase == COURSE))
        prevue = self.pose.copy()
        self.pose = self.slam.recaler(pts_lidar, self.pose.copy(), maj_carte=maj)
        self._etalonner(prevue)
        accepte = bool(self.slam.dernier_infos.get("accepte", True))
        if self.phase == CARTOGRAPHIE:
            if accepte and len(pts_lidar) >= 20:
                self.scans.append((self.pose.copy(), pts_lidar.copy(),
                                   self.dist_parcourue))
            p = self.arriere()[:2]
            if np.hypot(*(p - self.chemin[-1])) > 0.05:
                self.chemin.append(p.copy())
            if self.carte_depart is None and self.dist_parcourue > self.DIST_DEPART:
                self.carte_depart = [m.L.copy() for m in self.slam.maps]
            if (self.dist_parcourue > self.DIST_TOUR_MIN
                    and np.hypot(*(p - self.chemin[0])) < self.RAYON_RETOUR
                    and self.carte_depart is not None):
                self._essayer_fermeture(pts_lidar)
        elif self.phase in (COURSE, SECOURS):
            if self.phase == SECOURS:
                self._relocaliser(pts_lidar)
            accepte = bool(self.slam.dernier_infos.get("accepte", True))
            if (not accepte) or self.slam.score < self.SCORE_MIN:
                self.scans_mauvais += 1
            else:
                self.scans_mauvais = 0
            if self.phase == COURSE and self.scans_mauvais >= 5:
                self.phase = SECOURS
                self.message = "localisation perdue -> Follow The Gap"
            elif self.phase == SECOURS and self.scans_mauvais == 0:
                self.phase = COURSE
                self.reinitialiser_suivi()
                self.message = "localisation retrouvée"

    def _etalonner(self, prevue):
        """Corrige l'échelle de la vitesse odométrique : sur ~3 m de
        recalages réussis, compare l'avance recalée à l'avance prévue."""
        ds, self._ds_scan = self._ds_scan, 0.0
        if self.slam.score < 0.55 or ds <= 0.01 or self.phase == SECOURS:
            return
        th = prevue[2]
        corr = ((self.pose[0] - prevue[0]) * math.cos(th)
                + (self.pose[1] - prevue[1]) * math.sin(th))
        self._etal_odo += ds
        self._etal_corr += corr
        if self._etal_odo > 3.0:
            r = (self._etal_odo + self._etal_corr) / self._etal_odo
            self.echelle_v = float(np.clip(self.echelle_v * math.sqrt(max(r, 0.5)), 0.8, 1.3))
            self._etal_odo = self._etal_corr = 0.0

    # ------------------------------------------------------------ boucle
    def _essayer_fermeture(self, pts):
        """Recale le scan courant sur la carte du départ (sans dérive) ; si le
        recalage est bon et qu'on est revenu au départ, ferme la boucle."""
        from ..cartographie.slam2d import GridMap
        cartes = []
        for m, L in zip(self.slam.maps, self.carte_depart):
            g = GridMap.__new__(GridMap)
            g.res, g.n, g.origin, g.L = m.res, m.n, m.origin, L
            cartes.append(g)
        # La dérive accumulée sur le tour peut dépasser le bassin de
        # convergence du recalage : recherche large sur la carte de départ.
        self._essais_fermeture += 1
        if self._essais_fermeture % 4:
            return
        loc = Localisateur(cartes, poids_odo=self.slam.POIDS_ODO)
        pose = loc.recherche_large(pts, self.pose, dxy=0.6, dth_deg=20.0)
        cartes_l = loc.lisse()
        for lvl in reversed(range(len(cartes_l))):
            for _ in range(2):
                pose = loc._match_prior(cartes_l[lvl], pts, pose, pose, 8)
        M, _, _ = cartes_l[0].interp(self.slam._transform(pose, pts))
        P0 = 1.0 / (1.0 + np.exp(-cartes[0].L))
        connus = np.abs(P0 - 0.5) > 0.05
        w = self.slam._transform(pose, pts)
        ix = np.clip(((w[:, 0] - cartes[0].origin) / cartes[0].res).astype(int), 0, cartes[0].n - 1)
        iy = np.clip(((w[:, 1] - cartes[0].origin) / cartes[0].res).astype(int), 0, cartes[0].n - 1)
        dedans = connus[iy, ix]
        if dedans.sum() < 0.5 * len(pts):
            return
        score = float(np.mean(M[dedans]))
        arr = self.arriere(pose)
        if score < 0.5 or np.hypot(*(arr[:2] - self.chemin[0])) > 0.6:
            self._candidats_fermeture.clear()
            return
        # Validation sur plusieurs scans : deux corrections successives
        # doivent être cohérentes (le trajet entre les deux scans est le même
        # dans le repère estimé et dans le repère de la carte de départ).
        self._candidats_fermeture.append((pose.copy(), self.pose.copy()))
        if len(self._candidats_fermeture) >= 2:
            (p1, e1), (p2, e2) = list(self._candidats_fermeture)[-2:]
            corr1 = p1 - e1
            corr2 = p2 - e2
            corr1[2] = _wrap(corr1[2])
            corr2[2] = _wrap(corr2[2])
            if not corrections_coherentes(corr1, corr2):
                return
        else:
            return
        self._fermer_boucle(pose)

    def _recherche_large(self, cartes, pts, centre, dxy=0.6, dth_deg=20):
        loc = Localisateur(cartes, poids_odo=self.slam.POIDS_ODO)
        return loc.recherche_large(pts, centre, dxy=dxy, dth_deg=dth_deg)

    def _relocaliser(self, pts):
        """Localisation perdue : recherche large sur la carte figée."""
        self._essais_reloc += 1
        if self._essais_reloc % 3 or len(pts) < 20:
            return
        pose, infos = self.slam.localisateur.relocaliser(
            pts, self.pose, dxy=0.8, dth_deg=30.0)
        if infos["accepte"]:
            pose[2] = _wrap(pose[2])
            self.pose = pose
            self.slam.pose = pose.copy()
            self.slam.prev_pose = pose.copy()
            self.slam.score = float(infos["score"])
            self.slam.dernier_infos = dict(infos)
        else:
            self.slam.score = 0.0
            self.slam.dernier_infos = dict(infos)

    def _fermer_boucle(self, pose_vraie):
        """Répartit l'erreur de fermeture le long du tour puis reconstruit la carte."""
        erreur = pose_vraie - self.pose
        erreur[2] = _wrap(erreur[2])
        self.correction_boucle = erreur
        poses = np.array([p for p, _, _ in self.scans])
        dist = np.array([d for _, _, d in self.scans])
        f = dist / max(dist[-1], 1e-6)
        # 1) cap : correction linéaire, positions ré-intégrées avec les
        #    déplacements relatifs d'origine tournés
        corr = poses.copy()
        corr[:, 2] = poses[:, 2] + f * erreur[2]
        for i in range(1, len(poses)):
            dx, dy = poses[i, :2] - poses[i - 1, :2]
            c0, s0 = math.cos(poses[i - 1, 2]), math.sin(poses[i - 1, 2])
            lx, ly = c0 * dx + s0 * dy, -s0 * dx + c0 * dy          # repère local
            c1, s1 = math.cos(corr[i - 1, 2]), math.sin(corr[i - 1, 2])
            corr[i, :2] = corr[i - 1, :2] + (c1 * lx - s1 * ly, s1 * lx + c1 * ly)
        # 2) translation restante : linéaire
        reste = pose_vraie[:2] - corr[-1, :2]
        corr[:, :2] += f[:, None] * reste[None, :]
        corr[:, 2] = np.array([_wrap(a) for a in corr[:, 2]])
        # reconstruction de la carte avec les poses corrigées
        for m in self.slam.maps:
            m.L[:] = 0
        for (p, pts, _), pc in zip(self.scans, corr):
            self.slam._update_map(pc, pts)
        self.pose = pose_vraie.copy()
        self.slam.pose = self.pose.copy()
        self.slam.prev_pose = self.pose.copy()
        self.slam.last_update_pose = self.pose.copy()
        # chemin du tour (essieu arrière), du départ jusqu'à la fermeture
        self.chemin = [self.arriere(pc)[:2] for pc in corr]
        self._candidats_fermeture.clear()
        print(f"[pilote] boucle fermée : erreur corrigée dx={erreur[0]:+.2f} m "
              f"dy={erreur[1]:+.2f} m dcap={math.degrees(erreur[2]):+.1f}°")
        self.phase = CALCUL

    def _calculer_et_sauver(self, P, res, origin, chemin, voiture, maps_L,
                            dossier):
        """Calcul lourd (utilisable dans un thread) : trajectoire + fichiers."""
        r = tnp.calculer(P, res, (origin, origin), chemin, voiture)
        sauver_carte(os.path.join(dossier, "carte_slam"), P, res,
                     (origin, origin))
        np.savez_compressed(os.path.join(dossier, "carte_slam.npz"),
                            **{f"L{k}": L for k, L in enumerate(maps_L)})
        tnp.sauver_csv(os.path.join(dossier, "trajectoire_course.csv"),
                       r, voiture)
        return r

    def _appliquer_resultat_calcul(self, r, P, origin, n_map, res):
        self.diagnostic_trajectoire = dict(
            longueur=float(r["s"][-1]),
            temps_theorique=float(r["temps_tour"]),
            v_min=float(r["v"].min()), v_max=float(r["v"].max()),
            courbure_max=float(abs(r["k"]).max()))
        self._installer_traj(dict(x_m=r["xy"][:, 0], y_m=r["xy"][:, 1],
                                  v_mps=r["v"], s_m=r["s"], cap_rad=r["cap"],
                                  courbure_1pm=r["k"]))
        print(f"[pilote] trajectoire : {r['s'][-1]:.1f} m, tour théorique "
              f"{r['temps_tour']:.2f} s, v {r['v'].min():.1f}-{r['v'].max():.1f} m/s "
              f"-> carte_slam.png/.yaml, trajectoire_course.csv")
        g_infos = types.SimpleNamespace(origin=origin, n=n_map, res=res)
        self._apercu(P, g_infos, r)
        self.machine.transition(COURSE, "calcul terminé")
        self.message = "trajectoire prête"

    def calculer_trajectoire(self):
        """Version synchrone (tests / scripts) : carte -> trajectoire."""
        g = self.slam.maps[0]
        P = g.probability()
        chemin = np.array(self.chemin)
        print(f"[pilote] tour de cartographie : {self.dist_parcourue:.1f} m, "
              f"{len(chemin)} points ; calcul de la trajectoire...")
        r = self._calculer_et_sauver(
            P, g.res, g.origin, chemin, self.voiture,
            [m.L.copy() for m in self.slam.maps], self.dossier)
        self._appliquer_resultat_calcul(r, P, g.origin, g.n, g.res)
        return r

    @property
    def calcul_en_cours(self):
        return self._calcul_thread is not None and self._calcul_thread.is_alive()

    def demarrer_calcul(self):
        """Lance le calcul de trajectoire dans un thread (non bloquant)."""
        if self.calcul_en_cours:
            return False
        if self.phase == CARTOGRAPHIE:
            self.machine.transition(CALCUL, "fermeture de boucle")
        elif self.phase == COURSE:
            self.machine.transition(CALCUL, "recalcul trajectoire")
        g = self.slam.maps[0]
        P = g.probability().copy()
        res, origin, n_map = g.res, g.origin, g.n
        chemin = np.array(self.chemin)
        maps_L = [m.L.copy() for m in self.slam.maps]
        voiture = self.voiture
        dossier = self.dossier
        self._calcul_resultat = None
        self._calcul_erreur = None

        def travail():
            try:
                r = self._calculer_et_sauver(P, res, origin, chemin, voiture,
                                             maps_L, dossier)
                self._calcul_resultat = (r, P, origin, n_map, res)
            except Exception as e:                  # noqa: BLE001
                self._calcul_erreur = e

        if os.environ.get("PSC_CALC_SYNC", "0") == "1":
            # mode benchmark déterministe : calcul bloquant, résultat appliqué
            # au prochain appel de calcul_pret()
            try:
                r = self._calculer_et_sauver(P, res, origin, chemin, voiture,
                                             maps_L, dossier)
                self._calcul_resultat = (r, P, origin, n_map, res)
            except Exception as e:                  # noqa: BLE001
                self._calcul_erreur = e
            self._calcul_thread = None
            self.message = "calcul de trajectoire terminé (synchrone)"
            return True
        self._calcul_thread = threading.Thread(target=travail, daemon=True)
        self._calcul_thread.start()
        self.message = "calcul de trajectoire en cours..."
        return True

    def calcul_pret(self):
        """À appeler dans la boucle : applique le résultat quand il est prêt."""
        if self._calcul_thread is not None and self._calcul_thread.is_alive():
            return False
        if (self._calcul_thread is None
                and self._calcul_resultat is None
                and self._calcul_erreur is None):
            return False
        if self._calcul_thread is not None:
            self._calcul_thread.join(timeout=0)
            self._calcul_thread = None
        if self._calcul_erreur is not None:
            self.message = f"échec du calcul : {self._calcul_erreur}"
            self._calcul_erreur = None
            self.calcul_reussi = False
            if self.phase == CALCUL:
                if self.traj is not None:
                    self.message += " (trajectoire précédente conservée)"
                    self.machine.transition(COURSE, "échec du recalcul")
                else:
                    self.machine.transition(CARTOGRAPHIE)
            return True
        if self._calcul_resultat is None:
            return True
        r, P, origin, n_map, res = self._calcul_resultat
        self._calcul_resultat = None
        self._appliquer_resultat_calcul(r, P, origin, n_map, res)
        self.calcul_reussi = True
        return True

    def _apercu(self, P, g, r):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            return
        fig, ax = plt.subplots(figsize=(8, 8))
        a, b = g.origin, g.origin + g.n * g.res
        ax.imshow(P, cmap="gray_r", origin="lower", extent=(a, b, a, b),
                  vmin=0, vmax=1, interpolation="nearest")
        sc = ax.scatter(r["xy"][:, 0], r["xy"][:, 1], c=r["v"], s=6, cmap="Blues",
                        vmin=0, vmax=r["v"].max())
        ch = np.array(self.chemin)
        ax.plot(ch[:, 0], ch[:, 1], "--", color="#999999", lw=1)
        fig.colorbar(sc, ax=ax, fraction=0.04, label="vitesse (m/s)")
        m = 1.0
        ax.set_xlim(r["xy"][:, 0].min() - m, r["xy"][:, 0].max() + m)
        ax.set_ylim(r["xy"][:, 1].min() - m, r["xy"][:, 1].max() + m)
        ax.set_aspect("equal")
        ax.set_title(f"Trajectoire optimale (tour {r['temps_tour']:.2f} s)")
        fig.savefig(self._f("apercu_trajectoire.png"), dpi=110, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------ commande
    def commande_course(self, v_mesuree):
        """Renvoie (vitesse_m_s, braquage_deg) pour suivre la trajectoire."""
        xy, vp = self.traj["xy"], self.traj["v"]
        n = len(xy)
        x, y, th = self.arriere()
        if self.suivi is None:
            self.suivi = SuiviTrajectoire(xy, self.traj["s"],
                                          self.traj["cap"], self.traj["k"])
        proj = self.suivi.projeter(x, y, th)
        self.i_proche = int(proj["i"])
        i = self.i_proche
        v = max(v_mesuree if np.isfinite(v_mesuree) else 0.0, 0.0)
        pas = float(np.mean(np.diff(self.traj["s"][:10])))
        cap_t, k_t = self.traj["cap"], self.traj["k"]
        # écarts à la trajectoire (essieu arrière) : e > 0 = voiture à gauche,
        # psi > 0 = voiture tournée vers la gauche de la trajectoire
        e = proj["e_lat"]
        psi = proj["e_cap"]
        self.ecart_lat = e
        # 1. anticipation : courbure de la trajectoire un peu en avant
        #    (retard de la direction + du lacet), moyennée sur ~0,3 m
        i0 = i + int(round(v * self.T_ANTICIPATION / pas))
        idx = (i0 + np.arange(0, max(1, int(round(0.3 / pas))) + 1)) % n
        k_ff = float(np.mean(k_t[idx]))
        # 2. correction d'écart (loi cinématique essieu arrière, amortissement
        #    critique sur la distance Ld) : Ld plus courte dans les virages serrés
        Ld = (0.35 + 0.30 * v) / (1.0 + 0.4 * abs(k_ff))
        Ld = min(max(Ld, 0.35), 0.9)
        k_e, k_psi = 1.0 / (Ld * Ld), 2.0 / Ld
        den = max(0.5, 1.0 - k_ff * e)
        k_cmd = k_ff * math.cos(psi) / den - k_psi * math.sin(psi) - k_e * e
        delta = math.atan(self.L * k_cmd)
        delta = max(-self.braquage_max, min(self.braquage_max, delta))
        j = (i + int(round(Ld / pas))) % n
        self.cible = (float(xy[j, 0]), float(xy[j, 1]))
        # 3. vitesse : profil x facteur, avec freinage anticipé qui respecte la
        #    décélération réelle (a_frein) et le temps de réponse de la vitesse
        vf = vp * self.facteur_vitesse
        a_fr = self.voiture.a_frein_max
        m = int(round(4.0 / pas))
        idx = (i + np.arange(0, m + 1)) % n
        d = np.maximum(np.arange(0, m + 1) * pas - v * self.T_REPONSE_VITESSE, 0.0)
        v_cons = float(np.min(np.sqrt(vf[idx] ** 2 + 2.0 * a_fr * d)))
        # 4. hors trajectoire : on ralentit pour laisser la direction rattraper
        if abs(e) > 0.15:
            v_cons *= max(0.5, 1.0 - 2.0 * (abs(e) - 0.15))
        v_cons = max(v_cons, 0.3)
        return v_cons, math.degrees(delta)
