# Copyright 1996-2022 Cyberbotics Ltd.
#
# Controle de la voiture TT-02 simulateur CoVAPSy pour Webots 2023b
# Inspiré de vehicle_driver_altino controller
# Kévin Hoarau, Anthony Juton, Bastien Lhopitallier, Martin Raynaud
# août 2023
#
# Version "Follow The Gap" simplifie (moyenne ponderee des angles),
# + trajectoire optimale (projet PSC) :
#   1. tour de cartographie en Follow The Gap pendant que le SLAM fait la carte,
#   2. calcul de la trajectoire optimale et du profil de vitesse sur la carte,
#   3. course : localisation sur la carte + suivi de la trajectoire.
# Les donnees de conduite sont affichees en direct (telemetrie.py -> psc_telemetry).
# Voir covapsy/pilotage/pilote_circuit.py. Paramètres : config/tt02.yaml.

from vehicle import Driver
try:
    from vehicle import Car          # Car = Driver + encodeurs de roues
except ImportError:
    Car = None
from controller import Lidar
import math
import os
import sys
import time
import numpy as np

RACINE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

import covapsy.planification.trajectoire_np as tnp
from covapsy.config import charger_config, charger_voiture
from covapsy.pilotage.pilote_circuit import (PiloteCircuit, CARTOGRAPHIE,
                                             CALCUL, COURSE, SECOURS)
from covapsy.capteurs.lidar_tournant import LidarTournant
from covapsy.capteurs.scan import points_depuis_polaire
from covapsy.pilotage.securite import (distance_frontale, masque_couloir,
                                       compter_obstacles_couloir, DetecteurObstacle)
from covapsy.pilotage.exploration import choisir_gap

CFG = charger_config()
from carte_live import CarteLive
from telemetrie import Telemetrie

driver = Car() if Car is not None else Driver()

# Position reelle (diagnostic) : disponible si la voiture est superviseur
# (champ supervisor TRUE dans le monde). Repere : celui du SLAM (lidar au
# depart = origine, cap 0), pour comparer a la pose estimee.
try:
    NOEUD_VOITURE = driver.getSelf()
except Exception:
    NOEUD_VOITURE = None
_ref_vraie = None


def pose_vraie_lidar():
    """Pose reelle du lidar dans le repere du SLAM, ou None."""
    global _ref_vraie
    if NOEUD_VOITURE is None:
        return None
    try:
        p = NOEUD_VOITURE.getPosition()
        R = NOEUD_VOITURE.getOrientation()
    except Exception:
        return None
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(R))):
        return None
    th = math.atan2(R[3], R[0])
    x, y = p[0] + CFG["lidar"]["avance"] * math.cos(th), p[1] + CFG["lidar"]["avance"] * math.sin(th)
    if _ref_vraie is None:
        _ref_vraie = (x, y, th)
    x0, y0, th0 = _ref_vraie
    c, s = math.cos(th0), math.sin(th0)
    dx, dy = x - x0, y - y0
    return np.array([c * dx + s * dy, -s * dx + c * dy,
                     (th - th0 + math.pi) % (2 * math.pi) - math.pi])

basicTimeStep = int(driver.getBasicTimeStep())
# Le monde tourne a 4 ms (au lieu de 32 ms) : a 32 ms, la direction de la
# voiture Webots "lachait" en vitesse (roues a ~0 deg a 1,6 m/s pour une
# consigne de 18 deg, artefact numerique de la liaison pivot). Le SLAM garde
# sa cadence d'origine : un scan traite toutes les ~128 ms.
PERIODE_SCAN_MS = int(CFG["slam"].get("periode_scan_ms", 128))
sensorTimeStep = basicTimeStep * max(1, round(PERIODE_SCAN_MS / basicTimeStep))

# Lidar
lidar = Lidar("RpLidarA2")
# lu a chaque pas : le lidar "tournant" de Webots met a jour un secteur de
# ~90 deg par pas, le scan est recompose dans lidar_tournant.py
lidar.enable(basicTimeStep)
lidar.enablePointCloud()

# clavier
keyboard = driver.getKeyboard()
keyboard.enable(sensorTimeStep)

# vitesse en km/h
speed = 0
maxSpeed = 28  # km/h

# angle de la direction
angle = 0
# Butee reelle : 0,35 rad aux roues (proto), mais en Ackermann la roue
# interieure braque plus que la consigne. 20 deg donnaient 0,387 rad a la roue
# interieure : Webots ecretait et affichait "too big requested position" a
# chaque pas en virage serre. Limite calculee : 18,2 deg (voir trajectoire_np).
maxangle_degre = tnp.braquage_max_ackermann_deg(voie=0.15, empattement=0.257,
                                                roue_max_rad=0.35)

# mise a zéro de la vitesse et de la direction
driver.setSteeringAngle(angle)
driver.setCruisingSpeed(speed)

tableau_lidar_mm = [0] * 360

# ----------------------------------------------------------------------
# Distance frontale (affichee dans le journal, plus d'arret d'urgence)
# ----------------------------------------------------------------------
DEMI_ANGLE_FRONTAL_DEGRE = 12
DISTANCE_ARRET_M = 0.35   # n'arrete plus la voiture, garde pour test_navigation.py

# ----------------------------------------------------------------------
# Follow The Gap simplifie
# ----------------------------------------------------------------------
# Angle (deg) associe a chaque indice du tableau lidar : 0..89 -> 0..89 (gauche),
# 270..358 -> -90..-2 (droite), arriere ignore (poids nul).
ANGLESFTG = np.zeros(360)
ANGLESFTG[0:90] = np.arange(0, 90)
ANGLESFTG[270:359] = np.arange(270, 359) - 360


def distance_frontale_m(donnees_lidar_m):
    """Distance robuste dans un secteur de +/- DEMI_ANGLE_FRONTAL_DEGRE."""
    return distance_frontale(donnees_lidar_m,
                             demi_angle_deg=DEMI_ANGLE_FRONTAL_DEGRE)


# dernieres consignes envoyees (pour la telemetrie) : m/s, degres > 0 a gauche
consigne_vitesse_m_s = 0.0
consigne_direction_degre = 0.0


def set_vitesse_m_s(vitesse_m_s):
    global consigne_vitesse_m_s
    speed = vitesse_m_s * 3.6
    if speed > maxSpeed:
        speed = maxSpeed
    if speed < 0:
        speed = 0
    consigne_vitesse_m_s = speed / 3.6
    driver.setCruisingSpeed(speed)


def set_direction_degre(angle_degre):
    global consigne_direction_degre
    if angle_degre > maxangle_degre:
        angle_degre = maxangle_degre
    elif angle_degre < -maxangle_degre:
        angle_degre = -maxangle_degre
    consigne_direction_degre = angle_degre
    angle = -math.radians(angle_degre)
    driver.setSteeringAngle(angle)


def follow_the_gap(donnees_lidar):
    """Follow The Gap robuste : choisit le gap libre le plus sûr.

    donnees_lidar : distances en m, indice i = angle +i deg (0 devant,
    > 0 à gauche). Renvoie (angle_degre, vitesse_m_s).
    """
    angle, vitesse, _ = choisir_gap(
        donnees_lidar, largeur_voiture=VOITURE.largeur,
        marge=VOITURE.marge, vitesse_max=VITESSE_CARTOGRAPHIE_MAX)
    return angle, vitesse


# ----------------------------------------------------------------------
# Trajectoire optimale (PSC)
# ----------------------------------------------------------------------
VITESSE_CARTOGRAPHIE_MAX = CFG["cartographie"]["vitesse_max"]
TOURS_FTG = int(CFG["cartographie"]["tours_ftg"])  # tours FTG avant la
                                 # trajectoire optimale. Tour 1 : carte, recadree
                                 # a la fin ; tours suivants en FTG : la carte se
                                 # complete ; puis carte figee + trajectoire recalculee
REUTILISER_CARTE = False         # True : recharge carte + trajectoire d'un run
                                 # precedent (course directe sur la trajectoire)
RAYON_LIGNE_M = CFG["cartographie"]["rayon_ligne"]  # m : rayon de passage au depart
AVANCE_LIDAR_M = CFG["lidar"]["avance"]  # lidar devant l'essieu arriere
DOSSIER = os.path.dirname(os.path.abspath(__file__))

# Trajectoire. Limites MESUREES dans Webots au pas de 4 ms (banc d'essai :
# cercles stabilises a braquage et vitesse constants, sol plat) :
# - direction : la consigne est tenue (18 deg -> 17,8 a 1,2 m/s, 16,8 a 2 m/s) ;
#   au pas de 32 ms elle lachait (~6 deg a 1,2 m/s, ~0 a 1,6 m/s), d'ou les
#   anciennes limites (a_lat 1 m/s2) ;
# - acceleration laterale : 4 a 9 m/s2 atteints -> 5,0 (garde pour le suivi) ;
# - acceleration ET freinage : plafond 2,78 m/s2 du regulateur de vitesse
#   Webots (time0To100 = 10 s dans le proto) -> 2,4 ;
# - braquage de planification 18 deg (butee 18,2) ; epingles plus serrees
#   passees a 1,2 m/s. Marge aux murs 18 cm (erreur de localisation p95 ~0,2 m,
#   degagement mini mesure ~10 cm).
# Temps au tour (Webots, tours stabilises) : 33,5 s avant -> 17,2 s.
VOITURE = charger_voiture()
pilote = PiloteCircuit(DOSSIER, empattement=VOITURE.empattement,
                       avance_lidar=AVANCE_LIDAR_M,
                       braquage_max_deg=maxangle_degre, voiture=VOITURE,
                       resolution=CFG["slam"]["resolution"],
                       taille_carte=CFG["slam"]["taille_carte"],
                       reutiliser=REUTILISER_CARTE)
pilote.facteur_vitesse = float(os.environ.get("PSC_FACTEUR", "1.0"))
if pilote.message:
    print("[pilote]", pilote.message)

# Fenetre "carte SLAM en temps reel" (processus separe, ne ralentit pas la
# boucle). False pour la desactiver, ou PSC_CARTE=0 dans l'environnement.
AFFICHER_CARTE = os.environ.get("PSC_CARTE", "1") != "0"
carte_live = CarteLive(periode_s=0.2, periode_carte_s=0.5) if AFFICHER_CARTE else None

N_LIDAR = lidar.getHorizontalResolution()
# Convention du programme d'origine : rayon k a l'angle -k * 360/N (sens
# horaire, k = 0 devant). Verifiee au 1er scan avec le nuage de points.
ANGLES_LIDAR = -np.arange(N_LIDAR) * 2 * np.pi / N_LIDAR
convention_verifiee = False
# Décalage (en pas angulaires) entre l'ordre brut de getRangeImage() et la
# convention du contrôleur (indice 0 = devant, positif = gauche). Corrigé
# automatiquement au premier scan via getPointCloud().
DECALAGE_INDEX_DEG = 0
# recomposition des scans (lidar tournant) ; False = ancien comportement
RECOMPOSER_SCANS = os.environ.get("PSC_RECOMPOSER", "1") != "0"
lidar_tournant = LidarTournant(N_LIDAR, ANGLES_LIDAR, empattement=0.257,
                               avance_lidar=AVANCE_LIDAR_M,
                               age_max=max(1, round(256 / basicTimeStep)))  # 256 ms


def points_lidar(brut):
    """Impacts (N,2) dans le repere lidar (x avant, y gauche), sans la carrosserie."""
    r = np.asarray(brut[:N_LIDAR], dtype=float)
    return points_depuis_polaire(ANGLES_LIDAR, r, 0.12, 11.5,
                                 carrosserie=True)


def verifier_convention(brut):
    """Vérifie et corrige la convention angulaire du lidar Webots.

    Webots peut renvoyer les colonnes de getRangeImage() avec un décalage
    angulaire (par exemple 180 deg selon l'ordre gauche/droite du capteur).
    On compare au nuage de points officiel getPointCloud(), puis on applique
    le décalage aux angles et à l'ordre du tableau utilisé par le FTG.
    """
    global ANGLES_LIDAR, DECALAGE_INDEX_DEG
    try:
        nuage = lidar.getPointCloud()
    except Exception:
        return True
    r = np.asarray(brut[:N_LIDAR], dtype=float)
    ecarts = []
    for k in range(0, N_LIDAR, 5):
        p = nuage[k]
        if np.isfinite(r[k]) and 0.12 < r[k] < 11.5 and np.isfinite(p.x):
            ecarts.append(math.atan2(p.y, p.x) - ANGLES_LIDAR[k])
    if len(ecarts) < 10:
        return False
    e = float(np.angle(np.mean(np.exp(1j * np.array(ecarts)))))
    if abs(e) > math.radians(5):
        # Décalage à appliquer à chaque colonne brute.
        pas_deg = 360.0 / N_LIDAR
        decal = int(round(math.degrees(e) / pas_deg)) % N_LIDAR
        ANGLES_LIDAR = (ANGLES_LIDAR + e + math.pi) % (2.0 * math.pi) - math.pi
        DECALAGE_INDEX_DEG = (DECALAGE_INDEX_DEG + decal) % N_LIDAR
        if "lidar_tournant" in globals():
            lidar_tournant.redefinir_angles(ANGLES_LIDAR)
        journal(f"[pilote] convention lidar corrigee : decalage {math.degrees(e):+.0f} deg "
                f"(index +{decal})")
    else:
        journal("[pilote] convention lidar verifiee (k=0 devant, sens horaire)")
    return True


def obstacle_devant(pts, v):
    """Nombre d'impacts lidar dans un couloir devant la voiture qui ne sont
    pas des murs de la carte figée (autre voiture, objet déplacé...).

    Les cellules inconnues de la carte sont ignorées : seuls les impacts dans
    une zone connue et hors mur sont comptés.
    """
    n, _ = compter_obstacles_couloir(pts, pilote.pose,
                                     pilote.slam.lisses()[0], v)
    return n


_odo = {"enc": None, "v": 0.0}


def vitesse_odometrie(dt):
    """Vitesse (m/s) pour l'odometrie : encodeurs des roues arriere si
    disponibles, sinon getCurrentSpeed() (qui sous-estime de 7-15 % et renvoie
    parfois -0,2 / -0,3 m/s en roulant vite). Les sauts impossibles
    (> 15 m/s^2) sont ignores."""
    v = None
    if Car is not None:
        try:
            enc = np.array([driver.getWheelEncoder(Car.WHEEL_REAR_RIGHT),
                            driver.getWheelEncoder(Car.WHEEL_REAR_LEFT)])
            if np.all(np.isfinite(enc)):
                if _odo["enc"] is not None:
                    v = float(np.mean(enc - _odo["enc"])) / dt * driver.getRearWheelRadius()
                _odo["enc"] = enc
        except Exception:
            v = None
    if v is None or not np.isfinite(v):
        v = driver.getCurrentSpeed() / 3.6
    if np.isfinite(v) and v < -0.05 and _odo["v"] > 0.3:
        v = _odo["v"]          # faux recul pendant que la voiture avance
    if not np.isfinite(v) or abs(v - _odo["v"]) > 15.0 * dt:
        v = _odo["v"] + float(np.clip(v - _odo["v"], -15.0 * dt, 15.0 * dt)) \
            if np.isfinite(v) else _odo["v"]
    _odo["v"] = v
    return v


def conduite_follow_the_gap(vitesse_max):
    """Follow The Gap robuste, vitesse plafonnée pendant la cartographie."""
    global dernier_ftg
    donnees_lidar = np.asarray(tableau_lidar_mm, dtype=float) / 1000.0
    angle_degre, vitesse_m_s, infos = choisir_gap(
        donnees_lidar, largeur_voiture=VOITURE.largeur,
        marge=VOITURE.marge, vitesse_max=vitesse_max,
        braquage_max_deg=maxangle_degre)
    dernier_ftg = (angle_degre, vitesse_m_s)
    # tableau : angle > 0 = gauche, set_direction_degre(> 0) braque à gauche
    set_direction_degre(angle_degre)
    # (le ralentissement en virage est déjà dans choisir_gap)
    set_vitesse_m_s(min(vitesse_m_s, vitesse_max))



JOURNAL = os.path.join(DOSSIER, "journal_jaune.txt")
open(JOURNAL, "w", encoding="utf-8").close()


def journal(texte):
    """Ecrit dans la console ET dans journal_jaune.txt (diagnostic)."""
    print(texte)
    try:
        with open(JOURNAL, "a", encoding="utf-8") as f:
            f.write(f"{driver.getTime():8.2f}  {texte}\n")
    except OSError:
        pass


# mode auto desactive (PSC_AUTO=1 dans l'environnement : demarrage auto, pour
# lancer Webots sans clavier, ex. en mode batch)
modeAuto = os.environ.get("PSC_AUTO") == "1"
diag_scans = []                 # quelques scans bruts pour le diagnostic
dernier_ftg = (0.0, 0.0)
print("cliquer sur la vue 3D pour commencer")
print("a : mode auto, n : stop, c : refaire la cartographie, "
      "p / m : +/- 10 % de vitesse sur la trajectoire")
temps_dernier_affichage_s = 0.0
distance_m = float("inf")
phase_precedente = None
tours_finis = 1 if pilote.phase == COURSE else 0   # carte rechargee = deja un tour
if REUTILISER_CARTE and pilote.phase == COURSE:
    tours_finis = TOURS_FTG                          # course directe
loin_du_depart = False
sur_trajectoire = False
diag_course = []   # par scan : t, v, braquage, pose estimee (3), pose reelle (3),
                   # score, nb points, phase, tours finis, sur trajectoire
vraie = None
derniere_cmd = (float("nan"), float("nan"))   # (v consigne m/s, braquage rad) du suivi
diag_fin = []      # par pas de simulation, 1500 pas sur la trajectoire
evitement_jusqua = -1.0
en_evitement = False
calcul_attente = None   # None | "initial" | "ftg" : contexte du calcul asynchrone
detecteur_obstacle = DetecteurObstacle(seuil_points=4, nb_detections=2,
                                       fenetre_s=0.5)

telemetrie = Telemetrie(pilote, basicTimeStep / 1000.0, maxangle_degre)


def envoyer_etat():
    """Etat complet de la voiture, envoye a l'interface a chaque pas."""
    telemetrie.etat(driver.getTime(), auto=modeAuto, conduite=conduite,
                    v=vitesse_mesuree_m_s, v_cons=consigne_vitesse_m_s,
                    braq=-math.degrees(driver.getSteeringAngle()),
                    braq_cons=consigne_direction_degre,
                    d_avant=distance_m, calcul_s=time.perf_counter() - debut_calcul)


while driver.step() != -1:
    debut_calcul = time.perf_counter()
    conduite = "ARRET"      # algorithme qui commande la voiture a ce pas

    # Finalisation d'un calcul de trajectoire lance en arriere-plan.
    if calcul_attente is not None and not pilote.calcul_en_cours:
        if pilote.calcul_pret():
            if not pilote.calcul_reussi:
                # le pilote a affiché l'erreur et choisi la phase de repli
                pilote.reinitialiser_suivi()
            elif calcul_attente == "initial":
                tours_finis, loin_du_depart = 1, False
                pilote.carte_continue = TOURS_FTG > 1
                journal("[pilote] trajectoire initiale prête")
            elif calcul_attente == "ftg":
                pilote.reinitialiser_suivi()
                journal("[pilote] -> suivi de la trajectoire optimale "
                        f"(vitesse x{pilote.facteur_vitesse:.1f}, touches P / M)")
            calcul_attente = None
    while True:
        # recuperation de la touche clavier
        currentKey = keyboard.getKey()

        if currentKey == -1:
            break

        elif currentKey == ord('n') or currentKey == ord('N'):
            if modeAuto:
                modeAuto = False
                print("--------Modes Auto TT-02 jaune Désactivé-------")
        elif currentKey == ord('a') or currentKey == ord('A'):
            if not modeAuto:
                modeAuto = True
                print("------------Mode Auto TT-02 jaune Activé-----------------")
        elif currentKey == ord('c') or currentKey == ord('C'):
            pilote.recommencer_cartographie()
            print("[pilote] cartographie relancee : la position actuelle devient l'origine")
        elif currentKey == ord('p') or currentKey == ord('P'):
            pilote.facteur_vitesse = min(1.5, pilote.facteur_vitesse + 0.1)
            print(f"[pilote] facteur de vitesse {pilote.facteur_vitesse:.1f}")
        elif currentKey == ord('m') or currentKey == ord('M'):
            pilote.facteur_vitesse = max(0.3, pilote.facteur_vitesse - 0.1)
            print(f"[pilote] facteur de vitesse {pilote.facteur_vitesse:.1f}")

    # odometrie (vitesse mesuree + angle de braquage reel ; Webots : > 0 = droite)
    vitesse_mesuree_m_s = vitesse_odometrie(basicTimeStep / 1000.0)
    v_odo = vitesse_mesuree_m_s * pilote.echelle_v
    pilote.odometrie(v_odo, -driver.getSteeringAngle(), basicTimeStep / 1000.0)
    lidar_tournant.odometrie(v_odo, -driver.getSteeringAngle(), basicTimeStep / 1000.0)

    # acquisition des donnees du lidar
    donnees_lidar_brutes = lidar.getRangeImage()
    lidar_tournant.mesure(donnees_lidar_brutes)
    for i in range(360):
        indice_lidar = (DECALAGE_INDEX_DEG - i) % 360
        if (donnees_lidar_brutes[indice_lidar] > 0) and (donnees_lidar_brutes[indice_lidar] < 20):
            tableau_lidar_mm[i] = 1000 * donnees_lidar_brutes[indice_lidar]
        else:
            tableau_lidar_mm[i] = 0

    # Ne comparer que de vraies nouvelles trames Lidar. Le controleur, lui,
    # est appele quatre fois plus souvent que le capteur dans cette simulation.
    # Le lidar est rafraichi aux multiples de sensorTimeStep : on traite la
    # trame a ces instants-la, pour que l'odometrie et le scan soient synchrones.
    temps_s = driver.getTime()
    if int(round(temps_s * 1000)) % sensorTimeStep == 0:
        distance_m = distance_frontale_m(donnees_lidar_brutes)

        if not convention_verifiee:
            convention_verifiee = verifier_convention(donnees_lidar_brutes)
        if len(diag_scans) < 20 and temps_s > 0.5:
            try:
                nuage = lidar.getPointCloud()
                xyz = np.array([[p.x, p.y, p.z] for p in nuage[:N_LIDAR]])
            except Exception:
                xyz = np.zeros((N_LIDAR, 3))
            diag_scans.append((temps_s, np.asarray(donnees_lidar_brutes[:N_LIDAR], float), xyz))
            if len(diag_scans) == 20:
                np.savez(os.path.join(DOSSIER, "diag_lidar.npz"),
                         t=np.array([d[0] for d in diag_scans]),
                         ranges=np.array([d[1] for d in diag_scans]),
                         cloud=np.array([d[2] for d in diag_scans]))
        # SLAM : seulement en mode auto (voiture a l'arret sinon)
        pts_scan = (lidar_tournant.points() if RECOMPOSER_SCANS
                    else points_lidar(donnees_lidar_brutes))
        vraie = pose_vraie_lidar()
        if ((modeAuto or pilote.phase != CARTOGRAPHIE)
                and pilote.phase != CALCUL and not pilote.calcul_en_cours):
            pilote.nouveau_scan(pts_scan)
        telemetrie.scan(temps_s, pts_scan, N_LIDAR)
        if sur_trajectoire and pilote.phase == COURSE:
            n_obs = obstacle_devant(pts_scan, vitesse_mesuree_m_s)
            if detecteur_obstacle.maj(temps_s, n_obs):
                if temps_s >= evitement_jusqua:
                    journal(f"[pilote] obstacle hors carte devant ({n_obs} points) "
                            "-> evitement en Follow The Gap")
                evitement_jusqua = temps_s + 0.6
        else:
            detecteur_obstacle.reinitialiser()
        if modeAuto:
            diag_course.append([temps_s, vitesse_mesuree_m_s,
                                -driver.getSteeringAngle(), *pilote.pose,
                                *(vraie if vraie is not None else [np.nan] * 3),
                                pilote.slam.score, len(pts_scan),
                                ["CARTOGRAPHIE", "CALCUL", "COURSE", "SECOURS"].index(pilote.phase),
                                tours_finis, float(sur_trajectoire),
                                driver.getCurrentSpeed() / 3.6, pilote.echelle_v,
                                derniere_cmd[0], derniere_cmd[1], pilote.i_proche])
            if len(diag_course) % 40 == 0:
                np.save(os.path.join(DOSSIER, "diag_course.npy"), np.array(diag_course))
        if carte_live is not None:
            carte_live.publier(pilote, pts_scan, temps_s, verite=vraie,
                               etiquette=f"tour {tours_finis + 1} "
                               + ("trajectoire" if sur_trajectoire else "FTG"))

    if not modeAuto:
        set_direction_degre(0)
        set_vitesse_m_s(0)

    # comptage des tours apres la cartographie (passages pres du depart)
    if pilote.phase == COURSE and pilote.chemin:
        d_depart = float(np.hypot(*(pilote.arriere()[:2] - pilote.chemin[0])))
        if d_depart > 2.0:
            loin_du_depart = True
        elif loin_du_depart and d_depart < RAYON_LIGNE_M:
            loin_du_depart = False
            tours_finis += 1
            journal(f"[pilote] tour {tours_finis} termine")
            if tours_finis == TOURS_FTG:
                # carte completee pendant les tours en FTG : on la fige et on
                # recalcule la trajectoire en arriere-plan
                pilote.carte_continue = False
                set_vitesse_m_s(0)
                if not pilote.calcul_en_cours and calcul_attente is None:
                    if pilote.demarrer_calcul():
                        calcul_attente = "ftg"
                journal("[pilote] calcul de la trajectoire optimale...")
    sur_trajectoire = pilote.traj is not None and tours_finis >= TOURS_FTG

    if modeAuto:
        if pilote.phase == CALCUL:
            # calcul en arriere-plan : la voiture reste arretee
            set_vitesse_m_s(0)
            if calcul_attente is None and not pilote.calcul_en_cours:
                if pilote.demarrer_calcul():
                    calcul_attente = "initial"
            conduite = "CALCUL"
        elif pilote.phase == COURSE and sur_trajectoire and temps_s < evitement_jusqua:
            # obstacle hors carte devant (autre voiture) : Follow The Gap pour
            # le contourner, puis retour sur la trajectoire
            conduite = "FOLLOW THE GAP"
            conduite_follow_the_gap(VITESSE_CARTOGRAPHIE_MAX)
            en_evitement = True
        elif pilote.phase == COURSE and sur_trajectoire:
            if en_evitement:
                en_evitement = False
                pilote.reinitialiser_suivi()
            conduite = "PURE PURSUIT"   # suivi de la trajectoire (commande_course)
            vitesse_m_s, angle_degre = pilote.commande_course(vitesse_mesuree_m_s)
            derniere_cmd = (vitesse_m_s, math.radians(angle_degre))
            set_direction_degre(angle_degre)
            set_vitesse_m_s(vitesse_m_s)
        else:   # CARTOGRAPHIE, tours en FTG, ou SECOURS (localisation perdue)
            conduite = "FOLLOW THE GAP"
            conduite_follow_the_gap(VITESSE_CARTOGRAPHIE_MAX)

    # diagnostic fin (chaque pas) : reponse reelle de la direction et de la vitesse
    if sur_trajectoire and len(diag_fin) < 1500:
        diag_fin.append([temps_s, derniere_cmd[1], -driver.getSteeringAngle(),
                         derniere_cmd[0], vitesse_mesuree_m_s,
                         *(pose_vraie_lidar() if NOEUD_VOITURE is not None else [np.nan] * 3)])
        if len(diag_fin) == 1500:
            np.save(os.path.join(DOSSIER, "diag_fin.npy"), np.array(diag_fin))

    if pilote.phase != phase_precedente or pilote.message:
        if pilote.message:
            journal("[pilote] " + pilote.message)
            pilote.message = ""
        if pilote.phase != phase_precedente:
            journal(f"[pilote] phase : {pilote.phase}")
        phase_precedente = pilote.phase
    if modeAuto and temps_s - temps_dernier_affichage_s > 1.0:
        temps_dernier_affichage_s = temps_s
        x, y, th = pilote.arriere()
        vj = pose_vraie_lidar()
        journal(f"[pilote] t={temps_s:6.1f} s  {pilote.phase:<12} tour {tours_finis + 1} "
              f"{'TRAJ' if sur_trajectoire else 'FTG '} x={x:+.2f} y={y:+.2f} "
              f"cap={math.degrees(th):+.0f}°  v={vitesse_mesuree_m_s:.2f} m/s  "
              f"score={pilote.slam.score:.2f}  ftg(angle,v)={dernier_ftg[0]:+.1f},{dernier_ftg[1]:.2f}"
              f"  front={distance_m:.2f}  echelle_v={pilote.echelle_v:.2f}"
              + (f"  ERREUR={math.hypot(*(pilote.pose[:2] - vj[:2])):.2f} m "
                 f"{math.degrees((pilote.pose[2] - vj[2] + math.pi) % (2 * math.pi) - math.pi):+.0f}°"
                 if vj is not None else "")
              + (f"  parcouru={pilote.dist_parcourue:.1f} m"
                 if pilote.phase == CARTOGRAPHIE else ""))

    envoyer_etat()
