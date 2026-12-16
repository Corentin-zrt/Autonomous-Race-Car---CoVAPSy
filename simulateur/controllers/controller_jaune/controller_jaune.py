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
# Voir pilote_circuit.py. Version d'origine : controller_jaune_original_ftg.py.bak

from vehicle import Driver
from controller import Lidar
import math
import os
import time
import numpy as np

from pilote_circuit import (PiloteCircuit, CARTOGRAPHIE, CALCUL, COURSE,
                            SECOURS)
from telemetrie import Telemetrie

driver = Driver()

basicTimeStep = int(driver.getBasicTimeStep())
sensorTimeStep = 4 * basicTimeStep

# Lidar
lidar = Lidar("RpLidarA2")
lidar.enable(sensorTimeStep)
lidar.enablePointCloud()

# gyroscope : cap de l'odometrie
gyro = driver.getDevice("gyro")
if gyro:
    gyro.enable(basicTimeStep)

# clavier
keyboard = driver.getKeyboard()
keyboard.enable(sensorTimeStep)

# vitesse en km/h
speed = 0
maxSpeed = 28  # km/h

# angle de la direction
angle = 0
maxangle_degre = 20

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
    secteur = (list(donnees_lidar_m[:DEMI_ANGLE_FRONTAL_DEGRE + 1]) +
               list(donnees_lidar_m[-DEMI_ANGLE_FRONTAL_DEGRE:]))
    mesures_valides = [d for d in secteur if np.isfinite(d) and 0.1 < d < 12.0]
    if not mesures_valides:
        return float("inf")

    # Le percentile 20 ignore mieux les rayons aberrants qu'un minimum brut,
    # tout en restant sensible a un obstacle frontal relativement etroit.
    return float(np.percentile(mesures_valides, 20))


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
    angle = -angle_degre * 3.14 / 180
    driver.setSteeringAngle(angle)


def follow_the_gap(donnees_lidar):
    """donnees_lidar : distances en m, indice i = angle +i deg (0 devant, > 0 a
    gauche). Renvoie (angle_degre, vitesse_m_s) : moyenne des angles ponderee
    par la distance^1.5 (on braque vers la ou c'est le plus degage), vitesse
    proportionnelle a la distance devant."""
    poids = donnees_lidar ** 1.5
    somme_poids = np.sum(poids[0:90]) + np.sum(poids[270:359])
    if somme_poids <= 0:
        return 0.0, 0.5
    angle_degre = np.sum(ANGLESFTG * poids) / somme_poids
    vitesse_m_s = max(0.7 * donnees_lidar[0], 0.5)
    return angle_degre, vitesse_m_s


# ----------------------------------------------------------------------
# Trajectoire optimale (PSC)
# ----------------------------------------------------------------------
VITESSE_CARTOGRAPHIE_MAX = 1.2   # m/s pendant le tour de cartographie
FTG_SEUL = True                  # True : Follow The Gap conduit tout le temps
                                 # (trajectoire optimale ignoree)
REUTILISER_CARTE = not FTG_SEUL  # recharge carte + trajectoire d'un run precedent
                                 # (en FTG seul : nouvelle carte a chaque run)
AVANCE_LIDAR_M = 0.20            # lidar 20 cm devant l'essieu arriere (proto)
DOSSIER = os.path.dirname(os.path.abspath(__file__))

pilote = PiloteCircuit(DOSSIER, empattement=0.257, avance_lidar=AVANCE_LIDAR_M,
                       braquage_max_deg=maxangle_degre,
                       reutiliser=REUTILISER_CARTE,
                       facteur_roues=1.069,   # mesure au GPS dans Webots R2023b
                       retard_lidar=0.08)     # s, mesure en comparant les scans aux murs
if pilote.message:
    print("[pilote]", pilote.message)

N_LIDAR = lidar.getHorizontalResolution()
# Convention du programme d'origine : rayon k a l'angle -k * 360/N (sens
# horaire, k = 0 devant). Verifiee au 1er scan avec le nuage de points.
ANGLES_LIDAR = -np.arange(N_LIDAR) * 2 * np.pi / N_LIDAR
convention_verifiee = False


def points_lidar(brut):
    """Impacts (N,2) dans le repere lidar (x avant, y gauche), sans la carrosserie."""
    r = np.asarray(brut[:N_LIDAR], dtype=float)
    ok = np.isfinite(r) & (r > 0.12) & (r < 11.5)
    pts = np.stack([r[ok] * np.cos(ANGLES_LIDAR[ok]),
                    r[ok] * np.sin(ANGLES_LIDAR[ok])], 1)
    carrosserie = (pts[:, 0] > -0.35) & (pts[:, 0] < 0.20) & (np.abs(pts[:, 1]) < 0.13)
    return pts[~carrosserie]


def verifier_convention(brut):
    """Compare les angles supposes a ceux du nuage de points Webots."""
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
    e = np.angle(np.mean(np.exp(1j * np.array(ecarts))))
    if abs(e) > math.radians(5):
        print(f"[pilote] /!\\ nuage de points lidar decale de {math.degrees(e):.0f} deg "
              "par rapport a la convention du controleur : verifier ANGLES_LIDAR")
    else:
        journal("[pilote] convention lidar verifiee (k=0 devant, sens horaire)")
    return True


def conduite_follow_the_gap(vitesse_max):
    """Follow The Gap simplifie, vitesse plafonnee pendant la cartographie."""
    global dernier_ftg
    donnees_lidar = np.asarray(tableau_lidar_mm, dtype=float) / 1000.0
    angle_degre, vitesse_m_s = follow_the_gap(donnees_lidar)
    dernier_ftg = (angle_degre, vitesse_m_s)
    # tableau : angle > 0 = gauche, et set_direction_degre(> 0) braque a gauche
    # (dans setCommands(-angle, v), le signe - correspond a la convention
    # Webots, ou un angle de braquage > 0 tourne a droite)
    set_direction_degre(angle_degre)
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
    vitesse_mesuree_m_s = driver.getCurrentSpeed() / 3.6
    pilote.odometrie(vitesse_mesuree_m_s, -driver.getSteeringAngle(),
                     basicTimeStep / 1000.0,
                     lacet=gyro.getValues()[2] if gyro else None)

    # acquisition des donnees du lidar
    donnees_lidar_brutes = lidar.getRangeImage()
    for i in range(360):
        indice_lidar = (-i) % 360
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
        points = points_lidar(donnees_lidar_brutes)
        if modeAuto or pilote.phase != CARTOGRAPHIE:
            pilote.nouveau_scan(points)
        telemetrie.scan(temps_s, points, N_LIDAR)
        if pilote.phase == CALCUL:
            envoyer_etat()      # la simulation se fige pendant le calcul : prevenir avant

    if not modeAuto:
        set_direction_degre(0)
        set_vitesse_m_s(0)

    if modeAuto and FTG_SEUL:
        if pilote.phase == CALCUL:
            # fin du premier tour : sauvegarde carte SLAM + trajectoire,
            # puis le Follow The Gap continue de conduire
            set_vitesse_m_s(0)
            pilote.calculer_trajectoire()
        conduite = "FOLLOW THE GAP"
        conduite_follow_the_gap(VITESSE_CARTOGRAPHIE_MAX)
    elif modeAuto:
        if pilote.phase == CALCUL:
            set_vitesse_m_s(0)
            pilote.calculer_trajectoire()
        elif pilote.phase == COURSE:
            conduite = "PURE PURSUIT"
            vitesse_m_s, angle_degre = pilote.commande_course(vitesse_mesuree_m_s)
            set_direction_degre(angle_degre)
            set_vitesse_m_s(vitesse_m_s)
        else:   # CARTOGRAPHIE ou SECOURS (localisation perdue)
            conduite = "FOLLOW THE GAP"
            conduite_follow_the_gap(VITESSE_CARTOGRAPHIE_MAX)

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
        journal(f"[pilote] t={temps_s:6.1f} s  {pilote.phase:<12} x={x:+.2f} y={y:+.2f} "
              f"cap={math.degrees(th):+.0f}°  v={vitesse_mesuree_m_s:.2f} m/s  "
              f"score={pilote.slam.score:.2f}  ftg(angle,v)={dernier_ftg[0]:+.1f},{dernier_ftg[1]:.2f}"
              f"  front={distance_m:.2f}"
              + (f"  parcouru={pilote.dist_parcourue:.1f} m"
                 if pilote.phase == CARTOGRAPHIE else ""))

    envoyer_etat()
