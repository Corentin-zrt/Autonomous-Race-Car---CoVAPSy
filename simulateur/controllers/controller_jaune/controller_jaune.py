# Copyright 1996-2022 Cyberbotics Ltd.
#
# Controle de la voiture TT-02 simulateur CoVAPSy pour Webots 2023b
# Inspiré de vehicle_driver_altino controller
# Kévin Hoarau, Anthony Juton, Bastien Lhopitallier, Martin Raynaud
# août 2023
#
# Version "Follow The Gap" classique, avec garde-fous anti demi-tour,
# + trajectoire optimale (projet PSC) :
#   1. tour de cartographie en Follow The Gap pendant que le SLAM fait la carte,
#   2. calcul de la trajectoire optimale et du profil de vitesse sur la carte,
#   3. course : localisation sur la carte + suivi de la trajectoire.
# Voir pilote_circuit.py. Version d'origine : controller_jaune_original_ftg.py.bak

from vehicle import Driver
from controller import Lidar
import math
import os
import numpy as np

from pilote_circuit import (PiloteCircuit, CARTOGRAPHIE, CALCUL, COURSE,
                            SECOURS)

driver = Driver()

basicTimeStep = int(driver.getBasicTimeStep())
sensorTimeStep = 4 * basicTimeStep

# Lidar
lidar = Lidar("RpLidarA2")
lidar.enable(sensorTimeStep)
lidar.enablePointCloud()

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
# Parametres du TTC (Time To Collision)
# ----------------------------------------------------------------------
DEMI_ANGLE_TTC_DEGRE = 12
TTC_ARRET_S = 1.2
TTC_REDEMARRAGE_S = 2.0
DISTANCE_ARRET_M = 0.35

distance_frontale_precedente_m = None
temps_mesure_precedente_s = None
temps_derniere_trame_s = -sensorTimeStep / 1000.0
ttc_s = float("inf")
arret_ttc = False

# ----------------------------------------------------------------------
# Parametres du Follow The Gap
# ----------------------------------------------------------------------
# ANTI DEMI-TOUR : on n'analyse QUE le demi-plan avant, et meme un peu moins.
# Les rayons situes sur les cotes / a l'arriere ne sont jamais consideres,
# donc aucun "gap" ne peut se trouver derriere la voiture.
FOV_DEMI_DEGRE = 80        # on regarde de -75 deg a +75 deg

DISTANCE_MAX_MM = 4000       # on sature les mesures (evite qu'un gap lointain domine)
RAYON_BULLE_MM = 250         # demi-largeur de la voiture + marge de securite
SEUIL_LIBRE_MM = 700         # en dessous, un rayon n'est pas "libre"
LARGEUR_GAP_MIN_DEG = 8      # un gap plus etroit est ignore
LISSAGE = 5                  # fenetre de la moyenne glissante (impair)

KP_DIRECTION = 0.5           # angle_direction = KP * angle_du_gap
VARIATION_MAX_DIRECTION = 20  # degres max de variation de consigne par trame

# Marche arriere (ligne droite uniquement, jamais de demi-tour)
DUREE_RECUL_S = 0.8
temps_fin_recul_s = -1.0
angle_precedent_degre = 0.0


def distance_frontale_m(donnees_lidar_m):
    """Distance robuste dans un secteur de +/- DEMI_ANGLE_TTC_DEGRE."""
    secteur = (list(donnees_lidar_m[:DEMI_ANGLE_TTC_DEGRE + 1]) +
               list(donnees_lidar_m[-DEMI_ANGLE_TTC_DEGRE:]))
    mesures_valides = [d for d in secteur if np.isfinite(d) and 0.1 < d < 12.0]
    if not mesures_valides:
        return float("inf")

    # Le percentile 20 ignore mieux les rayons aberrants qu'un minimum brut,
    # tout en restant sensible a un obstacle frontal relativement etroit.
    return float(np.percentile(mesures_valides, 20))


def calculer_ttc(distance_m, temps_s):
    """Calcule distance / vitesse de rapprochement entre deux trames Lidar."""
    global distance_frontale_precedente_m, temps_mesure_precedente_s

    resultat = float("inf")
    if (distance_frontale_precedente_m is not None and
            temps_mesure_precedente_s is not None and
            np.isfinite(distance_m) and
            np.isfinite(distance_frontale_precedente_m)):
        dt = temps_s - temps_mesure_precedente_s
        if dt > 0:
            vitesse_rapprochement_m_s = (
                distance_frontale_precedente_m - distance_m) / dt
            if vitesse_rapprochement_m_s > 0.05:
                resultat = distance_m / vitesse_rapprochement_m_s

    distance_frontale_precedente_m = distance_m
    temps_mesure_precedente_s = temps_s
    return resultat


def set_vitesse_m_s(vitesse_m_s):
    speed = vitesse_m_s * 3.6
    if speed > maxSpeed:
        speed = maxSpeed
    if speed < 0:
        speed = 0
    driver.setCruisingSpeed(speed)


def set_direction_degre(angle_degre):
    if angle_degre > maxangle_degre:
        angle_degre = maxangle_degre
    elif angle_degre < -maxangle_degre:
        angle_degre = -maxangle_degre
    angle = -angle_degre * 3.14 / 180
    driver.setSteeringAngle(angle)


def recule():  # sur la voiture réelle, il y a un stop puis un recul pendant 1s.
    driver.setCruisingSpeed(-1)


# ----------------------------------------------------------------------
# Follow The Gap
# ----------------------------------------------------------------------
def follow_the_gap(tableau_mm):
    """
    Renvoie (angle_cible_degre, largeur_gap_degre, distance_min_mm).
    angle_cible_degre est dans [-FOV_DEMI_DEGRE, +FOV_DEMI_DEGRE] : il ne peut
    donc jamais pointer vers l'arriere.
    Si aucun gap n'est exploitable, angle_cible_degre vaut None.
    Convention d'angle identique au programme d'origine : un angle positif
    correspond aux indices positifs du tableau (ex. tableau_lidar_mm[60]).
    """
    angles = np.arange(-FOV_DEMI_DEGRE, FOV_DEMI_DEGRE + 1)
    tab = np.asarray(tableau_mm, dtype=float)
    dist = tab[angles % 360]

    # 0 = rayon invalide ou hors portee (>20 m) : on le considere comme tres loin
    dist = np.where(dist <= 0, DISTANCE_MAX_MM, dist)
    dist = np.minimum(dist, DISTANCE_MAX_MM)

    # Lissage (moyenne glissante, bords replies)
    demi = LISSAGE // 2
    if demi > 0:
        pad = np.pad(dist, demi, mode="edge")
        dist = np.convolve(pad, np.ones(LISSAGE) / LISSAGE, mode="valid")

    # 1) Point le plus proche
    i_min = int(np.argmin(dist))
    d_min = float(dist[i_min])

    # 2) Bulle de securite autour du point le plus proche
    demi_bulle_deg = np.degrees(np.arctan2(RAYON_BULLE_MM, max(d_min, 1.0)))
    demi_bulle_idx = int(np.ceil(demi_bulle_deg))
    libre = dist > SEUIL_LIBRE_MM
    libre[max(0, i_min - demi_bulle_idx):i_min + demi_bulle_idx + 1] = False

    # 3) Recherche du plus grand gap (suite de rayons libres consecutifs)
    meilleur_debut, meilleure_longueur = None, 0
    debut = None
    for i, est_libre in enumerate(np.append(libre, False)):
        if est_libre and debut is None:
            debut = i
        elif not est_libre and debut is not None:
            longueur = i - debut
            if longueur > meilleure_longueur:
                meilleur_debut, meilleure_longueur = debut, longueur
            debut = None

    if meilleur_debut is None or meilleure_longueur < LARGEUR_GAP_MIN_DEG:
        return None, 0, d_min

    # 4) Point cible : on pondere par la distance pour viser le "milieu"
    #    du gap en privilegiant la zone la plus degagee.
    debut_g = meilleur_debut
    fin_g = meilleur_debut + meilleure_longueur
    idx_gap = np.arange(debut_g, fin_g)
    poids = dist[debut_g:fin_g] ** 2
    i_cible = float(np.sum(idx_gap * poids) / np.sum(poids))
    angle_cible = float(np.interp(i_cible, np.arange(len(angles)), angles))

    # Securite supplementaire : jamais au-dela du champ de vision autorise
    angle_cible = max(-FOV_DEMI_DEGRE, min(FOV_DEMI_DEGRE, angle_cible))
    return angle_cible, meilleure_longueur, d_min


# ----------------------------------------------------------------------
# Trajectoire optimale (PSC)
# ----------------------------------------------------------------------
VITESSE_CARTOGRAPHIE_MAX = 1.2   # m/s pendant le tour de cartographie
TTC_URGENCE_COURSE_S = 0.4       # en course : arret seulement si TTC < 0,4 s
REUTILISER_CARTE = True          # recharge carte + trajectoire d'un run precedent
AVANCE_LIDAR_M = 0.20            # lidar 20 cm devant l'essieu arriere (proto)
DOSSIER = os.path.dirname(os.path.abspath(__file__))

pilote = PiloteCircuit(DOSSIER, empattement=0.257, avance_lidar=AVANCE_LIDAR_M,
                       braquage_max_deg=maxangle_degre,
                       reutiliser=REUTILISER_CARTE)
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
        print("[pilote] convention lidar verifiee (k=0 devant, sens horaire)")
    return True


def conduite_follow_the_gap(temps_s, vitesse_max):
    """Bloc Follow The Gap d'origine (inchange), vitesse plafonnee."""
    global temps_fin_recul_s, angle_precedent_degre
    angle_gap, largeur_gap, d_min_mm = follow_the_gap(tableau_lidar_mm)

    # --- Marche arriere en cours : toujours roues droites -----------
    if temps_s < temps_fin_recul_s:
        set_direction_degre(0)
        recule()

    # --- Aucun gap exploitable ou obstacle colle : on recule droit ---
    elif angle_gap is None or d_min_mm < 150:
        temps_fin_recul_s = temps_s + DUREE_RECUL_S
        angle_precedent_degre = 0.0
        set_direction_degre(0)
        recule()

    # --- Conduite normale ------------------------------------------
    else:
        consigne = KP_DIRECTION * angle_gap
        ecart = consigne - angle_precedent_degre
        ecart = max(-VARIATION_MAX_DIRECTION, min(VARIATION_MAX_DIRECTION, ecart))
        angle_degre = angle_precedent_degre + ecart
        angle_precedent_degre = angle_degre
        set_direction_degre(angle_degre)

        distance_avant_m = distance_frontale_m(donnees_lidar_brutes)
        if not np.isfinite(distance_avant_m):
            distance_avant_m = 4.0
        vitesse_m_s = 0.5 + 0.3 * min(distance_avant_m, 3.0)
        vitesse_m_s *= 1.0 - 0.4 * min(abs(angle_degre) / maxangle_degre, 1.0)
        vitesse_m_s = min(vitesse_m_s, vitesse_max)
        if arret_ttc:
            vitesse_m_s = 0.0
        set_vitesse_m_s(vitesse_m_s)


# mode auto desactive
modeAuto = False
print("cliquer sur la vue 3D pour commencer")
print("a : mode auto, n : stop, c : refaire la cartographie, "
      "p / m : +/- 10 % de vitesse sur la trajectoire")
temps_dernier_affichage_s = 0.0
distance_m = float("inf")
phase_precedente = None

while driver.step() != -1:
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
                     basicTimeStep / 1000.0)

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
        ttc_s = calculer_ttc(distance_m, temps_s)
        temps_derniere_trame_s = temps_s

        if distance_m <= DISTANCE_ARRET_M or ttc_s <= TTC_ARRET_S:
            arret_ttc = True
        elif distance_m > DISTANCE_ARRET_M and ttc_s > TTC_REDEMARRAGE_S:
            arret_ttc = False

        if not convention_verifiee:
            convention_verifiee = verifier_convention(donnees_lidar_brutes)
        # SLAM : seulement en mode auto (voiture a l'arret sinon)
        if modeAuto or pilote.phase != CARTOGRAPHIE:
            pilote.nouveau_scan(points_lidar(donnees_lidar_brutes))

    if not modeAuto:
        set_direction_degre(0)
        set_vitesse_m_s(0)

    if modeAuto:
        if pilote.phase == CALCUL:
            set_vitesse_m_s(0)
            pilote.calculer_trajectoire()
        elif pilote.phase == COURSE:
            vitesse_m_s, angle_degre = pilote.commande_course(vitesse_mesuree_m_s)
            # sur la trajectoire, les murs sont normalement "en face" dans les
            # virages : on ne garde que l'arret d'urgence (obstacle tres proche
            # ou collision imminente, ex. autre voiture)
            if distance_m <= DISTANCE_ARRET_M or ttc_s <= TTC_URGENCE_COURSE_S:
                vitesse_m_s = 0.0
            set_direction_degre(angle_degre)
            set_vitesse_m_s(vitesse_m_s)
        else:   # CARTOGRAPHIE ou SECOURS (localisation perdue)
            conduite_follow_the_gap(temps_s, VITESSE_CARTOGRAPHIE_MAX)

    if pilote.phase != phase_precedente or pilote.message:
        if pilote.message:
            print("[pilote]", pilote.message)
            pilote.message = ""
        if pilote.phase != phase_precedente:
            print(f"[pilote] phase : {pilote.phase}")
        phase_precedente = pilote.phase
    if modeAuto and temps_s - temps_dernier_affichage_s > 2.0:
        temps_dernier_affichage_s = temps_s
        x, y, th = pilote.arriere()
        print(f"[pilote] t={temps_s:6.1f} s  {pilote.phase:<12} x={x:+.2f} y={y:+.2f} "
              f"cap={math.degrees(th):+.0f}°  v={vitesse_mesuree_m_s:.2f} m/s  "
              f"score={pilote.slam.score:.2f}"
              + (f"  parcouru={pilote.dist_parcourue:.1f} m"
                 if pilote.phase == CARTOGRAPHIE else ""))
