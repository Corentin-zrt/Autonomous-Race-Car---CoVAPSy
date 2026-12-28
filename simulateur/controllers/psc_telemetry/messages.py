"""Protocole de messages entre la source (Webots, Pi, faux éditeur) et le dashboard.

Transport : ZeroMQ PUB/SUB, messages multipart [topic, en-tête JSON, charge utile binaire].

Conventions (identiques en simulation et en réel) :
    - repère voiture : x vers l'avant, y vers la gauche, z vers le haut
    - angles en DEGRÉS, 0° = devant, positif = vers la gauche (sens trigonométrique)
    - distances en mètres, accélérations en m/s², vitesses de rotation en deg/s
    - t  : horloge de la source (temps simulé Webots, ou horloge monotone du Pi)
    - tw : horloge murale (time.time()) à l'envoi, uniquement pour estimer la latence

Topic b"scan" : en-tête {"t","tw","seq","a0","da","n"} + float32[n] (mètres, NaN = pas d'écho)
Topic b"imu"  : en-tête {"t","tw","seq","acc":[ax,ay,az],"gyr":[gx,gy,gz]} + charge vide
Topic b"etat" : en-tête {"t","tw","seq","auto","phase","conduite","val":{...},"extra":{...}} + charge vide
                val = grandeurs de CHAMPS_ETAT (absente ou null = inconnue), extra = métriques libres
Topic b"carte": en-tête {"t","tw","seq","res","ox","oy","h","w"} + uint8[h*w], 1re ligne = bas,
                255 = occupé, 0 = libre, 128 = inconnu (repère carte du SLAM)
Topic b"traj" : en-tête {"t","tw","seq","n","longueur","temps"} + float32[n*5] (s, x, y, v, courbure) ;
                n = 0 : plus de trajectoire (cartographie relancée)
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field

import numpy as np

TOPIC_SCAN = b"scan"
TOPIC_IMU = b"imu"
TOPIC_ETAT = b"etat"
TOPIC_CARTE = b"carte"
TOPIC_TRAJ = b"traj"
DEFAULT_PORT = 5555

# Grandeurs du message « etat » : nom -> description. Pour en ajouter une : une ligne ici + la remplir
# à l'émission ; l'enregistrement et le replay suivent automatiquement.
CHAMPS_ETAT = {
    "v": "vitesse mesurée (codeurs des roues) [m/s]",
    "v_cons": "consigne de vitesse envoyée [m/s]",
    "v_prof": "profil de vitesse optimal au point courant, avant facteur [m/s]",
    "courbure_prof": "courbure de la trajectoire au point courant [1/m]",
    "longueur_traj": "longueur de la trajectoire chargée [m]",
    "temps_theorique": "temps au tour théorique du profil de vitesse [s]",
    "calcul_en_cours": "1 si le calcul de trajectoire tourne en arrière-plan [0/1]",
    "scans_rejetes": "nombre de scans rejetés par le SLAM/localisation [-]",
    "facteur": "facteur appliqué au profil de vitesse [-]",
    "braq": "angle de braquage réel, moyenne des deux roues avant [deg], + = gauche",
    "braq_cons": "consigne de braquage envoyée [deg], + = gauche",
    "braq_prof": "braquage théorique de la trajectoire au point courant [deg]",
    "braq_max": "butée de braquage [deg]",
    "x": "position de l'essieu arrière dans la carte [m]",
    "y": "position de l'essieu arrière dans la carte [m]",
    "cap": "cap dans la carte [deg]",
    "lidar_x": "avance du lidar sur l'essieu arrière [m]",
    "score": "qualité du recalage du SLAM [0-1]",
    "score_min": "score sous lequel la localisation est jugée mauvaise [0-1]",
    "s": "abscisse curviligne sur la trajectoire [m]",
    "e_lat": "écart latéral à la trajectoire [m], + = voiture à gauche",
    "e_cap": "écart de cap à la trajectoire [deg]",
    "cible_x": "point visé par le pure pursuit [m]",
    "cible_y": "point visé par le pure pursuit [m]",
    "a_lat": "accélération latérale estimée (modèle bicyclette) [m/s²]",
    "a_long": "accélération longitudinale estimée (dérivée de v) [m/s²]",
    "a_lat_max": "accélération latérale max du profil de vitesse [m/s²]",
    "d_avant": "distance au premier obstacle devant le lidar [m]",
    "ttc": "temps avant collision, obstacle supposé fixe [s]",
    "tour": "numéro du tour en cours (1 = premier tour de course)",
    "t_tour": "temps du tour en cours [s]",
    "t_dernier": "temps du dernier tour [s]",
    "t_meilleur": "meilleur temps au tour [s]",
    "dist": "distance parcourue [m]",
    "calcul_ms": "temps de calcul du contrôleur pour ce pas [ms]",
    "pas_ms": "pas de temps de la simulation [ms]",
    "temps_reel": "vitesse de la simulation / temps réel [-]",
}


@dataclass
class Scan:
    t: float
    tw: float
    seq: int
    angles: np.ndarray  # degrés, float32
    ranges: np.ndarray  # mètres, float32, NaN = pas d'écho


@dataclass
class Imu:
    t: float
    tw: float
    seq: int
    acc: tuple  # m/s²
    gyr: tuple  # deg/s


@dataclass
class Etat:
    """État complet de la voiture à un pas de temps. m["v"] -> valeur, NaN si inconnue."""
    t: float
    tw: float
    seq: int
    auto: bool
    phase: str      # phase du pilote (CARTOGRAPHIE, CALCUL, COURSE, SECOURS)
    conduite: str   # algorithme qui commande réellement la voiture
    val: dict
    extra: dict = field(default_factory=dict)

    def __getitem__(self, nom):
        return self.val.get(nom, math.nan)


@dataclass
class Carte:
    t: float
    tw: float
    seq: int
    res: float          # m par cellule
    ox: float           # coin bas-gauche (m)
    oy: float
    img: np.ndarray     # (h, w) uint8, ligne 0 = bas, 255 = occupé, 128 = inconnu


@dataclass
class Trajectoire:
    t: float
    tw: float
    seq: int
    longueur: float     # m, chemin fermé
    temps: float        # s, temps au tour théorique du profil (facteur 1)
    pts: np.ndarray     # (n, 5) float32 : s, x, y, v, courbure


@dataclass
class Reset:
    """Émis par le replay après un saut dans le temps : vider l'historique, recaler le yaw."""
    yaw: float = 0.0


def encode_scan(t, seq, a0, da, ranges, tw=None):
    r = np.asarray(ranges, dtype=np.float32)
    head = {"t": float(t), "tw": time.time() if tw is None else float(tw), "seq": int(seq),
            "a0": float(a0), "da": float(da), "n": int(r.size)}
    return [TOPIC_SCAN, json.dumps(head).encode(), r.tobytes()]


def encode_imu(t, seq, acc, gyr, tw=None):
    head = {"t": float(t), "tw": time.time() if tw is None else float(tw), "seq": int(seq),
            "acc": [float(v) for v in acc], "gyr": [float(v) for v in gyr]}
    return [TOPIC_IMU, json.dumps(head).encode(), b""]


def _fini(v):
    """float fini, ou None (NaN et inf n'existent pas en JSON)."""
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def encode_etat(t, seq, auto, phase, conduite, val, extra=None, tw=None):
    inconnus = set(val) - set(CHAMPS_ETAT)
    if inconnus:
        raise ValueError(f"champs absents de CHAMPS_ETAT : {sorted(inconnus)}")
    head = {"t": float(t), "tw": time.time() if tw is None else float(tw), "seq": int(seq),
            "auto": bool(auto), "phase": str(phase), "conduite": str(conduite),
            "val": {k: _fini(v) for k, v in val.items()},
            "extra": {str(k): _fini(v) for k, v in (extra or {}).items()}}
    return [TOPIC_ETAT, json.dumps(head).encode(), b""]


def encode_carte(t, seq, res, ox, oy, img, tw=None):
    img = np.ascontiguousarray(img, dtype=np.uint8)
    head = {"t": float(t), "tw": time.time() if tw is None else float(tw), "seq": int(seq),
            "res": float(res), "ox": float(ox), "oy": float(oy),
            "h": int(img.shape[0]), "w": int(img.shape[1])}
    return [TOPIC_CARTE, json.dumps(head).encode(), img.tobytes()]


def encode_traj(t, seq, pts, longueur=0.0, temps=0.0, tw=None):
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 5)
    head = {"t": float(t), "tw": time.time() if tw is None else float(tw), "seq": int(seq),
            "n": int(len(pts)), "longueur": float(longueur), "temps": float(temps)}
    return [TOPIC_TRAJ, json.dumps(head).encode(), pts.tobytes()]


def _nan(d):
    return {k: math.nan if v is None else float(v) for k, v in d.items()}


def decode(frames):
    """Décode un message multipart ZeroMQ -> Scan | Imu | Etat | Carte | Trajectoire,
    ou None (message inconnu ou corrompu)."""
    try:
        topic, head, payload = frames
        h = json.loads(head)
        if topic == TOPIC_SCAN:
            r = np.frombuffer(payload, dtype=np.float32)
            n = int(h["n"])
            if r.size != n:
                return None
            ang = (h["a0"] + h["da"] * np.arange(n)).astype(np.float32)
            return Scan(h["t"], h["tw"], h["seq"], ang, r)
        if topic == TOPIC_IMU:
            return Imu(h["t"], h["tw"], h["seq"], tuple(h["acc"]), tuple(h["gyr"]))
        if topic == TOPIC_ETAT:
            return Etat(h["t"], h["tw"], h["seq"], bool(h["auto"]), h["phase"], h["conduite"],
                        _nan(h["val"]), _nan(h["extra"]))
        if topic == TOPIC_CARTE:
            img = np.frombuffer(payload, dtype=np.uint8).reshape(int(h["h"]), int(h["w"]))
            return Carte(h["t"], h["tw"], h["seq"], h["res"], h["ox"], h["oy"], img)
        if topic == TOPIC_TRAJ:
            pts = np.frombuffer(payload, dtype=np.float32).reshape(int(h["n"]), 5)
            return Trajectoire(h["t"], h["tw"], h["seq"], h["longueur"], h["temps"], pts)
    except Exception:
        return None
    return None
