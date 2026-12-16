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
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np

TOPIC_SCAN = b"scan"
TOPIC_IMU = b"imu"
DEFAULT_PORT = 5555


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


def decode(frames):
    """Décode un message multipart ZeroMQ -> Scan | Imu | None (message inconnu ou corrompu)."""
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
    except Exception:
        return None
    return None
