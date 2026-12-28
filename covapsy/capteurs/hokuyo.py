# -*- coding: utf-8 -*-
"""Pilote SCIP 2.0 minimal pour lidar Hokuyo UTM-30LX-EW (socket TCP).

Extrait du script historique `lidar/hokuyo_live.py` pour être réutilisable par
l'adaptateur matériel réel (`covapsy.materiel.reel`).
"""

import math
import socket
import time

import numpy as np


class ScipError(Exception):
    pass


class HokuyoSCIP:
    def __init__(self, ip="192.168.0.10", port=10940, timeout=3.0):
        self.ip, self.port = ip, port
        self.sock = socket.create_connection((ip, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self._buf = b""
        # Paramètres par défaut d'un UTM-30LX (écrasés par la commande PP)
        self.params = {"DMIN": 23, "DMAX": 60000, "ARES": 1440,
                       "AMIN": 0, "AMAX": 1080, "AFRT": 540, "SCAN": 2400}

    # ---- bas niveau -------------------------------------------------------
    @staticmethod
    def _checksum(data: bytes) -> int:
        return (sum(data) & 0x3F) + 0x30

    def _send(self, cmd: str):
        self.sock.sendall(cmd.encode("ascii") + b"\n")

    def _read_block(self) -> list:
        """Lit une réponse complète (terminée par une ligne vide)."""
        while b"\n\n" not in self._buf:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("Connexion fermée par le lidar")
            self._buf += chunk
        block, self._buf = self._buf.split(b"\n\n", 1)
        return block.split(b"\n")

    def _command(self, cmd: str) -> list:
        self._send(cmd)
        lines = self._read_block()
        if len(lines) < 2:
            raise ScipError(f"Réponse invalide à {cmd}: {lines}")
        status = lines[1][:2].decode()
        if status not in ("00", "02"):   # 02 = laser déjà allumé, sans gravité
            raise ScipError(f"{cmd} -> statut {status}")
        return lines

    @staticmethod
    def _decode(data: bytes, nbytes: int) -> np.ndarray:
        """Décodage SCIP : chaque caractère porte 6 bits (valeur - 0x30)."""
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64) - 0x30
        n = len(arr) // nbytes
        arr = arr[: n * nbytes].reshape(n, nbytes)
        out = np.zeros(n, dtype=np.int64)
        for k in range(nbytes):
            out = (out << 6) | arr[:, k]
        return out

    # ---- haut niveau ------------------------------------------------------
    def setup(self):
        # Arrête une éventuelle acquisition laissée en cours, vide le tampon
        self._send("QT")
        time.sleep(0.2)
        self.sock.settimeout(0.3)
        try:
            while self.sock.recv(65536):
                pass
        except socket.timeout:
            pass
        self.sock.settimeout(3.0)
        self._buf = b""
        # Lecture des paramètres du capteur
        for line in self._command("PP")[2:]:
            txt = line.decode(errors="ignore")
            if ":" in txt and ";" in txt:
                key, val = txt.split(":", 1)
                val = val.split(";", 1)[0]
                if val.isdigit():
                    self.params[key] = int(val)
        self._command("BM")   # allume le laser

    def start_continuous(self, cluster=1):
        """MD : mesures en continu (00 = scans infinis)."""
        p = self.params
        self._cluster = cluster
        cmd = f"MD{p['AMIN']:04d}{p['AMAX']:04d}{cluster:02d}000"
        self._command(cmd)   # premier accusé « 00 »

    def read_scan(self):
        """Renvoie (timestamp_ms, angles_rad, distances_mm) pour un scan."""
        while True:
            lines = self._read_block()
            if len(lines) >= 3 and lines[1][:2] == b"99":
                break
            if len(lines) >= 2 and lines[1][:2] not in (b"00", b"99"):
                raise ScipError(f"Statut inattendu : {lines[1]!r}")
        ts = int(self._decode(lines[2][:4], 4)[0])
        data = b""
        for line in lines[3:]:
            payload, csum = line[:-1], line[-1]
            if self._checksum(payload) != csum:
                raise ScipError("Checksum invalide")
            data += payload
        dist = self._decode(data, 3)
        p = self.params
        steps = p["AMIN"] + np.arange(len(dist)) * self._cluster
        angles = (steps - p["AFRT"]) * 2 * math.pi / p["ARES"]
        return ts, angles, dist

    def close(self):
        try:
            self._send("QT")
            time.sleep(0.05)
        except OSError:
            pass
        self.sock.close()


