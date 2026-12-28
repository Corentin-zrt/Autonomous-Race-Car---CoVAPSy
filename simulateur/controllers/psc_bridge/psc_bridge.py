"""Pont Webots -> dashboard : publie le LiDAR (type Hokuyo UTM-30LX) et l'IMU (type BMI088) en ZeroMQ.

Utilisation :
    1. Copier le dossier `psc_bridge` dans  <ton_projet_webots>/controllers/
    2. Dans le robot Webots : champ `controller` = "psc_bridge"
    3. Installer pyzmq et numpy dans le Python utilisé par Webots (Tools > Preferences > Python command)
    4. Lancer la simulation, puis `python -m psc_telemetry` sur le PC.

Ce fichier est volontairement autonome (pas d'import du projet) : le format des messages est décrit
dans psc_telemetry/messages.py.
"""
import json
import math
import os
import time

import numpy as np
import zmq
from controller import Robot

# ------------------------------------------------------------------ réglages
PORT = int(os.environ.get("PSC_PORT", "5555"))
LIDAR_NAME = "RpLidarA2"         # champ `name` du nœud Lidar (la liste des devices est affichée si introuvable)
ACCEL_NAME = "accelerometer"     # champ `name` du nœud Accelerometer
GYRO_NAME = "gyro"               # champ `name` du nœud Gyro (optionnel : absent -> gyro publié à 0)
LIDAR_HZ = 10.0                  # RPLidar A2 simulé : ~10 Hz (Hokuyo UTM-30LX-EW réel : 25 Hz)
IMU_HZ = 100.0                   # BMI088 : on vise 100 Hz (limité par le pas de temps du monde)

# Webots range image : valeurs ordonnées de la GAUCHE vers la DROITE.
# Le dashboard attend des angles croissants (-fov/2 -> +fov/2, + = gauche) : on inverse le tableau.
REVERSE_SCAN = True

# Remise dans le repère voiture (x avant, y gauche, z haut) si le robot Webots est orienté autrement.
# Chaque ligne : (indice de l'axe Webots, signe). Identité par défaut.
AXES = ((0, 1.0), (1, 1.0), (2, 1.0))


def remap(v):
    return [s * v[i] for i, s in AXES]


def main():
    robot = Robot()
    dt_ms = int(robot.getBasicTimeStep())

    def get(name, optional=False):
        dev = robot.getDevice(name)
        if dev is None and not optional:
            names = [robot.getDeviceByIndex(i).getName() for i in range(robot.getNumberOfDevices())]
            raise RuntimeError(f"Device '{name}' introuvable. Devices du robot : {names}")
        return dev

    lidar, acc, gyr = get(LIDAR_NAME), get(ACCEL_NAME), get(GYRO_NAME, optional=True)
    if gyr is None:
        print(f"[psc_bridge] /!\\ pas de Gyro '{GYRO_NAME}' sur le robot : gyroscope publié à 0 "
              "(ajoute un nœud Gyro dans Webots pour avoir le cap et la vitesse de lacet).")
    k_lidar = max(1, round(1000.0 / LIDAR_HZ / dt_ms))
    k_imu = max(1, round(1000.0 / IMU_HZ / dt_ms))
    lidar.enable(k_lidar * dt_ms)
    acc.enable(k_imu * dt_ms)
    if gyr is not None:
        gyr.enable(k_imu * dt_ms)

    n = lidar.getHorizontalResolution()
    fov_deg = math.degrees(lidar.getFov())
    a0 = -fov_deg / 2.0
    # tour complet (RPLidar 360°) : n points répartis sur fov ; sinon, premier et dernier points aux bords
    da = fov_deg / n if fov_deg >= 359.0 else (fov_deg / (n - 1) if n > 1 else 0.0)
    rmin, rmax = lidar.getMinRange(), lidar.getMaxRange()
    print(f"[psc_bridge] pas={dt_ms} ms | LiDAR {n} pts, FOV {fov_deg:.0f}°, "
          f"{1000 / (k_lidar * dt_ms):.1f} Hz | IMU {1000 / (k_imu * dt_ms):.1f} Hz | port {PORT}")
    if k_imu * dt_ms != round(1000.0 / IMU_HZ):
        print("[psc_bridge] /!\\ pas de temps du monde trop grand pour l'IMU cible : "
              "baisse basicTimeStep (ex. 10 ms) pour approcher 100 Hz.")

    sock = zmq.Context.instance().socket(zmq.PUB)
    sock.bind(f"tcp://*:{PORT}")
    seq_scan = seq_imu = 0
    step = 0
    while robot.step(dt_ms) != -1:
        step += 1
        t = robot.getTime()
        if step % k_imu == 0:
            ax, ay, az = remap(acc.getValues())
            gx, gy, gz = ((math.degrees(v) for v in remap(gyr.getValues()))  # rad/s -> deg/s
                          if gyr is not None else (0.0, 0.0, 0.0))
            head = {"t": t, "tw": time.time(), "seq": seq_imu,
                    "acc": [ax, ay, az], "gyr": [gx, gy, gz]}
            sock.send_multipart([b"imu", json.dumps(head).encode(), b""], zmq.NOBLOCK)
            seq_imu += 1
        if step % k_lidar == 0:
            r = np.asarray(lidar.getRangeImage()[:n], dtype=np.float32)  # 1re couche
            r[~np.isfinite(r) | (r < rmin) | (r > rmax)] = np.nan       # pas d'écho -> NaN
            if REVERSE_SCAN:
                r = r[::-1]
            head = {"t": t, "tw": time.time(), "seq": seq_scan, "a0": a0, "da": da, "n": int(n)}
            sock.send_multipart([b"scan", json.dumps(head).encode(), r.tobytes()], zmq.NOBLOCK)
            seq_scan += 1


main()
