#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lecture / écriture des cartes d'occupation (même convention que slam2d.py).

Convention (identique à GridMap de slam2d.py)
---------------------------------------------
* tableau P[iy, ix] = probabilité d'occupation (0 = libre, 1 = obstacle,
  0.5 = inconnu), iy = 0 en BAS (affichage avec origin="lower") ;
* `resolution` = taille d'une cellule (m) ; `origin` = coin bas-gauche (m) ;
* affichage : imshow(P, cmap="gray_r", origin="lower", vmin=0, vmax=1)
  -> noir = obstacle, blanc = libre, gris = inconnu.

Format fichier (compatible ROS map_server)
------------------------------------------
* carte.png  : niveaux de gris, pixel = 255 * (1 - P)  (noir = occupé,
  blanc = libre, gris = inconnu), première ligne de l'image = haut de la carte ;
* carte.yaml : image, resolution, origin [x, y, theta], seuils.
"""

import os
import struct
import zlib

import numpy as np


def _png_gris(chemin, img):
    """PNG 8 bits niveaux de gris sans dépendance (utilisable dans Webots)."""
    h, w = img.shape
    brut = b"".join(b"\x00" + img[i].tobytes() for i in range(h))

    def bloc(type_, data):
        c = struct.pack(">I", len(data)) + type_ + data
        return c + struct.pack(">I", zlib.crc32(type_ + data) & 0xFFFFFFFF)

    with open(chemin, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(bloc(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)))
        f.write(bloc(b"IDAT", zlib.compress(brut, 9)))
        f.write(bloc(b"IEND", b""))


def sauver_carte(chemin_base, P, resolution, origin_xy):
    """Écrit chemin_base.png + chemin_base.yaml à partir de P[iy, ix]."""
    base = os.path.splitext(chemin_base)[0]
    dossier = os.path.dirname(os.path.abspath(base))
    if dossier:
        os.makedirs(dossier, exist_ok=True)
    img = np.round(255.0 * (1.0 - np.clip(P, 0, 1))).astype(np.uint8)
    _png_gris(base + ".png", np.ascontiguousarray(np.flipud(img)))
    with open(base + ".yaml", "w", encoding="utf-8") as f:
        f.write(f"image: {os.path.basename(base)}.png\n")
        f.write(f"resolution: {resolution:.6f}\n")
        f.write(f"origin: [{origin_xy[0]:.6f}, {origin_xy[1]:.6f}, 0.0]\n")
        f.write("negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    return base + ".png", base + ".yaml"


def sauver_carte_slam(gridmap, chemin_base):
    """Sauve une GridMap de slam2d.py (ex. slam.maps[0]) dans ce format."""
    return sauver_carte(chemin_base, gridmap.probability(), gridmap.res,
                        (gridmap.origin, gridmap.origin))


def _lire_yaml(chemin):
    meta = {}
    for ligne in open(chemin, encoding="utf-8"):
        ligne = ligne.split("#")[0].strip()
        if ":" not in ligne:
            continue
        k, v = (s.strip() for s in ligne.split(":", 1))
        if v.startswith("["):
            meta[k] = [float(t) for t in v.strip("[]").split(",")]
        else:
            try:
                meta[k] = float(v)
            except ValueError:
                meta[k] = v
    return meta


def charger_carte(chemin):
    """Charge carte.yaml (ou carte.png à côté d'un .yaml).

    Renvoie (P, resolution, origin_xy) avec P[iy, ix], iy = 0 en bas.
    """
    import matplotlib.image as mpimg
    base = os.path.splitext(chemin)[0]
    meta = _lire_yaml(base + ".yaml")
    png = os.path.join(os.path.dirname(base + ".yaml"), str(meta["image"]))
    img = mpimg.imread(png)
    if img.ndim == 3:
        img = img[..., 0]
    if img.dtype == np.uint8:
        img = img / 255.0
    P = 1.0 - np.flipud(img).astype(np.float64)
    if meta.get("negate", 0):
        P = 1.0 - P
    return P, float(meta["resolution"]), tuple(meta["origin"][:2])


def extent(P, resolution, origin_xy):
    """Étendue (xmin, xmax, ymin, ymax) pour imshow(origin="lower")."""
    ny, nx = P.shape
    x0, y0 = origin_xy
    return (x0, x0 + nx * resolution, y0, y0 + ny * resolution)
