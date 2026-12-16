# -*- coding: utf-8 -*-
"""
Écriture des cartes au format de PSC/trajectoire/carte_io.py (numpy seul).

carte.png  : niveaux de gris, pixel = 255 * (1 - P_occupation), 1re ligne = haut
carte.yaml : image, resolution, origin [x, y, 0] (format ROS map_server)
Lisible ensuite par PSC/trajectoire (charger_carte, afficher_trajectoire.py).
"""

import os
import struct
import zlib

import numpy as np


def _png_gris(chemin, img):
    """PNG 8 bits niveaux de gris, sans dépendance."""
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
    base = os.path.splitext(chemin_base)[0]
    img = np.round(255.0 * (1.0 - np.clip(P, 0, 1))).astype(np.uint8)
    _png_gris(base + ".png", np.ascontiguousarray(np.flipud(img)))
    with open(base + ".yaml", "w", encoding="utf-8") as f:
        f.write(f"image: {os.path.basename(base)}.png\n")
        f.write(f"resolution: {resolution:.6f}\n")
        f.write(f"origin: [{origin_xy[0]:.6f}, {origin_xy[1]:.6f}, 0.0]\n")
        f.write("negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    return base + ".png", base + ".yaml"


def sauver_carte_slam(gridmap, chemin_base):
    """Sauve une GridMap de slam2d.py (ex. slam.maps[0])."""
    return sauver_carte(chemin_base, gridmap.probability(), gridmap.res,
                        (gridmap.origin, gridmap.origin))
