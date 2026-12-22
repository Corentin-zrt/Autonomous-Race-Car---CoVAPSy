#!/usr/bin/env python3
"""
covapsy_track - géométrie du circuit CoVAPSy (sans interface graphique).

Module utilisé par l'éditeur (track_builder.py).
Aucune dépendance en dehors de la bibliothèque standard.

  build(pieces, lane_left, width)  -> polylignes bord / centre / bord opposé
  rasterize(geo)                   -> grille d'occupation (0 mur, 255 libre, 128 inconnu)
  save_nav2(base, ras)             -> .png + .yaml au format map_server
  save_centre_csv(path, centre)    -> points du centre de piste
"""

import csv
import math
import os
import struct
import zlib
from collections import deque

# ----------------------------------------------------------------- constantes
STRAIGHT_LEN = 0.50                          # brique droite (m)
CURVE_CHORD = 0.55                           # brique courbe : corde (m)
CURVE_ANGLE = math.pi / 2                    # arc de 90 degrés
CURVE_RADIUS = CURVE_CHORD / math.sqrt(2)    # rayon déduit de la corde (~0.389 m)
DEFAULT_WIDTH = 0.80                         # largeur de piste (m), règlement > 0.70
WALL_THICK = 0.10                            # épaisseur des murs (m)
SAMPLE = 0.01                                # pas d'échantillonnage (m)
GRID_RES = 0.02                              # résolution carte (m/pixel)
MARGIN = 0.5                                 # marge autour du circuit (m)

FREE_GRAY = 255
UNKNOWN_GRAY = 128
WALL_GRAY = 0

KINDS = {
    "straight": "Droite 50 cm",
    "curve_left": "Courbe gauche 55 cm",
    "curve_right": "Courbe droite 55 cm",
}
BRICK_COLORS = {
    "straight": "#c1121f",
    "curve_left": "#e85d04",
    "curve_right": "#f48c06",
}


# ------------------------------------------------------------------ géométrie
def _add(points, p):
    """Ajoute un point sauf s'il est identique au précédent."""
    if not points or math.hypot(p[0] - points[-1][0], p[1] - points[-1][1]) > 1e-9:
        points.append(p)


def build(pieces, lane_left, width):
    """
    Calcule la géométrie du circuit à partir de la suite de briques.

    Retourne un dict :
      border   : polyligne du bord dessiné (les briques)
      centre   : polyligne du centre de piste
      edge     : polyligne du bord opposé (à la largeur de piste)
      bricks   : liste (kind, points) pour l'affichage brique par brique
      closed   : True si le circuit revient au point de départ
      warnings : liste de messages (virages impossibles pour cette largeur)
    """
    s = 1.0 if lane_left else -1.0           # côté de la piste par rapport au tracé
    x, y, h = 0.0, 0.0, 0.0                  # pose de départ : origine, cap est
    border, centre, edge, bricks, warnings = [], [], [], [], []

    for idx, kind in enumerate(pieces, start=1):
        b0 = len(border)

        if kind == "straight":
            n = max(2, round(STRAIGHT_LEN / SAMPLE))
            nx, ny = -math.sin(h), math.cos(h)            # normale gauche
            for i in range(n + 1):
                t = STRAIGHT_LEN * i / n
                px, py = x + t * math.cos(h), y + t * math.sin(h)
                _add(border, (px, py))
                _add(centre, (px + s * width / 2 * nx, py + s * width / 2 * ny))
                _add(edge, (px + s * width * nx, py + s * width * ny))
            x = x + STRAIGHT_LEN * math.cos(h)
            y = y + STRAIGHT_LEN * math.sin(h)

        else:
            sign = 1.0 if kind == "curve_left" else -1.0
            R = CURVE_RADIUS
            # centre de l'arc : à gauche (virage gauche) ou à droite (virage droit)
            cx = x - sign * R * math.sin(h)
            cy = y + sign * R * math.cos(h)
            a0 = math.atan2(y - cy, x - cx)
            n = max(2, round(CURVE_ANGLE * R / SAMPLE))

            # rayon du bord opposé = R - sign*s*width
            radius_edge = R - sign * s * width
            if radius_edge <= 0.05:
                warnings.append(
                    f"Virage n°{idx} ({KINDS[kind]}) : bord opposé de rayon "
                    f"{radius_edge:+.2f} m, impossible avec cette largeur")

            for i in range(n + 1):
                f = i / n
                a = a0 + sign * CURVE_ANGLE * f
                ht = h + sign * CURVE_ANGLE * f
                px, py = cx + R * math.cos(a), cy + R * math.sin(a)
                nx, ny = -math.sin(ht), math.cos(ht)
                _add(border, (px, py))
                _add(centre, (px + s * width / 2 * nx, py + s * width / 2 * ny))
                _add(edge, (px + s * width * nx, py + s * width * ny))

            a_end = a0 + sign * CURVE_ANGLE
            x, y = cx + R * math.cos(a_end), cy + R * math.sin(a_end)
            h += sign * CURVE_ANGLE

        bricks.append((kind, border[max(0, b0 - 1):]))

    closed = (bool(pieces)
              and math.hypot(x, y) < 0.02
              and abs(math.remainder(h, 2 * math.pi)) < 0.01)

    return {"border": border, "centre": centre, "edge": edge,
            "bricks": bricks, "closed": closed, "warnings": warnings}


def rasterize(geo, start=None):
    """
    Construit une grille d'occupation :
      0 = mur, 255 = libre, 128 = inconnu (extérieur du circuit).
    Avec un départ, seule la zone accessible depuis celui-ci reste libre (l'intérieur
    des îlots devient inconnu), comme dans piste_webots.py.
    Retourne un dict avec la grille (lignes du haut vers le bas, format image),
    ses dimensions et l'origine (coin bas-gauche) en mètres.
    """
    pts = geo["border"] + geo["edge"]
    if not pts:
        return None

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = min(xs) - MARGIN, max(xs) + MARGIN
    y0, y1 = min(ys) - MARGIN, max(ys) + MARGIN
    W = math.ceil((x1 - x0) / GRID_RES)
    H = math.ceil((y1 - y0) / GRID_RES)
    grid = bytearray([FREE_GRAY]) * (W * H)

    rc = (WALL_THICK / 2) / GRID_RES
    rp = math.ceil(rc)
    disk = [(dx, dy) for dy in range(-rp, rp + 1) for dx in range(-rp, rp + 1)
            if dx * dx + dy * dy <= rc * rc]

    # murs = bord des briques + bord opposé
    for px, py in pts:
        gx = int((px - x0) / GRID_RES)
        gy = int((py - y0) / GRID_RES)
        for dx, dy in disk:
            ix, iy = gx + dx, gy + dy
            if 0 <= ix < W and 0 <= iy < H:
                grid[(H - 1 - iy) * W + ix] = WALL_GRAY

    # tout ce qui est accessible depuis l'extérieur de l'image devient inconnu
    q = deque()

    def push(i):
        if grid[i] == FREE_GRAY:
            grid[i] = UNKNOWN_GRAY
            q.append(i)

    for c in range(W):
        push(c)
        push((H - 1) * W + c)
    for r in range(H):
        push(r * W)
        push(r * W + W - 1)
    while q:
        i = q.popleft()
        r, c = divmod(i, W)
        if c > 0:
            push(i - 1)
        if c < W - 1:
            push(i + 1)
        if r > 0:
            push(i - W)
        if r < H - 1:
            push(i + W)

    if start:
        c0 = int((start["x"] - x0) / GRID_RES)
        r0 = H - 1 - int((start["y"] - y0) / GRID_RES)
        if 0 <= c0 < W and 0 <= r0 < H and grid[r0 * W + c0] == FREE_GRAY:
            piste = {r0 * W + c0}
            q.append(r0 * W + c0)
            while q:                      # le bord de l'image est déjà inconnu : pas de débordement
                i = q.popleft()
                for k in (i - 1, i + 1, i - W, i + W):
                    if grid[k] == FREE_GRAY and k not in piste:
                        piste.add(k)
                        q.append(k)
            for i in range(W * H):
                if grid[i] == FREE_GRAY and i not in piste:
                    grid[i] = UNKNOWN_GRAY

    return {"grid": grid, "width": W, "height": H, "origin": (x0, y0)}


# ------------------------------------------------------------------ exports
def write_png_gray(path, width, height, pixels):
    """Écrit une image PNG en niveaux de gris 8 bits (sans dépendance externe)."""
    raw = bytearray()
    for r in range(height):
        raw.append(0)                                   # filtre "None"
        raw += pixels[r * width:(r + 1) * width]

    def chunk(tag, data):
        body = tag + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", zlib.compress(bytes(raw), 9)))
        f.write(chunk(b"IEND", b""))


def save_nav2(base_path, ras):
    """Écrit <base>.png et <base>.yaml au format map_server de Nav2."""
    folder = os.path.dirname(base_path)
    name = os.path.splitext(os.path.basename(base_path))[0]
    png_path = os.path.join(folder, name + ".png")
    yaml_path = os.path.join(folder, name + ".yaml")

    write_png_gray(png_path, ras["width"], ras["height"], ras["grid"])
    x0, y0 = ras["origin"]
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"image: {name}.png\n")
        f.write("mode: trinary\n")
        f.write(f"resolution: {GRID_RES}\n")
        f.write(f"origin: [{x0:.3f}, {y0:.3f}, 0.0]\n")
        f.write("negate: 0\n")
        f.write("occupied_thresh: 0.65\n")
        f.write("free_thresh: 0.196\n")
    return png_path, yaml_path


def save_centre_csv(path, centre):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x_m", "y_m"])
        for x, y in centre:
            w.writerow([f"{x:.4f}", f"{y:.4f}"])


# ======================================================================
# Briques posées sur un maillage de 50 cm (format "covapsy-track" version 2)
# ======================================================================
#
# Les noeuds du maillage sont aux coordonnées (i * CELL, j * CELL) en mètres.
#   droite  : de (i, j) à (i+1, j)  [orient "H"]  ou  de (i, j) à (i, j+1)  [orient "V"]
#   courbe  : quart de cercle de rayon ARC_RADIUS = CELL centré sur le noeud (i, j),
#             dans le quadrant "NE", "NW", "SW" ou "SE". Les deux extrémités tombent
#             sur des noeuds voisins et les tangentes suivent les lignes du maillage,
#             donc une courbe se raccorde à une droite ou à une autre courbe.
CELL = 0.50
ARC_RADIUS = CELL                       # le quart de cercle remplit exactement une cellule
QUADRANTS = {"NE": (0, 90), "NW": (90, 180), "SW": (180, 270), "SE": (270, 360)}

# rotation 0..3 d'une courbe dans une cellule (ci, cj) : coin servant de centre, quadrant
CURVE_ROT = [((0, 0), "NE"), ((1, 0), "NW"), ((1, 1), "SW"), ((0, 1), "SE")]


def brick_key(b):
    """Identifiant hachable d'une brique (sert à interdire les doublons)."""
    if b["type"] == "straight":
        return ("S", b["i"], b["j"], b["orient"])
    return ("C", b["i"], b["j"], b["quadrant"])


def brick_points(b, step=SAMPLE):
    """Points (x, y) en mètres le long de l'axe de la brique."""
    if b["type"] == "straight":
        x0, y0 = b["i"] * CELL, b["j"] * CELL
        x1, y1 = (x0 + CELL, y0) if b["orient"] == "H" else (x0, y0 + CELL)
        n = max(1, round(CELL / step))
        return [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n + 1)]
    cx, cy = b["i"] * CELL, b["j"] * CELL
    a0, a1 = QUADRANTS[b["quadrant"]]
    n = max(2, round(math.pi / 2 * ARC_RADIUS / step))
    pts = []
    for k in range(n + 1):
        a = math.radians(a0 + (a1 - a0) * k / n)
        pts.append((cx + ARC_RADIUS * math.cos(a), cy + ARC_RADIUS * math.sin(a)))
    return pts


def brick_ends(b):
    """Les deux noeuds (indices entiers) où la brique se raccorde."""
    i, j = b["i"], b["j"]
    if b["type"] == "straight":
        return [(i, j), (i + 1, j)] if b["orient"] == "H" else [(i, j), (i, j + 1)]
    return {"NE": [(i + 1, j), (i, j + 1)], "NW": [(i, j + 1), (i - 1, j)],
            "SW": [(i - 1, j), (i, j - 1)], "SE": [(i, j - 1), (i + 1, j)]}[b["quadrant"]]


def dangling_nodes(bricks):
    """Noeuds où un nombre impair de briques se rejoignent (murs non fermés)."""
    deg = {}
    for b in bricks:
        for n in brick_ends(b):
            deg[n] = deg.get(n, 0) + 1
    return sorted(n for n, d in deg.items() if d % 2)


def bricks_geometry(bricks):
    """Géométrie au même format que build(), pour rasterize()."""
    pts = []
    brick_pts = []
    for b in bricks:
        p = brick_points(b)
        brick_pts.append((b["type"], p))
        pts.extend(p)
    dang = dangling_nodes(bricks)
    warnings = [f"{len(dang)} extrémité(s) de mur libre(s)"] if dang else []
    return {"border": pts, "edge": [], "centre": [], "bricks": brick_pts,
            "closed": not dang, "warnings": warnings}


def validate_brick(b):
    """Lève ValueError si le dictionnaire n'est pas une brique valide."""
    if not isinstance(b, dict) or b.get("type") not in ("straight", "curve"):
        raise ValueError("brique inconnue")
    if not isinstance(b.get("i"), int) or not isinstance(b.get("j"), int):
        raise ValueError("coordonnées de brique invalides")
    if b["type"] == "straight" and b.get("orient") not in ("H", "V"):
        raise ValueError("orientation de droite invalide")
    if b["type"] == "curve" and b.get("quadrant") not in QUADRANTS:
        raise ValueError("quadrant de courbe invalide")


# ======================================================================
# Export Webots (.wbt) - conventions de simulateur/ (Webots R2023b)
# ======================================================================
#   droite : Solid + Box 0,5 x 0,1 x 0,2 m, centre a z = 0,1
#   courbe : Solid + Mesh ImageToStl.com_virage.obj (deja dans simulateur/worlds/) : quart
#            d'anneau rayon 0,45-0,55 m autour d'un noeud, pose a z = 0,185 (murs de 0 a 0,2 m)
#   sol    : Box de 0,1 m d'epaisseur, face superieure a z = 0
#   voiture: TT02_2023b, origine = essieu arriere, avant = +x
WEBOTS_VERSION = "R2023b"
WEBOTS_CURVE_OBJ = "ImageToStl.com_virage.obj"
CURVE_Z = 0.185
TIME_STEP_MS = 4                 # a 32 ms la direction de la TT-02 decroche (voir controller_jaune.py)
CAR_PROTO = "TT02_2023b"
CAR_NAME = "TT02_jaune_python"
CAR_CONTROLLER = "controller_jaune"
CAR_COLOR = (0.69, 0.7, 0.2)
_ROT_FOR_QUADRANT = {"SW": 0.0, "SE": math.pi / 2, "NE": math.pi, "NW": -math.pi / 2}


def _components(bricks):
    """Composantes connexes de briques (boucles de mur) : liste d'indices de briques."""
    parent = list(range(len(bricks)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for idx, b in enumerate(bricks):
        for n in brick_ends(b):
            if n in seen:
                parent[find(idx)] = find(seen[n])
            else:
                seen[n] = idx
    comps = {}
    for idx in range(len(bricks)):
        comps.setdefault(find(idx), []).append(idx)
    return list(comps.values())


def _ray_to_wall(bricks, comps_of, x, y, dx, dy, half_width=0.06):
    """Premiere brique rencontree par un rayon (x,y)+t(dx,dy) : (distance, indice) ou (inf, None)."""
    best = (float("inf"), None)
    for idx, b in enumerate(bricks):
        for px, py in brick_points(b, 0.05):
            wx, wy = px - x, py - y
            t = wx * dx + wy * dy
            lateral = abs(-wx * dy + wy * dx)
            if t > 0.02 and lateral < half_width and t < best[0]:
                best = (t, idx)
    return best


def classify_walls(bricks, start=None):
    """
    Cote de chaque brique par rapport au sens de la course : "left" ou "right".
    Methode : les rayons gauche et droit partant du depart touchent chacun une boucle de mur ;
    les autres boucles prennent le cote de la boucle classee la plus proche.
    Sans depart exploitable : tour anti-horaire suppose (ilot a gauche, mur exterieur a droite).
    Retourne (liste de cotes, liste d'avertissements).
    """
    warnings = []
    comps = _components(bricks)
    comp_of = {}
    for ci, c in enumerate(comps):
        for idx in c:
            comp_of[idx] = ci
    side = {}

    def by_size():                                   # hypothese tour anti-horaire
        areas = []
        for c in comps:
            pts = [p for i in c for p in brick_points(bricks[i], 0.1)]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            areas.append((max(xs) - min(xs)) * (max(ys) - min(ys)))
        outer = max(range(len(comps)), key=lambda i: areas[i])
        return {ci: ("right" if ci == outer else "left") for ci in range(len(comps))}

    if not start:
        warnings.append("pas de point de depart : tour anti-horaire suppose pour les couleurs")
        side = by_size()
    else:
        h = math.radians(start["heading_deg"])
        fx, fy = math.cos(h), math.sin(h)
        lx, ly = -fy, fx
        ahead, _ = _ray_to_wall(bricks, comp_of, start["x"], start["y"], fx, fy)
        dl, il = _ray_to_wall(bricks, comp_of, start["x"], start["y"], lx, ly)
        dr, ir = _ray_to_wall(bricks, comp_of, start["x"], start["y"], -lx, -ly)
        if ahead < 0.8:
            warnings.append(f"le depart est oriente vers un mur a {ahead:.2f} m : cap a verifier, "
                            "couleurs deduites avec un tour anti-horaire")
            side = by_size()
        elif il is None or ir is None or comp_of[il] == comp_of[ir]:
            warnings.append("murs gauche et droit du depart non distincts : tour anti-horaire suppose")
            side = by_size()
        else:
            side[comp_of[il]] = "left"
            side[comp_of[ir]] = "right"
            classified = list(side)
            for ci, c in enumerate(comps):
                if ci in side:
                    continue
                best, best_d = classified[0], float("inf")
                pts = [p for i in c for p in brick_points(bricks[i], 0.2)]
                for cj in classified:
                    qts = [p for i in comps[cj] for p in brick_points(bricks[i], 0.2)]
                    d = min(math.hypot(a[0] - b[0], a[1] - b[1]) for a in pts for b in qts)
                    if d < best_d:
                        best, best_d = cj, d
                side[ci] = side[best]
    return [side[comp_of[i]] for i in range(len(bricks))], warnings


def _fmt(v):
    s = f"{v:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def export_webots(bricks, start=None, left_color="rouge", include_car=True,
                  controller=CAR_CONTROLLER, car_name=CAR_NAME, car_color=CAR_COLOR):
    """
    Retourne (texte .wbt, avertissements). Le .wbt reference ImageToStl.com_virage.obj et, avec la
    voiture, ../protos/TT02_2023b.proto : a enregistrer dans simulateur/worlds/.
    left_color : couleur du mur situe a gauche dans le sens de la course ("rouge" ou "vert").
    """
    sides, warnings = classify_walls(bricks, start)
    right_color = "vert" if left_color == "rouge" else "rouge"
    rgb = {"rouge": (1.0, 0.0, 0.0), "vert": (0.0, 1.0, 0.0)}
    curve_rgb = {"rouge": (0.9, 0.0, 0.0), "vert": (0.0, 0.6, 0.0)}
    pts = [p for b in bricks for p in brick_points(b, 0.1)] or [(0.0, 0.0)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    span = max(max(xs) - min(xs), max(ys) - min(ys))

    lines = [f"#VRML_SIM {WEBOTS_VERSION} utf8", "",
             'EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2022b/projects/objects/backgrounds/protos/TexturedBackground.proto"',
             'EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2022b/projects/objects/backgrounds/protos/TexturedBackgroundLight.proto"']
    if include_car:
        lines.append(f'EXTERNPROTO "../protos/{CAR_PROTO}.proto"')
    lines += ["", "WorldInfo {", f"  basicTimeStep {TIME_STEP_MS}", "}", "Viewpoint {", "  orientation 0 1 0 1.5707963",
              f"  position {_fmt(cx)} {_fmt(cy)} {_fmt(max(4.0, span * 1.1))}", "}",
              "TexturedBackground {", "}", "TexturedBackgroundLight {", "}", "Group {", "  children ["]
    counts = {"droit": 0, "virage": 0}
    for idx, b in enumerate(bricks):
        color = left_color if sides[idx] == "left" else right_color
        if b["type"] == "straight":
            counts["droit"] += 1
            if b["orient"] == "H":
                x, y, ang = (b["i"] + 0.5) * CELL, b["j"] * CELL, 0.0
            else:
                x, y, ang = b["i"] * CELL, (b["j"] + 0.5) * CELL, math.pi / 2
            r, g, bl = rgb[color]
            lines += ["    Solid {", f"      translation {_fmt(x)} {_fmt(y)} 0.1",
                      f"      rotation 0 0 1 {_fmt(ang)}", "      children [", "        Shape {",
                      "          appearance PBRAppearance {", f"            baseColor {_fmt(r)} {_fmt(g)} {_fmt(bl)}",
                      "            metalness 0", "          }", "          geometry Box {",
                      "            size 0.5 0.1 0.2", "          }", "        }", "      ]",
                      f'      name "droit_50cm_{color}_{counts["droit"]}"', "      boundingObject Box {",
                      "        size 0.5 0.1 0.2", "      }", "    }"]
        else:
            counts["virage"] += 1
            x, y = b["i"] * CELL, b["j"] * CELL
            r, g, bl = curve_rgb[color]
            col = f"{_fmt(r)} {_fmt(g)} {_fmt(bl)}"
            lines += ["    Solid {", f"      translation {_fmt(x)} {_fmt(y)} {_fmt(CURVE_Z)}",
                      f"      rotation 0 0 1 {_fmt(_ROT_FOR_QUADRANT[b['quadrant']])}", "      children [",
                      "        Shape {", "          appearance Appearance {", "            material Material {",
                      "              ambientIntensity 0.5", f"              diffuseColor {col}",
                      f"              emissiveColor {col}", f"              specularColor {col}", "            }",
                      "          }", "          geometry Mesh {", "            url [", f'              "{WEBOTS_CURVE_OBJ}"',
                      "            ]", "          }", "        }", "      ]",
                      f'      name "virage_{color}_{counts["virage"]}"', "      boundingObject Mesh {",
                      "        url [", f'          "{WEBOTS_CURVE_OBJ}"', "        ]", "      }", "    }"]
    side_len = max(10.0, span + 3.0)
    lines += ["  ]", "}", "Solid {", f"  translation {_fmt(cx)} {_fmt(cy)} -0.05", "  children [", "    Shape {",
              "      appearance PBRAppearance {", "      }", "      geometry Box {",
              f"        size {_fmt(side_len)} {_fmt(side_len)} 0.1", "      }", "    }", "  ]",
              '  name "sol_piste"', "  boundingObject Shape {", "    geometry Box {",
              f"      size {_fmt(side_len)} {_fmt(side_len)} 0.1", "    }", "  }", "}"]
    if include_car:
        if start:
            pos = f"{_fmt(start['x'])} {_fmt(start['y'])} 0.04"
            rot = f"0 0 1 {_fmt(math.radians(start['heading_deg']))}"
        else:
            pos, rot = "0 0 0.04", "0 0 1 0"
        lines += [f"{CAR_PROTO} {{", f"  translation {pos}", f"  rotation {rot}", f'  name "{car_name}"',
                  f'  controller "{controller}"',
                  "  supervisor TRUE",
                  f"  color {_fmt(car_color[0])} {_fmt(car_color[1])} {_fmt(car_color[2])}", "}"]
    return "\n".join(lines) + "\n", warnings


# ======================================================================
# Import d'un monde Webots (.wbt) -> briques sur le maillage de 50 cm
# ======================================================================
def _balanced_blocks(text, keyword):
    """Contenus {...} des noeuds 'keyword { ... }' (accolades equilibrees, sans imbrication de meme nom)."""
    import re
    out = []
    for m in re.finditer(r"(?<![A-Za-z_])" + keyword + r"\s*\{", text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        out.append(text[m.end():i - 1])
    return out


def _pose(block):
    """(x, y, angle autour de z) ; angle=None si l'axe de rotation n'est pas vertical."""
    import re
    t = re.search(r"translation\s+(\S+)\s+(\S+)\s+(\S+)", block)
    x, y = (float(t.group(1)), float(t.group(2))) if t else (0.0, 0.0)
    r = re.search(r"rotation\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", block)
    ang = 0.0
    if r:
        ax, ay, az, a = (float(r.group(k)) for k in range(1, 5))
        if abs(a) > 1e-9:
            if abs(az) < 0.99 or abs(ax) > 0.05 or abs(ay) > 0.05:
                return x, y, None
            ang = a if az > 0 else -a
    return x, y, ang


def import_webots(text, tolerance=0.06):
    """
    Lit un monde Webots au format CoVAPSy (Solid + Box 0,1 x 0,2 m de longueur multiple de 0,5 m,
    Solid + Mesh 'virage') et le convertit en briques du maillage.
    Retourne (briques, depart ou None, rapport). Les solides a plus de `tolerance` m du maillage
    ou de forme inconnue sont ecartes et listes dans rapport["ignores"].
    """
    import re
    quad = {0: "SW", 1: "SE", 2: "NE", 3: "NW"}
    bricks, seen, ignored, snapped = [], set(), [], 0

    def add(b):
        k = brick_key(b)
        if k not in seen:
            seen.add(k)
            bricks.append(b)

    for blk in _balanced_blocks(text, "Solid"):
        name = (re.search(r'name\s+"([^"]*)"', blk) or [None, "?"])[1]
        x, y, ang = _pose(blk)
        box = re.search(r"geometry\s+Box\s*\{\s*size\s+(\S+)\s+(\S+)\s+(\S+)", blk)
        mesh = re.search(r"geometry\s+Mesh", blk)
        if name == "sol_piste" or not (box or mesh):
            continue
        if ang is None or abs(ang - round(ang / (math.pi / 2)) * math.pi / 2) > 0.01:
            ignored.append((name, "rotation non multiple de 90 degres", (x, y)))
            continue
        k = round(ang / (math.pi / 2)) % 4
        if mesh:
            if "virage" not in blk.lower():
                ignored.append((name, "maillage inconnu", (x, y)))
                continue
            i, j = x / CELL, y / CELL
            res = max(abs(i - round(i)), abs(j - round(j))) * CELL
            if res > tolerance:
                ignored.append((name, f"hors maillage de {res * 100:.0f} cm", (x, y)))
                continue
            snapped += res > 0.005
            add({"type": "curve", "i": round(i), "j": round(j), "quadrant": quad[k]})
            continue
        sx, sy, sz = (float(box.group(n)) for n in (1, 2, 3))
        n_br = sx / CELL
        if abs(sy - 0.1) > 1e-3 or abs(sz - 0.2) > 1e-3 or abs(n_br - round(n_br)) > 1e-3 or round(n_br) < 1:
            ignored.append((name, f"boite {sx:g}x{sy:g}x{sz:g} m non reconnue comme mur", (x, y)))
            continue
        horiz = k % 2 == 0
        pieces, worst = [], 0.0
        for q in range(int(round(n_br))):
            off = -sx / 2 + CELL / 2 + CELL * q
            cx, cy = (x + off, y) if horiz else (x, y + off)
            i, j = (cx / CELL - 0.5, cy / CELL) if horiz else (cx / CELL, cy / CELL - 0.5)
            worst = max(worst, max(abs(i - round(i)), abs(j - round(j))) * CELL)
            pieces.append({"type": "straight", "orient": "H" if horiz else "V", "i": round(i), "j": round(j)})
        if worst > tolerance:
            ignored.append((name, f"hors maillage de {worst * 100:.0f} cm", (x, y)))
            continue
        snapped += worst > 0.005
        for b in pieces:
            add(b)

    # depart = pose de la voiture ; s'il y en a plusieurs, celle de CAR_CONTROLLER en priorite
    start = None
    for blk in _balanced_blocks(text, r"TT02_20\d\d[a-z]"):
        x, y, ang = _pose(blk)
        if ang is None:
            continue
        ours = f'"{CAR_CONTROLLER}"' in blk
        if start is None or ours:
            start = {"x": round(x, 3), "y": round(y, 3), "heading_deg": round(math.degrees(ang) % 360, 1)}
        if ours:
            break
    report = {"ignores": ignored, "recales": int(snapped), "solides_importes": len(bricks)}
    return bricks, start, report
