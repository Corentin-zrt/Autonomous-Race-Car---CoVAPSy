#!/usr/bin/env python3
"""
CoVAPSy Track Builder v2 - pose manuelle des briques sur un maillage de 50 cm.

Briques (chaque brique est un segment de mur de 10 cm d'épaisseur, 20 cm de haut) :
  Droite  50 cm : suit une arête du maillage (horizontale ou verticale)
  Courbe  90 deg : quart de cercle de rayon 50 cm qui remplit une cellule du
                   maillage ; ses extrémités tombent sur des noeuds et ses
                   tangentes suivent le maillage (raccord parfait avec les droites)

Outils (touches) :
  1 Droite   2 Courbe   3 Gomme   4 Départ
  R / Maj+R  tourne la courbe (4 positions dans la cellule) ou le cap du départ
  clic gauche pose (glisser pour poser plusieurs briques), clic droit efface
  molette ou +/- : zoom   clic milieu ou flèches : déplacer   F : tout voir
  Ctrl+Z / Ctrl+Y : annuler / rétablir

Sorties :
  *.json          circuit (format covapsy-track, version 2)
  *.png + *.yaml  carte d'occupation pour ROS 2 Nav2 (map_server)
  *.wbt           monde Webots R2023b avec la TT02_2023b et controller_jaune : a enregistrer
                  dans simulateur/worlds/ (l'import relit un .wbt de ce format : droites 0,5 m / 1 m et virages 'virage')

Dépendances : Python 3 et tkinter uniquement.
Lancement : python track_builder.py
"""

import copy
import json
import math
import os
import shutil

import tkinter as tk
from tkinter import filedialog, messagebox

import covapsy_track as ct

CELL = ct.CELL
WORLDS_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           "..", "simulateur", "worlds"))
TOOLS = [("straight", "1  Droite 50 cm"), ("curve", "2  Courbe 90° (R 50 cm)"),
         ("erase", "3  Gomme"), ("start", "4  Point de départ")]
COLORS = {"straight": "#c1121f", "curve": "#e85d04"}
START_GRID = 0.25            # le départ se pose au quart de mètre
HEADINGS = ["Est", "Nord", "Ouest", "Sud"]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CoVAPSy Track Builder v2 - maillage 50 cm")
        self.geometry("1200x780")

        self.bricks = []
        self.start = None                      # {"x", "y", "heading_deg"}
        self.undo_stack, self.redo_stack = [], []
        self.tool = tk.StringVar(value="straight")
        self.rot = 0
        self.hover = None                      # position souris en mètres
        self.scale = 110.0                     # pixels par mètre
        self.cx, self.cy = 2.0, 1.0            # point du monde au centre du canvas
        self.cw = self.ch = 1
        self._pan_from = None
        self._painting = False
        self._stroke_changed = False
        self._last_paint = None

        self._build_ui()
        self.after(100, self.redraw)

    # ------------------------------------------------------------ interface
    def _build_ui(self):
        side = tk.Frame(self, padx=10, pady=10)
        side.pack(side=tk.LEFT, fill=tk.Y)

        def section(text):
            tk.Label(side, text=text, font=("Helvetica", 11, "bold")).pack(anchor="w", pady=(10, 2))

        def btn(text, cmd):
            tk.Button(side, text=text, command=cmd, anchor="w", width=30).pack(fill=tk.X, pady=2)

        section("Outil")
        for key, label in TOOLS:
            tk.Radiobutton(side, text=label, variable=self.tool, value=key, anchor="w",
                           command=self.refresh_ghost, indicatoron=False, width=28,
                           padx=6, pady=3).pack(fill=tk.X, pady=1)
        btn("Tourner   (R)", lambda: self.rotate(1))

        section("Édition")
        btn("Annuler   (Ctrl+Z)", self.undo)
        btn("Rétablir   (Ctrl+Y)", self.redo)
        btn("Tout effacer", self.clear)
        btn("Tout voir   (F)", self.fit_view)

        section("Fichiers")
        btn("Sauver le circuit (.json)", self.save_json)
        btn("Ouvrir un circuit (.json)", self.load_json)
        btn("Exporter Nav2 (.png + .yaml)", self.export_nav2)
        btn("Exporter Webots (.wbt)", self.export_webots)
        btn("Importer un monde Webots (.wbt)", self.import_webots)

        tk.Label(side, justify=tk.LEFT, fg="#555", wraplength=250, pady=10, text=(
            "Maillage 50 cm. Clic gauche : poser, clic droit : effacer, "
            "molette : zoom, clic milieu ou flèches : déplacer.")).pack(anchor="w")

        right = tk.Frame(self)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(right, bg="white", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.status = tk.Label(right, anchor="w", padx=10, pady=6, font=("Helvetica", 10))
        self.status.pack(fill=tk.X, side=tk.BOTTOM)

        c = self.canvas
        c.bind("<Configure>", self._on_configure)
        c.bind("<Motion>", self._on_motion)
        c.bind("<ButtonPress-1>", self._on_press)
        c.bind("<B1-Motion>", self._on_drag)
        c.bind("<ButtonRelease-1>", self._on_release)
        c.bind("<ButtonPress-3>", self._on_erase_click)
        c.bind("<ButtonPress-2>", self._on_pan_start)
        c.bind("<B2-Motion>", self._on_pan_move)
        c.bind("<MouseWheel>", self._on_wheel)
        c.bind("<Button-4>", lambda e: self._zoom_at(e.x, e.y, 1.15))
        c.bind("<Button-5>", lambda e: self._zoom_at(e.x, e.y, 1 / 1.15))
        c.bind("<Leave>", lambda e: self._set_hover(None))

        self.bind("1", lambda e: self._set_tool("straight"))
        self.bind("2", lambda e: self._set_tool("curve"))
        self.bind("3", lambda e: self._set_tool("erase"))
        self.bind("4", lambda e: self._set_tool("start"))
        self.bind("r", lambda e: self.rotate(1))
        self.bind("R", lambda e: self.rotate(-1))
        self.bind("f", lambda e: self.fit_view())
        self.bind("<Control-z>", lambda e: self.undo())
        self.bind("<Control-y>", lambda e: self.redo())
        self.bind("<plus>", lambda e: self._zoom_at(self.cw / 2, self.ch / 2, 1.15))
        self.bind("<equal>", lambda e: self._zoom_at(self.cw / 2, self.ch / 2, 1.15))
        self.bind("<minus>", lambda e: self._zoom_at(self.cw / 2, self.ch / 2, 1 / 1.15))
        for key, dx, dy in (("<Left>", -1, 0), ("<Right>", 1, 0), ("<Up>", 0, 1), ("<Down>", 0, -1)):
            self.bind(key, lambda e, dx=dx, dy=dy: self._pan_world(dx * 0.25, dy * 0.25))

    # ------------------------------------------------------------- repères
    def w2c(self, x, y):
        return (self.cw / 2 + (x - self.cx) * self.scale, self.ch / 2 - (y - self.cy) * self.scale)

    def c2w(self, px, py):
        return (self.cx + (px - self.cw / 2) / self.scale, self.cy - (py - self.ch / 2) / self.scale)

    # --------------------------------------------------------------- vue
    def _on_configure(self, e):
        self.cw, self.ch = e.width, e.height
        self.redraw()

    def _pan_world(self, dx, dy):
        self.cx += dx
        self.cy += dy
        self.redraw()

    def _zoom_at(self, px, py, factor):
        wx, wy = self.c2w(px, py)
        self.scale = min(max(self.scale * factor, 20.0), 600.0)
        self.cx = wx - (px - self.cw / 2) / self.scale
        self.cy = wy + (py - self.ch / 2) / self.scale
        self.redraw()

    def _on_wheel(self, e):
        self._zoom_at(e.x, e.y, 1.15 if e.delta > 0 else 1 / 1.15)

    def _on_pan_start(self, e):
        self._pan_from = (e.x, e.y, self.cx, self.cy)

    def _on_pan_move(self, e):
        if self._pan_from:
            x0, y0, cx0, cy0 = self._pan_from
            self.cx = cx0 - (e.x - x0) / self.scale
            self.cy = cy0 + (e.y - y0) / self.scale
            self.redraw()

    def fit_view(self):
        pts = [p for b in self.bricks for p in ct.brick_points(b, 0.1)]
        if self.start:
            pts.append((self.start["x"], self.start["y"]))
        if not pts:
            self.cx, self.cy, self.scale = 2.0, 1.0, 110.0
        else:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            w = max(max(xs) - min(xs), 1.0) + 1.0
            h = max(max(ys) - min(ys), 1.0) + 1.0
            self.scale = max(20.0, min((self.cw - 40) / w, (self.ch - 40) / h, 300.0))
            self.cx, self.cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        self.redraw()

    # --------------------------------------------------------------- outils
    def _set_tool(self, name):
        self.tool.set(name)
        self.refresh_ghost()

    def rotate(self, step):
        self.rot = (self.rot + step) % 4
        self.refresh_ghost()

    def _set_hover(self, pos):
        self.hover = pos
        self.refresh_ghost()

    def _on_motion(self, e):
        self._set_hover(self.c2w(e.x, e.y))

    def _brick_under_cursor(self, x, y):
        """Brique à poser selon l'outil (droite / courbe), ou None."""
        g = CELL
        if self.tool.get() == "straight":
            j = round(y / g)
            i = math.floor(x / g)
            dh = math.hypot(x - (i + 0.5) * g, y - j * g)
            i2 = round(x / g)
            j2 = math.floor(y / g)
            dv = math.hypot(x - i2 * g, y - (j2 + 0.5) * g)
            if dh <= dv:
                return {"type": "straight", "orient": "H", "i": i, "j": j}
            return {"type": "straight", "orient": "V", "i": i2, "j": j2}
        if self.tool.get() == "curve":
            ci, cj = math.floor(x / g), math.floor(y / g)
            (ox, oy), quad = ct.CURVE_ROT[self.rot]
            return {"type": "curve", "i": ci + ox, "j": cj + oy, "quadrant": quad}
        return None

    def _nearest_brick(self, x, y, max_dist=0.25):
        best, best_d = None, max_dist
        for idx, b in enumerate(self.bricks):
            d = min(math.hypot(x - px, y - py) for px, py in ct.brick_points(b, 0.05))
            if d < best_d:
                best, best_d = idx, d
        return best

    def _start_under_cursor(self, x, y):
        s = START_GRID
        return {"x": round(x / s) * s, "y": round(y / s) * s, "heading_deg": 90.0 * self.rot}

    # ---------------------------------------------------------- historique
    def _snapshot(self):
        return copy.deepcopy(self.bricks), copy.deepcopy(self.start)

    def _push_history(self):
        self.undo_stack.append(self._snapshot())
        self.redo_stack.clear()

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(self._snapshot())
            self.bricks, self.start = self.undo_stack.pop()
            self.redraw()

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(self._snapshot())
            self.bricks, self.start = self.redo_stack.pop()
            self.redraw()

    def clear(self):
        if (self.bricks or self.start) and messagebox.askyesno("Effacer", "Supprimer tout le circuit ?"):
            self._push_history()
            self.bricks, self.start = [], None
            self.redraw()

    # ---------------------------------------------------------------- souris
    def _apply(self, x, y):
        tool = self.tool.get()
        if tool in ("straight", "curve"):
            b = self._brick_under_cursor(x, y)
            key = ct.brick_key(b)
            if key == self._last_paint or any(ct.brick_key(o) == key for o in self.bricks):
                return False
            self.bricks.append(b)
            self._last_paint = key
            return True
        if tool == "erase":
            idx = self._nearest_brick(x, y)
            if idx is not None:
                del self.bricks[idx]
                return True
            return False
        if tool == "start":
            self.start = self._start_under_cursor(x, y)
            return True
        return False

    def _on_press(self, e):
        self._push_history()                           # annulé à la fin du geste si rien n'a changé
        self._painting = True
        self._stroke_changed = False
        self._last_paint = None
        self._stroke(e)

    def _on_drag(self, e):
        if self._painting and self.tool.get() != "start":
            self._stroke(e)
        else:
            self._on_motion(e)

    def _stroke(self, e):
        x, y = self.c2w(e.x, e.y)
        if self._apply(x, y):
            self._stroke_changed = True
            self.redraw()
        self._set_hover((x, y))

    def _on_release(self, e):
        if self._painting and not self._stroke_changed and self.undo_stack:
            self.undo_stack.pop()
        self._painting = False
        self._last_paint = None

    def _on_erase_click(self, e):
        x, y = self.c2w(e.x, e.y)
        idx = self._nearest_brick(x, y)
        if idx is not None:
            self._push_history()
            del self.bricks[idx]
            self.redraw()

    # ----------------------------------------------------------------- dessin
    def _poly(self, pts, color, width, tags, dash=None):
        flat = [c for p in pts for c in self.w2c(*p)]
        if len(flat) >= 4:
            self.canvas.create_line(*flat, fill=color, width=width, tags=tags, dash=dash,
                                    capstyle=tk.ROUND, joinstyle=tk.ROUND)

    def _draw_start(self, s, color, tags):
        x, y = self.w2c(s["x"], s["y"])
        a = math.radians(s["heading_deg"])
        dx, dy = math.cos(a), -math.sin(a)
        L = 0.3 * self.scale
        self.canvas.create_line(x, y, x + dx * L, y + dy * L, fill=color, width=3,
                                arrow=tk.LAST, arrowshape=(12, 14, 5), tags=tags)
        self.canvas.create_oval(x - 6, y - 6, x + 6, y + 6, outline=color, width=2, tags=tags)

    def redraw(self):
        c = self.canvas
        c.delete("all")
        if self.cw < 50 or self.ch < 50:
            return
        # maillage 50 cm
        x0, y1 = self.c2w(0, 0)
        x1, y0 = self.c2w(self.cw, self.ch)
        i0, i1 = math.floor(x0 / CELL), math.ceil(x1 / CELL)
        j0, j1 = math.floor(y0 / CELL), math.ceil(y1 / CELL)
        for i in range(i0, i1 + 1):
            px = self.w2c(i * CELL, 0)[0]
            major = i % 2 == 0
            c.create_line(px, 0, px, self.ch, fill="#bbb" if major else "#e3e3e3")
            if major and self.scale > 45:
                c.create_text(px + 3, self.ch - 4, text=f"{i * CELL:g} m", anchor="sw",
                              fill="#999", font=("Helvetica", 8))
        for j in range(j0, j1 + 1):
            py = self.w2c(0, j * CELL)[1]
            major = j % 2 == 0
            c.create_line(0, py, self.cw, py, fill="#bbb" if major else "#e3e3e3")
            if major and self.scale > 45:
                c.create_text(4, py - 2, text=f"{j * CELL:g} m", anchor="sw",
                              fill="#999", font=("Helvetica", 8))
        ox, oy = self.w2c(0, 0)
        c.create_line(ox - 10, oy, ox + 10, oy, fill="black")
        c.create_line(ox, oy - 10, ox, oy + 10, fill="black")

        # briques
        width = max(3.0, ct.WALL_THICK * self.scale)
        for b in self.bricks:
            self._poly(ct.brick_points(b, 0.02), COLORS[b["type"]], width, "bricks")
        # noeuds libres (murs non fermés)
        for (i, j) in ct.dangling_nodes(self.bricks):
            px, py = self.w2c(i * CELL, j * CELL)
            c.create_oval(px - 5, py - 5, px + 5, py + 5, outline="#1d4ed8", width=2)
        if self.start:
            self._draw_start(self.start, "#1d4ed8", "start")
        self.refresh_ghost()

    def refresh_ghost(self):
        c = self.canvas
        c.delete("ghost")
        tool = self.tool.get()
        if self.hover is not None and self.cw > 50:
            x, y = self.hover
            width = max(3.0, ct.WALL_THICK * self.scale)
            if tool in ("straight", "curve"):
                b = self._brick_under_cursor(x, y)
                exists = any(ct.brick_key(o) == ct.brick_key(b) for o in self.bricks)
                self._poly(ct.brick_points(b, 0.02), "#999999" if exists else "#7aa2f7",
                           width, "ghost", dash=(6, 4))
            elif tool == "erase":
                idx = self._nearest_brick(x, y)
                if idx is not None:
                    self._poly(ct.brick_points(self.bricks[idx], 0.02), "#00b4d8",
                               width + 4, "ghost")
            elif tool == "start":
                self._draw_start(self._start_under_cursor(x, y), "#7aa2f7", "ghost")
        self._set_status()

    def _set_status(self):
        n_s = sum(1 for b in self.bricks if b["type"] == "straight")
        n_c = len(self.bricks) - n_s
        length = n_s * CELL + n_c * math.pi / 2 * ct.ARC_RADIUS
        dang = ct.dangling_nodes(self.bricks)
        if not self.bricks:
            walls = "circuit vide"
        elif dang:
            walls = f"{len(dang)} extrémité(s) libre(s) (cercles bleus)"
        else:
            walls = "murs fermés ✓"
        start = (f"départ ({self.start['x']:g}, {self.start['y']:g}) cap {HEADINGS[int(self.start['heading_deg'] // 90) % 4]}"
                 if self.start else "pas de départ")
        pos = ""
        if self.hover is not None:
            pos = f"   |   curseur ({self.hover[0]:.2f}, {self.hover[1]:.2f}) m"
        tool = self.tool.get()
        rot = ""
        if tool == "curve":
            rot = f"   |   courbe : position {self.rot + 1}/4 (R)"
        elif tool == "start":
            rot = f"   |   cap : {HEADINGS[self.rot]} (R)"
        self.status.config(
            text=f"{n_s} droite(s), {n_c} courbe(s), {length:.2f} m de mur   |   {walls}   |   {start}{pos}{rot}")

    # ---------------------------------------------------------------- fichiers
    def _require_bricks(self):
        if not self.bricks:
            messagebox.showwarning("Circuit vide", "Posez des briques avant d'exporter.")
            return False
        return True

    def save_json(self):
        if not self._require_bricks():
            return
        path = filedialog.asksaveasfilename(defaultextension=".json",
                                            filetypes=[("Circuit JSON", "*.json")])
        if not path:
            return
        data = {
            "format": "covapsy-track",
            "version": 2,
            "units": "m",
            "grid_m": CELL,
            "brick_sizes": {"straight_m": CELL, "curve_radius_m": ct.ARC_RADIUS, "curve_angle_deg": 90},
            "wall_thickness_m": ct.WALL_THICK,
            "walls_closed": not ct.dangling_nodes(self.bricks),
            "start": self.start,
            "bricks": self.bricks,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)

    def load_json(self):
        path = filedialog.askopenfilename(filetypes=[("Circuit JSON", "*.json")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if data.get("format") != "covapsy-track":
                raise ValueError("format de fichier inconnu")
            if "bricks" not in data:
                raise ValueError("ancien format (chaîne de briques) : non pris en charge par "
                                 "l'éditeur, à redessiner")
            for b in data["bricks"]:
                ct.validate_brick(b)
            start = data.get("start")
            if start is not None:
                start = {"x": float(start["x"]), "y": float(start["y"]),
                         "heading_deg": float(start["heading_deg"])}
        except (OSError, ValueError, KeyError, TypeError) as e:
            messagebox.showerror("Erreur de lecture", str(e))
            return
        self._push_history()
        self.bricks, self.start = data["bricks"], start
        self.fit_view()

    def export_nav2(self):
        if not self._require_bricks():
            return
        geo = ct.bricks_geometry(self.bricks)
        ras = ct.rasterize(geo, self.start)
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("Image PNG", "*.png")],
                                            initialfile="circuit.png")
        if not path:
            return
        png, yml = ct.save_nav2(path, ras)
        note = ""
        if geo["warnings"]:
            note = ("\n\nAttention : " + geo["warnings"][0] + ". Si les murs ne sont pas fermés, "
                    "tout l'intérieur apparaît comme inconnu sur la carte.")
        messagebox.showinfo(
            "Export Nav2",
            f"Fichiers créés :\n{png}\n{yml}\n\nCarte : {ras['width']} x {ras['height']} px, "
            f"résolution {ct.GRID_RES} m/px.\nChargez le YAML avec nav2_map_server "
            f"(paramètre yaml_filename).{note}")

    def export_webots(self):
        if not self._require_bricks():
            return
        left_red = messagebox.askyesno(
            "Couleurs des bordures",
            "Mur rouge a GAUCHE et vert a DROITE dans le sens de la course ?\n\n"
            "Le sens est celui du cap du point de depart. Non = inverse.")
        car = bool(self.start) and messagebox.askyesno(
            "Voiture", f"Ajouter une TT-02 au point de depart (controleur {ct.CAR_CONTROLLER}) ?")
        path = filedialog.asksaveasfilename(defaultextension=".wbt", filetypes=[("Monde Webots", "*.wbt")],
                                            initialdir=WORLDS_DIR, initialfile="Piste_nouvelle.wbt")
        if not path:
            return
        wbt, warnings = ct.export_webots(self.bricks, self.start,
                                         left_color="rouge" if left_red else "vert", include_car=car)
        if not self.start:
            warnings.append("pas de point de depart (outil 4) : monde exporte sans voiture")
        folder = os.path.dirname(os.path.abspath(path))
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(wbt)
            obj = os.path.join(folder, ct.WEBOTS_CURVE_OBJ)
            if not os.path.exists(obj):
                shutil.copy(os.path.join(WORLDS_DIR, ct.WEBOTS_CURVE_OBJ), obj)
        except OSError as e:
            messagebox.showerror("Erreur d'export", str(e))
            return
        if car and not os.path.exists(os.path.join(folder, "..", "protos", ct.CAR_PROTO + ".proto")):
            warnings.append(f"../protos/{ct.CAR_PROTO}.proto introuvable depuis ce dossier : "
                            "enregistrez plutot le monde dans simulateur/worlds/")
        note = ("\n\nAttention :\n- " + "\n- ".join(warnings)) if warnings else ""
        messagebox.showinfo("Export Webots", f"Monde cree :\n{path}\n\n"
                            f"A ouvrir dans Webots {ct.WEBOTS_VERSION}.{note}")

    def import_webots(self):
        path = filedialog.askopenfilename(initialdir=WORLDS_DIR, filetypes=[("Monde Webots", "*.wbt")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
            bricks, start, rep = ct.import_webots(text)
        except (OSError, UnicodeDecodeError) as e:
            messagebox.showerror("Erreur de lecture", str(e))
            return
        if not bricks:
            messagebox.showwarning("Import Webots", "Aucune brique reconnue (droites 0,5 m / 1 m ou virages).")
            return
        if self.bricks and not messagebox.askyesno("Importer", "Remplacer le circuit actuel ?"):
            return
        self._push_history()
        self.bricks, self.start = bricks, start
        self.fit_view()
        lines = [f"{len(bricks)} briques importees"
                 + (f", {rep['recales']} recalee(s) sur le maillage" if rep["recales"] else "") + "."]
        if rep["ignores"]:
            lines.append(f"{len(rep['ignores'])} solide(s) ignore(s) :")
            lines += [f"- {n} ({x:.2f}, {y:.2f}) : {why}" for n, why, (x, y) in rep["ignores"][:8]]
            lines.append("Posez-les a la main sur le maillage (les cercles bleus marquent les murs ouverts).")
        if start is None:
            lines.append("Aucune voiture TT02 dans le monde : posez le depart (outil 4).")
        messagebox.showinfo("Import Webots", "\n".join(lines))


if __name__ == "__main__":
    App().mainloop()
