"""Onglet « Conduite » : carte, consignes / mesures en direct et profil de vitesse le long du tour."""
from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from . import theme
from .sources import HISTORY_S
from .widgets import Ring, Tile, panel

FENETRE_S = HISTORY_S["etat"]
DASH = QtCore.Qt.PenStyle.DashLine
COINS = np.array([(-0.10, -0.10), (0.34, -0.10), (0.34, 0.10), (-0.10, 0.10), (-0.10, -0.10)])  # TT-02
COL = {n: i for i, n in enumerate(
    ("t", "v", "v_cons", "v_prof", "braq", "braq_cons", "e_lat", "x", "y"))}


def txt(v, fmt, unite=""):
    return f"{v:{fmt}}{unite}" if math.isfinite(v) else "—"


def graphe(titre, unite):
    """Graphe au style du dashboard, dans son panneau. Renvoie (PlotWidget, panneau)."""
    p = pg.PlotWidget()
    p.showGrid(x=True, y=True, alpha=0.15)
    p.setMouseEnabled(x=False, y=False)
    p.setMenuEnabled(False)
    p.hideButtons()
    p.getAxis("left").setWidth(44)
    cap = QtWidgets.QLabel(f"{titre.upper()} ({unite})")
    cap.setObjectName("cap")
    lay = QtWidgets.QVBoxLayout()
    lay.setContentsMargins(10, 6, 10, 6)
    lay.setSpacing(2)
    haut = QtWidgets.QHBoxLayout()
    haut.addWidget(cap)
    haut.addStretch(1)
    lay.addLayout(haut)
    lay.addWidget(p, 1)
    p.entete = haut
    return p, panel(lay)


def courbe(p, nom, couleur, **style):
    """Ajoute une courbe et son entrée de légende (dans l'en-tête, jamais sur les données)."""
    c = p.plot(pen=pg.mkPen(couleur, width=2, **style), connect="finite", name=nom)
    trait = "┅" if style.get("style") == DASH else "━"
    lab = QtWidgets.QLabel(f'<span style="color:{couleur}">{trait}</span> {nom}')
    p.entete.addWidget(lab)
    p.entete.addSpacing(8)
    return c


def tracer(c, x, y):
    """setData, en évitant les courbes entièrement NaN (avertissements de numpy)."""
    if len(y) and np.isfinite(y).any():
        c.setData(x, y)
    else:
        c.setData([], [])


class Curseur(QtCore.QObject):
    """Au survol : ligne verticale et valeurs de toutes les courbes du graphe."""

    def __init__(self, plot, nom_x, unite_x, fmt="+.2f"):
        super().__init__(plot)
        self.p, self.nom_x, self.unite_x, self.fmt = plot, nom_x, unite_x, fmt
        self.ligne = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.MUTED))
        self.texte = pg.TextItem(color=theme.TEXT, fill=pg.mkBrush(theme.BG), border=pg.mkPen(theme.BORDER))
        for it in (self.ligne, self.texte):
            it.setZValue(50)
            it.hide()
            plot.addItem(it, ignoreBounds=True)
        plot.scene().sigMouseMoved.connect(self._bouge)
        plot.viewport().installEventFilter(self)

    def eventFilter(self, _, e):
        if e.type() == QtCore.QEvent.Type.Leave:
            self.ligne.hide()
            self.texte.hide()
        return False

    def _bouge(self, pos):
        vb = self.p.getViewBox()
        if not vb.sceneBoundingRect().contains(pos):
            return
        x = vb.mapSceneToView(pos).x()
        (x0, x1), (_, y1) = vb.viewRange()
        lignes = [f"{self.nom_x} {x:.1f} {self.unite_x}"]
        for c in self.p.getPlotItem().listDataItems():
            xs, ys = c.getData()
            if not c.name() or xs is None or not len(xs):
                continue
            i = int(np.nanargmin(np.abs(xs - x)))
            if abs(xs[i] - x) < (x1 - x0) / 50 and math.isfinite(ys[i]):
                lignes.append(f"{c.name()} : {ys[i]:{self.fmt}}")
        self.texte.setText("\n".join(lignes))
        self.texte.setAnchor((1.05, 0) if x > (x0 + x1) / 2 else (-0.05, 0))
        self.texte.setPos(x, y1)
        self.ligne.setPos(x)
        self.ligne.show()
        self.texte.show()


class VueConduite(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.ring = Ring(cap=20000, cols=len(COL))      # ~10 min à 31 Hz (trace sur la carte)
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        root.addLayout(self._tuiles())
        corps = QtWidgets.QHBoxLayout()
        corps.setSpacing(8)
        corps.addWidget(self._carte(), 5)
        corps.addLayout(self._courbes(), 6)
        root.addLayout(corps, 5)
        bas = QtWidgets.QHBoxLayout()
        bas.setSpacing(8)
        bas.addWidget(self._profil(), 4)
        bas.addWidget(self._details(), 2)
        root.addLayout(bas, 3)
        self.reset()

    # ------------------------------------------------------------------ construction
    def _tuiles(self):
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        self.tuile = {}
        for cle, nom, unite in (("v", "Vitesse", "m/s"), ("braq", "Braquage (+ = gauche)", "deg"),
                                ("e_lat", "Écart à la trajectoire", "cm"), ("tour", "Tour en cours", "s"),
                                ("avant", "Obstacle devant", "m"), ("score", "Localisation", "%")):
            self.tuile[cle] = Tile(nom, unite, detail=True)
            row.addWidget(self.tuile[cle], 1)
        return row

    def _carte(self):
        p = self.p_carte = pg.PlotWidget()
        p.setAspectLocked(True)
        p.setMenuEnabled(False)
        p.hideAxis("left")
        p.hideAxis("bottom")
        self.img = pg.ImageItem(axisOrder="row-major")
        # libre = gris foncé, inconnu = fond du panneau, mur = clair
        self.img.setLookupTable(pg.ColorMap(
            [0.0, 0.45, 0.5, 0.55, 1.0],
            ["#232a3a", "#171b25", theme.PANEL, "#2a3040", "#c9d1e3"]).getLookupTable(nPts=256))
        self.img.setLevels((0, 255))
        p.addItem(self.img)
        self.trace = p.plot(pen=pg.mkPen(theme.MESURE, width=1.5), connect="finite")
        self.traj_pts = pg.ScatterPlotItem(size=5, pen=None)
        self.scan_pts = pg.ScatterPlotItem(size=3, pen=None, brush=pg.mkBrush(theme.RED))
        self.visee = p.plot(pen=pg.mkPen(theme.CONSIGNE, width=1.5), symbol="o", symbolSize=8,
                            symbolBrush=theme.CONSIGNE, symbolPen=None)
        self.voiture = p.plot(pen=pg.mkPen(theme.TEXT, width=2), fillLevel=None)
        self.nez = p.plot(pen=pg.mkPen(theme.TEXT, width=3))
        p.addItem(self.traj_pts)
        p.addItem(self.scan_pts)
        for z, it in enumerate((self.trace, self.traj_pts, self.scan_pts, self.visee, self.voiture, self.nez)):
            it.setZValue(z + 1)
        self.rampe = pg.ColorMap([0.0, 0.5, 1.0], list(theme.PROFIL_RAMPE))

        cap = QtWidgets.QLabel("CARTE DU SLAM")
        cap.setObjectName("cap")
        self.suivre = QtWidgets.QComboBox()
        self.suivre.addItems(["Piste entière", "Suivre la voiture"])
        self.suivre.currentIndexChanged.connect(self._cadrer)
        haut = QtWidgets.QHBoxLayout()
        haut.addWidget(cap)
        haut.addStretch(1)
        haut.addWidget(self.suivre)
        self.legende = QtWidgets.QLabel()
        self.legende.setObjectName("key")
        lay = QtWidgets.QVBoxLayout()
        lay.setContentsMargins(10, 6, 10, 6)
        lay.addLayout(haut)
        lay.addWidget(p, 1)
        lay.addWidget(self.legende)
        return panel(lay)

    def _courbes(self):
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(8)
        self.g_v, f1 = graphe("Vitesse", "m/s")
        self.g_b, f2 = graphe("Braquage", "°, + = gauche")
        self.g_e, f3 = graphe("Écart à la trajectoire", "cm, + = à gauche")
        self.c = {
            "v_prof": courbe(self.g_v, "profil × facteur", theme.PROFIL),
            "v_cons": courbe(self.g_v, "consigne", theme.CONSIGNE),
            "v": courbe(self.g_v, "mesurée", theme.MESURE),
            "braq_cons": courbe(self.g_b, "consigne", theme.CONSIGNE),
            "braq": courbe(self.g_b, "réel", theme.MESURE),
            "e_lat": courbe(self.g_e, "écart latéral", theme.MESURE),
        }
        self.butees = [pg.InfiniteLine(angle=0, pen=pg.mkPen(theme.MUTED, style=DASH)) for _ in range(2)]
        for b in self.butees:
            self.g_b.addItem(b, ignoreBounds=True)
        self.g_e.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen(theme.MUTED)), ignoreBounds=True)
        for g, f in ((self.g_v, f1), (self.g_b, f2), (self.g_e, f3)):
            g.setXRange(-FENETRE_S, 0, padding=0)
            Curseur(g, "t", "s")
            col.addWidget(f, 1)
        self.g_v.setLimits(yMin=0)
        return col

    def _profil(self):
        self.g_p, cadre = graphe("Profil de vitesse le long du tour", "m/s")
        self.cp = {
            "profil": courbe(self.g_p, "profil optimal", theme.PROFIL, style=DASH),
            "cible": courbe(self.g_p, "profil × facteur", theme.PROFIL),
            "dernier": courbe(self.g_p, "tour précédent", theme.MUTED),
            "cours": courbe(self.g_p, "tour en cours", theme.MESURE),
        }
        self.g_p.setLabel("bottom", "abscisse le long de la trajectoire (m)")
        self.ici = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.TEXT, width=1.5))
        self.g_p.addItem(self.ici, ignoreBounds=True)
        self.attente = QtWidgets.QLabel(
            "Disponible à la fin du tour de cartographie, quand la trajectoire est calculée.")
        self.attente.setObjectName("key")
        self.attente.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        lay = QtWidgets.QVBoxLayout(self.g_p)       # texte centré par-dessus le graphe vide
        lay.addWidget(self.attente)
        self.attente.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        Curseur(self.g_p, "s", "m", fmt=".2f")
        return cadre

    def _details(self):
        lay = QtWidgets.QVBoxLayout()
        lay.setContentsMargins(12, 6, 12, 6)
        cap = QtWidgets.QLabel("DÉTAILS")
        cap.setObjectName("cap")
        lay.addWidget(cap)
        self.grille = QtWidgets.QGridLayout()
        self.grille.setVerticalSpacing(3)
        self.ligne = {}
        for nom in ("Tour théorique (facteur actuel)", "Facteur de vitesse", "Accélération latérale",
                    "Accélération longitudinale", "Écart de cap", "Distance parcourue",
                    "Calcul du contrôleur", "Vitesse de simulation"):
            self._detail(nom)
        contenu = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(contenu)
        v.setContentsMargins(0, 0, 6, 0)
        v.addLayout(self.grille)
        v.addStretch(1)
        zone = QtWidgets.QScrollArea()
        zone.setWidgetResizable(True)
        zone.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        zone.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        zone.setWidget(contenu)
        lay.addWidget(zone, 1)
        return panel(lay)

    def _detail(self, nom):
        i = self.grille.rowCount()
        k, v = QtWidgets.QLabel(nom), QtWidgets.QLabel("—")
        k.setObjectName("key")
        v.setObjectName("num")
        v.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        self.grille.addWidget(k, i, 0)
        self.grille.addWidget(v, i, 1)
        self.ligne[nom] = v

    # ------------------------------------------------------------------ données
    def reset(self):
        self.ring.clear()
        self.etat = self.traj = self.carte = None
        self._scan = self._scan_monde = None
        self.tours = {}                 # numéro de tour -> ([s], [v])
        self._dernier = None            # (numéro, s, v) du tour précédent, prêt à tracer
        self._calcul = []               # (t, ms) sur la dernière seconde
        self.effacer_traj()
        self.img.clear()
        for c in (*self.c.values(), self.trace, self.visee, self.voiture, self.nez):
            c.setData([], [])
        self.scan_pts.setData([], [])
        for t in self.tuile.values():
            t.set("—", theme.MUTED, "")
        for v in self.ligne.values():
            v.setText("—")

    def effacer_traj(self):
        self.traj = None
        self.traj_pts.setData([], [])
        for c in self.cp.values():
            c.setData([], [])
        self._facteur_trace = None
        self._axes_profil(False)
        self.g_e.setYRange(-20, 20)
        self.ici.hide()
        self.attente.show()
        self.legende.setText("Points rouges : lidar. Trait bleu : chemin parcouru.")

    def _axes_profil(self, visibles):
        for a in ("left", "bottom"):        # pas de graduations sans données
            self.g_p.getAxis(a).setStyle(showValues=visibles)

    def ajouter_carte(self, m):
        self.carte = m
        self.img.setImage(m.img, autoLevels=False)
        h, w = m.img.shape
        self.img.setRect(QtCore.QRectF(m.ox, m.oy, w * m.res, h * m.res))
        self._cadrer()

    def ajouter_traj(self, m):
        self.ring.clear()               # la carte vient d'être recalée : l'ancienne trace est décalée
        self.tours, self._dernier = {}, None
        self.effacer_traj()
        if not len(m.pts):
            return
        self.traj = m
        s, x, y, v, _ = m.pts.T
        f = (v - v.min()) / max(float(np.ptp(v)), 1e-6)
        self.traj_pts.setData(x, y, brush=[pg.mkBrush(c) for c in self.rampe.map(f, "qcolor")])
        self.attente.hide()
        self._axes_profil(True)
        self.g_e.enableAutoRange(axis="y")
        self.ici.show()
        self.g_p.setXRange(0, m.longueur, padding=0.01)
        a, _, b = theme.PROFIL_RAMPE
        self.legende.setText(
            f'Trajectoire optimale : <span style="color:{a}">●</span> {v.min():.1f} m/s → '
            f'<span style="color:{theme.PROFIL}">●</span> → <span style="color:{b}">●</span> {v.max():.1f} m/s'
            "  ·  points rouges : lidar  ·  trait bleu : chemin parcouru")

    def ajouter_scan(self, m):
        self._scan = m

    def ajouter_etat(self, m):
        self.etat = m
        if self.traj is None or m.t >= self.traj.t:
            self.ring.append((m.t, m["v"], m["v_cons"], m["v_prof"] * m["facteur"], m["braq"],
                              m["braq_cons"], 100 * m["e_lat"], m["x"], m["y"]))
        if math.isfinite(m["tour"]) and math.isfinite(m["s"]):
            n = int(m["tour"])
            if n not in self.tours:
                prec = self.tours.get(n - 1)
                self._dernier = None if prec is None else (n - 1, *self._par_abscisse(*prec))
                self.tours = {n: ([], [])}
            self.tours[n][0].append(m["s"])
            self.tours[n][1].append(m["v"])
        if math.isfinite(m["calcul_ms"]):
            self._calcul.append((m.t, m["calcul_ms"]))
            while self._calcul[0][0] < m.t - 1.0:
                self._calcul.pop(0)
        # le scan est placé avec la pose du même instant
        if self._scan is not None and m.t >= self._scan.t:
            a = np.radians(self._scan.angles)
            ok = np.isfinite(self._scan.ranges)
            r = self._scan.ranges[ok]
            self._scan_monde = self._vers_carte(
                m, np.stack([m["lidar_x"] + r * np.cos(a[ok]), r * np.sin(a[ok])], 1))
            self._scan = None

    @staticmethod
    def _vers_carte(m, pts):
        c, s = math.cos(math.radians(m["cap"])), math.sin(math.radians(m["cap"]))
        return pts @ np.array([[c, s], [-s, c]]) + (m["x"], m["y"])

    def _par_abscisse(self, s, v):
        """Coupe la courbe là où s repasse de la fin du tour à 0."""
        s, v = np.array(s, float), np.array(v, float)
        if self.traj is None or len(s) < 2:
            return s, v
        i = np.flatnonzero(np.abs(np.diff(s)) > self.traj.longueur / 2) + 1
        return np.insert(s, i, s[i]), np.insert(v, i, np.nan)

    # ------------------------------------------------------------------ affichage
    def _cadrer(self):
        if self.suivre.currentIndex() == 1 and self.etat is not None:
            x, y = self.etat["x"], self.etat["y"]
            self.p_carte.setRange(xRange=(x - 2, x + 2), yRange=(y - 2, y + 2), padding=0)
        elif self.carte is not None:
            m = self.carte
            h, w = m.img.shape
            self.p_carte.setRange(xRange=(m.ox, m.ox + w * m.res), yRange=(m.oy, m.oy + h * m.res),
                                  padding=0.03)

    def dessiner(self):
        m = self.etat
        if m is None:
            return
        self._dessiner_tuiles(m)
        self._dessiner_details(m)
        self._dessiner_carte(m)
        v = self.ring.view()
        if len(v):
            v = v[np.searchsorted(v[:, 0], v[-1, 0] - FENETRE_S):]
            x = v[:, 0] - v[-1, 0]
            for nom, c in self.c.items():
                tracer(c, x, v[:, COL[nom]])
        if math.isfinite(m["braq_max"]):
            b = m["braq_max"]
            self.butees[0].setPos(b)
            self.butees[1].setPos(-b)
            self.g_b.setYRange(-1.2 * b, 1.2 * b, padding=0)
        self._dessiner_profil(m)

    def _dessiner_carte(self, m):
        v = self.ring.view()
        pas = max(1, len(v) // 2000)
        tracer(self.trace, v[::pas, COL["x"]], v[::pas, COL["y"]])
        if not math.isfinite(m["x"]):
            return
        c = self._vers_carte(m, COINS)
        self.voiture.setData(c[:, 0], c[:, 1])
        n = self._vers_carte(m, np.array([(0.18, 0.0), (0.50, 0.0)]))
        self.nez.setData(n[:, 0], n[:, 1])
        if self._scan_monde is not None:
            self.scan_pts.setData(self._scan_monde[:, 0], self._scan_monde[:, 1])
        if math.isfinite(m["cible_x"]):
            self.visee.setData([m["x"], m["cible_x"]], [m["y"], m["cible_y"]])
        else:
            self.visee.setData([], [])
        if self.suivre.currentIndex() == 1:
            self._cadrer()

    def _dessiner_profil(self, m):
        if self.traj is None:
            return
        s, v = self.traj.pts[:, 0], self.traj.pts[:, 3]
        f = m["facteur"]
        if f != self._facteur_trace:
            self._facteur_trace = f
            self.cp["profil"].setData(s, v)
            self.cp["cible"].setData(s, v * f)
            self.g_p.setYRange(0, 1.08 * float(v.max()) * max(1.0, f), padding=0)
        tracer(self.cp["cours"], *self._par_abscisse(*self.tours.get(int(m["tour"]), ((), ())))
               if math.isfinite(m["tour"]) else ((), ()))
        tracer(self.cp["dernier"], *(self._dernier[1:] if self._dernier else ((), ())))
        if math.isfinite(m["s"]):
            self.ici.setPos(m["s"])

    def _dessiner_tuiles(self, m):
        t = self.tuile
        t["v"].set(txt(m["v"], ".2f"), theme.TEXT,
                   f"consigne {txt(m['v_cons'], '.2f')} · profil {txt(m['v_prof'] * m['facteur'], '.2f')}")
        butee = abs(m["braq_cons"]) >= m["braq_max"] - 0.1
        t["braq"].set(txt(m["braq"], "+.1f"), theme.AMBER if butee else theme.TEXT,
                      f"consigne {txt(m['braq_cons'], '+.1f')}"
                      + (" · EN BUTÉE" if butee else f" · trajectoire {txt(m['braq_prof'], '+.1f')}"))
        t["e_lat"].set(txt(100 * m["e_lat"], "+.1f"), theme.TEXT,
                       f"cap {txt(m['e_cap'], '+.1f', '°')}" if self.traj else "pas encore de trajectoire")
        t["tour"].set(txt(m["t_tour"], ".1f"), theme.TEXT,
                      f"n° {m['tour']:.0f} · dernier {txt(m['t_dernier'], '.2f')} · "
                      f"meilleur {txt(m['t_meilleur'], '.2f')}"
                      if math.isfinite(m["tour"]) else "chrono au début de la course")
        ttc = m["ttc"]
        t["avant"].set(txt(m["d_avant"], ".2f"),
                       theme.RED if ttc < 0.4 else theme.AMBER if ttc < 1.0 else theme.TEXT,
                       f"collision dans {ttc:.1f} s à cette vitesse" if ttc < 10 else "voie libre à cette vitesse"
                       if math.isfinite(ttc) else "")
        perdu = m["score"] < m["score_min"]
        t["score"].set(txt(100 * m["score"], ".0f"), theme.RED if perdu else theme.TEXT,
                       ("RECALAGE MAUVAIS · " if perdu else "")
                       + f"x {txt(m['x'], '+.2f')} · y {txt(m['y'], '+.2f')} · cap {txt(m['cap'], '+.0f', '°')}")

    def _dessiner_details(self, m):
        f = m["facteur"]
        calc = [c for _, c in self._calcul]
        lim = txt(m["a_lat_max"], ".1f")
        valeurs = {
            "Tour théorique (facteur actuel)": txt(self.traj.temps / f, ".2f", " s")
            if self.traj and f > 0 else "—",
            "Facteur de vitesse": txt(f, ".1f", " ×"),
            "Accélération latérale": f"{txt(m['a_lat'], '+.2f')} / {lim} m/s²",
            "Accélération longitudinale": txt(m["a_long"], "+.2f", " m/s²"),
            "Écart de cap": txt(m["e_cap"], "+.1f", "°"),
            "Distance parcourue": txt(m["dist"], ".1f", " m"),
            "Calcul du contrôleur": f"moy. {np.mean(calc):.1f} · max {max(calc):.1f} / "
                                    f"{txt(m['pas_ms'], '.0f')} ms" if calc else "—",
            "Vitesse de simulation": txt(m["temps_reel"], ".2f", " × temps réel"),
        }
        for nom, v in m.extra.items():
            if nom not in self.ligne:
                self._detail(nom)
            valeurs[nom] = txt(v, ".3g")
        for nom, v in valeurs.items():
            if self.ligne[nom].text() != v:
                self.ligne[nom].setText(v)
