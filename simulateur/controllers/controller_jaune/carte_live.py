# -*- coding: utf-8 -*-
"""
Carte SLAM en temps reel pendant une simulation Webots (voiture jaune).

Le controleur ne dessine rien lui-meme : il lance ce fichier dans un second
processus Python (fenetre matplotlib) et lui envoie, quelques fois par
seconde, la carte du SLAM, la pose de la voiture, le dernier scan lidar et le
chemin parcouru. L'envoi se fait dans un thread : la boucle de controle ne
bloque jamais, meme si la fenetre est lente ou fermee.

Cote controleur (voir controller_jaune.py) :
    from carte_live import CarteLive
    carte = CarteLive(periode_s=0.2)
    ...
    carte.publier(pilote, points_lidar, t)     # a chaque scan

Cote fenetre (lancee automatiquement) :
    python carte_live.py <port> <cle>
"""

import math
import os
import subprocess
import sys
import threading

import numpy as np
from multiprocessing.connection import Client, Listener


# ======================================================================
#  Cote controleur
# ======================================================================
class CarteLive:
    """Lance la fenetre et lui envoie l'etat du pilote, sans bloquer."""

    def __init__(self, periode_s=0.2, periode_carte_s=0.5):
        self.periode_s = periode_s              # pose + scan
        self.periode_carte_s = periode_carte_s  # grille (plus lourde)
        self.t_envoi = -1e9
        self.t_carte = -1e9
        self.actif = True
        self._dernier = None
        self._evt = threading.Event()
        self._verrou = threading.Lock()
        self._traj_envoyee = None
        try:
            cle = os.urandom(16)
            self._listener = Listener(("127.0.0.1", 0), authkey=cle)
            port = self._listener.address[1]
            script = os.path.abspath(__file__)
            self._proc = subprocess.Popen(
                [sys.executable, script, str(port), cle.hex()],
                cwd=os.path.dirname(script))
        except Exception as e:                  # pas de fenetre, on continue
            print(f"[carte] fenetre temps reel indisponible : {e}")
            self.actif = False
            return
        threading.Thread(target=self._envoyer, daemon=True).start()

    # -- thread d'envoi : prend toujours le dernier etat (les anciens sont jetes)
    def _envoyer(self):
        try:
            conn = self._listener.accept()
        except Exception as e:
            print(f"[carte] connexion a la fenetre impossible : {e}")
            self.actif = False
            return
        while self.actif:
            self._evt.wait()
            self._evt.clear()
            with self._verrou:
                msg, self._dernier = self._dernier, None
            if msg is None:
                continue
            if "L" in msg:                      # log-odds -> probabilite 0..255
                msg["P"] = (255.0 / (1.0 + np.exp(-msg.pop("L")))).astype(np.uint8)
            try:
                conn.send(msg)
            except (OSError, EOFError, BrokenPipeError):
                print("[carte] fenetre fermee : plus d'affichage temps reel")
                self.actif = False

    def publier(self, pilote, pts_lidar, t, etiquette="", verite=None):
        """A appeler a chaque scan ; n'envoie que toutes les periode_s."""
        if not self.actif or t - self.t_envoi < self.periode_s:
            return
        self.t_envoi = t
        x, y, th = pilote.pose                  # pose du lidar (repere carte)
        ar = pilote.arriere()
        tr = pilote.slam.trajectory
        pas = max(1, len(tr) // 3000)
        msg = dict(t=t, phase=(pilote.phase + "  " + etiquette).strip(),
                   lidar=np.array([x, y, th]), arriere=np.array(ar),
                   avance=pilote.avance_lidar,
                   score=float(pilote.slam.score),
                   chemin=np.array(tr[::pas] + [tr[-1]]) if tr else None,
                   dist=float(pilote.dist_parcourue))
        if verite is not None:
            xv, yv, tv = verite
            msg["verite"] = np.array([xv - pilote.avance_lidar * math.cos(tv),
                                      yv - pilote.avance_lidar * math.sin(tv), tv])
        if pts_lidar is not None and len(pts_lidar):
            c, s = math.cos(th), math.sin(th)
            msg["scan"] = np.column_stack(
                [c * pts_lidar[:, 0] - s * pts_lidar[:, 1] + x,
                 s * pts_lidar[:, 0] + c * pts_lidar[:, 1] + y]).astype(np.float32)
        if t - self.t_carte >= self.periode_carte_s:
            self.t_carte = t
            g = pilote.slam.maps[0]
            msg["L"] = g.L.copy()
            msg["origine"], msg["res"] = g.origin, g.res
        if pilote.traj is not None and pilote.traj is not self._traj_envoyee:
            msg["course"] = pilote.traj["xy"].copy()
            self._traj_envoyee = pilote.traj
        with self._verrou:
            if self._dernier is not None:       # garder la carte / trajectoire
                for k in ("L", "origine", "res", "course"):   # non encore envoyees
                    if k in self._dernier and k not in msg:
                        msg[k] = self._dernier[k]
            self._dernier = msg
        self._evt.set()


# ======================================================================
#  Cote fenetre
# ======================================================================
def _fenetre(port, cle):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    conn = Client(("127.0.0.1", port), authkey=cle)
    plt.rcParams["toolbar"] = "toolbar2"
    fig, ax = plt.subplots(figsize=(7.5, 7.5), num="Carte SLAM - voiture jaune")
    ax.set_facecolor("#cfcfcf")
    img = ax.imshow(np.full((2, 2), 128, np.uint8), cmap="gray_r", origin="lower",
                    vmin=0, vmax=255, interpolation="nearest", extent=(0, 1, 0, 1))
    course, = ax.plot([], [], "-", color="#1f77b4", lw=1.5, alpha=0.8,
                      label="trajectoire optimale")
    chemin, = ax.plot([], [], "-", color="#ff7f0e", lw=1.2, label="chemin parcouru")
    scan, = ax.plot([], [], ".", color="#d62728", ms=2, label="scan lidar")
    voiture = Polygon(np.zeros((5, 2)), closed=True, fc="#f2c200", ec="k",
                      lw=1.2, zorder=5, label="voiture")
    ax.add_patch(voiture)
    reelle = Polygon(np.zeros((5, 2)), closed=True, fc="none", ec="#2ca02c",
                     lw=1.5, ls="--", zorder=6, label="position réelle (Webots)")
    ax.add_patch(reelle)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper right", fontsize=8)
    titre = ax.set_title("en attente du SLAM (touche A dans Webots)")
    fig.tight_layout()

    # contour de la voiture (repere essieu arriere : x avant, y gauche)
    LONG_AR, LONG_AV, DEMI_LARG = 0.08, 0.38, 0.10
    forme = np.array([[-LONG_AR, -DEMI_LARG], [LONG_AV - 0.06, -DEMI_LARG],
                      [LONG_AV, 0.0], [LONG_AV - 0.06, DEMI_LARG],
                      [-LONG_AR, DEMI_LARG]])

    suivre = [True]           # cadrage automatique, coupe des que l'on zoome

    def touche(ev):
        if ev.key == "f":
            suivre[0] = not suivre[0]
    fig.canvas.mpl_connect("key_press_event", touche)

    def zoom_manuel(ev):
        tb = getattr(fig.canvas, "toolbar", None)
        mode = getattr(tb, "mode", "") if tb is not None else ""
        if str(getattr(mode, "value", mode)):
            suivre[0] = False
    fig.canvas.mpl_connect("button_release_event", zoom_manuel)

    plt.show(block=False)
    boite = None
    while plt.fignum_exists(fig.number):
        msg = None
        try:
            while conn.poll(0):                 # ne garder que le plus recent
                m = conn.recv()
                if msg is not None:
                    for k in ("P", "origine", "res", "course"):
                        if k in msg and k not in m:
                            m[k] = msg[k]
                msg = m
        except (EOFError, OSError):
            break                               # simulation arretee / relancee
        if msg is None:
            plt.pause(0.05)
            continue

        if "P" in msg:
            P, o, r = msg["P"], msg["origine"], msg["res"]
            connu = np.abs(P.astype(np.int16) - 128) > 13
            if connu.any():
                iy, ix = np.nonzero(connu)
                a, b = max(iy.min() - 10, 0), min(iy.max() + 11, P.shape[0])
                c, d = max(ix.min() - 10, 0), min(ix.max() + 11, P.shape[1])
                img.set_data(P[a:b, c:d])
                img.set_extent((o + c * r, o + d * r, o + a * r, o + b * r))
                boite = (o + c * r, o + d * r, o + a * r, o + b * r)
        if "course" in msg:
            course.set_data(msg["course"][:, 0], msg["course"][:, 1])
        if msg.get("chemin") is not None:
            chemin.set_data(msg["chemin"][:, 0], msg["chemin"][:, 1])
        if "scan" in msg:
            scan.set_data(msg["scan"][:, 0], msg["scan"][:, 1])
        xa, ya, th = msg["arriere"]
        cth, sth = math.cos(th), math.sin(th)
        voiture.set_xy(forme @ np.array([[cth, sth], [-sth, cth]]) + [xa, ya])
        if "verite" in msg:
            xv, yv, tv = msg["verite"]
            cv, sv = math.cos(tv), math.sin(tv)
            reelle.set_xy(forme @ np.array([[cv, sv], [-sv, cv]]) + [xv, yv])

        if suivre[0]:
            pts = [[xa - 1.5, ya - 1.5], [xa + 1.5, ya + 1.5]]
            if boite is not None:
                pts += [[boite[0], boite[2]], [boite[1], boite[3]]]
            pts = np.array(pts)
            (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
            cx, cy, h = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2 + 0.3
            ax.set_xlim(cx - h, cx + h)
            ax.set_ylim(cy - h, cy + h)

        xl, yl, _ = msg["lidar"]
        titre.set_text(f"t={msg['t']:6.1f} s   {msg['phase']}   "
                       f"x={xl:+.2f}  y={yl:+.2f}  cap={math.degrees(th):+.0f}°   "
                       f"score={msg['score']:.2f}"
                       + ("" if suivre[0] else "   [F : recadrer]"))
        fig.canvas.draw_idle()
        plt.pause(0.03)
    try:
        conn.close()
    except Exception:
        pass
    plt.close("all")


if __name__ == "__main__":
    _fenetre(int(sys.argv[1]), bytes.fromhex(sys.argv[2]))
