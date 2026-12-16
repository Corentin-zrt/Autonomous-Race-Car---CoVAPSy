"""Côté contrôleur : publication ZeroMQ et ouverture automatique du dashboard.

Règle d'or : la télémétrie ne doit jamais ralentir ni arrêter la voiture. Les envois ne bloquent pas,
et sans pyzmq, sans PyQt6 ou avec un port déjà pris, le contrôleur roule normalement.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

from .messages import DEFAULT_PORT

DOSSIER_CONTROLEURS = Path(__file__).resolve().parent.parent
INSTALLER = "pip install -r requirements.txt, avec le Python réglé dans Webots"


class Emetteur:
    """Socket de publication non bloquante.

    XPUB signale chaque nouvel abonné : les messages « retenus » (carte, trajectoire), envoyés
    rarement, lui sont alors renvoyés. Un dashboard ouvert en cours de route affiche donc tout."""

    def __init__(self, port=DEFAULT_PORT, hote="127.0.0.1"):
        import zmq
        self._zmq = zmq
        self.adresse = f"tcp://{hote}:{port}"
        self._sock = None
        self._prochain_essai = 0.0
        self._refus_signale = False
        self._retenus = {}          # topic -> message complet

    def _ouvrir(self):
        """Ouvre le port ; s'il est pris (ancien contrôleur en train de se fermer), réessaie chaque seconde."""
        if self._sock is not None:
            return True
        if time.monotonic() < self._prochain_essai:
            return False
        s = self._zmq.Context.instance().socket(self._zmq.XPUB)
        s.setsockopt(self._zmq.LINGER, 0)           # ne retarde pas l'arrêt du contrôleur
        s.setsockopt(self._zmq.XPUB_VERBOSE, 1)
        try:
            s.bind(self.adresse)
        except self._zmq.ZMQError as e:
            s.close(0)
            self._prochain_essai = time.monotonic() + 1.0
            if not self._refus_signale:
                self._refus_signale = True
                print(f"[telemetrie] {self.adresse} indisponible ({e}) : nouvel essai chaque seconde")
            return False
        self._sock = s
        return True

    def _envoyer(self, frames):
        try:
            self._sock.send_multipart(frames, self._zmq.NOBLOCK)
        except self._zmq.Again:
            pass

    def publier(self, frames, retenir=False):
        if retenir:
            self._retenus[frames[0]] = frames
        if not self._ouvrir():
            return
        nouveau = False
        while True:
            try:
                nouveau |= self._sock.recv(self._zmq.NOBLOCK)[:1] == b"\x01"
            except self._zmq.Again:
                break
        if nouveau:
            for topic, m in self._retenus.items():
                if m is not frames:
                    self._envoyer(m)
        self._envoyer(frames)

    def close(self):
        if self._sock is not None:
            self._sock.close(0)
            self._sock = None


def env_sans_webots(env):
    """Copie de l'environnement sans les bibliothèques de Webots.

    Webots ajoute ses dossiers aux chemins de bibliothèques du contrôleur ; or il embarque son propre
    Qt, qui entrerait en conflit avec celui de PyQt6."""
    env = dict(env)
    racine = env.get("WEBOTS_HOME")
    if not racine:
        return env
    racine = os.path.normcase(os.path.normpath(racine))

    def dans_webots(chemin):
        c = os.path.normcase(os.path.normpath(chemin))
        return c == racine or c.startswith(racine + os.sep)

    for cle in ("PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "PYTHONPATH",
                "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
        for nom in [k for k in env if k.upper() == cle]:        # « Path » sous Windows
            reste = [c for c in env[nom].split(os.pathsep) if c and not dans_webots(c)]
            if reste:
                env[nom] = os.pathsep.join(reste)
            else:
                del env[nom]
    return env


def lancer_dashboard(port=DEFAULT_PORT):
    """Ouvre le dashboard dans un processus séparé. Renvoie True s'il a été lancé.

    Après un reset de la simulation, la fenêtre déjà ouverte est réutilisée : --auto quitte
    aussitôt si un dashboard écoute déjà ce port."""
    manquants = [m for m in ("pyqtgraph", "PyQt6") if importlib.util.find_spec(m) is None]
    if manquants:
        print(f"[telemetrie] interface non ouverte, il manque {', '.join(manquants)} : {INSTALLER}")
        return False
    options = {}
    if sys.platform == "win32":
        options["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    runs = DOSSIER_CONTROLEURS / "runs"
    try:
        runs.mkdir(exist_ok=True)
        with open(runs / "dashboard.log", "w", encoding="utf-8") as log:
            subprocess.Popen([sys.executable, "-m", "psc_telemetry", "--auto", "--port", str(port)],
                             cwd=DOSSIER_CONTROLEURS, env=env_sans_webots(os.environ),
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, **options)
    except OSError as e:
        print(f"[telemetrie] interface non ouverte : {e}")
        return False
    print("[telemetrie] interface ouverte (en cas de problème : controllers/runs/dashboard.log)")
    return True
