"""Lancement :  python -m psc_telemetry [--host 127.0.0.1] [--port 5555] [--replay runs/run_xxx.npz]"""
import argparse
import sys

from .dashboard import run
from .messages import DEFAULT_PORT


def main():
    ap = argparse.ArgumentParser(description="Dashboard télémétrie PSC CoVAPSy")
    ap.add_argument("--host", default="127.0.0.1", help="IP de la source (Webots: 127.0.0.1, Pi: son IP)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--replay", default=None, help="ouvrir directement un run .npz")
    ap.add_argument("--runs-dir", default="runs", help="dossier des enregistrements")
    ap.add_argument("--auto", action="store_true",
                    help="utilisé par le contrôleur : ne rien ouvrir si une fenêtre écoute déjà")
    a = ap.parse_args()
    sys.exit(run(f"tcp://{a.host}:{a.port}", a.replay, a.runs_dir, a.auto))


if __name__ == "__main__":
    main()
