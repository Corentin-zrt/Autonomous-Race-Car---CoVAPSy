# -*- coding: utf-8 -*-
"""Chargement d'une trajectoire précalculée (CSV de trajectoire_optimale)."""

import numpy as np


def charger_trajectoire_csv(chemin):
    """Lit un CSV s,x,y,cap,courbure,braquage,v,a_long,a_lat,t.

    Renvoie un dict prêt pour `PiloteCircuit._installer_traj` :
    x_m, y_m, s_m, cap_rad, courbure_1pm, v_mps, a_long_mps2, a_lat_mps2.
    """
    try:
        with open(chemin, encoding="utf-8") as f:
            entete = f.readline().lstrip("# ").strip()
    except OSError:
        raise
    meta = {}
    for t in entete.split():
        if "=" in t:
            k, v = t.split("=", 1)
            meta[k] = v
    d = np.genfromtxt(chemin, delimiter=",", names=True, skip_header=1)
    if d.dtype.names is None:
        raise ValueError(f"CSV de trajectoire illisible : {chemin}")
    return dict(
        x_m=np.atleast_1d(d["x_m"]), y_m=np.atleast_1d(d["y_m"]),
        s_m=np.atleast_1d(d["s_m"]), cap_rad=np.atleast_1d(d["cap_rad"]),
        courbure_1pm=np.atleast_1d(d["courbure_1pm"]),
        v_mps=np.atleast_1d(d["v_mps"]),
        a_long_mps2=np.atleast_1d(d["a_long_mps2"]),
        a_lat_mps2=np.atleast_1d(d["a_lat_mps2"]),
        meta=meta,
    )
