# Simulateur Webots CoVAPSy (R2023b)

Projet Webots de la course CoVAPSy, avec nos contrôleurs. Ouvrir
`worlds/Piste_CoVAPSy_2023b.wbt` dans **Webots R2023b**.

Dans Webots, *Tools > Preferences > Python command* doit pointer vers un Python
où `numpy` (et `pyzmq` pour `psc_bridge`) est installé : `pip install -r ../requirements.txt`.

## Contrôleurs (`controllers/`)
| Dossier | Rôle |
|---|---|
| `controller_jaune` | Voiture jaune : tour de cartographie (SLAM), calcul de la trajectoire optimale puis course en pure pursuit. Voir [`README_trajectoire.md`](controllers/controller_jaune/README_trajectoire.md). |
| `controller_violet` | Contrôleur de base fourni (Follow The Gap simple). |
| `my_controller_c` | Exemple de contrôleur en C (`make` pour compiler ; binaires non versionnés). |
| `psc_bridge` | Pont Webots → ZeroMQ : publie le lidar et l'IMU de la voiture. |
| `psc_telemetry` | Dashboard de télémétrie (live, enregistrement, replay) : `python -m psc_telemetry` depuis `controllers/`. |

Les fichiers `slam2d.py` et `carte_io.py` de `controller_jaune` sont des copies
adaptées de [`lidar/`](../lidar) et [`trajectoire/`](../trajectoire) : Webots
n'importe que les modules du dossier du contrôleur. `trajectoire_np.py` reprend
la méthode de `trajectoire/trajectoire_optimale.py` sans scipy.

## Protos et mondes
* `protos/` : voiture TT-02 (`TT02_2023b.proto`), roues, lidar RPLidar A2, carrosseries STL.
* `worlds/` : piste CoVAPSy 2023b.
