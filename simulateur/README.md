# Simulateur Webots CoVAPSy (R2023b)

Projet Webots de la course CoVAPSy, avec nos contrôleurs. Ouvrir
`worlds/Piste_CoVAPSy_2023b.wbt` ou `worlds/Piste_PSC_1.wbt` dans **Webots R2023b**.
La piste `Piste_PSC_1` est générée avec `WorldCircuitGen/` (éditeur de circuits
brique par brique, export Webots et carte Nav2).

Dans Webots, *Tools > Preferences > Python command* doit pointer vers un Python
où les dépendances sont installées : `pip install -r ../requirements.txt` (`numpy` suffit pour rouler ;
`pyzmq`, `pyqtgraph` et `PyQt6` servent à l'interface de télémétrie).

## Contrôleurs (`controllers/`)
| Dossier | Rôle |
|---|---|
| `controller_jaune` | Voiture jaune : tour de cartographie (SLAM), calcul de la trajectoire optimale puis course en pure pursuit. Voir [`README_trajectoire.md`](controllers/controller_jaune/README_trajectoire.md). |
| `controller_violet` | Contrôleur de base fourni (Follow The Gap simple). |
| `my_controller_c` | Exemple de contrôleur en C (`make` pour compiler ; binaires non versionnés). |
| `psc_bridge` | Pont Webots → ZeroMQ : publie le lidar et l'IMU de la voiture. |
| `psc_telemetry` | Interface de télémétrie (direct, enregistrement, replay), ouverte automatiquement par `controller_jaune`. Voir ci-dessous. |

Le contrôleur `controller_jaune` est une enveloppe Webots : le noyau partagé
(SLAM, cartes, planification, machine à états, lidar tournant) est dans le paquet
[`covapsy/`](../covapsy) à la racine du dépôt. Les paramètres de la voiture sont
dans [`config/tt02.yaml`](../config/tt02.yaml). `trajectoire_np.py` est la version
sans scipy de la planification, utilisable dans Webots.

## Interface de télémétrie
Elle s'ouvre toute seule au lancement de la simulation. Après un reset, la même fenêtre est réutilisée.

* **Conduite** : vitesse et braquage (consigne / réel), carte du SLAM avec la trajectoire optimale,
  profil de vitesse le long du tour comparé à la vitesse réelle, écart à la trajectoire, temps au tour,
  distance et temps avant collision, qualité de la localisation, temps de calcul.
  Le bandeau indique la phase du pilote et l'algorithme qui conduit réellement la voiture.
* **Capteurs** : lidar brut et IMU (avec `psc_bridge`).

Raccourcis : **R** démarre / arrête l'enregistrement (dans `controllers/runs/`), **Espace** lecture / pause
en replay. Survoler une courbe affiche ses valeurs.

| Besoin | Commande ou réglage |
|---|---|
| Revoir un run | `python -m psc_telemetry --replay runs/run_xxx.npz` depuis `controllers/` |
| Ne pas ouvrir la fenêtre, garder les données | variable d'environnement `PSC_TELEMETRIE=envoi` |
| Tout désactiver | `PSC_TELEMETRIE=0` |
| Essayer l'interface sans Webots | `python test_pilote_2d.py piste_webots.yaml --x0 -1.87 --y0 -1.96 --telemetrie` depuis `controller_jaune/` |

**Ajouter une métrique**, depuis `controller_jaune.py` (elle apparaît dans « Détails » et dans les runs) :
```python
telemetrie.metrique("Écart voiture devant (m)", 1.2)
```
Pour une grandeur permanente, ajouter une ligne à `CHAMPS_ETAT` dans `psc_telemetry/messages.py` et la
remplir dans `controller_jaune/telemetrie.py`.

Côté voiture, `telemetrie.py` ne fait que lire le pilote : si l'interface est fermée, ou si la télémétrie
échoue, la conduite continue à l'identique. Le port 5555 est aussi celui de `psc_bridge` : ne pas
utiliser les deux en même temps.

Les temps au tour et l'écart à la trajectoire sont calculés avec la position estimée par le SLAM : ils ne
sont fiables que si la localisation l'est (les points rouges du lidar doivent tomber sur les murs).

## Protos et mondes
* `protos/` : voiture TT-02 (`TT02_2023b.proto`), roues, lidar RPLidar A2, carrosseries STL.
* `worlds/` : pistes `Piste_CoVAPSy_2023b` et `Piste_PSC_1`.
