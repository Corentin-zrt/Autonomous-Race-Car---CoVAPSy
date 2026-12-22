# Autonomous Race Car – CoVAPSy

Projet scientifique collectif (PSC, École polytechnique) : voiture autonome
pour la course [CoVAPSy](https://ajuton-ens.github.io/CourseVoituresAutonomesSaclay/)
(châssis TT-02, lidar, Raspberry Pi).

## Structure
```
.
├── lidar/                 Lidar Hokuyo UTM-30LX-EW : affichage live + SLAM 2D par scan matching
├── trajectoire/           Génération de circuit, trajectoire optimale et profil de vitesse
├── simulateur/            Projet Webots R2023b (piste, voiture TT-02, contrôleurs)
├── WorldCircuitGen/       Éditeur de circuits : export vers Webots et cartes ROS
├── tests/                 Tests automatiques (pytest)
└── docs/                  Documents du projet (proposition INF10)
```

| Module | Point d'entrée | Documentation |
|---|---|---|
| Lidar + SLAM | `python lidar/hokuyo_live.py` | [lidar/README.md](lidar/README.md) |
| Trajectoire optimale | `python trajectoire/trajectoire_optimale.py trajectoire/circuit.yaml` | [trajectoire/README.md](trajectoire/README.md) |
| Simulation | `simulateur/worlds/Piste_CoVAPSy_2023b.wbt` (Webots) | [simulateur/README.md](simulateur/README.md) |
| Éditeur de circuits | `python WorldCircuitGen/track_builder.py` | [WorldCircuitGen/README.md](WorldCircuitGen/README.md) |

## Installation
Python ≥ 3.10.
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS : source .venv/bin/activate)
pip install -r requirements-dev.txt
```

## Tests
```bash
pytest
```
Les tests couvrent le format des cartes (`carte_io`), le SLAM sur un lidar
simulé (`slam2d`), le calcul de trajectoire (`generer_circuit`,
`trajectoire_optimale`) et la télémétrie du simulateur (`psc_telemetry`).

## Format de carte commun
Les cartes d'occupation (SLAM, circuits générés, simulateur) partagent le même
format : `carte.png` (noir = obstacle, blanc = libre, gris = inconnu) +
`carte.yaml` (résolution, origine), compatible ROS `map_server`. Voir
`trajectoire/carte_io.py`.

## Contribuer
Travailler sur une branche, puis ouvrir une pull request vers `main`.
Lancer `pytest` avant de pousser.
