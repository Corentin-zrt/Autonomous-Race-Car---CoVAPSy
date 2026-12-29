# Voiture jaune : SLAM + trajectoire optimale (projet PSC)

Dépendance : **numpy** seulement (matplotlib facultatif, pour `apercu_trajectoire.png` ; pyzmq,
pyqtgraph et PyQt6 facultatifs, pour l'interface de télémétrie).

## Utilisation dans Webots
1. Lancer la simulation, cliquer sur la vue 3D, appuyer sur **A**.
2. **Tour de cartographie** : la voiture roule en Follow The Gap (≤ 1,2 m/s) pendant que le SLAM
   construit la carte. Quand elle revient au départ, la boucle est fermée (la dérive est corrigée
   et la carte reconstruite).
3. **Calcul** (quelques secondes, dans un thread non bloquant ; la voiture est arrêtée) :
   trajectoire optimale + profil de vitesse. Pour un benchmark déterministe, `PSC_CALC_SYNC=1`
   rend le calcul bloquant. Fichiers écrits ici : `carte_slam.png/.yaml` (même format que
   `trajectoire/`), `carte_slam.npz`, `trajectoire_course.csv`, `apercu_trajectoire.png`.
4. **Course** : localisation sur la carte (scan matching + odométrie), suivi de la trajectoire en
   pure pursuit, vitesse = profil optimal × facteur (1,0 par défaut, réglable par `PSC_FACTEUR`
   ou les touches P/M).

Touches : **A** auto, **N** stop, **P/M** facteur de vitesse ±0,1, **C** refaire la cartographie
(la position actuelle devient l'origine).

Au lancement, la carte et la trajectoire sont refaites (`REUTILISER_CARTE = False`) : la voiture
recommence la cartographie. Pour recharger une carte/trajectoire existante, passer
`REUTILISER_CARTE = True` dans `controller_jaune.py` (il faut alors démarrer au même endroit).
Si la localisation est perdue, la voiture repasse en Follow The Gap jusqu'à se relocaliser.
En course, il n'y a pas d'arrêt automatique sur le TTC : la télémétrie calcule le TTC, et un
obstacle hors carte détecté déclenche un évitement temporaire en Follow The Gap. La détection
ignore les cellules inconnues de la carte et demande une persistance sur deux scans.

Pour voir le résultat avec les outils PSC :
`python trajectoire/afficher_trajectoire.py carte_slam.yaml trajectoire_course.csv`

## Fichiers
| Fichier | Rôle |
|---|---|
| `controller_jaune.py` | Enveloppe Webots : Follow The Gap + les 3 phases ci-dessus |
| `telemetrie.py` | Métriques de conduite envoyées à l'interface `../psc_telemetry` |
| `carte_live.py` | Fenêtre « Carte SLAM » en temps réel (processus séparé) |
| `test_pilote_2d.py` | Test hors Webots : faux Webots + lidar simulé sur une carte de circuit |

Le noyau partagé (SLAM, cartes, planification, machine à états, lidar tournant) est
dans le paquet `covapsy/` à la racine du dépôt. Les paramètres de la TT-02 sont dans
`config/tt02.yaml` (source de vérité unique, chargée par `covapsy.config`).

Test hors Webots (nécessite matplotlib, et une carte de circuit comme trajectoire/exemples/circuit.yaml) :
`python test_pilote_2d.py chemin/vers/circuit.yaml --duree 110`

## Carte en temps réel

Au lancement du contrôleur, une fenêtre « Carte SLAM - voiture jaune » s'ouvre
(`carte_live.py`, processus séparé : la boucle de contrôle n'attend jamais).
Elle montre la carte du SLAM, la voiture (essieu arrière + cap), le dernier
scan lidar, le chemin parcouru et, une fois calculée, la trajectoire optimale.
La carte ne se remplit qu'en mode auto (touche A). Le cadrage suit la voiture ;
après un zoom à la main, touche F pour revenir au cadrage automatique.
Pour la désactiver : `PSC_CARTE=0` dans l'environnement. Nécessite matplotlib.

## Pas de simulation : 4 ms (et non 32 ms)

Au pas de 32 ms, la direction de la TT-02 Webots « lâchait » avec la vitesse :
pour 18° demandés, les roues braquaient de ~6° à 1,2 m/s et ~0° à 1,6 m/s
(artefact numérique de la liaison pivot avec des roues légères qui tournent
vite, pas un manque d'adhérence). Le monde tourne donc à 4 ms
(`basicTimeStep 4`). Mesures au banc à 4 ms : braquage tenu (16,8° à 2 m/s),
accélération latérale 4 à 9 m/s², accélération et freinage plafonnés à
2,78 m/s² par le régulateur de vitesse Webots. Le SLAM garde un scan toutes les
~128 ms (`PERIODE_SCAN_MS`). Réglages de `VOITURE` recalés dessus : temps au
tour 33,5 s -> 17,2 s (tours stabilisés, sans contact avec les murs).

## Lidar de Webots et dérive du SLAM

Le RpLidarA2 de Webots est un lidar « tournant » : au pas de 32 ms (ancien réglage) la
tête tournait de ~138° mais seul un secteur de ~90° est mesuré. L'image de
`getRangeImage()` est donc une mosaïque de secteurs pris à des instants
différents, déformée quand la voiture roule. `covapsy/capteurs/lidar_tournant.py` lit l'image à
chaque pas, date chaque colonne et replace tous les impacts à l'instant du scan
avec l'odométrie (`PSC_RECOMPOSER=0` pour revenir à l'ancien comportement).

Le poids de l'odométrie dans le recalage est réglé par `POIDS_ODO` dans
`covapsy/pilotage/pilote_circuit.py` (essais Webots et 2D résumés à côté de la valeur). La fermeture de boucle en fin
de premier tour cherche autour de l'estimée (±20°, ±0,6 m), répartit la
correction sur le tour, reconstruit la carte puis la fige.

Test hors Webots, lidar en mosaïque comme dans Webots :
`python test_pilote_2d.py piste_webots.yaml --x0 -1.87 --y0 -1.96 --cap0 4 --lidar-tournant`
