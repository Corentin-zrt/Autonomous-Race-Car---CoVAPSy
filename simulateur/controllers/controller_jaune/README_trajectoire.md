# Voiture jaune : SLAM + trajectoire optimale (projet PSC)

Dépendance : **numpy** seulement (matplotlib facultatif, pour `apercu_trajectoire.png` ; pyzmq,
pyqtgraph et PyQt6 facultatifs, pour l'interface de télémétrie).

## Utilisation dans Webots
1. Lancer la simulation, cliquer sur la vue 3D, appuyer sur **A**.
2. **Tour de cartographie** : la voiture roule en Follow The Gap (≤ 1,2 m/s) pendant que le SLAM
   construit la carte. Quand elle revient au départ, la boucle est fermée (la dérive est corrigée
   et la carte reconstruite).
3. **Calcul** (quelques secondes, simulation figée) : trajectoire optimale + profil de vitesse.
   Fichiers écrits ici : `carte_slam.png/.yaml` (même format que PSC/trajectoire),
   `carte_slam.npz`, `trajectoire_course.csv`, `apercu_trajectoire.png`.
4. **Course** : localisation sur la carte (scan matching + odométrie), suivi de la trajectoire en
   pure pursuit, vitesse = profil optimal × facteur (0,8 au départ).

Touches : **A** auto, **N** stop, **P/M** facteur de vitesse ±0,1, **C** refaire la cartographie
(la position actuelle devient l'origine).

Au run suivant, la carte et la trajectoire sont rechargées (`REUTILISER_CARTE = True`) : la voiture
part directement en course. Cela suppose qu'elle démarre au même endroit (reset de la simulation).
Si la localisation est perdue, la voiture repasse en Follow The Gap jusqu'à se relocaliser.
En course, l'arrêt TTC ne se déclenche qu'en urgence (TTC < 0,4 s ou obstacle à < 35 cm).

Pour voir le résultat avec les outils PSC :
`python PSC/trajectoire/afficher_trajectoire.py carte_slam.yaml trajectoire_course.csv`

## Fichiers
| Fichier | Rôle |
|---|---|
| `controller_jaune.py` | Contrôleur : Follow The Gap + TTC d'origine, et les 3 phases ci-dessus |
| `pilote_circuit.py` | Machine à états, SLAM avec odométrie + fermeture de boucle, pure pursuit |
| `telemetrie.py` | Métriques de conduite envoyées à l'interface `../psc_telemetry` |
| `slam2d.py` | Copie de PSC/lidar/slam2d.py (sans modification) |
| `trajectoire_np.py` | Méthode de PSC/trajectoire/trajectoire_optimale.py, réécrite sans scipy |
| `carte_io.py` | Sauvegarde des cartes au format PSC (PNG écrit sans dépendance) |
| `test_pilote_2d.py` | Test hors Webots : faux Webots + lidar simulé sur une carte de circuit |
| `controller_jaune_original_ftg.py.bak` | Contrôleur d'origine |

Paramètres de la voiture : `Voiture` dans `trajectoire_np.py` (TT-02 : empattement 0,257 m,
braquage 19°, a_lat 4 m/s², etc.). Ajuste `a_lat_max` / `facteur_vitesse` si elle glisse.

Test hors Webots (nécessite matplotlib, et une carte de circuit comme PSC/trajectoire/circuit.yaml) :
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
différents, déformée quand la voiture roule. `lidar_tournant.py` lit l'image à
chaque pas, date chaque colonne et replace tous les impacts à l'instant du scan
avec l'odométrie (`PSC_RECOMPOSER=0` pour revenir à l'ancien comportement).

Le cap odométrique est peu fiable (glissement) : son poids dans le recalage
est faible (`POIDS_ODO` dans `pilote_circuit.py`). La fermeture de boucle en fin
de premier tour cherche autour de l'estimée (±20°, ±0,6 m), répartit la
correction sur le tour, reconstruit la carte puis la fige.

Test hors Webots, lidar en mosaïque comme dans Webots :
`python test_pilote_2d.py piste_webots.yaml --x0 -1.87 --y0 -1.96 --cap0 4 --lidar-tournant`
