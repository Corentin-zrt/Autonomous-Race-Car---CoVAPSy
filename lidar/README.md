# Lidar Hokuyo UTM-30LX-EW : affichage live

## 1. Installation
    pip install numpy matplotlib

## 2. Réseau (Windows)
Le lidar a par défaut l'IP 192.168.0.10. Le PC doit être sur le même sous-réseau :
Paramètres > Réseau > Ethernet > Modifier les options de l'adaptateur > IPv4 >
IP fixe 192.168.0.20, masque 255.255.255.0 (pas de passerelle).
Vérifier ensuite : `ping 192.168.0.10`

## 3. Lancement
    python hokuyo_live.py                       # vue cartésienne, 10 m
    python hokuyo_live.py --max-range 30        # portée complète
    python hokuyo_live.py --polar               # vue polaire
    python hokuyo_live.py --ip 192.168.0.11 --port 10940
    python hokuyo_live.py --save scans.csv      # enregistre chaque scan (timestamp ms, 1081 distances en mm)
    python hokuyo_live.py --no-rays             # sans les rayons verts
    python hokuyo_live.py --ray-alpha 0.3       # rayons plus opaques (défaut 0.15)

Fermer la fenêtre arrête proprement le laser.
Repère : X vers l'avant du lidar (haut de l'écran), 270° de champ, 0,25° par pas, ~40 Hz.

## 4. SLAM (2e fenêtre)
`slam2d.py` doit être dans le même dossier que `hokuyo_live.py`. Au lancement, une 2e fenêtre
« SLAM - carte » affiche la carte d'occupation construite au fil du déplacement (noir = obstacle,
blanc = libre, gris = inconnu), la trajectoire (bleu), la pose actuelle du lidar (point + trait vert)
et le scan courant recalé sur la carte (rouge).

Méthode : scan matching scan -> carte (type Hector SLAM). Chaque scan est recalé par Gauss-Newton
sur la grille d'occupation interpolée, d'abord sur une grille grossière (20 cm) puis plus fine
(10 cm, 5 cm). Aucune odométrie : prédiction à vitesse constante. La position de départ est (0, 0),
avant du lidar vers le haut.

    python hokuyo_live.py --no-slam                          # sans SLAM
    python hokuyo_live.py --map-resolution 0.03 --map-size 60
    python slam2d.py scans.csv                               # rejoue un enregistrement --save

Conseils : déplacer le lidar lentement (< 1 m/s, rotations douces), le garder horizontal, éviter les
longs couloirs sans détails (le recalage glisse le long du couloir). Pas de fermeture de boucle :
une petite dérive peut s'accumuler sur de longues trajectoires.
