# Trajectoire optimale d'une voiture RC sur une carte d'occupation

    pip install numpy scipy matplotlib

## Fichiers
| Fichier | Rôle |
|---|---|
| `carte_io.py` | Lecture/écriture des cartes : `carte.png` (noir = mur, blanc = libre, gris = inconnu) + `carte.yaml` (résolution, origine). Même convention que `GridMap` de `slam2d.py` (grille `P[iy, ix]`, iy = 0 en bas, 5 cm/cellule, carte carrée centrée sur l'origine), compatible ROS map_server. `sauver_carte_slam(slam.maps[0], "ma_carte")` sauve une vraie carte du SLAM dans ce format. |
| `generer_circuit.py` | Génère un circuit synthétique (≈ 50 m, piste de 1 m, ligne droite, chicane, épingle, S). `--bruit` ajoute des imperfections type SLAM. |
| `trajectoire_optimale.py` | Carte -> trajectoire + profil de vitesse -> `trajectoire.csv`. |
| `afficher_trajectoire.py` | Trace la trajectoire colorée par la vitesse sur la carte + vitesse et braquage en fonction de s. |

## Utilisation
    python generer_circuit.py                         # circuit.png + circuit.yaml
    python trajectoire_optimale.py circuit.yaml       # trajectoire.csv
    python afficher_trajectoire.py circuit.yaml trajectoire.csv
    python afficher_trajectoire.py circuit.yaml trajectoire.csv --png apercu.png

Paramètres voiture (défauts = RC 1/10) : `--empattement 0.26 --largeur 0.20 --braquage-max-deg 25
--v-max 8 --a-lat-max 7 --a-acc-max 4 --a-frein-max 6 --marge 0.05`.

## Méthode
1. **Zone roulable** : cellules libres (P < 0.35, l'inconnu compte comme interdit), érodées de
   la demi-largeur de la voiture + marge.
2. **Ligne centrale** : lieu équidistant du bord intérieur et du bord extérieur ; largeurs dispo à
   gauche/droite mesurées le long de la normale.
3. **Trajectoire** : décalage latéral a_i de la ligne centrale, borné par la piste. On minimise
   Σ|P''|² + λ Σ|P'|² (courbure + longueur) par moindres carrés bornés. On balaie λ et on garde la
   trajectoire de temps au tour minimal dont la courbure respecte le braquage :
   |k| ≤ tan(δ_max) / empattement (rayon min 0,56 m par défaut).
4. **Vitesse** : v ≤ √(a_lat_max/|k|), puis passe avant (accélération moteur décroissante avec v)
   et passe arrière (freinage), toutes deux limitées par l'ellipse d'adhérence
   (a_long/a_max)² + (a_lat/a_lat_max)² ≤ 1. Circuit fermé : plusieurs tours enchaînés.
5. **Braquage** : δ = atan(empattement · k) (modèle bicyclette).

CSV : `s_m, x_m, y_m, cap_rad, courbure_1pm, braquage_deg, v_mps, a_long_mps2, a_lat_mps2, t_s`
(1re ligne : temps au tour et paramètres).

Limites : pas de vitesse de braquage max ni de dérapage (modèle cinématique) ; l'optimum
« temps minimal » est approché par le balayage de λ, pas résolu exactement.
