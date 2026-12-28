# Trajectoire optimale d'une voiture RC sur une carte d'occupation

    pip install numpy scipy matplotlib

## Fichiers
| Fichier | Rôle |
|---|---|
| `../covapsy/cartographie/carte_io.py` | Lecture/écriture des cartes : `carte.png` (noir = mur, blanc = libre, gris = inconnu) + `carte.yaml` (résolution, origine). Même convention que `GridMap` de `slam2d.py` (grille `P[iy, ix]`, iy = 0 en bas, 5 cm/cellule, carte carrée centrée sur l'origine), compatible ROS map_server. `sauver_carte_slam(slam.maps[0], "ma_carte")` sauve une vraie carte du SLAM dans ce format. |
| `generer_circuit.py` | Génère un circuit synthétique (≈ 50 m, piste de 1 m, ligne droite, chicane, épingle, S). `--bruit` ajoute des imperfections type SLAM. |
| `trajectoire_optimale.py` | Carte -> trajectoire + profil de vitesse -> `trajectoire.csv`. |
| `afficher_trajectoire.py` | Trace la trajectoire colorée par la vitesse sur la carte + vitesse et braquage en fonction de s. |
| `diagnostic_carte.py` | Affiche la carte, la ligne centrale (squelette), les limites roulables, la clearance et la largeur roulable. |

## Arborescence
```
trajectoire/
├── README.md
├── trajectoire_optimale.py   # CLI carte -> trajectoire + vitesse
├── generer_circuit.py        # CLI génération de circuit synthétique
├── afficher_trajectoire.py   # CLI visualisation trajectoire + vitesse
├── diagnostic_carte.py       # CLI diagnostic carte / ligne centrale
├── exemples/
│   ├── circuit.png
│   └── circuit.yaml
└── resultats/                # sorties générées (ignorées par Git, .gitkeep conservé)
```
Le code réutilisable est dans `covapsy/` (planification, cartographie, outils).

## Utilisation
    python generer_circuit.py                         # resultats/circuit.png + .yaml
    python generer_circuit.py --circuit ovale --largeur 1.25 --sortie exemples/circuit_ovale
    python generer_circuit.py --circuit sinueux --largeur 1.25 --sortie exemples/circuit_sinueux
    python generer_circuit.py --circuit serre --largeur 1.25 --sortie exemples/circuit_serre
    python generer_circuit.py --circuit ovale --bruit --largeur 1.25 --sortie exemples/circuit_ovale_bruit
    python trajectoire_optimale.py exemples/circuit.yaml
        # -> resultats/trajectoire.csv et resultats/ligne_centrale.csv
    python afficher_trajectoire.py exemples/circuit.yaml resultats/trajectoire.csv
    python afficher_trajectoire.py exemples/circuit.yaml resultats/trajectoire.csv --png resultats/apercu.png
    python diagnostic_carte.py exemples/circuit.yaml --png resultats/diagnostic.png

Les paramètres par défaut de la voiture sont lus dans `config/tt02.yaml` (TT-02 mesurée).

## Méthode
1. **Zone roulable** : cellules libres (P < 0.35, l'inconnu compte comme interdit), érodées de
   la demi-largeur de la voiture + marge.
2. **Ligne centrale** : squelette (axe médian) de la zone libre, nettoyée par morphologie et
   ramenée à une boucle fermée unique. La méthode gère les cartes à plusieurs îlots et les
   largeurs variables. Largeurs disponibles à gauche/droite mesurées le long de la normale
   dans la zone roulable ; clearance calculée par champ de distance aux murs.
3. **Trajectoire** : décalage latéral a_i de la ligne centrale, borné par la piste. On minimise
   courbure + longueur + lissage du décalage sous la **contrainte explicite**
   |κ_i| ≤ tan(δ_max) / empattement (rayon min ≈ 0,79 m avec la config TT-02 mesurée), par SLSQP
   avec courbure et gradient évalués par abscisse curviligne. La faisabilité est vérifiée après
   coup (courbure, clearance carrosserie, orientation) ; une piste trop serrée produit un
   avertissement et un diagnostic au lieu d'une exception.
4. **Vitesse** : v ≤ √(a_lat_max/|k|), limitée aussi par la vitesse de braquage
   |dδ/dt| ≤ `vitesse_braquage_rad_s`, puis passes avant/arrière **itérées jusqu'à
   convergence périodique**, avec accélération moteur décroissante, freinage et ellipse
   d'adhérence (a_long/a_max)² + (a_lat/a_lat_max)² ≤ 1. Le profil est vérifié
   après coup (`verifier_profil_vitesse`).
5. **Braquage** : δ = atan(empattement · k) (modèle bicyclette).

CSV : `s_m, x_m, y_m, cap_rad, courbure_1pm, braquage_deg, v_mps, a_long_mps2, a_lat_mps2, t_s`
(1re ligne : temps au tour et paramètres).

Limites actuelles : pas de vitesse de braquage max ni de dérapage (modèle cinématique) ; le
profil de vitesse est traité au bloc 4.
