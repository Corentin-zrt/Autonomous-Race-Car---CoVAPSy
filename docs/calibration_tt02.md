# Calibration de la voiture TT-02 réelle

La configuration unique est `config/tt02.yaml`. Les valeurs actuelles viennent
des mesures Webots R2023b au pas de 4 ms. Avant de faire rouler la voiture
réelle, remplacer les valeurs concernées après les mesures ci-dessous.

## 1. Procédure de mesure sur banc

| Grandeur | Méthode | Champ `config/tt02.yaml` |
|---|---|---|
| Empattement, largeur, porte-à-faux | mètre / réglet sur le châssis | `empattement`, `largeur`, `porte_a_faux_avant`, `porte_a_faux_arriere` |
| Butée de braquage | roues braquées à fond, mesurer l'angle d'une roue avant | `braquage_max_deg` |
| Vitesse maximale | ligne droite chronométrée, ou log encodeurs | `v_max` |
| Accélération | 0 → vitesse cible sur une ligne droite, chronométrée | `a_acc_max` |
| Freinage | vitesse cible → arrêt, mesurer la distance | `a_frein_max` |
| Adhérence latérale | cercle stabilisé à vitesse croissante ; retenir la vitesse où la voiture commence à glisser | `a_lat_max` |
| Vitesse de braquage | braquage en butée depuis le centre, mesurer le temps de réponse | `vitesse_braquage_rad_s` |
| Marge aux murs | distance minimale souhaitée entre la carrosserie et les murs | `marge` |

## 2. Vérification de cohérence

```bash
python -c "from covapsy.config import verifier_config; print(verifier_config())"
```

Le contrôle vérifie que les paramètres sont physiquement bornés, que la marge
est compatible avec la largeur de la voiture et que les porte-à-faux sont
positifs.

## 3. Après modification

1. Lancer `pytest -q`.
2. Régénérer les trajectoires de test :
   `python trajectoire/trajectoire_optimale.py trajectoire/exemples/circuit.yaml`.
3. Vérifier le profil de vitesse avec `PSC_CALC_SYNC=1` lors des premiers essais.
4. Mettre à jour `docs/generer_documentation.py` puis régénérer le PDF si les
   valeurs de référence changent.

## Limites du modèle

Le modèle du profil de vitesse est cinématique : pas de dérapage, pas de
transfert de charge, pas de dynamique de suspension. Il devient optimiste près
de la limite d'adhérence ; garder une marge de sécurité sur `a_lat_max`.
