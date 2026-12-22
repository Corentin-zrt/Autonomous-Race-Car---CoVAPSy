# WorldCircuitGen : éditeur de circuits

Dessine un circuit brique par brique sur une grille de 50 cm, puis l'exporte en monde Webots
pour notre simulateur ou en carte ROS / Nav2. Python et tkinter suffisent.

```bash
python WorldCircuitGen/track_builder.py
```

## Créer une piste pour Webots
1. Dessiner les **deux** bords de la piste (les briques sont des murs) : `1` droite, `2` courbe
   (`R` pour tourner), `3` gomme. Les cercles bleus signalent les murs non fermés.
2. Poser le départ avec `4` (`R` pour le cap) : c'est la position de l'essieu arrière.
3. *Exporter Webots* et enregistrer dans `simulateur/worlds/` (dossier proposé par défaut).
4. Ouvrir le fichier dans Webots R2023b.

Le monde exporté utilise la voiture `TT02_2023b` avec `controller_jaune` et un pas de 4 ms.
Ces réglages sont en tête de la partie « Export Webots » de `covapsy_track.py`.

## Repartir d'un monde existant
*Importer un monde Webots* relit les murs et la position de la voiture. Les murs à plus de 6 cm
de la grille sont ignorés et listés.

## Carte Nav2
`.png` + `.yaml` à 2 cm par pixel. Si un départ est posé, seule la piste est marquée libre.
