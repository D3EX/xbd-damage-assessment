# v3 : ViT / U-Net + géométrie de prise de vue

Code : `v3/xbd_v3/`. Entraînement sur Kaggle (T4). Protocole A (split officiel), macro-F1 sur les crops du split `test`.

| Modèle | macro-F1 |
|---|---|
| ViT v3 (test, brut) | 0.8011 |
| ViT v3 (test, prior corrigé) | 0.7825 |
| U-Net v3 (test, brut) | 0.7576 |
| Ensemble ViT+U-Net (test, prior corrigé) | 0.7813 |
| Ensemble + contexte (test) | 0.7774 |

Nouveautés : angles de prise de vue en entrée (parallaxe), étiquettes douces ordonnées, phase finale ciblée sur les exemples difficiles.
Reproduire : voir le notebook `xbd_v3_kaggle.ipynb` (code embarqué).
Auteur : hadilmjbr, entraînement sur Kaggle (T4)
