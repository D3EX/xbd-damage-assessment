# v4 : ViT-Base + calibration + ensemble (hadilmjbr)

Protocole A (split officiel), macro-F1 sur les crops du split `test`. Le choix du modèle retenu est fait sur la validation.

| Modèle | macro-F1 val | macro-F1 test |
|---|---|---|
| ViT-B v4 (brut) | 0.7526 | 0.7968 |
| ViT-B v4 (calibré) | 0.7575 | 0.8075 |
| (référence) ViT v3 brut | n/a | 0.8011 |

**Modèle retenu (choisi sur la validation) : ViT-B v4 (calibré) → test 0.8075**

Voir `v4/results/` pour les rapports, matrices de confusion et la comparaison appariée.