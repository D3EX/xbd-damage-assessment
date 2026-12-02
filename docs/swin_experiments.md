# Siamese Swin Transformer with Cross-Attention — Documentation d'expérience

**Auteure :** Medjber Hadil (Master 2 I2A, UMBB)  
**Branche / Modules indépendants :** Aucun ancien modèle ou script existant n'a été modifié ou supprimé.

---

## 1. Architecture implémentée (`src/swin_cross_attention.py`)

Le modèle `SiameseSwinCrossAttention` traite une paire de crops `(pre, post)` centrés sur un bâtiment :

1. **Backbone Swin Transformer partagé (`timm`)** :
   - Par défaut `swin_tiny_patch4_window7_224` pré-entraîné, avec poids partagés entre les branches `pre` et `post`.
   - Extraction des tokens spatiaux via `forward_features` (grille `7 × 7 = 49` tokens de dimension `768` pour une entrée `224 × 224`).
2. **Module Cross-Attention bidirectionnel (`CrossAttentionBlock`)** :
   - Projection linéaire + `LayerNorm` des tokens spatiaux vers `attn_dim = 256`.
   - Attention croisée `post -> pre` (chaque patch après catastrophe interroge les patchs avant catastrophe) et `pre -> post` (et inversement), avec `MultiheadAttention(8 heads)`, connexions résiduelles et FFN (`GELU`).
   - Permet de modéliser les changements structurels même en présence de légers décalages d'alignement entre images satellites.
3. **Fusion multi-caractéristiques** :
   - Concaténation de `[f_pre, f_post, |f_post - f_pre|, f_cross]` où `f_pre` et `f_post` sont les moyennes globales des tokens spatiaux, `|f_post - f_pre|` est la différence absolue, et `f_cross` est la moyenne des tokens enrichis par Cross-Attention.
4. **Têtes de prédiction** :
   - **Tête principale (4 classes)** : `no-damage`, `minor-damage`, `major-damage`, `destroyed`.
   - **Tête auxiliaire ordinale (3 logits)** : prédiction cumulative `y > 0`, `y > 1`, `y > 2` (désactivable via `--no-ordinal` pour étude d'ablation).
   - Perte combinée : `CrossEntropy(label_smoothing) + lam * BCEWithLogits(ordinal)`.

---

## 2. Protocole expérimental et garantie anti-fuite

- **Protocole A officiel** : split `train` / `test` / `hold` identique au reste du projet.
- **Validation croisée** : `GroupKFold(5)` strictement groupée par colonne `image` (un assert vérifie l'absence totale d'intersection d'images entre train et validation).
- **Données Kaggle** : `https://www.kaggle.com/datasets/hieuhm31/xbd-dataset`.
  - Mode `cache` : utilise `cache/train_bal` (`51 010` crops équilibrés) et `cache/test` (`14 863` crops naturels), comparable au **Level 2**.
  - Mode `full` : utilise l'ensemble du split `train` (`~152 644` crops) avec échantillonnage pondéré `count^-0.5` (`--alpha 0.5`), comparable au **Level 3**.
- **Aucune fuite du test** : sélection des checkpoints et tuning éventuel des offsets uniquement sur OOF (repondéré vers la distribution publique `HOLD`), jamais sur les labels de `test`.
- **Reproductibilité et reprise** : seeds fixées (`--seed`), mixed precision AMP fp16 sur GPU, sauvegarde des checkpoints après chaque epoch (`--resume`).

---

## 3. Commandes d'exécution

### Tests locaux (unitaires + smoke test sur mini-échantillon)
```bash
python -m pytest -v tests/test_splits.py tests/test_swin_cross_attention.py
```

### Entraînement Kaggle GPU (Protocole A, `train_bal` -> `test`)
```bash
python scripts/train_swin.py --mode cache --cache cache --out results/swin_experiment \
    --arch swin_tiny_patch4_window7_224 --size 224 --epochs 10 --bs 32 \
    --folds 5 --run-folds 0 1 2 3 4 --tta 4 --seed 42 --resume
```

### Évaluation autonome
```bash
python scripts/evaluate_swin.py --exp-dir results/swin_experiment --cache cache
```

---

## 4. Tableau comparatif (Protocole A, jeu `test`)

| Modèle | Protocole / Données | Macro-F1 (test) |
|---|---|---|
| Random Forest (descripteurs) | Protocole A (`train_bal -> test`, 3 seeds) | `0.479 ± 0.001` |
| DINOv2 ViT-S/14 Linear Probe | Protocole A (`train_bal -> test`) | `0.640` (`0.648` prior-corr.) |
| Stacking (3 modèles gelés) | Protocole A (`train_bal -> test`) | `0.683` |
| Siamese ConvNeXt-T (fold 0) | Protocole A (`train_bal -> test`) | `0.762` |
| Siamese DINOv2 ViT-S (fold 0) | Protocole A (`train_bal -> test`) | `0.774` |
| Level 2 Ensemble (DINOv2-S + ConvNeXt-FPN, 5-fold) | Protocole A (`train_bal -> test`) | `0.788` |
| Level 3 Ensemble (DINOv2-S + ConvNeXt-FPN, 5-fold) | Protocole A (`full train -> test`) | `0.806` |
| Meilleur ensemble existant (Level 3/3b, 3 modèles) | Protocole A (`full train -> test`) | `0.810` |
| **Siamese Swin Cross-Attention (Hadil)** | Protocole A | *À compléter après exécution Kaggle GPU* |
