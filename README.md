# Post-Disaster Building Damage Assessment from Satellite Images (xBD)

Pattern Recognition module project, Master 2 I2A, UMBB (Faculty of Sciences, Computer Science Department).

We compare satellite images of the same area taken before and after a disaster and classify each
building's damage level (no damage, minor, major, destroyed) to help prioritize emergency response.
Building outlines are taken as given; we classify a crop around each building from the before and after images.

## Team

| Member | Main role |
|---|---|
| Mendas Imadeddine | _to assign_ |
| Dahmani Fares | _to assign_ |
| Idjeri Lina | _to assign_ |
| Oulebsir Katia | _to assign_ |
| Medjber Hadil | _to assign_ |

Roles to distribute: data and splits, classical baseline, representations (DINO/ResNet) and linear probing,
ensembles (RF/OOB, XGBoost, stacking), evaluation and error analysis, retrieval module, demo, report.
Everyone must understand the whole pipeline.

## Dataset

xBD (Gupta et al., 2019, https://xview2.org/dataset), licence CC BY-NC-SA 4.0. We use the Kaggle copy of the
challenge subset: 4,665 pre/post pairs, 272,041 labeled buildings, 10 events. The data is **not** stored in this repository.

## Method

1. Classical baseline: colour, LBP and HOG differences between before and after crops, then SVM or Random Forest.
2. Learned representations: DINO or ResNet embeddings (before, after, difference), linear probing, PCA plots.
3. Ensembles: Random Forest with OOB error, XGBoost, stacking with out-of-fold predictions grouped by image.
4. Specialized module: retrieval of similar damage examples (precision@k, mAP).

## Protocols (frozen before any experiment)

- **Preparation:** drop `un-classified` buildings and buildings touching the image border; 128 px window centred on
  the building, clamped inside the image; flag crops with black no-data areas.
- **Protocol A:** official train/test/hold split (probably optimistic: events appear in all splits).
- **Protocol B:** leave-one-event-out among Matthew, Harvey and Michael.
- **Imbalance:** the training set is rebalanced (equal class sizes, spread over events). Validation and test keep their natural distribution.
- **Never split by building:** crops of the same image stay on the same side.
- **Metrics:** macro-F1, per-class F1, confusion matrix, per-event results, 3 seeds, error gallery.

## Repository layout

```
src/            config, index builder, splits (protocols + balancing), crop extraction
notebooks/      exploration and experiments (one notebook per topic, name it by owner)
scripts/        command-line scripts (feature extraction, training)
tests/          unit tests (pytest)
docs/           experiments_log.md, decisions
reports/        figures and the final report
data/           local only (git-ignored)
```

## Setup

```bash
git clone <repo-url> && cd xbd-damage-assessment
pip install -r requirements.txt
python -m src.build_index --root /kaggle/input --out data/index.csv   # one row per building
pytest -q tests
```

## Team workflow

- One branch per task (`git checkout -b feature/<topic>`), merge into `main` through a pull request reviewed by one teammate.
- Commit often with clear messages; every member commits their own work (the history is graded).
- Record each experiment in `docs/experiments_log.md` (seed, protocol, features, model, scores).
- Do not commit data, crops, embeddings or model weights; share them as a Kaggle dataset.

## References

Gupta, R. et al. xBD: A Dataset for Assessing Building Damage from Satellite Imagery. arXiv:1911.09296, 2019.
