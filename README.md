# Post-Disaster Building Damage Assessment from Satellite Images (xBD)

Pattern Recognition module project, Master 2 I2A, UMBB (Faculty of Sciences, Computer Science Department).

We compare satellite images of the same area taken before and after a disaster and classify each
building's damage level (no damage, minor, major, destroyed) to help prioritize emergency response.
Building outlines are taken as given; we classify a crop around each building from the before and after images.
Localization (finding the buildings) is out of scope.

## Team

| Member | Main role |
|---|---|
| Mendas Imadeddine | _to assign_ |
| Dahmani Fares | _to assign_ |
| Idjeri Lina | _to assign_ |
| Oulebsir Katia | _to assign_ |
| Medjber Hadil | _to assign_ |

Roles to distribute: data and splits, classical baseline, representations (DINOv2/ResNet) and linear probing,
ensembles (RF/OOB, XGBoost, stacking), evaluation and error analysis, retrieval module, demo, report.
Everyone must understand the whole pipeline.

## Dataset

xBD (Gupta et al., 2019, https://xview2.org/dataset), licence CC BY-NC-SA 4.0. We use the Kaggle copy of the
challenge subset: 4,665 pre/post pairs, 272,041 labeled buildings, 10 events. The data is **not** stored in this repository.
Cached crops (128 px, before and after) are shared as a private Kaggle dataset.

## Method

1. **Classical baseline:** colour, LBP and HOG differences between before and after crops, then LinearSVC or
   Random Forest (OOB error), with an optional building-size feature to measure the size shortcut.
2. **Learned representations:** frozen DINOv2 ViT-S/14 and ResNet50 embeddings of the before crop, the after crop
   and their difference; linear probing (logistic regression).
3. **Ensembles:** XGBoost on PCA-reduced embeddings, and stacking of three base models (logistic regression on
   each encoder, XGBoost) with out-of-fold predictions grouped by image (GroupKFold) and a logistic-regression
   meta-learner.
4. **Prior correction:** probabilities are reweighted by (target prior / training prior). The target prior is the
   class distribution of the official `hold` split, so no test labels are used.
5. **Specialized module:** content-based retrieval of similar damage examples on the embeddings
   (cosine similarity, precision@k and mAP, with a same-event vs other-event analysis).

## Protocols (frozen before any experiment)

- **Preparation:** drop `un-classified` buildings and buildings touching the image border; 128 px window centred on
  the building, clamped inside the image; crops with black no-data areas (more than 5% of the pixels) are dropped.
- **Protocol A:** official train/test/hold split. Probably optimistic: all events appear in every split.
  Training uses a class-balanced sample (`train_bal`); the test set keeps its natural distribution (77% no-damage).
- **Protocol B:** leave-one-hurricane-out among Matthew, Michael and Harvey. Training uses the crops of the other
  events from both `train_bal` and `test`; evaluation uses the held-out hurricane's `test`-split crops.
  Two variants: train on the other two hurricanes only, or on all other events. Class-balanced weights are used.
- **Never split by building:** crops of the same image stay on the same side (GroupKFold by image).
- **Metrics:** macro-F1 (over the four classes), per-class F1, confusion matrix, per-event results,
  3 seeds where the model is random, error gallery.

## Results (test set)

### Protocol A (official split, single run unless noted)

| Model | Macro-F1 |
|---|---|
| Majority class | 0.217 |
| LinearSVC, handcrafted features | 0.430 (0.440 with size) |
| Random Forest, handcrafted features (3 seeds) | 0.479 ± 0.001 (0.482 with size) |
| Logistic regression, DINOv2 | 0.640 (0.648 prior-corrected) |
| Logistic regression, ResNet50 | 0.642 |
| XGBoost, DINOv2 PCA-128 | 0.645 |
| **Stacking (3 base models), prior-corrected** | **0.683** (0.676 raw) |

Stacking per-class F1 (no damage, minor, major, destroyed): 0.930, 0.397, 0.620, 0.785.

### Protocol B (unseen hurricane), macro-F1

| Training data | Model | Matthew | Michael | Harvey | Mean |
|---|---|---|---|---|---|
| 2 hurricanes | RF handcrafted (3 seeds) | 0.192 | 0.219 | 0.084 | 0.165 |
| 2 hurricanes | LinearSVC handcrafted | 0.237 | 0.251 | 0.184 | 0.224 |
| 2 hurricanes | LR DINOv2 | 0.288 | 0.264 | 0.191 | 0.248 |
| 2 hurricanes | XGBoost DINOv2 (3 seeds) | 0.334 | 0.243 | _to run_ | - |
| all other events | RF handcrafted (3 seeds) | 0.186 | 0.301 | 0.223 | 0.237 |
| all other events | LinearSVC handcrafted | 0.185 | 0.299 | 0.248 | 0.244 |
| all other events | LR DINOv2 | 0.264 | 0.284 | 0.259 | 0.269 |

Controls with LR on DINOv2 (two hurricanes): per-event feature standardization gives 0.301 / 0.254 / 0.240
(mean 0.265); an in-event oracle (train and test inside the same hurricane, GroupKFold by image) gives
0.534 for Matthew and 0.357 for Michael.

### Retrieval (DINOv2, before + after + difference)

Queries come from `test` (1,000 per class), the database is `train_bal`; a neighbour is relevant when it has the
query's damage class. Random reference: 0.25.

| Setting | P@10 | Chance |
|---|---|---|
| All events | 0.647 (P@1 0.654, mAP 0.347) | 0.25 |
| Same event only | 0.659 | 0.465 |
| Other events only | 0.291 | 0.217 |

93.5% of the top-10 neighbours come from the same event as the query (chance: 15.1%).
Across events, minor (0.127) and major (0.162) fall below chance.

## Main findings

- Pretrained embeddings and stacking beat handcrafted features by a wide margin under the official split
  (0.683 against 0.479 macro-F1).
- The gain mostly does not carry over to an unseen hurricane. In protocol B all models score between roughly
  0.08 and 0.33 macro-F1, close to the 0.18 to 0.20 that a classifier predicting only the most frequent class of the
  held-out set would get (computed by hand from the class counts).
- Minor and major damage do not transfer across events (F1 of about 0.01 to 0.15), and retrieval across events is
  below chance for these two classes.
- Embeddings are dominated by scene and event appearance: retrieval mostly returns crops from the same disaster.
- Adding more training events helps handcrafted features much more (+0.07 mean for the RF) than the embeddings (+0.02).
- The generalized damage scale means different things in different disasters, so classes are not directly
  comparable across events.

## Limitations

- Protocol A scores are probably optimistic (adjacent images of the same event may sit on both sides).
- Most protocol B and stacking numbers come from a single run; only the RF and XGBoost folds use 3 seeds.
- Hyperparameters of the stack meta-learner, XGBoost and the ResNet50 probe were not tuned.
- Satellite roofs only: no structural damage inside the buildings, so this does not replace field inspection.
- About 2-3% of xBD labels are noisy, and minor versus major is genuinely ambiguous.
- Building outlines are assumed given. The Kaggle copy is a third-party upload of the challenge subset.

## Repository layout

```
src/            config, index builder, splits (protocols + balancing), crop extraction, features
notebooks/      exploration and experiments (one notebook per topic, name it by owner)
scripts/        command-line scripts (crop caching, baselines, embedding extraction)
tests/          unit tests (pytest)
docs/           experiments_log.md, decisions
results/        JSON results and figures (baseline, stacking, retrieval gallery, confusion matrices)
reports/        figures and the final report
data/           local only (git-ignored)
```

## Setup and reproduction

```bash
git clone https://github.com/D3EX/xbd-damage-assessment.git && cd xbd-damage-assessment
pip install -r requirements.txt
python -m src.build_index --root /kaggle/input --out data/index.csv   # one row per building
pytest -q tests
```

Run from the repository root (Kaggle paths shown; adapt them locally):

```bash
# 1. crop caches
python scripts/cache_crops.py --set train_bal --out cache
python scripts/cache_crops.py --set test --out cache

# 2. classical baseline, protocol A (3 seeds; add --with-size for the size feature)
python scripts/baseline_classical.py --cache cache --seeds 0 1 2

# 3. classical baseline, protocol B (add --train-on all for all other events)
python scripts/baseline_loeo.py --cache cache --seeds 0 1 2

# 4. embeddings (GPU; needs internet for the pretrained weights)
python scripts/extract_embeddings.py --cache cache --out emb --arch dinov2_vits14
python scripts/extract_embeddings.py --cache cache --out emb --arch resnet50
```

The linear probe, XGBoost, stacking, retrieval and the embedding-based protocol B experiments currently run as
Kaggle notebook cells on the files written by step 4. They still need to be exported to `scripts/`.

## Team workflow

- One branch per task (`git checkout -b feature/<topic>`), merge into `main` through a pull request reviewed by one teammate.
- Commit often with clear messages; every member commits their own work (the history is graded).
- Run `git pull --rebase origin main` before pushing; never force-push to `main`.
- Record each experiment in `docs/experiments_log.md` (seed, protocol, features, model, scores).
- Do not commit data, crops, embeddings or model weights; share them as a Kaggle dataset.

## References

Gupta, R. et al. xBD: A Dataset for Assessing Building Damage from Satellite Imagery. arXiv:1911.09296, 2019.