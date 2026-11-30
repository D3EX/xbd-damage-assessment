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
ensembles (RF/OOB, XGBoost, stacking), fine-tuning and model search, evaluation and error analysis, retrieval module,
demo, report. Everyone must understand the whole pipeline.

## Dataset

xBD (Gupta et al., 2019, https://xview2.org/dataset), licence CC BY-NC-SA 4.0. We use the Kaggle copy of the
challenge subset: 4,665 pre/post pairs, 272,041 labeled buildings, 10 events. The data is **not** stored in this repository.
Cached crops (128 px, before and after) are shared as a private Kaggle dataset.

## Method

**Level 1 (frozen features)**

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

**Level 2 (end-to-end fine-tuning, protocol A only)**

6. **Siamese fine-tuning** (`scripts/finetune_siamese.py`): one shared backbone encodes the before and the after
   crop; the head sees `[f_before, f_after, f_after - f_before]`. Loss = cross-entropy (label smoothing 0.1) plus an
   ordinal term (cumulative binary targets y>0, y>1, y>2, since damage levels are ordered); the final probabilities
   average the class head and the ordinal head. Augmentation: the same flip/rotation (8 dihedral transforms) on the
   before and after crop, plus mild independent brightness/contrast jitter. AdamW, cosine schedule with warm-up,
   mixed precision, separate learning rates for backbone and head, 8-way dihedral test-time augmentation.
7. **Model search** (`scripts/autosearch.py`): time-budgeted, resumable, three stages. (1) Screen random configurations
   across 8 model families (ConvNeXt-T/S, DINOv2 ViT-S/B, EfficientNet-B3, ResNet50, and two "FPN" models that add a
   U-Net-style multi-scale before/after change decoder on a CNN backbone) on the full window and on centre-zoomed
   96/64 px views, for 3 epochs on half of fold 0. (2) Refine the best configurations for 8 epochs. (3) Train the best
   distinct model families on the 5 folds (GroupKFold by image), giving out-of-fold (OOF) probabilities.
8. **Final ensemble:** mean of the models' probabilities, then prior correction and per-class logit offsets tuned
   on the OOF predictions only (reweighted to the `hold` class distribution) and applied once to the test set.
   A logistic-regression stack was also tried; the plain mean was chosen on OOF (and was also better on test).

## Protocols (frozen before any experiment)

- **Preparation:** drop `un-classified` buildings and buildings touching the image border; 128 px window centred on
  the building, clamped inside the image; crops with black no-data areas (more than 5% of the pixels) are dropped.
- **Protocol A:** official train/test/hold split. Probably optimistic: all events appear in every split.
  Training uses a class-balanced sample (`train_bal`, 51,010 crops after filtering); the test set keeps its natural
  distribution (77% no-damage, 14,863 crops).
- **Protocol B:** leave-one-hurricane-out among Matthew, Michael and Harvey. Training uses the crops of the other
  events from both `train_bal` and `test`; evaluation uses the held-out hurricane's `test`-split crops.
  Two variants: train on the other two hurricanes only, or on all other events. Class-balanced weights are used.
  **Level 2 (fine-tuning) has not been evaluated under protocol B.**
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
| Logistic regression, DINOv2 (frozen) | 0.640 (0.648 prior-corrected) |
| Logistic regression, ResNet50 (frozen) | 0.642 |
| XGBoost, DINOv2 PCA-128 (frozen) | 0.645 |
| Stacking (3 frozen base models), prior-corrected | 0.683 (0.676 raw) |
| Fine-tuned siamese ConvNeXt-T, 128 px, 12 epochs (fold 0 model) | 0.762 (prior-corrected) |
| Fine-tuned siamese ConvNeXt-T, 160 px, 6 epochs (fold 0 model) | 0.769 (prior-corrected) |
| Fine-tuned siamese DINOv2 ViT-S, 126 px, 6 epochs (fold 0 model) | 0.774 (prior-corrected) |
| Fine-tuned DINOv2 ViT-S, 154 px, 8 epochs, 5-fold mean, tuned offsets | 0.786 |
| **Fine-tuned DINOv2 ViT-S + ConvNeXt-T-FPN, 5-fold mean, tuned offsets** | **0.788** |

Stacking (frozen) per-class F1 (no damage, minor, major, destroyed): 0.930, 0.397, 0.620, 0.785.
Final fine-tuned ensemble per-class F1: 0.955, 0.598, 0.741, 0.860. Confusion matrix (rows = true class):

| true \ predicted | no damage | minor | major | destroyed |
|---|---|---|---|---|
| no damage | 10985 | 346 | 57 | 26 |
| minor | 419 | 790 | 102 | 17 |
| major | 113 | 143 | 775 | 39 |
| destroyed | 74 | 35 | 88 | 854 |

Fine-tuning gained about 10 macro-F1 points over the frozen-feature stack (0.683 to 0.788); most of it comes from
the fine-tuning itself. Choices tried afterwards moved the score by well under one point each: input resolution
(128 to 160 px), a second backbone family in the ensemble (+0.3 over DINOv2-S alone), per-class offsets (+0.5), and
a larger search.

Out-of-fold macro-F1 over the 5 folds (class-balanced `train_bal`): DINOv2-S 0.757, ConvNeXt-T-FPN 0.748; single-fold
scores range from 0.738 to 0.779, so differences below about 1.5 points between single runs are within noise.

### Model search (fold 0, class-balanced validation, macro-F1)

16 of the 24 planned screening configurations ran in the time budget (3 epochs, half of the fold-0 training set);
the 3 best were refined for 8 epochs on the full fold-0 training set.

| Model family | Screening (3 epochs, half data) | Refined (8 epochs) | Time per refined run |
|---|---|---|---|
| DINOv2 ViT-B, 154 px | 0.774 | 0.781 | 74 min |
| DINOv2 ViT-S, 154 px | 0.762 | 0.779 | 26 min |
| ConvNeXt-T-FPN, 160 px | 0.771 | 0.762 | 40 min |

The other screened configurations (ConvNeXt-T/S, EfficientNet-B3, ResNet50, ResNet50-FPN) scored between 0.735 and
0.761. The three configurations promoted to refinement all used the full 128 px window; no centre-zoomed view reached
the top of the screening ranking. Longer training helped the ViT (+1.7 points) but not the ConvNeXt-FPN, which
overfits. DINOv2-B was not used in the final ensemble because its five folds did not fit in the time budget. Per-run
JSON files are in `results/search/runs/`, probabilities in `results/search/probs/`.

### Protocol B (unseen hurricane), macro-F1

| Training data | Model | Matthew | Michael | Harvey | Mean |
|---|---|---|---|---|---|
| 2 hurricanes | RF handcrafted (3 seeds) | 0.192 | 0.219 | 0.084 | 0.165 |
| 2 hurricanes | LinearSVC handcrafted | 0.237 | 0.251 | 0.184 | 0.224 |
| 2 hurricanes | LR DINOv2 | 0.288 | 0.264 | 0.191 | 0.248 |
| 2 hurricanes | XGBoost DINOv2 (3 seeds) | 0.334 | 0.243 | 0.187 | 0.255 |
| all other events | RF handcrafted (3 seeds) | 0.186 | 0.301 | 0.223 | 0.237 |
| all other events | LinearSVC handcrafted | 0.185 | 0.299 | 0.248 | 0.244 |
| all other events | LR DINOv2 | 0.264 | 0.284 | 0.259 | 0.269 |

Controls with LR on DINOv2 (two hurricanes): per-event feature standardization gives 0.301 / 0.254 / 0.240
(mean 0.265); an in-event oracle (train and test inside the same hurricane, GroupKFold by image) gives
0.534 for Matthew, 0.357 for Michael and 0.504 for Harvey.

### Retrieval (DINOv2 frozen, before + after + difference)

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
  (0.683 against 0.479 macro-F1), and end-to-end fine-tuning of a siamese backbone adds about 10 more points
  (0.788). The remaining weakness is the minor class (F1 0.60): about a third of minor buildings are predicted
  as no damage.
- Under protocol A the choice of backbone, input resolution and ensembling matters little once the model is fine-tuned
  (each moves the score by under one point); fold-to-fold variation (about ±1.5 points) is larger than most of these
  differences.
- The frozen-feature gain mostly does not carry over to an unseen hurricane. In protocol B all frozen models score
  between roughly 0.08 and 0.33 macro-F1, close to the 0.18 to 0.20 that a classifier predicting only the most frequent
  class of the held-out set would get (computed by hand from the class counts). We have not tested whether
  fine-tuning changes this.
- Minor and major damage do not transfer across events (F1 of about 0.01 to 0.15), and retrieval across events is
  below chance for these two classes.
- Embeddings are dominated by scene and event appearance: retrieval mostly returns crops from the same disaster.
- The loss under event shift differs by hurricane: training inside the same hurricane gives 0.534 (Matthew) and
  0.504 (Harvey) against 0.288 and 0.191 on an unseen event, so these classes are learnable but event-specific;
  Michael is hard even in-event (0.357).
- Adding more training events helps handcrafted features much more (+0.07 mean for the RF) than the embeddings (+0.02).
- The generalized damage scale means different things in different disasters, so classes are not directly
  comparable across events.

## Limitations

- Protocol A scores are probably optimistic (adjacent images of the same event may sit on both sides).
- The level 2 numbers are protocol A only; fine-tuned models were not evaluated on an unseen hurricane, so they
  should not be read as evidence of better cross-event generalization.
- The test split was used to monitor results during development (it never entered training, offset tuning or
  model selection, which use out-of-fold predictions only), but some design choices (resolution, backbone) were made
  while its scores were visible. A final evaluation on the untouched `hold` split is planned.
- Level 2 results come from one seed per configuration; protocol B and stacking numbers from level 1 are also mostly
  single runs, and only the RF and XGBoost folds use 3 seeds.
- Hyperparameters of the level 1 stack meta-learner, XGBoost and the ResNet50 probe were not tuned. The level 2 search
  covered only part of its plan (16 of 24 screening configurations, 3 refined, 2 models in the final ensemble).
- Model weights of the fine-tuned models were not saved (only predicted probabilities), so Grad-CAM or retrieval with
  fine-tuned features requires retraining.
- Satellite roofs only: no structural damage inside the buildings, so this does not replace field inspection.
- About 2-3% of xBD labels are noisy, and minor versus major is genuinely ambiguous.
- Building outlines are assumed given. The Kaggle copy is a third-party upload of the challenge subset.

## Repository layout

```
src/            config, index builder, splits (protocols + balancing), crop extraction, features
notebooks/      exploration and experiments (one notebook per topic, name it by owner)
scripts/        command-line scripts (crop caching, baselines, embeddings, fine-tuning, model search)
tests/          unit tests (pytest)
docs/           experiments_log.md, decisions
results/        JSON results and figures (baseline, stacking, retrieval gallery, confusion matrices)
  finetune/       fold-0 fine-tuning runs and the first two-model ensemble
  search/         model search: runs/ (one JSON per run), probs/ (OOF and test probabilities), final_results.json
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

# 5. fine-tuning, one fold of a 5-fold GroupKFold by image (GPU, about 15-30 min per fold)
python scripts/finetune_siamese.py --cache cache --out ft_dino \
    --arch vit_small_patch14_dinov2.lvd142m --size 126 --lr-bb 3e-5 --epochs 6 --folds 5 --run-folds 0

# 6. model search + 5-fold finalists + final ensemble (GPU, about 6 h with --hours 8.5; resumable)
python scripts/autosearch.py --stage all --hours 8.5 --n1 24 \
    --cache tight=cache --views z96=tight:96 z64=tight:64 --out search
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