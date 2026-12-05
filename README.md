# NeuroVision


## Final results (THINGS-EEG2, subject 01, 200-way zero-shot test)

| model | top-1 | top-5 | top-10 | median rank |
|---|---|---|---|---|
| chance | 0.5 | 2.5 | 5.0 | 100 |
| original Kaggle model | 16.0 | 43.0 | 60.0 | 6 |
| **NeuroVision final** (app) | **25.0** | **53.5** | **72.0** | **4** |
| final recipe, mean of 3 seeds | 24.3 ± 2.1 | 53.8 | 71.2 | 4.3 |

- **Metric:** EEG averaged over all repeats of each test image before encoding.
- **Final recipe:**
  - preprocessing: -0.1–0.8 s, 63 channels, trial z-score, per-session MVNN
  - EEG encoder: Conformer
  - image features: CLIP ViT-B/32 (QuickGELU) + DINOv2-S, linear image head
  - training: stronger EEG augmentation, encoder dropout 0.5, validation by held-out concepts
- **Published subject-1 top-1 (UBP paper, Table 1):** NICE 13.2, ATM-S 25.6, UBP 41.2.
- **Full experiment log:** see the Step 1–4 result sections below.

## Multimodal EEG–Vision System for Human Visual Intention / Object Recognition

NeuroVision is a research-oriented multimodal AI pipeline that learns a shared representation between **brain activity (EEG)** and the **visual stimulus presented to a participant**. The primary dataset is **THINGS-EEG2**, containing 63-channel EEG recordings collected while participants viewed natural images.

The system is designed in stages:

1. Load and validate THINGS-EEG2.
2. Preprocess raw EEG.
3. Convert the 63-electrode EEG into a spatial/graph representation.
4. Learn EEG representations with a **spatial graph neural network + temporal Transformer/Conformer**.
5. Extract complementary image representations using **DINOv2** and **CLIP ViT-B/32**.
6. Project EEG and image representations into a common embedding space.
7. Train the two modalities with **InfoNCE contrastive alignment**.
8. Add **subject-adversarial learning** to reduce subject-specific information.
9. Evaluate EEG→image and image→EEG retrieval and downstream visual recognition.
10. Extend the shared latent representation to retrieval, visual reconstruction and multimodal reasoning.

The repository is intentionally separated from the large EEG/image dataset. The `data/` directory is expected to contain the locally available THINGS-EEG2 data and is **not included in the project ZIP**.

---

# Current Implementation Status (prototype)

| README phase | Status | Where |
|---|---|---|
| 1. Data, preprocessing, pairing | Implemented, tested (synthetic + fake-BIDS); real THINGS-EEG2 **not yet run** | `src/data/`, `scripts/build_epochs.py` |
| 2. EEGNet baseline | Implemented | `src/models/eegnet_encoder.py` |
| 3. Conformer | Implemented | `src/models/eeg_conformer.py` |
| 4. Spatial GAT + Conformer | Implemented (GATv2 / GAT / GCN switchable); wired into the encoder factory | `src/models/spatial_gnn.py` |
| 5. DINOv2 + CLIP feature caching | Implemented; pretrained weights **not yet downloaded/tested here** | `src/vision/`, `scripts/cache_features.py` |
| 6. Projection heads + InfoNCE | Implemented (false-negative masking for repeated images) | `src/models/`, `src/training/losses.py` |
| 7. Subject-adversarial (GRL) | Implemented; needs >= 2 subjects | `src/models/subject_adversary.py` |
| 8. Retrieval evaluation + FAISS | Implemented (Recall@K, MRR, median rank, both directions) | `src/evaluation/`, `scripts/evaluate.py` |
| MVNN whitening | Implemented; fitted per session on training trials only, stored in the checkpoint | `src/data/mvnn.py` |
| Signal-averaged evaluation (app protocol) | Implemented (all repeats + k-curve) | `src/evaluation/signal_averaged.py` |
| App artifact export | Implemented (writes the app's artifacts from a repo run) | `scripts/export_app_artifacts.py` |
| ICA / bad-trial rejection (4.3) | **Not implemented** | - |
| Reconstruction, Brain-RAG, deployment | Deferred, per section 13 | - |

Changes made to the original code: fixed the broken `src.models` import, `get_image_path` return bug,
CLIP model-name (`ViT-B/32` -> open_clip `ViT-B-32`), added the missing `open_clip_torch` requirement,
made the vision package import lazily, made channel validation/ordering strict, made the dataset memmap-friendly.

**Step 0 (reproducibility) changes:**
- `gnn_conformer` is now built by the encoder factory (it used to raise `NotImplementedError`).
- `build_model` again rejects subject-adversarial training with one subject and mismatched embedding sizes.
- The training recipe used for `artifacts/best.pt` (MVNN, LR warm-up, EEG augmentation, repeat-averaging,
  label smoothing) is now in the repo as config switches; `configs/phase1_repro.yaml` turns them on.
  The switches' exact notebook semantics were not recoverable, so numbers should be close, not identical.
- Label smoothing is implemented so it stays finite with false-negative masking.
- `training.learnable_temperature` makes `model.logit_scale` actually used (it was dead before).
- Sessions are auto-discovered when `dataset.session(s)` is not set (build_epochs and training).
- Test results now include **signal-averaged** metrics (what the app shows) next to the embedding-averaged ones.
- Tests moved back to `tests/`; requirements list mne, pyyaml, tqdm, faiss-cpu, pytest, edfio.
- Config paths are project-relative again (no `C:/...`).
- Known issue kept on purpose for comparability: `normalization: trial_zscore` makes the baseline correction a no-op
  (Step 1's `no_zscore` variant tests removing it).

## Running on Windows with the real dataset (PowerShell)

The configs point at `C:/things_eeg2/sub-01`. That folder must contain `sub-01/ses-0X/eeg/` (events + BDF)
and `stimuli/`. Nothing in the pipeline writes to the dataset folder.

```powershell
cd C:\Users\koush\VsCode\projects\neurovision\neurovision-step1-fix2\neurovision-main
.\.venv\Scripts\Activate.ps1

# 1. read-only dataset check: must end with READY
python scripts/check_dataset.py --config configs/phase1_repro.yaml --report dataset_report.txt
  
# 2. real-data tests (previously skipped)
$env:THINGS_EEG2_ROOT = "C:/things_eeg2/sub-01"
python -m pytest -q tests/test_pairing.py tests/test_eeg_preprocessing.py tests/test_real_layouts.py -rs

# 3. smoke runs (minutes), written to separate folders
python scripts/build_epochs.py --config configs/phase1_repro.yaml --max-trials 200 --processed-dir data/processed_smoke
python scripts/cache_features.py --config configs/phase1_repro.yaml --limit 64

# 4. full runs: all four sessions, all 16,740 + 200 images
python scripts/build_epochs.py --config configs/phase1_repro.yaml
python scripts/cache_features.py --config configs/phase1_repro.yaml
```

If `check_dataset.py` reports git-annex placeholders, the real files were never downloaded. Fetch them with the
tool the dataset came from (e.g. `datalad get` / `git annex get`, or re-download the files) before building epochs.

## Step 1: preprocessing ablations

**Question:** which preprocessing works best for this model? The four candidates are: per-trial z-score
vs baseline only, time window, 63 vs 17 posterior channels, and MVNN on/off.

**How it works.**
- Build the epochs **once** as a wide superset: -0.2..1.0 s, all channels, baseline-corrected, no z-score.
- Each variant is a cheap load-time *view* of that superset (`preprocessing.view`, see
  `src/data/epoch_view.py`): crop the window, pick channels, then normalise.
- The `ref` view reproduces the original pipeline sample for sample.
- The model input size and MVNN matrices follow the view automatically.
- `scripts/run_ablation.py` runs every variant with the same seeds, so the train/val image split is
  paired. It resumes after interruptions and writes `runs.csv`, `summary.csv` and `summary.md`.

```bash
# 0. one-time superset build (~same time as a normal build_epochs run)
python scripts/build_epochs.py --config configs/phase1_repro.yaml \
    --epoch-start -0.2 --epoch-end 1.0 --normalization none --processed-dir data/processed_wide

# 1. plan, quick pass (1 seed), then the full 3-seed study (resumes; finished runs are skipped)
python scripts/run_ablation.py configs/ablations/step1_preprocessing.yaml --dry-run
python scripts/run_ablation.py configs/ablations/step1_preprocessing.yaml --seeds 42
python scripts/run_ablation.py configs/ablations/step1_preprocessing.yaml

# 2. results
cat results/step1_preprocessing/summary.md
```

| variant | change vs `ref` |
|---|---|
| `ref` | best.pt preprocessing: -0.1..0.8 s, 63 ch, trial z-score, MVNN |
| `no_zscore` | baseline correction only (z-score off), MVNN does the scaling |
| `win_0_1000` | 0..1.0 s window (NICE / ATM / UBP) |
| `post17` | 17 occipito-parietal channels |
| `no_mvnn` | MVNN off (measures its contribution) |
| `combo_literature` | no_zscore + 0..1.0 s + 17 channels together |

**On Kaggle (recommended without a GPU):** see `kaggle/README_KAGGLE.md` and `kaggle/neurovision_step1.ipynb`.

**Result (seed 42, Kaggle T4, test = 200 unseen-concept images, EEG averaged over all repeats):**

| variant | top-1 | top-5 | top-10 | single-trial top-1 | val MRR (by-image split) |
|---|---|---|---|---|---|
| **ref** | **19.0** | **41.5** | **56.0** | **4.0** | 0.155 |
| no_zscore | 6.0 | 11.5 | 21.5 | 1.3 | 0.067 |
| win_0_1000 | 13.0 | 32.5 | 45.5 | 3.5 | 0.171 |
| post17 | 10.0 | 32.5 | 50.5 | 3.0 | 0.186 |
| no_mvnn | 11.0 | 29.0 | 40.5 | 2.1 | 0.138 |
| combo_literature | 9.0 | 23.5 | 33.5 | 2.6 | 0.147 |

- **Conclusion:** keep the original preprocessing. MVNN and per-trial z-scoring both matter.
- **Validation disagreed with the test** because it split by *image*, so validation concepts were also seen
  in training, whereas the THINGS-EEG2 test is zero-shot (new concepts).
- From Step 2 on, studies use `training.val_split: concept`.

**Decision rule.**
- Prefer a variant only if it beats `ref` on the **validation score** *and* on paired test avg R@1 in
  at least 2 of 3 seeds.
- Differences under about 1 point of R@1 on 200 test images are noise.
- Copy the winning `preprocessing.view` / `mvnn` settings into the config used for Step 2.
- `export_app_artifacts.py` only exports models with 63 x 225 input, since the app is fixed to that.

## Step 2 result: image features

Seed 42, Kaggle T4. Validation held out by concept. The test is the same 200 unseen-concept images (all repeats averaged).

| variant | top-1 | top-5 | top-10 | median rank | single-trial top-1 | val MRR |
|---|---|---|---|---|---|---|
| ref (CLIP B/32 GELU + DINOv2-S, MLP head) | 13.5 | 34.5 | 49.0 | 11 | 3.6 | 0.092 |
| b32_quickgelu | 19.5 | 40.5 | 53.5 | 9 | 3.3 | 0.091 |
| l14 | 18.0 | 39.0 | 58.5 | 8 | 3.5 | 0.078 |
| h14 | 14.0 | 41.0 | 54.5 | 9 | 4.1 | 0.078 |
| h14_clip_only | 11.5 | 39.0 | 58.0 | 8 | 3.7 | 0.084 |
| **h14_linear_head** | **23.5** | **54.5** | **72.0** | **4** | **4.2** | **0.114** |

- **Winner:** OpenCLIP ViT-H/14 + DINOv2-S with a *linear* image head. It wins on validation and on every test metric.
- **Why the head matters:** the MLP image head overfits. ViT-H with the MLP head is no better than the reference.
- **Next:** Step 3 starts from this setup.

## Step 3 result: overfitting (seed 42; all with the linear image head)

| variant | top-1 | top-5 | top-10 | single | 10-trial top-1 | val MRR |
|---|---|---|---|---|---|---|
| ref = h14 + linear head | 23.5 | 54.5 | 72.0 | 4.2 | 15.2 | 0.114 |
| **b32q + linear head** | **26.0** | **58.0** | **75.0** | 4.2 | **18.0** | **0.134** |
| aug_strong | 23.0 | 56.5 | 74.5 | 4.2 | 14.8 | 0.124 |
| dropout_high | 25.0 | 57.5 | 73.0 | 4.1 | 16.1 | 0.117 |
| ema | 20.0 | 57.0 | 70.0 | 4.5 | 16.2 | 0.118 |
| wd_high | 20.0 | 57.0 | 70.0 | 4.5 | 16.2 | 0.119 |
| small_conformer | 22.5 | 53.0 | 69.5 | 3.2 | 12.4 | 0.102 |
| avg_more | 19.0 | 54.0 | 66.5 | 3.5 | 13.8 | 0.108 |
| h14_linear_clip_only | 18.0 | 46.5 | 65.0 | 3.8 | 12.8 | 0.104 |

- **The linear image head is the key change.** With it, CLIP B/32 (QuickGELU) is at least as good as ViT-H/14.
- **DINOv2 helps.** Removing it costs about 5 points of top-1.
- **Smaller model and more repeat-averaging hurt.**
- **Augmentation and dropout:** small, uncertain gains. These are being confirmed with 3 seeds in
  `configs/ablations/step3b_confirm.yaml`.

## Step 3b result: final model (3 seeds: 42, 43, 44)

| candidate | val MRR | top-1 | top-5 | top-10 | median rank |
|---|---|---|---|---|---|
| **b32q_linear_reg** | **0.145** | 24.3 ± 2.1 | 53.8 | 71.2 | 4.3 |
| b32q_linear | 0.139 | 25.7 ± 4.0 | 57.0 | 72.0 | 4.0 |
| h14_linear | 0.122 | 23.5 ± 1.0 | 55.0 | 71.3 | 4.3 |
| h14_linear_reg | 0.124 | 20.0 ± 4.0 | 52.7 | 68.3 | 5.0 |

- **Final recipe (chosen by validation):** CLIP ViT-B/32 (QuickGELU) + DINOv2-S, linear image head, stronger augmentation,
  encoder dropout 0.5. Test differences between the top candidates are within seed noise.
- **App model:** the run with the best validation score, `b32q_linear_reg_s44`.
  Test top-1 25.0 / top-5 53.5 / top-10 72.0, median rank 4 (original Kaggle model: 16.0 / 43.0 / 60.0, median rank 6).

## Step 4 result: EEG encoder architectures (seed 42, final recipe)

| encoder | params | val MRR | top-1 | top-5 | top-10 | single | 10-trial top-1 | median rank | min/run (T4) |
|---|---|---|---|---|---|---|---|---|---|
| **Conformer** | 5.3 M | **0.145** | 26.0 | **57.0** | **73.0** | **4.6** | **19.0** | 4 | 48 |
| GNN-Conformer | ~5.3 M | 0.125 | 27.0 | 56.0 | 72.0 | 4.3 | 17.0 | 4 | 105 |
| EEGNet (lr 1e-3) | ~30 k | 0.132 | 22.0 | 55.0 | 66.5 | 3.5 | 14.5 | 5 | 17 |
| EEGNet (lr 1e-4) | ~30 k | 0.098 | 15.0 | 44.0 | 63.0 | 3.4 | 11.7 | 6 | 33 |

- **The Conformer stays.** It has the best validation and is best or tied on test.
- **The GNN ties on test** (within seed noise) but is worse on validation, and takes 2.2× the training time.
- **EEGNet gets within 2 points on top-5** with about 1/170 of the parameters, and needs the higher learning rate.

## Quickstart

```bash
python -m pip install -r requirements.txt
python -m pytest -q                                   # data/network tests auto-skip; add -m "not slow" for a quick run

# 1. Prototype run with NO dataset (synthetic EEG + image features)
python -m src.training.train_alignment --synthetic --epochs 10
python -m src.training.train_alignment --synthetic --encoder gnn_conformer --epochs 3

# 2. Real THINGS-EEG2 (data/ must exist locally)
python scripts/inspect_dataset.py
python scripts/build_epochs.py --config configs/phase1.yaml          # BDF -> data/processed/*.npy
python scripts/cache_features.py --config configs/phase1.yaml        # DINOv2 + CLIP -> data/embeddings
python -m src.training.train_alignment --config configs/phase1.yaml --encoder eegnet
python scripts/evaluate.py --checkpoint checkpoints/<run>/best.pt --topk-demo 5

# 3. Reproduce the app's model from repo code (Step 0), then export it for the app
python scripts/build_epochs.py   --config configs/phase1_repro.yaml       # all sessions of sub-01
python scripts/cache_features.py --config configs/phase1_repro.yaml
python -m src.training.train_alignment --config configs/phase1_repro.yaml --run-name repro_s42
python scripts/evaluate.py --checkpoint checkpoints/repro_s42/best.pt --config configs/phase1_repro.yaml
python scripts/export_app_artifacts.py --checkpoint checkpoints/repro_s42/best.pt \
       --config configs/phase1_repro.yaml --out artifacts_export        # review, then copy into artifacts/
```

Synthetic runs only validate the *pipeline*; they say nothing about real-brain performance.

---

# 1. Project Goal

The central research question is:

> Can EEG recorded while a person observes an image be transformed into a representation that is close to the representation of that image in a shared multimodal embedding space?

For a stimulus image `I` and its corresponding EEG segment `E`:

```text
EEG E ──► EEG Encoder ──► EEG Embedding ──┐
                                          ├──► Shared Embedding Space
Image I ─► Vision Encoder ─► Image Embedding┘
```

The model is trained so that the EEG embedding for an image is close to that image's embedding and far from embeddings belonging to other images.

This enables:

- EEG-to-image retrieval
- image-to-EEG retrieval
- visual object/category recognition from EEG
- cross-modal representation learning
- later EEG-conditioned visual reconstruction
- later multimodal reasoning over retrieved/generated visual evidence

---

# 2. Dataset: THINGS-EEG2

NeuroVision uses THINGS-EEG2 as the primary EEG dataset.

Important characteristics used by the pipeline:

- 10 participants/subjects
- 63 EEG channels
- EEG sampling rate: 1000 Hz
- approximately 16,540 distinct training images
- 200 test images
- rapid serial visual presentation at approximately 5 Hz
- multiple recording sessions per subject
- event metadata identifying the presented image/stimulus

The project should not assume that the entire dataset must be loaded into RAM.

The intended implementation is:

```text
Disk
  │
  ▼
Event metadata
  │
  ▼
Stimulus ↔ EEG trial pairing
  │
  ▼
Lazy dataset / DataLoader
  │
  ▼
Preprocessing
  │
  ▼
Model
```

Only the required subject/session/trial data should be loaded for each experiment.

---

# 3. End-to-End Architecture

The planned architecture is:

```text
                         THINGS-EEG2
                              │
             ┌────────────────┴────────────────┐
             │                                 │
             ▼                                 ▼
       63-channel EEG                    Stimulus Image
             │                                 │
             ▼                                 ▼
     EEG preprocessing                 Image preprocessing
             │                                 │
     Band-pass filtering                     │
     Artifact correction                     │
     Baseline correction                     │
     Epoch extraction                        │
     Downsampling 1000→250 Hz                │
             │                                 │
             ▼                                 ▼
     Spatial electrode graph          ┌────────┴────────┐
             │                         │                 │
             ▼                         ▼                 ▼
        Graph encoder              DINOv2           CLIP ViT-B/32
             │                    structural          semantic
             │                    features            features
             ▼                         │                 │
      Temporal Conformer                └───────┬─────────┘
             │                                 │
             ▼                                 ▼
       EEG projection                  Vision projection
             │                                 │
             ▼                                 ▼
        EEG embedding                   Image embedding
             │                                 │
             └──────────────┬──────────────────┘
                            ▼
                   Shared embedding space
                            │
                     InfoNCE alignment
                            │
             ┌──────────────┴──────────────┐
             ▼                             ▼
      EEG→Image retrieval            Image→EEG retrieval
             │
             ▼
      Downstream recognition
             │
             ▼
      Future extensions:
      FAISS retrieval → visual reconstruction
      → multimodal reasoning / Brain-RAG
```

---

# 4. EEG Preprocessing

The preprocessing pipeline will transform the raw THINGS-EEG2 recordings into stable, model-ready EEG epochs.

## 4.1 Channel handling

The original recording contains 63 EEG channels.

The implementation should preserve the channel identity/order consistently across:

- sessions
- subjects
- trials
- preprocessing
- graph construction

Channel names and electrode locations should be used whenever the dataset metadata provides them.

## 4.2 Filtering

A configurable band-pass filter will remove slow drifts and high-frequency noise.

The exact filter limits should remain configurable through the YAML configuration rather than hard-coded throughout the code.

## 4.3 Artifact correction

Artifact handling should be implemented as a reproducible preprocessing stage.

Possible artifacts include:

- eye movements
- blinks
- muscle activity
- line noise
- bad channels
- abnormal trials

ICA can be used where appropriate for separating ocular/muscle components. The implementation should keep artifact removal configurable because ICA decisions can affect downstream EEG representations.

## 4.4 Baseline correction

Stimulus-locked epochs should support baseline correction using an appropriate pre-stimulus interval when available.

The implementation should not invent a baseline interval when the event structure does not provide one.

## 4.5 Epoch extraction

Continuous EEG is converted into stimulus-aligned epochs.

The event parser will use the THINGS-EEG2 event metadata to associate:

```text
EEG segment ↔ image identifier ↔ trial metadata
```

The pairing must be deterministic and testable.

## 4.6 Downsampling

The raw sampling rate is 1000 Hz.

The planned model input rate is:

```text
1000 Hz → 250 Hz
```

Downsampling reduces the temporal dimensionality by a factor of four while retaining the frequency content needed by the intended EEG representation.

Anti-alias filtering/resampling must be performed correctly before or as part of downsampling.

---

# 5. EEG Representation

The EEG branch is intentionally more expressive than a simple CNN.

The planned encoder combines:

1. spatial graph modeling
2. temporal sequence modeling

## 5.1 Electrode graph

The 63 electrodes are represented as graph nodes.

Each node contains a temporal EEG feature sequence.

Graph edges represent spatial relationships between electrodes.

A graph can be constructed using:

- known electrode coordinates
- neighborhood relationships
- distance-based connectivity

The graph is intended to model the fact that nearby/related electrodes can contain correlated neural information.

Conceptually:

```text
Electrodes
   │
   ▼
Spatial Graph
   │
   ▼
GNN / GAT / ST-GNN
   │
   ▼
Spatially enriched temporal features
```

## 5.2 Graph Attention / Spatial GNN

The planned architecture uses a graph-based spatial encoder, with **Graph Attention Network (GAT)** or a closely related spatial-temporal GNN implementation.

Attention allows the network to learn which neighboring electrode relationships are useful for a particular representation.

The implementation should keep the graph encoder modular so that GAT/GNN variants can be compared.

## 5.3 EEG Conformer

After spatial feature extraction, the temporal dimension is modeled using an EEG Conformer-style Transformer.

The Conformer combines convolutional/local feature extraction with self-attention.

Self-attention is useful because EEG patterns can contain relationships across non-adjacent time points.

The planned sequence is:

```text
EEG
 ↓
Spatial GNN/GAT
 ↓
Temporal feature sequence
 ↓
Conformer
 ↓
Temporal aggregation
 ↓
EEG representation
```

## 5.4 EEGNet baseline

EEGNet will be retained as a lightweight baseline.

It is not the final intended architecture.

It is useful for:

- validating preprocessing
- establishing a baseline
- comparing lightweight vs. graph/Transformer architectures
- debugging the EEG branch

The baseline should be implemented so that experiments can switch encoders through configuration.

---

# 6. Vision Branch

The vision branch uses pretrained models rather than training a large image model from scratch.

Two complementary representations are planned.

## 6.1 DINOv2

DINOv2 provides a strong visual representation learned through self-supervised learning.

Its features are useful for capturing visual structure and object-level information.

The planned use is:

```text
Image
 ↓
DINOv2
 ↓
Structural visual embedding
 ↓
Projection head
```

DINOv2 will initially be frozen.

## 6.2 CLIP ViT-B/32

CLIP provides an image representation learned through image-text contrastive learning.

CLIP is useful for semantic information.

The planned use is:

```text
Image
 ↓
CLIP ViT-B/32 image encoder
 ↓
Semantic visual embedding
 ↓
Projection head
```

The CLIP encoder will initially be frozen.

## 6.3 Multi-scale/complementary vision representation

DINOv2 and CLIP are not treated as identical models.

The purpose is to combine:

```text
DINOv2 → visual structure
CLIP   → semantic representation
```

Their outputs can be projected into a common vision representation before multimodal alignment.

This creates a richer target representation for EEG.

---

# 7. Projection Heads

Raw EEG and vision features generally have different dimensions.

Projection heads map them into a common dimensionality.

```text
EEG encoder
    ↓
EEG projection head
    ↓
z_eeg ∈ R^D

Vision encoder
    ↓
Vision projection head
    ↓
z_img ∈ R^D
```

The projected vectors are normalized before contrastive learning.

The shared dimensionality `D` should be configurable.

---

# 8. Contrastive Learning with InfoNCE

The main multimodal alignment objective is **InfoNCE**.

For a batch:

```text
EEG embeddings:   E1 E2 E3 ... EN
Image embeddings: I1 I2 I3 ... IN
```

The correct pairs are:

```text
E1 ↔ I1
E2 ↔ I2
E3 ↔ I3
...
EN ↔ IN
```

The model should maximize similarity for matching pairs and minimize similarity for mismatched pairs.

A symmetric loss is planned:

```text
EEG → Image InfoNCE
+
Image → EEG InfoNCE
```

Conceptually:

```text
Similarity matrix

        I1    I2    I3    I4
E1     +     -     -     -
E2     -     +     -     -
E3     -     -     +     -
E4     -     -     -     +
```

Temperature scaling will be configurable.

This alignment is the central training objective for the shared EEG–vision space.

---

# 9. Subject-Invariant Representation

EEG is strongly affected by subject-specific characteristics.

The project therefore plans an optional adversarial subject-invariance component.

Architecture:

```text
EEG embedding
      │
      ├──────────────► EEG-image alignment
      │
      └──► Gradient Reversal Layer
                    │
                    ▼
             Subject classifier
```

The subject classifier attempts to predict the participant.

The gradient reversal mechanism causes the EEG encoder to learn features that are less useful for identifying the subject while remaining useful for EEG–image alignment.

This component should be introduced after the basic alignment pipeline works.

---

# 10. Training Strategy

The implementation should proceed incrementally rather than training the entire architecture at once.

## Phase 1 — Data and preprocessing

Implement and validate:

- dataset indexing
- event parsing
- EEG/image pairing
- filtering
- artifact handling
- baseline correction
- epoch extraction
- 1000→250 Hz resampling
- PyTorch Dataset/DataLoader

## Phase 2 — EEG baseline

Implement:

```text
EEG → EEGNet → EEG embedding
```

Validate the complete EEG pipeline.

## Phase 3 — Temporal Transformer baseline

Implement:

```text
EEG → Conformer → EEG embedding
```

Compare against EEGNet.

## Phase 4 — Spatial + temporal EEG model

Implement:

```text
EEG
 ↓
63-electrode graph
 ↓
GAT / spatial GNN
 ↓
Conformer
 ↓
EEG embedding
```

## Phase 5 — Vision features

Implement cached pretrained features:

```text
Image → DINOv2
Image → CLIP ViT-B/32
```

Caching is important because repeatedly running large vision encoders during every EEG training step is inefficient.

## Phase 6 — Cross-modal alignment

Implement:

```text
EEG encoder → projection
Vision encoder → projection
                 ↓
              InfoNCE
```

## Phase 7 — Subject invariance

Add:

```text
Gradient Reversal + Subject Classifier
```

after the basic multimodal system is stable.

## Phase 8 — Evaluation

Evaluate:

- EEG→image retrieval
- image→EEG retrieval
- Recall@K
- mean reciprocal rank where appropriate
- embedding similarity
- subject-generalization experiments
- downstream image/category recognition

---

# 11. Evaluation

The primary evaluation is retrieval in the shared embedding space.

Given an EEG segment:

```text
EEG
 ↓
EEG encoder
 ↓
EEG embedding
 ↓
similarity against image embeddings
 ↓
Top-K retrieved images
```

Useful metrics include:

- Recall@1
- Recall@5
- Recall@10
- Median rank
- Mean reciprocal rank
- cosine similarity

The evaluation must ensure that train/test leakage does not occur.

For test images that are intentionally held out, their image embeddings must be handled according to the experimental protocol.

---

# 12. Future Extensions

Once EEG–vision alignment works, the shared representation can support more advanced components.

## 12.1 FAISS retrieval

A FAISS index can store image embeddings.

```text
EEG
 ↓
EEG embedding
 ↓
FAISS nearest-neighbor search
 ↓
Top-K visual candidates
```

This makes large-scale EEG-to-image retrieval efficient.

## 12.2 EEG-conditioned visual reconstruction

An EEG adapter can transform the EEG representation into a conditioning representation for a latent diffusion / SDXL-style image generation system.

Conceptually:

```text
EEG
 ↓
EEG encoder
 ↓
EEG adapter
 ↓
latent conditioning
 ↓
diffusion model
 ↓
reconstructed visual content
```

This is a later-stage research extension and is not required for the first working version.

## 12.3 Multimodal reasoning / Brain-RAG

Retrieved or generated visual evidence can later be supplied to a multimodal reasoning system.

Conceptually:

```text
EEG
 ↓
EEG embedding
 ↓
Visual retrieval
 ↓
Retrieved visual evidence
 ↓
Multimodal reasoning
```

The goal is to allow the system to produce interpretable semantic information from neural representations.

## 12.4 Deployment interfaces

The final system can expose inference through:

- REST
- WebSocket
- MCP-compatible interfaces

These are deployment concerns and should be implemented after the research pipeline is validated.

---

# 13. Components Explicitly Deferred

Some technologies were considered but are not part of the first implementation.

### Frequency Mamba

Frequency-domain Mamba-style modeling is reserved for an ablation/experimental branch.

It should not complicate the initial pipeline.

### ControlNet

ControlNet is not required for the initial visual reconstruction stage.

The first reconstruction experiments should focus on the EEG-to-conditioning interface.

### Large multimodal LLM integration

LLM/multimodal-LLM integration is not the core EEG representation-learning contribution.

It should be treated as a later reasoning layer rather than replacing the EEG–vision alignment model.

---

# 14. Repository Structure

Current repository:

```text
NeuroVisionProject/
│
├── configs/
│   ├── phase1.yaml            # baseline (all recipe switches off)
│   ├── phase1_repro.yaml      # recipe that reproduces artifacts/best.pt
│   └── ablations/step1_preprocessing.yaml
│
├── scripts/
│   ├── inspect_dataset.py
│   ├── build_epochs.py        # BDF -> processed epochs
│   ├── cache_features.py      # DINOv2 + CLIP cache
│   ├── evaluate.py            # checkpoint -> retrieval metrics / FAISS top-K
│   ├── export_app_artifacts.py  # repo run -> files the Streamlit app reads
│   └── run_ablation.py        # variants x seeds -> summary table
│
├── src/
│   ├── data/
│   │   ├── eeg_dataset.py
│   │   ├── event_parser.py
│   │   ├── preprocessing.py
│   │   ├── mvnn.py
│   │   ├── channels.py        # 63-channel order, posterior-17 set
│   │   ├── epoch_view.py      # load-time crop / channel pick / normalisation
│   │   └── synthetic.py
│   │
│   ├── models/   # eegnet_encoder, eeg_conformer, spatial_gnn, eeg_encoder (factory),
│   │             # projection_head, subject_adversary, aligner
│   ├── training/ # losses.py (InfoNCE), train_alignment.py
│   ├── evaluation/ # metrics.py, retrieval.py, faiss_index.py
│   │
│   ├── utils/
│   │   ├── config.py
│   │   ├── logging.py
│   │   └── seed.py
│   │
│   └── vision/
│       ├── cache_embeddings.py
│       ├── clip_features.py
│       ├── dinov2_features.py
│       └── image_projection.py
│
└── tests/
    ├── test_eeg_preprocessing.py
    ├── test_pairing.py
    └── test_vision_pipeline.py
```

The repository should evolve toward:

```text
src/
├── data/
├── models/
│   ├── eegnet.py
│   ├── eeg_conformer.py
│   ├── spatial_gnn.py
│   ├── eeg_encoder.py
│   ├── projection_head.py
│   └── subject_adversary.py
│
├── training/
│   ├── train_eeg.py
│   └── train_alignment.py
│
├── evaluation/
│   ├── retrieval.py
│   └── metrics.py
│
├── vision/
└── utils/
```

---

# 15. Engineering Requirements

The implementation should follow these principles:

- PyTorch-based model implementation.
- PyTorch Geometric for graph neural network components.
- MNE-Python for EEG-oriented preprocessing where appropriate.
- Hugging Face Transformers for compatible pretrained vision models where appropriate.
- Reproducible random seeds.
- YAML-based configuration.
- Modular Dataset/DataLoader implementation.
- No hard-coded local dataset paths.
- No loading the entire THINGS-EEG2 dataset into memory.
- Cache expensive DINOv2/CLIP features.
- Unit-test preprocessing and trial pairing.
- Keep model components independently testable.
- Log training loss and evaluation metrics.
- Save model checkpoints and configuration used for each experiment.
- Make experiments reproducible from configuration files.

---

# 16. Expected Final System

The target research pipeline is:

```text
                 THINGS-EEG2
                      │
          ┌───────────┴───────────┐
          │                       │
          ▼                       ▼
      Raw EEG                  Image
          │                       │
          ▼                       ▼
  EEG preprocessing        Image preprocessing
          │                       │
          ▼                 ┌─────┴─────┐
   63-channel graph         ▼           ▼
          │               DINOv2      CLIP
          ▼                 │           │
     Spatial GNN             └─────┬─────┘
          │                         │
          ▼                         ▼
      Conformer              Vision projection
          │                         │
          ▼                         ▼
    EEG projection            Image embedding
          │                         │
          ▼                         │
      EEG embedding                 │
          │                         │
          └──────────┬──────────────┘
                     ▼
              InfoNCE Alignment
                     │
                     ▼
             Shared latent space
                     │
          ┌──────────┼──────────┐
          ▼          ▼          ▼
       Retrieval  Recognition  Future
                              Reconstruction
                                   │
                                   ▼
                           Multimodal reasoning
```

The first milestone is **not** image generation. The first milestone is a correctly paired, reproducible EEG preprocessing pipeline followed by a working EEG encoder and measurable EEG–image contrastive alignment.

---

# 17. Important Development Rule

Do not implement every advanced component simultaneously.

The system should be built and tested in this order:

```text
Data
 ↓
Preprocessing
 ↓
EEGNet baseline
 ↓
Conformer baseline
 ↓
Spatial GNN + Conformer
 ↓
DINOv2 + CLIP feature extraction
 ↓
Projection heads
 ↓
InfoNCE
 ↓
Retrieval evaluation
 ↓
Subject adversarial learning
 ↓
FAISS
 ↓
Visual reconstruction
 ↓
Multimodal reasoning
```

At every stage, existing tests should continue to pass.

The codebase should favor **correctness, reproducibility and modular experiments** over prematurely adding large models or complex deployment components.
