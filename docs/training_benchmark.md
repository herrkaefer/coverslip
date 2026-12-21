# Coverslip `cell_seg` Training & Export Benchmark

All numbers below were measured locally on **Apple M4 (MPS)** on 2026-12-17 from real runs.
Commands and artifacts are reproducible; weights live in `artifacts/` (gitignored) and are
published to the GitHub Release `v0.1.1` with SHA256 hashes pinned in `models_manifest.json`.

> Dataset reference: BBBC038v1, Broad Bioimage Benchmark Collection (CC0 1.0), 670 training images.

## 0. Train / Validation / Test split (rigorous version)

Each ML experiment uses **three disjoint splits**:

| Split | Role | Used how? |
|---|---|---|
| **train** | update model weights | every epoch |
| **val** (validation / evaluation during training) | tune hyperparameters & choose `best.pt` | every epoch, never for final claims |
| **test** (hold-out test) | final unbiased report | evaluated once after training finishes |

Implementation: `group_train_val_test_split` in `src/coverslip/apps/cell_seg/data/dataset.py`.
It splits **groups** (never individual images across splits) and is **stratified by modality** so
every modality is represented in train, val, and test. The exact membership is saved to
`artifacts/<run>/split.json` (`train_sample_ids`, `val_sample_ids`, `test_sample_ids`).

**BBBC038 grouping note (honest limitation)**: BBBC038v1 `stage1_train` has no patient / slide /
plate metadata. We therefore do **not** fabricate fake slide IDs: `group_id = sample_id` and
`modality` is stored as an explicit manifest column (`fluorescence_dark` / `histology_stained` /
`brightfield_light`). If a future dataset manifest provides real plate/slide/patient IDs in
`group_id`, the same splitter keeps those groups intact automatically.

### Resulting split distribution (seed=42, val_ratio=0.15, test_ratio=0.15)

| Dataset | total | train | val | test |
|---|---:|---:|---:|---:|
| Synthetic (12 plates, group = plate_id) | 120 | 80 (8 plates) | 20 (2 plates) | 20 (2 plates) |
| BBBC038v1 (group = sample_id, stratified by modality) | 670 | 470 | 100 | 100 |

BBBC038 per-modality counts:

| Modality | total | train | val | test |
|---|---:|---:|---:|---:|
| fluorescence_dark | 546 | 382 | 82 | 82 |
| histology_stained | 101 | 71 | 15 | 15 |
| brightfield_light | 23 | 17 | 3 | 3 |

All three splits have zero `group_id` overlap (asserted in code and covered by tests).

## 1. Dataset preparation (real output)

```bash
uv run python -m coverslip.apps.cell_seg.data.prepare synthetic \
  --output-dir data/processed/synthetic --plates 12 --samples-per-plate 10 --image-size 256 --seed 42

uv run python -m coverslip.apps.cell_seg.data.prepare bbbc038 \
  --raw-dir data/raw/bbbc038 --output-dir data/processed/bbbc038
```

| Dataset | Samples | Modalities | Resolution range |
|---|---:|---|---|
| Synthetic microscopy | 120 | synthetic | 256×256 |
| BBBC038v1 stage1_train | 670 | fluorescence_dark 546, histology_stained 101, brightfield_light 23 | 256×256 – 1388×1040 |

## 2. Experiment results

Evaluation command is identical for val and test, only `--split` changes:

```bash
uv run python -m coverslip.apps.cell_seg.evaluate \
  --checkpoint artifacts/<run>/best.pt \
  --output-dir artifacts/eval_<run>_<split> --device mps --split test
```

### Experiment 1 — ScratchUNet on synthetic data (fast convergence check)

```bash
uv run python -m coverslip.apps.cell_seg.train \
  --manifest data/processed/synthetic/manifest.csv \
  --output-dir artifacts/scratch_synthetic --model scratch_unet \
  --batch-size 8 --epochs 12 --lr 0.001 --device mps --seed 42
```

- Split: 80 train / 20 val / 20 test (8 / 2 / 2 plates), zero plate overlap
- Best checkpoint selected on val: epoch 6 (`val_dice=0.9791`)
- Final held-out **test**: Dice **0.9842**, IoU **0.9689**, Precision **0.9800**, Recall **0.9884**,
  Counting MAE **1.40** (mean true 16.85, predicted 15.85)

Acceptance target (`Dice >= 0.85`, `Counting MAE <= 2.5` on test): **met**.

### Experiment 2 — ScratchUNet baseline on BBBC038v1

```bash
uv run python -m coverslip.apps.cell_seg.train \
  --manifest data/processed/bbbc038/manifest.csv \
  --output-dir artifacts/scratch_bbbc038 --model scratch_unet \
  --batch-size 8 --epochs 20 --lr 0.001 --device mps --seed 42
```

- Split: 470 train / 100 val / 100 test (stratified across all three modalities)
- Best checkpoint selected on val: epoch 17 (`val_dice=0.8937`), 1,948,322 parameters
- Final held-out **test**:

| Dice | IoU | Precision | Recall | Counting MAE | Mean true count | Mean predicted count |
|---:|---:|---:|---:|---:|---:|---:|
| 0.8925 | 0.8181 | 0.8926 | 0.9093 | 9.59 | 45.46 | 40.83 |

Per-modality **test** performance (ScratchUNet):

| Modality | n | Dice | IoU | Precision | Recall | Counting MAE | mean true / pred count |
|---|---:|---:|---:|---:|---:|---:|---|
| fluorescence_dark | 82 | 0.9145 | 0.8484 | 0.9108 | 0.9263 | 6.95 | 46.15 / 40.39 |
| histology_stained | 15 | 0.8268 | 0.7187 | 0.7925 | 0.8973 | 15.07 | 35.33 / 46.67 |
| brightfield_light | 3 | 0.6215 | 0.4869 | 0.8940 | 0.5049 | 54.33 | 77.33 / 23.67 |

### Experiment 3 — ResNet34-UNet transfer learning on BBBC038v1

Two-stage training: 2 epochs with frozen ImageNet encoder warmup (`trainable=3,163,202`)
then 18 epochs end-to-end with differential learning rates (`encoder_lr=1e-4`, `decoder_lr=1e-3`).

```bash
uv run python -m coverslip.apps.cell_seg.train \
  --manifest data/processed/bbbc038/manifest.csv \
  --output-dir artifacts/resnet_bbbc038 --model resnet_unet \
  --batch-size 8 --epochs 20 --warmup-epochs 2 \
  --lr 0.001 --encoder-lr 0.0001 --device mps --seed 42
```

- Split: identical 470 / 100 / 100 split to Experiment 2
- Best checkpoint selected on val: epoch 20 (`val_dice=0.9023`), 24,447,874 parameters
- Final held-out **test**:

| Dice | IoU | Precision | Recall | Counting MAE | Mean true count | Mean predicted count |
|---:|---:|---:|---:|---:|---:|---:|
| **0.9030** | **0.8299** | 0.9029 | 0.9107 | **8.40** | 45.46 | 42.36 |

Per-modality **test** performance (ResNet34-UNet):

| Modality | n | Dice | IoU | Precision | Recall | Counting MAE | mean true / pred count |
|---|---:|---:|---:|---:|---:|---:|---|
| fluorescence_dark | 82 | 0.9161 | 0.8505 | 0.9194 | 0.9178 | 6.50 | 46.15 / 41.26 |
| histology_stained | 15 | 0.8496 | 0.7455 | 0.8219 | 0.8990 | 13.60 | 35.33 / 47.47 |
| brightfield_light | 3 | 0.8117 | 0.6905 | 0.8571 | 0.7741 | 34.33 | 77.33 / 47.00 |

### Baseline comparison (held-out test)

| Model (BBBC038v1 test, n=100) | Params | Best epoch | Dice | IoU | Precision | Recall | Counting MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| ScratchUNet | 1.95 M | 17 | 0.8925 | 0.8181 | 0.8926 | 0.9093 | 9.59 |
| ResNet34-UNet (ImageNet init) | 24.45 M | 20 | **0.9030** | **0.8299** | 0.9029 | 0.9107 | **8.40** |

ResNet34-UNet improved held-out test Dice by ~1.0 point and reduced Counting MAE by ~12%
vs ScratchUNet. It also helped the weak modality substantially: brightfield test Dice went
from 0.62 to 0.81. **But cross-modality performance is still clearly uneven**: fluorescence is
excellent (~0.91), histology is moderate (~0.85), and brightfield has only 3 test images with
dense nuclei (~77 true cells/image) where both models under-count. These are real findings,
not smoothed over.

### Val vs test consistency

| Model | val Dice | test Dice | val Counting MAE | test Counting MAE |
|---|---:|---:|---:|---:|
| ScratchUNet | 0.8931 | 0.8925 | 12.79 | 9.59 |
| ResNet34-UNet | 0.9017 | 0.9030 | 10.92 | 8.40 |

Val and test are close, supporting that the checkpoint selection did not overfit the test set;
test was only evaluated after training/checkpoint selection completed.

## 3. ONNX export & CPU inference

```bash
uv run python -m coverslip.apps.cell_seg.export \
  --checkpoint artifacts/scratch_bbbc038/best.pt \
  --output artifacts/exported/scratch_unet.onnx \
  --model-id cell-nuclei:scratch-unet-onnx-v1

uv run python -m coverslip.apps.cell_seg.export \
  --checkpoint artifacts/resnet_bbbc038/best.pt \
  --output artifacts/exported/resnet34_unet.onnx \
  --model-id cell-nuclei:resnet34-onnx-v1
```

| ONNX model | Size | Max abs diff vs PyTorch | Median inference ms (M4 CPU, ORT threads=2) | Median total request ms |
|---|---:|---:|---:|---:|
| `scratch_unet.onnx` | 7.4 MB | 4.1e-6 | 51.32 ms | 81.89 ms |
| `resnet34_unet.onnx` | 93.3 MB | 1.1e-5 | 52.36 ms | 84.60 ms |

Latency was measured with `CellSegPlugin(runtime="onnxruntime", threads=2)` on all 12 bundled
sample images (3 repeated runs after warmup; median `timings_ms["inference"]` and total request time).

## 4. Failure analysis / next steps

- **Counting is harder than pixel overlap**: overall test Dice ~0.90 but Counting MAE ~8–10 at
  ~45 cells/image. The distance-peak separator merges dense touching nuclei, especially in
  brightfield (77 true vs 24–47 predicted) and dense histology fields.
- **Brightfield is the weakest modality** (only 23 images total, 3 in test). It needs either
  more labeled data, modality-specific augmentation/balancing, or a dedicated calibration of
  `peak_threshold` / `min_peak_distance`.
- **Histology has moderate pixel Dice but imperfect counts**: model tends to over-split
  connected chromatin regions (predicted count > true count on some fields).
- **Grouping honesty**: because BBBC038v1 ships no slide/patient IDs, `group_id = sample_id`.
  This prevents image duplicates across splits but cannot guarantee slide-level separation.
  When real slide/patient metadata is available (future datasets), pass it as `group_id` and the
  same splitter will enforce group-level separation automatically; a fully external hold-out
  dataset remains the final gold standard.
- **Sample gallery honesty**: the UI now ships 12 bundled examples (3 synthetic + 3 examples per
  BBBC modality covering train / val / test). Every card shows its modality and split badge:
  the 3 synthetic cards are OOD for the BBBC models, while the 9 BBBC038 cards are one train,
  one validation, and one held-out test image per modality; labels state this explicitly.
- **Export warning**: PyTorch 2.9+ prints a deprecation warning for the legacy TorchScript ONNX
  exporter; parity checks pass with dynamic batch, and a future iteration can migrate to
  `dynamo=True`.
