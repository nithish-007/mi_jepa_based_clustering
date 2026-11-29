# MI-JEPA + SupCon + EBM for Open-World Retail Product Clustering — Architecture, Experiments and Results

This document records the model architecture, the evaluation protocol, and every experiment run on branch `SSL-design-exp` so far. It covers the audit of the original run, memory benchmarks, gradient-conflict diagnostics, staged pilots, clustering-stage audits, full-length training runs and the final test evaluation. The results come from `mlflow.db`, `results/**/audit.csv`, `results/evaluation_*/metrics.csv` and `results/gradient_diagnostics/*.csv`. A number that was not measured is marked as such. Nothing here is estimated.

---

## 1. Summary

**Task.** Group product images into one cluster per product (SKU) without knowing how many products there are. The test products never appear in training (open-world). The dataset is RP2K, split by SKU: 1,671 training, 358 validation and 358 test products.

**Main result.** These numbers come from the final test evaluation in §7.9. The pair calibration and merge threshold are fitted on the validation split only.

| Model | test_100 B³-F1 | test_250 | test_all (≤20 img/SKU) | **test_full (43,112 images)** |
|---|---|---|---|---|
| Frozen DINOv2 ViT-S/14, cosine graph | 0.687 | 0.619 | 0.617 | 0.590 |
| Original reported checkpoint (`ijepa_ebm_vits14`) | 0.931 | 0.900 | 0.845 | not evaluated |
| **`full_b4_v2` (this work: 4 trainable blocks + I-JEPA + SupCon + EBM)** | **0.939** | **0.903** | **0.880** | **0.873** |

**Conclusions.** Full evidence is in §7 and §8.
1. **Fine-tuning helps a lot.** On the full test set (43,112 images, 358 unseen products), B³-F1 rises from 0.590 (frozen DINOv2) to 0.873.
2. **The energy (EBM) pair score does most of the clustering work.** Energy alone matches cosine+energy, and cosine alone is clearly worse.
3. **I-JEPA has a small, unconfirmed effect.**
   - On validation, the difference with and without I-JEPA is noise (0.8548 vs 0.8527).
   - On test, I-JEPA is ahead by about 0.01–0.02 in every variant.
   - This is a single seed, and I-JEPA costs about 2× VRAM and runs 1.4× slower.
   - Its gradient on the backbone is 2–9% of the size of the other losses' gradients and unrelated to them in direction (cosine about 0).
4. **Feature preservation against frozen DINOv2 doesn't help.** At λ=1 it keeps the features close to DINOv2 (cosine 0.94 instead of 0.72) but lowers validation B³ (0.811 vs 0.826 in the 2-block pilots).
5. **There is no harmful gradient conflict, so PCGrad isn't justified.**
   - The SupCon and EBM gradients point in opposite directions only at initialisation (cosine −0.05).
   - From the first epoch onward they point the same way (+0.30 to +0.48, 0% of measurements negative).
6. **The main remaining error is products split into several clusters, not products merged together.**
   - On test_full, 64% of products are split, with about 4 clusters per product on average. Precision is 0.916 and recall 0.833.
   - Changing how the clustering graph is built doesn't fix this. Separate linkage threshold, single linkage, k=20 and denser calibration all change B³ by at most about ±0.01 in the audits, and single linkage is clearly worse. The problem is in the representation.
7. **Training saturates early.**
   - Validation B³ reaches its plateau (0.85 ± 0.004) after about 3,000 steps.
   - The energy head then overfits: training EBM loss falls towards 0 while validation pair AUC drops from 0.866 to 0.843.

---

## 2. Data and splits

Source: `data/splits/rp2k/summary.json` and `manifest.csv` (sha256 `c526fd70…c7a6`), seed 0.

| Step | Images |
|---|---|
| Images discovered (RP2K official train + test folders) | 384,311 |
| − images in the excluded SKU `others` | 10,655 |
| − within-SKU exact duplicates | 13,779 |
| − cross-SKU exact duplicates | 43 |
| = images in manifest | **359,834** |

| Split | SKUs | Images |
|---|---|---|
| train | 1,671 | 270,561 |
| val | 358 | 46,161 |
| test | 358 | 43,112 |

- The splits are **SKU-disjoint**. `RP2KDataModule.setup` checks for train/val SKU overlap; `tests/test_data.py` checks for overlap across all three splits.
- 2,384 SKUs appear in both of RP2K's official folders. They are merged before splitting, so the official train/test division is not used.
- Images per SKU are very unbalanced: median 40, mean 151, max 3,990.

**Evaluation corpora.** All use test SKUs only. They are nested: a smaller corpus is a subset of a larger one.

| Corpus | SKUs | Images per SKU | Images |
|---|---|---|---|
| test_20 | 20 | all | 2,523 |
| test_100 | 100 | all | 15,099 |
| test_250 | 250 | all | 31,194 |
| test_all | 358 | ≤ 20 | 5,858 |
| **test_full** | 358 | all | **43,112** (evaluated for the first time in this work) |

**Calibration data.** The validation split only, capped at 10 images per SKU (3,318 images, 358 SKUs). The `_cal100` variants cap at 100 per SKU instead. `evaluate_model` refuses to calibrate on a corpus split.

---

## 3. Architecture

```
                         ┌──────────────────────────────── I-JEPA branch (training only) ───────────────┐
                         │  context-masked patches → student → predictor (4 blk, d=192) → predicted     │
                         │  full image → EMA target encoder (momentum 0.996→1.0) → target patch tokens  │
                         │  loss: smooth-L1(predicted, target) on 4 target blocks                       │
                         └──────────────────────────────────────────────────────────────────────────────┘
 image 196×196 ──► DINOv2 ViT-S/14 (12 blocks, 14×14 patches)
                   blocks 0..7 frozen (no_grad)  ──prefix tokens──┐
                   blocks 8..11 trainable                         │
                        │                                         ▼
                        │                         Frozen reference suffix (original DINOv2 blocks 8..11 + norm)
                        │                         → reference CLS  →  drift metric / preservation loss
                        ▼
                  CLS (pooled, 384-d)
                   ├──► InvarianceHead   MLP 384→512→128, L2-norm  → z_inv  (SupCon, kNN candidates, cosine)
                   └──► DiscriminationHead MLP 384→512→128, L2-norm → z_dis
                                     E(z_i, z_j) = MLP([|a−b|, a⊙b, a·b]) 257→256→64→1  (symmetric energy)
```

### 3.1 Backbone
- `timm` `vit_small_patch14_dinov2.lvd142m`, initialised from the official `dinov2_vits14_pretrain.pth`.
- Input 196 px with aspect-preserving padding, giving a 14×14 patch grid. Pooling: CLS token.
- `trainable_blocks` sets how many of the last blocks train: 4 in the reported and final designs, 2 in the stage-2/3 pilots, 0 in stage 1.
- The frozen prefix runs under `torch.no_grad`, so it costs no activation memory.

### 3.2 Heads and losses

The total loss is a weighted sum of the four terms below. Each weight can start at a later epoch and can follow a linear schedule.

| Objective | Input | Loss | Weight |
|---|---|---|---|
| **SupCon** (invariance) | `z_inv` of P×K batch | supervised contrastive, τ = 0.1 | 1.0 |
| **EBM** (discrimination) | `z_dis` pairs → energy E | margin ranking (hardest positive vs hardest negative, margin 1.0) + class-balanced BCE with logit −E | 1.0 (+1.0 × 1.0) |
| **I-JEPA** | masked context → predictor vs EMA target | smooth-L1 on 4 target blocks (scale 0.15–0.2) | 1.0 |
| **Preservation** (new) | student CLS vs frozen-reference CLS | 1 − cos (alternatives: mse, intermediate-block or patch levels) | 0 in the final design, 1.0 in stage 2/3 |

Each batch holds P = 16 products × K = 4 images = 64 images. With probability 0.25 a size or flavour sibling of a product (same product family) is added as a hard negative. Augmentation:
- random-resized crop 0.6–1.0;
- rotation ±10°;
- colour jitter without hue change;
- no horizontal flip, because mirrored text is a different view.

### 3.3 Frozen reference teacher (new, `src/models/reference.py`)
The reference is the **original DINOv2**. It is separate from the I-JEPA EMA target, which follows the student.

- **Suffix-only design.** The student's frozen prefix is bit-identical to the original, so the reference stores only the trainable blocks and the final norm. It continues the forward pass from the student's own prefix tokens. This gives exactly the original model's output on the same augmented view, at the cost of running 4 blocks instead of 12.
- **Safety checks.**
  - A SHA-256 digest of the student's prefix is compared with the reference's on first use.
  - `assert_unchanged()` checks the weight checksum, that no parameter requires a gradient, and that no `.grad` exists.
  - The reference sits outside the `nn.Module` tree, so it never appears in `state_dict`, checkpoints or the optimizer.
- **Optional cache mode.** A float16 memmap of reference features stores a fingerprint (image hash, weights digest, preprocessing). Building resumes after interruption, and a stale cache is refused.
- **Drift is always logged** when a reference exists (`train/drift/*`, `val/drift/*`), even with a preservation weight of 0.

### 3.4 Gradient diagnostics (`src/training/gradient_diagnostics.py`)
- Every `every_n_steps`, the per-loss gradients on the shared trainable backbone parameters are computed with `torch.autograd.grad(retain_graph=True)`, scaled to match AMP's loss scaling.
- Logged: cosine for every pair of losses (overall and per block), gradient norms, and an epoch summary (mean, p10/p50/p90, fraction negative). The full history goes to MLflow as CSV.
- Measuring doesn't change the training gradients; a test checks this. PCGrad (`gradient_diagnostics.surgery: pcgrad`) is implemented but was not used (§7.3).

### 3.5 Clustering (inference, label-free)
1. **Candidates.** kNN (k = 10, FAISS) on `z_inv` (or `pooled`).
2. **Pair probability.** P(same) = σ(w·f + b), with f taken from one of three modes:

   | Mode | Features |
   |---|---|
   | `cosine` | [cos(z_inv)] |
   | `energy` | [−E] |
   | `cosine+energy` | [cos, −E] |

3. **Calibration (validation only).**
   - w and b come from class-balanced logistic regression on validation kNN pairs.
   - The merge threshold is the one that maximises validation B³-F1 over a grid.
   - Optionally, a separate linkage threshold is chosen jointly.
4. **Graph clustering.** Union-find processes edges in order of decreasing probability. A merge of two clusters is accepted only if the **average** probability over up to 32 sampled cross pairs passes the threshold. This average-linkage check stops chaining.
5. **Baselines.**
   - HDBSCAN.
   - k-means with the true K (`kmeans_oracle`). This is diagnostic only: it uses the number of test products, and every row records `uses_true_k`.

### 3.6 Metrics
- **B³ precision, recall and F1** (primary), pairwise P/R/F1, NMI, ARI, purity.
- **Open-world metrics** (new):
  - `false_merge_rate`: fraction of predicted clusters containing more than one SKU.
  - `false_split_rate`: fraction of SKUs spread over more than one cluster.
  - `fragments_per_sku`.
  - `unassigned_fraction`.
  - `candidate_edge_recall`.
  - `oracle_bcubed_recall`: B³ recall if every same-SKU candidate edge were merged.
- **Checkpoint selection:** `val/bcubed_f1` (cosine+energy graph on validation). Test labels are never used for checkpoints, calibration or thresholds.

### 3.7 Training configuration (`configs/train.yaml`)

| | |
|---|---|
| Optimizer | AdamW. Backbone LR 2e-5, heads and predictor 5e-4. Weight decay 0.05, warm-up 2 epochs, cosine decay to 1% |
| Precision | 16-mixed, gradient clip 1.0 |
| Epoch | 1,000 P×K batches (64,000 images) |
| Checkpoints | top-3 by `val/bcubed_f1` plus `last.ckpt`. Auto-resume restores RNG states (Python, NumPy, torch, CUDA, PCGrad), calibration and fingerprints |
| Early stopping | patience 4 in the full runs (10 by default) |
| Pre-training validation | `val_init/*` logged on a fresh run |
| Hardware | NVIDIA RTX 500 Ada, **4 GB VRAM**, Windows 11 |
| Software | PyTorch 2.11 + cu130, Lightning 2.6.5, timm 1.0.26, Lightly 1.5.23, MLflow 3.12, FAISS, scikit-learn |

---

## 4. Code changes in this work

The changes are grouped by area. The existing folder layout, MLflow logging, early stopping, top-3 checkpoints and resume all still work.

### Bugs fixed in the version found at HEAD

| Problem | Fix |
|---|---|
| `module.py` referenced `self.net.reference_teacher`, `reference_features` and `_grad_diag.measure`, none of which existed, so validation crashed | Rewrote the training module |
| `reference.py` had a `NameError` (`first`) and read `datamodule.train_frame`, which didn't exist | Fixed both |
| Saving the NumPy RNG state broke weights-only checkpoint loading | Store the state as plain Python types |
| The throughput metric counted validation time | Count training batch time only |
| `kmeans_oracle` used the true K but this wasn't flagged | Every row now records `uses_true_k` |
| Nothing prevented calibrating on a test split | `evaluate_model` now refuses this up front |

### New features

**Model**
- Frozen suffix reference.
- Preservation loss: cos or mse, at the CLS, intermediate-block or patch level.
- Drift logging.

**Training**
- Gradient-conflict diagnostics.
- Optional PCGrad.
- Linear or cosine EMA schedule.
- Linear schedules for loss weights.
- Pre-training validation.
- Peak-memory and throughput logging.

**Configs**
- A config can name a parent with `base:` and inherits from it. Staged configs (`train_stage1..4*.yaml`) use this.

**Evaluation**
- Open-world metrics.
- Calibration stores its k, mutual-kNN setting, linkage mode, a separate linkage threshold and a flag for a threshold at the grid edge.
- Energy-only graph method.
- `test_full` corpus.

**Scripts**
- `scripts/diagnose_gradients.py`.
- `scripts/benchmark_memory.py`.
- `scripts/audit_clustering.py`, built on `src/evaluation/clustering_audit.py`: calibrates each variant on validation and applies it frozen to the test corpora. It caches embeddings and resumes.

### Tests
**37 tests pass.** They cover:
- the reference: outside the module tree, exact suffix, unchanged while training, prefix-mismatch detection, cache fingerprint and resume;
- gradient routing per loss, I-JEPA stop-gradient, diagnostics leaving gradients unchanged, per-loss gradients summing to the total;
- PCGrad;
- SupCon checked against a brute-force reference implementation;
- open-world metrics, graph clustering never seeing labels or K, the calibration-split guard;
- config inheritance;
- end-to-end training and resume (top-3 checkpoints, RNG state restored, epoch count).

---

## 5. Evaluation protocol (applies to every result below)

1. Train on train SKUs. Select the checkpoint by validation B³-F1.
2. Fit pair calibration and threshold(s) on validation SKUs only.
3. Apply the frozen calibration to test corpora. No test label is used for anything except computing the metric.
4. For choices between models, use validation scores. Test numbers in the audits are reported, but they were not used to tune anything.

---

## 6. Experiment list

| # | Experiment | Runs / outputs | Section |
|---|---|---|---|
| E0 | Audit of the original reported run | MLflow `ijepa_ebm_vits14`, `checkpoints/ijepa_ebm_vits14` | 7.1 |
| E1 | Memory and throughput benchmark | `scripts/benchmark_memory.py` | 7.2 |
| E2 | Gradient-conflict diagnostics | `results/gradient_diagnostics/` | 7.3 |
| E3 | Staged pilots (ablations 2–7) | MLflow `pilot_*`, `checkpoints/pilot_*` | 7.4 |
| E4 | Pilot clustering audit on test | `results/audit_pilots/audit.csv` | 7.5 |
| E5 | Clustering-stage audit of the reported checkpoint | `results/audit/audit.csv` | 7.6 |
| E6 | Full runs: I-JEPA on and off | MLflow `full_b4_v2`, `full_b4_nojepa` | 7.7 |
| E7 | Full-run clustering audit | `results/audit_full/audit.csv` | 7.8 |
| E8 | Final test evaluation incl. test_full | `results/evaluation_full_b4_v2/`, `results/evaluation_dinov2_vits14_frozen/` | 7.9 |

Mapping to the ablation list:

| Ablation | Setting | Where |
|---|---|---|
| 1 | Frozen DINOv2, cosine | `dinov2_vits14_frozen` |
| 2 | Frozen + SupCon | `pilot_s1_frozen`, cosine |
| 3 | Frozen + EBM, no SupCon | `pilot_s1_frozen`, pooled_candidates+energy |
| 4 | Frozen + SupCon + EBM | `pilot_s1_frozen`, cosine+energy |
| 5 | Selective fine-tuning (2 blocks) without preservation | `pilot_s2_unprotected_b2` |
| 6 | Same, with preservation | `pilot_s2_protected_b2` |
| 7 | Same as 6, plus I-JEPA | `pilot_s3_protected_jepa_b2` |
| 8 | PCGrad | not run: not justified by E2 |

On ablation 3: with a frozen encoder the two heads share no trainable parameters, so the EBM head trained alongside SupCon is identical to one trained alone. The separate `train_stage1_ebm_only.yaml` run therefore isn't needed.

---

## 7. Results

### 7.1 E0 — Audit of the original reported run (`ijepa_ebm_vits14`)
Design: 4 trainable blocks + I-JEPA + SupCon + EBM, no preservation, run length 195 min.

| Claim / question | What the evidence shows |
|---|---|
| Training length | MLflow has **11 validation epochs** (steps 999 … 10,999). Early stopping ended the run. Checkpoint files exist only up to epoch 4 |
| "Best" checkpoint | **Epoch 0** (after 1,000 steps). Validation B³ never improved afterwards: 0.8486 → 0.8364–0.8460 |
| Pre-training baseline | Not recorded. The pre-training validation was added in this work: `val_init/bcubed_f1` = **0.5477** |
| Threshold | 0.3, the lowest value on the grid. Widening the grid (E5) still picks 0.3 at 10 images per SKU |
| Overfitting | Validation pair AUC drifted 0.864 → 0.838 while training EBM loss approached 0 |
| Data counts | Reconciled exactly (§2). The 43,112-image full test split had never been evaluated |
| Calibration size | 3,318 validation images (10 per SKU) |

Validation curve of the original run:

| Step | 999 | 1999 | 2999 | 3999 | 4999 | 5999 | 6999 | 7999 | 8999 | 9999 | 10999 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| val B³-F1 | **0.8486** | 0.8440 | 0.8368 | 0.8429 | 0.8460 | 0.8409 | 0.8401 | 0.8364 | 0.8368 | 0.8444 | 0.8396 |
| val pair AUC | 0.8560 | 0.8640 | 0.8519 | 0.8537 | 0.8510 | 0.8452 | 0.8493 | 0.8409 | 0.8410 | 0.8441 | 0.8379 |
| val recall@1 | 0.9536 | 0.9496 | 0.9496 | 0.9517 | 0.9481 | 0.9493 | 0.9430 | 0.9436 | 0.9448 | 0.9490 | 0.9421 |

### 7.2 E1 — Memory and throughput (P16 × K4 = 64 images per step, fp16-mixed)
These numbers come from `scripts/benchmark_memory.py` using synthetic batches. "Compute img/s" excludes data loading. The console output was not saved to a file.

| Configuration | Peak allocated (MB) | Peak reserved (MB) | Compute img/s |
|---|---|---|---|
| Stage 1: frozen encoder, heads only | 264 | — | 542 |
| Stage 2: 2 blocks, no I-JEPA | 744 | — | 375 |
| Stage 3: 2 blocks + I-JEPA | 1,710 | — | 148 |
| Reported: 4 blocks + I-JEPA | 2,266 | 2,556 | 134 |
| Reported + gradient checkpointing | 1,353 | — | not recorded |
| `diagnose_gradients.py` on 4 blocks + I-JEPA (4 extra backward passes) | ≈3,900 | ≈4,500 | — |

From real training runs (MLflow `perf/*`, loader included, epoch average):

| Run | Peak reserved (MB) | Training img/s |
|---|---|---|
| `pilot_s1_frozen` | 616 | 261–283 |
| `pilot_s2_unprotected_b2` | 1,070 | 209–311 |
| `pilot_s2_protected_b2` | 1,110 | 128–225 |
| `pilot_s3_protected_jepa_b2` | 2,338 | 97–123 |
| `full_b4_v2` (4 blocks + I-JEPA) | 3,034 | 125–144 |
| `full_b4_nojepa` (4 blocks) | 1,554 | 178–261 |

All designs fit in 4 GB at batch 64. Gradient checkpointing gives about 40% headroom if needed.

### 7.3 E2 — Gradient-conflict diagnostics
Setup: 40 training batches, shared parameters = blocks 8–11 + final norm. Preservation was measured at λ=1 even where it isn't trained. Source: `results/gradient_diagnostics/*_summary.csv`.

**Mean cosine between per-loss gradients**

| Pair | Initial (pretrained) | Original run, epoch 0 | Original run, epoch 4 |
|---|---|---|---|
| SupCon ↔ EBM | **−0.050** (85% negative) | **+0.377** (0% negative) | **+0.457** (0% negative) |
| I-JEPA ↔ SupCon | −0.013 | −0.006 | −0.008 |
| I-JEPA ↔ EBM | +0.006 | +0.001 | −0.001 |
| Preservation ↔ SupCon | +0.003 | +0.033 | +0.019 |
| Preservation ↔ EBM | −0.001 | +0.007 | −0.008 |

**Mean gradient norm (shared parameters)**

| Loss | Initial | Epoch 0 | Epoch 4 |
|---|---|---|---|
| SupCon | 33.8 | 10.5 | 5.1 |
| EBM | 19.8 | 26.8 | 11.6 |
| I-JEPA | 0.73 | 0.49 | 0.45 |
| Preservation (λ=1) | 0 (no drift yet) | 5.9 | 3.7 |
| Drift: cosine(student CLS, reference CLS) | 1.000 | 0.624 | 0.383 |

The same pattern holds in every logged training run. `grad_diag_epoch/cos_discrimination_vs_invariance_mean` stays between +0.29 and +0.48 with 0% negative from epoch 1 onward in `full_b4_v2`, `full_b4_nojepa` and all pilots. I-JEPA vs either loss stays within ±0.02.

**Interpretation.**
- SupCon and EBM conflict only briefly at initialisation and then cooperate.
- The I-JEPA gradient is unrelated to the other two in direction and **about 10–55× smaller in magnitude**. It neither fights nor much steers the backbone.
- PCGrad would roughly double the backward cost to remove a conflict that doesn't exist, so stage 4 (ablation 8) was not run.

### 7.4 E3 — Staged pilots (validation)
Equal budget for every pilot:
- 4 epochs × 500 batches (2,000 steps, 128,000 images);
- warm-up 0.5 epoch, patience 10;
- runner `results/pilots/run_all.sh`.

Validation B³ is cosine+energy, best epoch. Drift is the cosine to the frozen-DINOv2 CLS on validation, last epoch.

| Pilot | Trainable blocks | I-JEPA | Preservation λ | Backbone LR | val B³-F1 (best) | val pair AUC (last epoch) | val recall@1 (last epoch) | val drift cos (last epoch) | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| `val_init` (untrained heads) | – | – | – | – | 0.548 | – | – | 1.0 | – |
| `pilot_s1_frozen` | 0 | – | – | – | 0.735 | 0.810 | 0.874 | 1.0 | 13.0 |
| `pilot_s2_unprotected_b2` | 2 | – | 0 | 1e-5 | **0.826** | 0.836 | 0.937 | 0.721 | 14.4 |
| `pilot_s2_protected_b2` | 2 | – | 1.0 | 1e-5 | 0.811 | 0.828 | 0.928 | 0.938 | 22.3 |
| `pilot_s3_protected_jepa_b2` | 2 | ✓ | 1.0 | 1e-5 | 0.813 | 0.831 | 0.925 | 0.937 | 27.9 |
| `pilot_s0_reported_b4` | 4 | ✓ | 0 | 2e-5 | **0.846** | 0.847 | 0.954 | 0.517 | 26.9 |

Per-epoch validation B³-F1 for each pilot:

| Pilot | Epoch 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| s1 frozen | 0.6945 | 0.7277 | 0.7319 | 0.7354 |
| s2 unprotected | 0.7832 | 0.8038 | 0.8178 | 0.8261 |
| s2 protected | 0.7855 | 0.7982 | 0.8034 | 0.8109 |
| s3 protected + I-JEPA | 0.7763 | 0.8062 | 0.8083 | 0.8132 |
| s0 reported b4 | 0.8353 | 0.8424 | 0.8457 | 0.8427 |

**Readings.**
- Training only the heads on a frozen encoder takes validation B³ from 0.548 to 0.735.
- Training 2 blocks adds +0.09; training 4 blocks adds another +0.02.
- Preservation at λ=1 holds the features close to DINOv2 (drift 0.94) but **costs** 0.015 B³.
- Adding I-JEPA to the protected 2-block model changes B³ by +0.002, which is noise.

### 7.5 E4 — Pilot clustering audit on test
Protocol: each (model, variant) pair is calibrated on validation (10 images per SKU, or 100 for `_cal100`), then applied frozen to the test corpora. Source: `results/audit_pilots/audit.csv`, 180 rows.

**B³-F1, cosine+energy (the proposed scorer)**

| Model | val B³ | test_20 | test_100 | test_250 | test_all |
|---|---|---|---|---|---|
| s1 frozen heads | 0.735 | 0.823 | 0.841 | 0.795 | 0.746 |
| s2 unprotected b2 | 0.826 | 0.846 | 0.901 | 0.873 | 0.832 |
| s2 protected b2 | 0.811 | 0.862 | 0.904 | 0.862 | 0.830 |
| s3 protected + I-JEPA b2 | 0.813 | 0.856 | 0.900 | 0.871 | 0.824 |
| s0 reported b4 (pilot budget) | 0.846 | 0.863 | 0.924 | 0.889 | **0.859** |
| original reported checkpoint | 0.849 | **0.898** | **0.931** | **0.900** | 0.845 |

**B³-F1 on test_all for every scoring variant.** The last column is the frozen DINOv2 model, which has no energy head.

| Variant | s1 | s2u | s2p | s3 | s0 b4 | reported | frozen DINOv2 |
|---|---|---|---|---|---|---|---|
| cosine (z_inv) | 0.718 | 0.815 | 0.802 | 0.802 | 0.844 | 0.820 | 0.617 |
| energy | 0.744 | 0.829 | 0.826 | 0.810 | 0.857 | 0.845 | – |
| cosine+energy | 0.746 | 0.832 | 0.830 | 0.824 | 0.859 | 0.845 | – |
| pooled_cosine | 0.615* | 0.808 | 0.766 | 0.766 | 0.862 | 0.860 | 0.615 |
| pooled_candidates+energy | 0.746 | 0.835 | 0.838 | 0.830 | **0.865** | 0.854 | – |
| cosine+energy_cal100 | 0.738 | 0.831 | 0.817 | 0.821 | 0.851 | 0.842 | – |
| cosine_cal100 | 0.717 | 0.816 | 0.802 | 0.804 | 0.843 | 0.821 | 0.617 |

\* In s1 the encoder is frozen, so `pooled_cosine` is plain DINOv2 and identical to the frozen model.

**Ablations 1–4 on test_100** (frozen encoder throughout):

| Ablation | Setting | test_100 | test_all |
|---|---|---|---|
| 1 | Plain DINOv2, cosine | 0.687 | 0.617 |
| 2 | + SupCon | 0.774 | 0.718 |
| 3 | + EBM only (DINOv2 candidates, energy score) | 0.863 | 0.746 |
| 4 | + SupCon + EBM | 0.841 | 0.746 |

**Readings.**
- The EBM energy score is the strongest single ingredient: ablation 3 ≥ ablation 2.
- `energy` ≈ `cosine+energy` in every model.
- Calibrating on 100 images per SKU raises cosine-only scores on the dense test_100 corpus (frozen DINOv2 0.687 → 0.742; reported checkpoint 0.858 → 0.901).
  - For cosine+energy the effect is mixed: +0.02–0.03 on test_100 for the pilots, but about 0 for the reported checkpoint (0.931 → 0.928) and the full runs (§7.8).
  - On test_all (≤20 images per SKU), denser calibration is neutral or slightly negative for every model.

### 7.6 E5 — Clustering-stage audit of the original reported checkpoint
Source: `results/audit/audit.csv`. Every variant is calibrated on validation.

| Variant | Threshold (linkage) | val B³ | test_100 B³ | test_100 P / R | test_all B³ | test_all false-split | test_all oracle recall |
|---|---|---|---|---|---|---|---|
| reported_cap10 (cos+E) | 0.30 | 0.849 | **0.931** | 0.990 / 0.879 | 0.846 | 0.486 | 0.970 |
| reported_cap10_cosine | 0.40 | 0.824 | 0.858 | 0.989 / 0.758 | 0.817 | 0.601 | 0.970 |
| widegrid_cap10 | 0.30 | 0.849 | 0.931 | 0.990 / 0.879 | 0.846 | 0.486 | 0.970 |
| widegrid_cap100 | 0.10 | 0.859 | 0.928 | 0.987 / 0.875 | 0.846 | 0.506 | 0.970 |
| widegrid_cap100_cosine | 0.10 | 0.841 | 0.901 | 0.983 / 0.831 | 0.820 | 0.528 | 0.970 |
| widegrid_cap100_energy | 0.15 | 0.856 | 0.920 | 0.991 / 0.858 | **0.852** | 0.508 | 0.970 |
| linkage_sep_cap100 | 0.30 (0.10) | 0.861 | 0.926 | 0.987 / 0.872 | 0.845 | 0.534 | 0.970 |
| single_cap100 (no linkage check) | 0.60 | 0.782 | 0.921 | 0.933 / 0.910 | 0.792 | 0.682 | 0.970 |
| k20_cap100 | 0.15 | 0.856 | 0.931 | 0.987 / 0.881 | 0.838 | 0.506 | 0.985 |

**Readings.**
- The grid-edge threshold of 0.3 is not an artefact: a wider grid picks the same value.
- The candidate graph is not the bottleneck. The oracle B³ recall (merging every same-SKU candidate edge) is 0.984 on test_100 and 0.970 on test_all, against 0.879 and 0.848 achieved.
- Changing the threshold policy, adding a separate linkage threshold or using k=20 moves B³ by at most ±0.01.
- Removing the average-linkage check (single linkage) increases recall but loses a lot of precision on test_all, dropping B³ to 0.792.
- The remaining errors come from the **pair score**, i.e. from the representation, not from the graph procedure.

### 7.7 E6 — Full-length runs (I-JEPA on vs off)
Both runs use the reported design: 4 blocks, no preservation (drift still logged). Settings: 10 epochs × 1,000 batches, early-stopping patience 4, diagnostics every 100 steps. The only difference is I-JEPA (`model.ijepa.enabled`, `loss.ijepa.weight`).

| | `full_b4_v2` (I-JEPA) | `full_b4_nojepa` |
|---|---|---|
| Epochs completed | 10 (no early stop) | 10 (no early stop) |
| Best val B³-F1 (epoch) | **0.8548** (8) | 0.8527 (5) |
| Top-3 checkpoints | epochs 5, 8, 9 | epochs 5, 6, 9 |
| Peak reserved VRAM | 3,034 MB | 1,554 MB |
| Training img/s | 125–144 | 178–261 |
| Train time per epoch | 444–510 s | 246–359 s |
| Wall time (incl. validation) | 84.4 min | 60.8 min |
| `val_init/bcubed_f1` | 0.5477 | 0.5477 |

**Per-epoch validation curves**

| Epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| **I-JEPA**: val B³-F1 | 0.8408 | 0.8476 | 0.8441 | 0.8505 | 0.8479 | 0.8532 | 0.8500 | 0.8479 | **0.8548** | 0.8530 |
| val pair AUC | 0.8569 | 0.8639 | 0.8653 | **0.8656** | 0.8573 | 0.8530 | 0.8541 | 0.8423 | 0.8455 | 0.8431 |
| val pair AUC, cosine only | 0.8253 | 0.8170 | 0.8292 | 0.8234 | 0.8252 | 0.8193 | 0.8214 | 0.8124 | 0.8129 | 0.8132 |
| val recall@1 (z_inv) | 0.9484 | 0.9521 | 0.9530 | 0.9481 | 0.9502 | 0.9478 | 0.9496 | 0.9511 | 0.9499 | 0.9499 |
| val recall@1 (pooled) | 0.9647 | 0.9701 | 0.9714 | 0.9674 | 0.9689 | 0.9701 | 0.9680 | 0.9686 | 0.9686 | 0.9689 |
| val drift cos | 0.668 | 0.558 | 0.496 | 0.425 | 0.430 | 0.421 | 0.407 | 0.405 | 0.402 | 0.404 |
| SupCon↔EBM grad cos | 0.298 | 0.433 | 0.460 | 0.477 | 0.431 | 0.443 | 0.337 | 0.345 | 0.430 | 0.357 |
| threshold | 0.4 | 0.4 | 0.5 | 0.4 | 0.5 | 0.5 | 0.5 | 0.5 | 0.4 | 0.5 |
| **No I-JEPA**: val B³-F1 | 0.8323 | 0.8417 | 0.8466 | 0.8485 | 0.8511 | **0.8527** | 0.8522 | 0.8455 | 0.8511 | 0.8513 |
| val pair AUC | 0.8551 | 0.8543 | **0.8563** | 0.8542 | 0.8477 | 0.8561 | 0.8540 | 0.8420 | 0.8454 | 0.8451 |
| val recall@1 (z_inv) | 0.9542 | 0.9460 | 0.9448 | 0.9454 | 0.9442 | 0.9499 | 0.9499 | 0.9524 | 0.9517 | 0.9533 |
| val drift cos | 0.661 | 0.541 | 0.476 | 0.446 | 0.416 | 0.407 | 0.398 | 0.398 | 0.392 | 0.394 |
| SupCon↔EBM grad cos | 0.293 | 0.404 | 0.444 | 0.412 | 0.431 | 0.441 | 0.338 | 0.412 | 0.442 | 0.397 |
| threshold | 0.3 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 0.5 |

I-JEPA ↔ SupCon and I-JEPA ↔ EBM gradient cosines stayed within −0.011 … +0.017 in every epoch.

**Readings.**
- Validation B³ plateaus at 0.85 ± 0.004 from about epoch 3. Epoch-to-epoch noise (±0.004) is larger than the I-JEPA gap (+0.002).
- Pair AUC peaks at epochs 2–3 and then declines. The EBM head is overfitting the training identities, the same pattern seen in the original run.
- Features keep drifting from DINOv2 (cosine 0.42 → 0.37–0.40) after validation has stopped improving.
- Compared with the original run, the new full run reaches a higher validation B³: 0.855 vs 0.849.

### 7.8 E7 — Full-run clustering audit (test, calibrated on validation)
Source: `results/audit_full/audit.csv`, 56 rows.

**B³-F1 by variant.** Each cell is I-JEPA / no I-JEPA.

| Variant | val B³ | test_20 | test_100 | test_250 | test_all |
|---|---|---|---|---|---|
| cosine+energy | 0.855 / 0.853 | 0.860 / **0.873** | **0.939** / 0.928 | **0.903** / 0.891 | **0.880** / 0.861 |
| cosine | 0.826 / 0.831 | 0.843 / 0.856 | 0.913 / 0.901 | 0.867 / 0.857 | 0.851 / 0.834 |
| energy | 0.855 / 0.854 | 0.853 / 0.861 | 0.935 / 0.923 | 0.899 / 0.883 | 0.875 / 0.852 |
| pooled_cosine | 0.862 / 0.863 | 0.837 / 0.846 | 0.901 / 0.899 | 0.874 / 0.877 | 0.873 / 0.863 |
| pooled_candidates+energy | 0.864 / 0.852 | 0.863 / 0.873 | **0.941** / 0.929 | **0.910** / 0.898 | **0.885** / 0.865 |
| cosine+energy_cal100 | 0.871 / 0.862 | 0.861 / 0.877 | 0.940 / 0.934 | 0.900 / 0.897 | 0.880 / 0.861 |
| cosine_cal100 | 0.841 / 0.843 | 0.855 / 0.864 | 0.927 / 0.913 | 0.884 / 0.874 | 0.852 / 0.833 |

**Error profile on test_all, cosine+energy**

| | I-JEPA | No I-JEPA |
|---|---|---|
| B³ precision / recall | 0.903 / 0.859 | 0.877 / 0.845 |
| False-merge rate | 0.166 | 0.179 |
| False-split rate | 0.464 | 0.489 |
| Fragments per SKU | 1.82 | 1.88 |
| NMI / ARI | 0.965 / 0.833 | 0.959 / 0.800 |

**Readings.**
- On test_100, test_250 and test_all, I-JEPA is ahead in every variant except pooled_cosine on test_250 (−0.003). The gap is typically 0.01–0.02.
- On test_20, which has only 20 SKUs and so gives a noisy estimate, no-JEPA is ahead in every variant.
- On validation the gap is ≤0.012 and goes either way.
- With one seed, this is suggestive but not conclusive (§9).

### 7.9 E8 — Final test evaluation
Run once with `scripts/evaluate.py`, with the model chosen beforehand on validation. Calibration: validation, 10 images per SKU, threshold grid 0.3–0.9.

**`full_b4_v2`**

| Corpus | Method | Images | B³-F1 | B³ P | B³ R | NMI | ARI | False-merge | False-split | Frag/SKU | Pred / true clusters |
|---|---|---|---|---|---|---|---|---|---|---|---|
| test_100 | graph (cos+E) | 15,099 | **0.939** | 0.995 | 0.888 | 0.963 | 0.956 | 0.059 | 0.630 | 3.80 | 366 / 100 |
| test_100 | graph_cosine | 15,099 | 0.913 | 0.995 | 0.843 | 0.945 | 0.939 | 0.054 | 0.680 | 5.64 | 548 / 100 |
| test_100 | graph_energy | 15,099 | 0.935 | 0.994 | 0.882 | 0.961 | 0.952 | 0.090 | 0.650 | 3.87 | 366 / 100 |
| test_100 | hdbscan | 15,099 | 0.672 | 0.973 | 0.513 | 0.731 | 0.533 | 0.007 | 0.620 | 45.99 | 4,588 / 100 |
| test_100 | kmeans_oracle † | 15,099 | 0.727 | 0.955 | 0.587 | 0.897 | 0.542 | 0.620 | 0.480 | 1.98 | 100 / 100 |
| test_250 | graph (cos+E) | 31,194 | **0.903** | 0.964 | 0.849 | 0.953 | 0.883 | 0.167 | 0.632 | 3.88 | 865 / 250 |
| test_250 | graph_cosine | 31,194 | 0.867 | 0.964 | 0.787 | 0.933 | 0.843 | 0.117 | 0.684 | 5.62 | 1,305 / 250 |
| test_250 | graph_energy | 31,194 | 0.899 | 0.971 | 0.837 | 0.952 | 0.882 | 0.157 | 0.656 | 4.05 | 913 / 250 |
| test_all | graph (cos+E) | 5,858 | **0.880** | 0.903 | 0.859 | 0.965 | 0.833 | 0.166 | 0.464 | 1.82 | 571 / 358 |
| test_all | graph_cosine | 5,858 | 0.851 | 0.895 | 0.812 | 0.955 | 0.796 | 0.153 | 0.562 | 2.17 | 687 / 358 |
| test_all | graph_energy | 5,858 | 0.875 | 0.913 | 0.840 | 0.964 | 0.835 | 0.162 | 0.489 | 1.89 | 595 / 358 |
| test_all | hdbscan | 5,858 | 0.768 | 0.950 | 0.644 | 0.930 | 0.720 | 0.064 | 0.634 | 3.79 | 1,307 / 358 |
| test_all | kmeans_oracle † | 5,858 | 0.843 | 0.835 | 0.852 | 0.953 | 0.812 | 0.439 | 0.441 | 1.71 | 358 / 358 |
| **test_full** | graph (cos+E) | 43,112 | **0.873** | 0.916 | 0.833 | 0.945 | 0.829 | 0.228 | 0.637 | 4.05 | 1,243 / 358 |
| **test_full** | graph_cosine | 43,112 | 0.838 | 0.915 | 0.773 | 0.927 | 0.796 | 0.183 | 0.698 | 5.69 | 1,815 / 358 |
| **test_full** | graph_energy | 43,112 | **0.875** | 0.939 | 0.819 | 0.946 | 0.843 | 0.237 | 0.679 | 4.23 | 1,289 / 358 |

† Uses the true number of test products. Diagnostic only, not a valid open-world method.

**Frozen DINOv2 ViT-S/14** (no energy head, so cosine graph only)

| Corpus | Method | B³-F1 | B³ P | B³ R | NMI | ARI | False-split | Frag/SKU | Pred clusters |
|---|---|---|---|---|---|---|---|---|---|
| test_100 | graph_cosine | 0.687 | 0.951 | 0.538 | 0.826 | 0.611 | 0.880 | 13.25 | 1,191 |
| test_250 | graph_cosine | 0.619 | 0.859 | 0.484 | 0.821 | 0.497 | 0.896 | 12.91 | 2,630 |
| test_all | graph_cosine | 0.617 | 0.707 | 0.548 | 0.874 | 0.456 | 0.872 | 4.22 | 1,102 |
| test_full | graph_cosine | 0.590 | 0.767 | 0.479 | 0.814 | 0.430 | 0.916 | 12.89 | 3,576 |
| test_100 / test_all | hdbscan | 0.066 / 0.375 | | | | | | | |
| test_100 / test_all | kmeans_oracle † | 0.543 / 0.554 | | | | | | | |

**Comparison with the original reported checkpoint** (same protocol, `results/evaluation_ijepa_ebm_vits14`):

| Corpus | Original checkpoint (graph) | `full_b4_v2` (graph) | Δ |
|---|---|---|---|
| test_100 | 0.931 | 0.939 | +0.008 |
| test_250 | 0.900 | 0.903 | +0.003 |
| test_all | 0.845 | 0.880 | +0.036 |

---

## 8. Answers to the research questions

| Question | Answer | Evidence |
|---|---|---|
| Does fine-tuning beat frozen DINOv2? | **Yes, by a wide margin**: B³ 0.590 → 0.873 on test_full | §7.9 |
| Does adaptation depth matter? | Yes. 0 → 2 → 4 trainable blocks: validation B³ 0.735 → 0.826 → 0.846 at equal budget | §7.4 |
| Does SupCon + EBM beat either alone? | The EBM score is the key part. Energy-only ≈ cosine+energy; cosine-only is 0.03–0.04 lower. SupCon still helps the backbone and the candidate graph | §7.5, §7.8 |
| Does I-JEPA help? | **Not shown.** Validation difference is noise; test is +0.01–0.02 with one seed. Its gradient is about 10–55× smaller than the others'. Costs 2× VRAM and 1.4× time | §7.3, §7.7, §7.8 |
| Does preservation against frozen DINOv2 help? | **No, at λ=1**: drift 0.72 → 0.94 but validation B³ −0.015. Weaker λ (0.1–0.3) not yet tested | §7.4 |
| Is there harmful gradient conflict? Is PCGrad needed? | **No.** SupCon↔EBM conflict only at initialisation; I-JEPA is unrelated in direction (cosine about 0) | §7.3 |
| Is the clustering stage the bottleneck? | **No.** Candidate oracle recall is 0.97–0.98; graph and threshold variants move B³ by ≤0.01 | §7.6 |
| What is the main error mode? | **Over-segmentation**: 64% of SKUs split, about 4 fragments per SKU on test_full, precision 0.92 | §7.9 |
| Does training longer help? | No. Plateau from about 3k steps; pair AUC declines afterwards (EBM overfits) | §7.1, §7.7 |
| Does it fit in 4 GB? | Yes. Peak reserved 3.0 GB for the full design; 1.55 GB without I-JEPA | §7.2 |

---

## 9. Limitations

- **Single seed for every training run.** Differences under about 0.01 B³ (I-JEPA on/off, protected vs unprotected) are not distinguishable from seed variance. The epoch-to-epoch spread alone is ±0.004 on validation.
- **Short pilots.** Pilots used 2,000 steps. Rankings at that budget matched the full runs where both exist (4 blocks > 2 blocks), but this was not verified for every pilot.
- **Preservation was tested at one weight** (λ=1, 2 blocks). Weaker weights and preservation on the 4-block design are untested.
- **Benchmark console output was not saved.** §7.2 benchmark numbers were recorded from the console during the session.
- **Test corpora overlap.** test_20 ⊂ test_100 ⊂ test_250 ⊂ test_full, and test_all is drawn from the same 358 SKUs, so they are not independent samples.
- **Only ViT-S/14 at 196 px was studied.** Larger backbones and resolutions were not tested because of the 4 GB budget.

---

## 10. Recommended next steps

1. **Seed replicates of the I-JEPA question** (about 3.5 h per seed pair). Run `seed=1` and `seed=2` for `full_b4_v2` and `full_b4_nojepa`, add them to `results/audit_full`, and report mean ± range. Keep I-JEPA only if the test gap holds in the same direction for every seed. Otherwise the no-I-JEPA model is the better trade-off on 4 GB.
2. **Regularise the energy head**, which overfits after about 3k steps. Options:
   - dropout or weight decay on `discrimination_head`;
   - lower EBM weight;
   - checkpoint selection by validation pair AUC.

   A cheap 4-epoch pilot is enough to test these.
3. **Reduce over-segmentation directly.** Candidate oracle recall (0.97–0.98) is far above what is achieved (0.83–0.88). Options:
   - a second, cluster-level merge pass (centroid similarity, calibrated on validation);
   - test-time multi-crop embedding averaging.
4. **Optional ablation 8b:** preservation λ ∈ {0.1, 0.3} on the 4-block design.

---

## 11. Reproducing

```powershell
# environment
.venv\Scripts\activate
python -m unittest discover -s tests -t .                         # 37 tests

# data splits (already built: data/splits/rp2k/manifest.csv)
# memory benchmark / gradient diagnostics
python scripts/benchmark_memory.py bench.steps=20
python scripts/diagnose_gradients.py diagnose.checkpoint=checkpoints/full_b4_v2/last.ckpt diagnose.tag=full_b4_v2_last

# staged pilots + pilot audit (resumable)
bash results/pilots/run_all.sh

# full runs
python scripts/train.py experiment.name=full_b4_v2 trainer.max_epochs=10 early_stopping.patience=4 gradient_diagnostics.every_n_steps=100
python scripts/train.py experiment.name=full_b4_nojepa trainer.max_epochs=10 early_stopping.patience=4 gradient_diagnostics.every_n_steps=100 model.ijepa.enabled=false loss.ijepa.weight=0

# clustering audits (validation-calibrated, resumable)
python scripts/audit_clustering.py                                 # E5: reported checkpoint
python scripts/audit_clustering.py configs/audit_pilots.yaml       # E4: pilots
python scripts/audit_clustering.py configs/audit_pilots.yaml output_dir=results/audit_full "models=[{name: full_b4_v2, checkpoint: best}, {name: full_b4_nojepa, checkpoint: best}]"

# final evaluation (once, model chosen on validation)
python scripts/evaluate.py "models=[{name: full_b4_v2, checkpoint: best}, {name: dinov2_vits14_frozen, checkpoint: null, backbone: {name: vit_small_patch14_dinov2.lvd142m, checkpoint: ~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth, pretrained: true, pooling: cls}, data: {image_size: 196, resize: pad}}]" "corpora=[{name: test_100, split: test, max_skus: 100, max_images_per_sku: null}, {name: test_250, split: test, max_skus: 250, max_images_per_sku: null}, {name: test_all, split: test, max_skus: null, max_images_per_sku: 20}, {name: test_full, split: test, max_skus: null, max_images_per_sku: null}]"
```

Staged configs: `configs/train_stage1_frozen.yaml`, `train_stage1_ebm_only.yaml`, `train_stage2_protected.yaml`, `train_stage2_unprotected.yaml`, `train_stage3_jepa.yaml`, `train_stage4_pcgrad.yaml`. Each inherits from `configs/train.yaml` through `base:`, and command-line overrides take precedence over the file chain.

MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db`, experiment `rp2k-product-clustering`.
