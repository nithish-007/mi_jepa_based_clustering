# MI-JEPA + SupCon + EBM for Open-World Retail Product Clustering — Architecture, Experiments and Results

This document records the model architecture, the evaluation protocol, and every experiment run so far. It covers:
- the audit of the original run, memory benchmarks and gradient-conflict diagnostics;
- staged pilots and clustering-stage audits;
- full-length training runs with 3 seeds;
- energy-head regularisation pilots;
- the cluster-level merge pass;
- the final test evaluation.

The results come from `mlflow.db`, `results/**/audit.csv`, `results/evaluation_*/metrics.csv`, `results/final/`, `results/final_rounds/`, `results/final_tta/` and `results/gradient_diagnostics/*.csv`. A number that was not measured is marked as such. Nothing here is estimated.

---

## 1. Summary

**Task.** Group product images into one cluster per product (SKU) without knowing how many products there are. The test products never appear in training (open-world). The dataset is RP2K, split by SKU: 1,671 training, 358 validation and 358 test products.

**Main result.** Every number below is calibrated on the validation split only and applied unchanged to test. The trained-model rows are the mean over 3 training seeds, with [min–max] across seeds (§7.12, §7.15, §7.17). E19 (§7.20) kept the 100/SKU calibration and left the purity split out, so the TTA row is the final pipeline. Its single-model final evaluation is in §7.20.

| Pipeline | test_100 B³-F1 | test_250 | test_all (≤20 img/SKU) | **test_full (43,112 images)** |
|---|---|---|---|---|
| Frozen DINOv2 ViT-S/14, cosine graph, same 100/SKU calibration as the final pipeline | 0.742 | 0.670 | 0.617 | 0.620 |
| 4 blocks + SupCon + EBM + I-JEPA, original graph clustering | 0.923 | 0.887 | 0.867 | 0.858 [0.842–0.873] |
| 4 blocks + SupCon + EBM, no I-JEPA, original graph clustering | 0.909 | 0.876 | 0.858 | 0.849 [0.847–0.854] |
| 4 blocks + SupCon + EBM, no I-JEPA, + 100/SKU calibration + merge pass (1 round, §7.12) | 0.945 | 0.913 | 0.872 | 0.881 [0.868–0.903] |
| **Same, with up to 5 merge rounds chosen on validation (final, §7.15)** | **0.952** | **0.920** | **0.874** | **0.887 [0.874–0.911]** |
| Final pipeline with I-JEPA | 0.953 | 0.919 | 0.881 | 0.890 [0.882–0.900] |
| **+ test-time multi-crop averaging (TTA, §7.17): final pipeline, confirmed by E19 (§7.20)** | **0.949** | **0.921** | **0.885** | **0.895 [0.880–0.912]** |

**Conclusions.** Full evidence is in §7 and §8.
1. **Fine-tuning helps a lot.** On the full test set (43,112 images, 358 unseen products), B³-F1 rises from 0.620 (frozen DINOv2, same calibration, no TTA) to 0.887 with the same clustering pipeline, and to 0.895 with TTA (3-seed means).
   - The single model chosen on validation (`full_b4_nojepa_s1`) scores 0.912 with the final pipeline (§7.20), and 0.911 without TTA (§7.15).
   - The original reported checkpoint scored 0.845 on test_all, against 0.874 now (3-seed mean).
2. **The clustering stage had the second-largest lever.** Two changes, both selected on validation only:
   - calibrating on 100 instead of 10 images per validation product;
   - a learned cluster-level merge pass, which since §7.15 is repeated for up to 5 rounds on the merged clusters.

   The first two together raise test_full B³ by **+0.025 to +0.032** on average, in both designs and all 3 seeds. Merge rounds add another **+0.006 to +0.008** on average (in all 9 trained models on test_full). Over-segmentation drops sharply: split products fall from 66–68% to 54–55%, fragments per product from 4.5–4.6 to 2.8–2.9, and predicted clusters from about 1,390–1,445 to about 780–800. Precision costs only −0.016. With rounds, fragments fall further to 2.6 and predicted clusters to 679 (§7.15).
3. **I-JEPA is not worth its cost.**
   - Across 3 seeds it gives +0.002 to +0.005 on validation, and +0.001 to +0.003 on test_full under the final pipeline (1 round / rounds). The per-seed sign varies.
   - It needs 2× the VRAM (3.0 vs 1.55 GB) and 1.4× the training time.
   - Its backbone gradient is 10–55× smaller than SupCon's and EBM's and unrelated to them in direction (cosine about 0).
   - **The final design drops I-JEPA.**
4. **The energy (EBM) pair score does most of the pair-scoring work.** Energy alone matches cosine+energy, and cosine alone is clearly worse.
5. **Strong feature preservation against frozen DINOv2 hurts; a light one is neutral to slightly positive.** At λ=1 it lowers validation B³ (0.811 vs 0.826 in the 2-block pilots). On the 4-block design (§7.19), λ=0.3 is slightly worse. λ=0.1 is +0.004 on validation but ahead on test_full in only 1 of 3 seeds, so it is not adopted.
6. **There is no harmful gradient conflict, so PCGrad isn't justified.**
   - The SupCon and EBM gradients point in opposite directions only at initialisation (cosine −0.05).
   - From the first epoch onward they point the same way (+0.29 to +0.48, 0% of measurements negative).
7. **Training saturates early, and the energy head overfits.**
   - Validation B³ reaches its plateau (0.85 ± 0.004) after about 3,000 steps, while validation pair AUC declines.
   - Dropout 0.1 on the energy head looked promising in a single-seed pilot (§7.11), but **did not replicate at full length over 3 seeds** (§7.14):
     - Best validation B³ during training is lower in every seed (mean 0.8450 vs 0.8517).
     - The late decline in pair AUC is still present.
     - Under the final pipeline: validation 0.871 vs 0.874, test_full 0.880 vs 0.881, ahead in only 1 of 3 seeds.
   - **The final design has no energy-head dropout.**
   - Selecting checkpoints by pair AUC instead of B³ is worse: validation −0.002 and test_full −0.005, behind in 3 of 3 seeds (§7.18).
8. **Test-time multi-crop averaging helps cheaply** (§7.17). No retraining is needed, at 6× the embedding time. Validation +0.006 and test_full +0.007 (3-seed means), mostly through precision: the false-merge rate falls from 0.31 to 0.27. **Adopted.**
9. **A purity split helps in-sample on validation, but not under cross-validation** (§7.16, §7.20).
   - It passed its in-sample validation rule (+0.009 to +0.019), but on test it halves one 1,000-image product (test_100 −0.011).
   - Under product-level cross-validation inside validation it is ahead in only 1 of 3 seeds. **Not adopted.**
10. **Calibrating on all validation images doesn't beat 100 per product** (§7.20).
    - Under product-level cross-validation it is ahead in only 2 of 3 seeds (+0.002 on average).
    - It lowers the threshold and trades precision for recall: test_full 0.895 vs 0.895, better on dense corpora, worse on test_all.
    - **The 100/SKU calibration stays.** A post-hoc candidate (all images + split) is left for a pre-declared test on new seeds (§10).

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
5. **Cluster-level merge pass** (new; `merge_pass: true`, evaluate method `graph_merge`). It targets fragments of one product that are linked by a few strong edges but fail the image-level average-linkage check.
   - Every pair of first-pass clusters joined by at least one candidate edge is described by 5 label-free features:

     | Feature | Meaning |
     |---|---|
     | `max_edge_logit` | max logit P(same) over the cross edges |
     | `mean_edge_logit` | mean logit P(same) over the cross edges |
     | `log_edge_density` | log(1 + cross edges / size of the smaller cluster) |
     | `centroid_cosine` | cosine of the two cluster centroids |
     | `avg_link_logit` | logit of the mean P(same) over 32 sampled cross pairs |

   - On **validation**, a cluster pair is labelled "same product" when the two clusters' majority SKUs agree. A class-balanced logistic regression is fitted on these pairs.
   - The merge threshold is chosen by validation B³-F1 from {0.5, 0.6, 0.7, 0.8, 0.9, 0.95}. "No merge" is also a candidate and wins ties, so the pass switches itself off when it doesn't help on validation.
   - At test time, cluster pairs are merged with union-find in descending probability. Here too, an average-linkage check over fragment pairs stops one strong pair from chaining two products.
   - **Merge rounds** (`merge_max_rounds`, new in E14; final pipeline: up to 5). After a round, the features are recomputed on the merged clusters and the same merge model is applied again, until nothing merges or the limit is reached. Merging grows clusters, so a fragment whose edges to its product's main cluster were too few or too weak can pass in a later round. The number of rounds is chosen on validation jointly with the merge threshold; fewer rounds win ties, and one round is always a candidate.
   - Code: `cluster_pair_features` and `merge_clusters` in `src/inference/clustering.py`; `_fit_merge` and `apply_merge` in `src/inference/scoring.py`.
   - **Purity split** (`split_pass`, method `graph_merge_split`, E15; not in the final pipeline). Each cluster of at least 4 images is cut by 2-means, and the cut is kept when the merge model gives the two halves P(same) below a split threshold chosen on validation ("no split" wins ties).
   - **Test-time multi-crop averaging** (`embedding.tta`, E16; in the final pipeline). The full view plus 5 crops of 85% of the side are embedded, and `z_inv` / `z_dis` are averaged and re-normalised, for validation and test alike.
6. **Baselines.**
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
- Cluster-level merge pass, plus the `graph_merge` method in `evaluate.py`; repeated merge rounds (`merge_max_rounds`) chosen on validation.
- `configs/evaluate.yaml` defaults to the final pipeline: calibration on 100 validation images per SKU, a threshold grid starting at 0.05, `graph_merge` with up to 5 merge rounds, and TTA embeddings.
- Purity split (`split_pass`, `graph_merge_split`) and test-time multi-crop embedding averaging (`embedding.tta`; audit embedding caches include it in their key only when set).
- Audit option `val_cv_folds`: product-level k-fold cross-validation inside validation, so calibrations fitted at different image caps can be compared on identical held-out validation corpora.

**Scripts**
- `scripts/diagnose_gradients.py`.
- `scripts/benchmark_memory.py`.
- `scripts/audit_clustering.py`, built on `src/evaluation/clustering_audit.py`: calibrates each variant on validation and applies it frozen to the test corpora. It caches embeddings and resumes.
- `scripts/summarize_seeds.py`: mean/min/max over seeds per design, variant and corpus, plus per-seed differences between designs.

### Tests
**43 tests pass.** They cover:
- the reference: outside the module tree, exact suffix, unchanged while training, prefix-mismatch detection, cache fingerprint and resume;
- gradient routing per loss, I-JEPA stop-gradient, diagnostics leaving gradients unchanged, per-loss gradients summing to the total;
- PCGrad;
- SupCon checked against a brute-force reference implementation;
- open-world metrics, graph clustering never seeing labels or K, the calibration-split guard;
- the merge pass: it rejoins fragments, an average-linkage veto blocks chaining, it switches itself off when the first pass is already right, and it is deterministic and label-free at test time;
- merge rounds: the multi-round sweep is never worse on validation than one round, the frozen calibration reproduces the validation result, and extra rounds change nothing at a fixed point;
- purity split: proposals cut a mixed cluster (larger half keeps the id) and can be undone; the split threshold is calibrated on validation ("no split" is a candidate) and reproduced frozen; TTA views are deterministic and leave the batch untouched when off;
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
| E8 | First test evaluation incl. test_full (single seed) | `results/evaluation_full_b4_v2/`, `results/evaluation_dinov2_vits14_frozen/` | 7.9 |
| E9 | Seed replicates (seeds 1, 2) of I-JEPA on/off | MLflow `full_b4_*_s1`, `full_b4_*_s2`; `results/audit_full/audit.csv` | 7.10 |
| E10 | Energy-head regularisation pilots | MLflow `pilot_b4_nojepa_base`, `pilot_b4_ebm_drop0.1`, `pilot_b4_ebm_w0.5` | 7.11 |
| E11 | Cluster-level merge pass and denser calibration, 6 models × 4 corpora | `results/audit_final/` (`audit.csv`, `seed_summary.csv`, `seed_pairs.csv`) | 7.12 |
| E12 | Final evaluation of the chosen pipeline | `results/final/` | 7.13 |
| E13 | Energy-head dropout 0.1 at full length (3 seeds) | MLflow `full_b4_nojepa_drop0.1{,_s1,_s2}`; rows in `results/audit_final/audit.csv` (`configs/audit_dropout.yaml`); `results/dropout/` | 7.14 |
| E14 | Fragment reachability diagnostics; repeated merge rounds (9 models) and final evaluation with rounds | `configs/audit_rounds.yaml` → `results/audit_final/audit.csv`; `results/final_rounds/`; `results/rounds/` | 7.15 |
| E15 | Purity split after the merge pipeline (9 models) + diagnosis | `configs/audit_split.yaml` → `results/audit_final/audit.csv` | 7.16 |
| E16 | Test-time multi-crop embedding averaging (3 seeds) | `configs/audit_tta.yaml` → `results/audit_tta/` | 7.17 |
| E17 | Checkpoint selection by validation pair AUC (3 seeds) | MLflow `full_b4_nojepa_auc{,_s1,_s2}`; `configs/audit_auc.yaml` | 7.18 |
| E18 | Preservation λ ∈ {0.1, 0.3}, 4 blocks (3 seeds each) | MLflow `full_b4_nojepa_pres0.{1,3}{,_s1,_s2}`; `configs/audit_preservation.yaml` | 7.19 |
| E19 | Calibration on all validation images vs 100/SKU, with and without the split, decided by product-level CV; final evaluation of the selected pipeline | `configs/audit_calall.yaml` → `results/audit_tta/audit.csv`; `results/final_tta/` | 7.20 |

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
| 8b | Preservation λ ∈ {0.1, 0.3} on the 4-block design | `full_b4_nojepa_pres0.1`, `full_b4_nojepa_pres0.3` (§7.19) |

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

### 7.9 E8 — First test evaluation (seed 0, original clustering)
Run once with `scripts/evaluate.py`, with the model chosen beforehand on validation. Calibration: validation, 10 images per SKU, threshold grid 0.3–0.9. The seed-averaged results and the final pipeline are in §7.12–7.13.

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

### 7.10 E9 — Seed replicates: I-JEPA on vs off (3 seeds each)
Same commands as §7.7 with `seed=1` and `seed=2`. Early stopping (patience 4) ended two runs early: `full_b4_v2_s2` after epoch 8 and `full_b4_nojepa_s2` after epoch 4.

| Run | Seed | Epochs | Best epoch | Best val B³-F1 | Peak reserved VRAM | Wall time |
|---|---|---|---|---|---|---|
| `full_b4_v2` (I-JEPA) | 0 | 10 | 8 | 0.8548 | 3,034 MB | 84.4 min |
| `full_b4_v2_s1` | 1 | 10 | 6 | 0.8552 | 3,054 MB | 134.9 min * |
| `full_b4_v2_s2` | 2 | 9 | 4 | 0.8553 | 3,042 MB | 78.8 min |
| `full_b4_nojepa` | 0 | 10 | 5 | 0.8527 | 1,554 MB | 60.8 min |
| `full_b4_nojepa_s1` | 1 | 10 | 7 | 0.8540 | 1,556 MB | 84.0 min * |
| `full_b4_nojepa_s2` | 2 | 5 | 0 | 0.8483 | 1,554 MB | 25.5 min |
| **Mean** | | | | **I-JEPA 0.8551 / no I-JEPA 0.8517** | | |

\* These wall times include other load on the machine, so compare by per-epoch training time instead (§7.7).

**Test audit across seeds** (`results/audit_full/audit.csv`, cosine+energy, 10 images per SKU calibration). Cells are the mean [min–max] over 3 seeds.

| Corpus | I-JEPA | No I-JEPA | Per-seed Δ (no I-JEPA − I-JEPA), seeds 0 / 1 / 2 |
|---|---|---|---|
| val (calibration) | 0.852 | 0.850 | −0.002 / −0.003 / −0.001 |
| test_100 | 0.923 [0.915–0.939] | 0.909 [0.898–0.928] | −0.011 / −0.017 / −0.016 |
| test_250 | 0.887 [0.875–0.903] | 0.876 [0.867–0.891] | −0.011 / −0.006 / −0.017 |
| test_all | 0.867 [0.859–0.880] | 0.858 [0.852–0.861] | −0.020 / +0.001 / −0.006 |

**Readings.**
- I-JEPA is slightly ahead on average: about +0.003 validation B³ at the best checkpoint, and +0.01 on test.
- The seed-to-seed spread is as large as the gap: seed 0 of the I-JEPA design was its best seed on test.
- The decision rule set before these runs was "keep I-JEPA only if it is ahead on test_all (cosine+energy) in all 3 seeds". It is ahead in 2 of 3, so the rule says drop it. Under the final pipeline the gap shrinks further (§7.12).

### 7.11 E10 — Energy-head regularisation pilots
Setup: the no-I-JEPA design at the pilot budget (4 epochs × 500 batches, warm-up 0.5 epoch). One change per run against a matching baseline. Each run took 18.5–18.9 min. Training EBM loss is the last epoch.

| Pilot | Change | val B³-F1 per epoch (0 / 1 / 2 / 3) | Best | val pair AUC per epoch | Peak AUC → last | Training EBM loss |
|---|---|---|---|---|---|---|
| `pilot_b4_nojepa_base` | none | 0.8288 / **0.8504** / 0.8435 / 0.8404 | 0.8504 | 0.8429 / 0.8548 / 0.8470 / 0.8446 | −0.0102 | 0.120 |
| `pilot_b4_ebm_drop0.1` | `discrimination_head.dropout=0.1` | 0.8237 / 0.8456 / **0.8540** / 0.8526 | **0.8540** | 0.8344 / 0.8428 / 0.8469 / 0.8460 | **−0.0009** | 0.159 |
| `pilot_b4_ebm_w0.5` | `loss.discrimination.weight=0.5` | 0.8208 / **0.8519** / 0.8510 / 0.8503 | 0.8519 | 0.8450 / 0.8545 / 0.8517 / 0.8482 | −0.0063 | 0.106 |

**Readings.**
- Dropout 0.1 does what was intended. The late decline in pair AUC almost disappears (−0.001 vs −0.010), training EBM loss stays higher, and the best validation B³ is +0.0036 above the baseline. But its peak AUC is lower (0.847 vs 0.855).
- Halving the EBM weight is in between.
- Both gains are within one seed standard deviation of the full runs (validation B³ 0.8483–0.8540 across no-I-JEPA seeds). This is a single-seed pilot, so dropout is a **candidate**, not an established improvement. It is not part of the final design.
- **Update:** the full-length 3-seed replication (§7.14) did not confirm it. Dropout is not adopted.

### 7.12 E11 — Cluster-level merge pass and denser calibration (6 models, 3 seeds × 2 designs)
Setup:
- Source: `results/audit_final/`, from `python scripts/audit_clustering.py configs/audit_final.yaml`, which took about 2 h 10 min.
- Each of the 4 variants is calibrated on validation (10 or 100 images per SKU) and applied frozen to all test corpora, including test_full.
- Threshold grid 0.05–0.9; merge grid 0.5–0.95.

**Selection on validation only.** Each variant is compared with its no-merge twin, calibrated on the same validation set.

| Calibration | val B³ without merge (mean) | val B³ with merge (mean) | Gain | Models improved | Chosen merge threshold |
|---|---|---|---|---|---|
| 10 images/SKU | 0.8511 | 0.8555 | +0.004 | 6 / 6 | 0.9 in all 6 |
| **100 images/SKU** | 0.8647 | 0.8763 | **+0.012** | 6 / 6 | 0.8 in all 6 |

The 100-images-per-SKU calibration with the merge pass has the largest validation gain, so it was chosen as the **final clustering pipeline**. The merge thresholds are identical across all 6 models, so the procedure is stable.

**Test B³-F1**: mean [min–max] over 3 seeds.

| Design | Variant | test_100 | test_250 | test_all | test_full |
|---|---|---|---|---|---|
| I-JEPA | cosine+energy (original) | 0.923 [0.915–0.939] | 0.887 [0.875–0.903] | 0.867 [0.859–0.880] | 0.858 [0.842–0.873] |
| I-JEPA | + merge (10/SKU) | 0.928 [0.917–0.941] | 0.892 [0.885–0.904] | 0.873 [0.862–0.884] | 0.862 [0.854–0.874] |
| I-JEPA | 100/SKU calibration | 0.932 [0.920–0.940] | 0.896 [0.888–0.900] | 0.870 [0.858–0.880] | 0.869 [0.862–0.877] |
| I-JEPA | **100/SKU + merge** | **0.947** [0.935–0.954] | **0.911** [0.903–0.916] | **0.880** [0.870–0.887] | **0.883** [0.875–0.891] |
| no I-JEPA | cosine+energy (original) | 0.909 [0.898–0.928] | 0.876 [0.867–0.891] | 0.858 [0.852–0.861] | 0.849 [0.847–0.854] |
| no I-JEPA | + merge (10/SKU) | 0.915 [0.902–0.929] | 0.881 [0.868–0.893] | 0.865 [0.854–0.877] | 0.854 [0.847–0.860] |
| no I-JEPA | 100/SKU calibration | 0.927 [0.908–0.937] | 0.896 [0.880–0.911] | 0.861 [0.853–0.870] | 0.867 [0.851–0.890] |
| no I-JEPA | **100/SKU + merge** | **0.945** [0.933–0.952] | **0.913** [0.901–0.926] | **0.872** [0.865–0.883] | **0.881** [0.868–0.903] |

The final pipeline improves on the original clustering in **every model and every corpus** (24 of 24 comparisons), by +0.006 to +0.058. The merge pass on its own also never hurts:
- with 10/SKU calibration: +0.0004 to +0.015 (24 of 24);
- with 100/SKU calibration: +0.006 to +0.024 (24 of 24).

**Error profile on test_full** (mean over 3 seeds):

| Design | Variant | B³ P | B³ R | False-merge | False-split | Frag/SKU | Pred clusters (true 358) | NMI | ARI |
|---|---|---|---|---|---|---|---|---|---|
| I-JEPA | original | 0.924 | 0.801 | 0.210 | 0.665 | 4.47 | 1,388 | 0.939 | 0.821 |
| I-JEPA | 100/SKU + merge | 0.908 | 0.859 | 0.288 | 0.551 | 2.83 | 780 | 0.952 | 0.850 |
| no I-JEPA | original | 0.925 | 0.785 | 0.203 | 0.677 | 4.63 | 1,445 | 0.935 | 0.811 |
| no I-JEPA | 100/SKU + merge | 0.910 | 0.855 | 0.283 | 0.541 | 2.89 | 799 | 0.951 | 0.851 |

**I-JEPA under the final pipeline.**

| | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| val B³: I-JEPA / no I-JEPA | 0.883 / 0.872 | 0.875 / 0.879 | 0.879 / 0.871 | 0.879 / 0.874 |
| test_full B³: I-JEPA / no I-JEPA | 0.881 / 0.872 | 0.891 / 0.903 | 0.875 / 0.868 | 0.883 / 0.881 |

The difference is +0.001 on test_full and +0.005 on validation, with the sign flipping across seeds. For about 2× the memory and 1.4× the training time, this doesn't justify I-JEPA. **The final design has no I-JEPA.**

**Why the 10/SKU merge pass gains little.** Diagnostic on `full_b4_v2` (scratch analysis on the cached embeddings):
- The merge model separates same-SKU from different-SKU cluster pairs on test_full well: median merge probability 0.675 vs 0.209, and AUC 0.883 on validation.
- But calibration on 10 images per SKU has few fragments: 1,379 cluster pairs, 8.6% positive, against 36% positive on test_full. The chosen threshold of 0.9 then merges only 5.8% of the same-SKU pairs on test_full.
- Validation clusters as dense as the test clusters (100/SKU) produce a calibration that transfers. Its threshold is 0.8, applied on top of a looser first pass (threshold 0.15 instead of 0.4).
- On test_full, 10.4% of images lie outside their SKU's largest first-pass cluster, and 78% of that fragment mass has a direct candidate edge to the SKU's main cluster. The remaining 22% can't be reached by any cluster-level merge without new candidates.

### 7.13 E12 — Final evaluation of the chosen pipeline
How the pipeline was chosen, using validation only:
- Design without I-JEPA (§7.10, §7.12).
- Seed 1 (`full_b4_nojepa_s1`), the best of that design's three seeds on validation (0.8785 with the final clustering).
- Clustering: calibration on 100 validation images per SKU (17,777 images, 358 SKUs) plus the merge pass.

Calibration chose a first-pass threshold of 0.15 and a merge threshold of 0.8.

Run once with `scripts/evaluate.py` into `results/final/`. It reproduces the corresponding `audit_final` rows exactly (test_full: 0.8896 / 0.9032), which confirms that the audit and the evaluation pipeline give identical results.

| Corpus | Method | Images | B³-F1 | B³ P | B³ R | NMI | ARI | False-merge | False-split | Frag/SKU | Pred / true clusters |
|---|---|---|---|---|---|---|---|---|---|---|---|
| test_100 | graph (cos+E) | 15,099 | 0.937 | 0.990 | 0.890 | 0.962 | 0.950 | 0.103 | 0.640 | 3.99 | 378 / 100 |
| test_100 | **graph_merge (final)** | 15,099 | **0.952** | 0.988 | 0.919 | 0.974 | 0.964 | 0.159 | 0.470 | 2.31 | 203 / 100 |
| test_100 | graph_cosine | 15,099 | 0.937 | 0.986 | 0.892 | 0.961 | 0.954 | 0.113 | 0.570 | 3.96 | 368 / 100 |
| test_250 | graph (cos+E) | 31,194 | 0.911 | 0.963 | 0.864 | 0.956 | 0.925 | 0.159 | 0.620 | 4.08 | 924 / 250 |
| test_250 | **graph_merge (final)** | 31,194 | **0.926** | 0.959 | 0.895 | 0.966 | 0.942 | 0.234 | 0.528 | 2.66 | 543 / 250 |
| test_250 | graph_cosine | 31,194 | 0.910 | 0.949 | 0.875 | 0.954 | 0.924 | 0.210 | 0.584 | 3.97 | 856 / 250 |
| test_all | graph (cos+E) | 5,858 | 0.870 | 0.889 | 0.852 | 0.961 | 0.808 | 0.156 | 0.483 | 1.90 | 598 / 358 |
| test_all | **graph_merge (final)** | 5,858 | **0.883** | 0.879 | 0.888 | 0.966 | 0.818 | 0.183 | 0.369 | 1.63 | 488 / 358 |
| test_all | graph_cosine | 5,858 | 0.836 | 0.806 | 0.869 | 0.951 | 0.733 | 0.218 | 0.458 | 1.85 | 539 / 358 |
| **test_full** | graph (cos+E) | 43,112 | 0.890 | 0.937 | 0.847 | 0.950 | 0.880 | 0.198 | 0.631 | 4.22 | 1,327 / 358 |
| **test_full** | **graph_merge (final)** | 43,112 | **0.903** | 0.931 | 0.877 | 0.958 | 0.893 | 0.278 | 0.536 | 2.78 | 775 / 358 |
| **test_full** | graph_cosine | 43,112 | 0.859 | 0.866 | 0.852 | 0.937 | 0.817 | 0.258 | 0.601 | 4.13 | 1,223 / 358 |

**Frozen DINOv2 ViT-S/14 under the same calibration** (100/SKU; cosine graph, because it has no energy head; calibration threshold 0.2):

| Corpus | B³-F1 | B³ P | B³ R | NMI | ARI | False-split | Frag/SKU | Pred clusters |
|---|---|---|---|---|---|---|---|---|
| test_100 | 0.742 | 0.904 | 0.629 | 0.848 | 0.676 | 0.870 | 10.76 | 946 |
| test_250 | 0.670 | 0.796 | 0.578 | 0.834 | 0.570 | 0.876 | 10.48 | 2,060 |
| test_all | 0.617 | 0.624 | 0.610 | 0.863 | 0.379 | 0.844 | 3.72 | 893 |
| test_full | 0.620 | 0.697 | 0.558 | 0.819 | 0.457 | 0.888 | 10.73 | 2,833 |

**Readings.**
- The chosen model is the best of three seeds on validation, and it is also the best on test (0.903 on test_full). This single number is therefore optimistic.
- **The 3-seed mean, 0.881 [0.868–0.903], is the result to quote** for the pipeline (§7.12). Superseded by merge rounds: 0.887 [0.874–0.911] (§7.15).
- Against frozen DINOv2 under identical calibration, test_full B³ rises from 0.620 to 0.881 (3-seed mean).
- With 100/SKU calibration, cosine alone almost matches cosine+energy on the dense corpora (test_100, test_250). It stays clearly behind on test_all (−0.034) and test_full (−0.031).

### 7.14 E13 — Energy-head dropout 0.1 at full length (3 seeds)
**Question.** Does the pilot signal from §7.11 hold up at full length and across seeds?

**Setup.**
- Design: the final no-I-JEPA design plus `model.discrimination_head.dropout=0.1`, otherwise identical to the full runs (10 epochs, patience 4), with seeds 0, 1 and 2.
- Clustering: `configs/audit_dropout.yaml` reruns the exact protocol of §7.12 (same 4 variants, validation calibration, grids and corpora) and appends rows to `results/audit_final/audit.csv`. The comparison is against `full_b4_nojepa{,_s1,_s2}`.
- Decision rule, fixed before the runs: adopt dropout only if (a) its mean validation B³ under the final pipeline is higher **and** (b) it is ahead on test_full in at least 2 of the 3 seed pairs.

**Training.**

| Run | Seed | Epochs | Best epoch | Best val B³-F1 | Baseline (same seed, no dropout) | Peak reserved VRAM |
|---|---|---|---|---|---|---|
| `full_b4_nojepa_drop0.1` | 0 | 10 | 8 | 0.8480 | 0.8527 | 1,556 MB |
| `full_b4_nojepa_drop0.1_s1` | 1 | 7 | 2 | 0.8476 | 0.8540 | 1,556 MB |
| `full_b4_nojepa_drop0.1_s2` | 2 | 9 | 4 | 0.8395 | 0.8483 | 1,556 MB |
| **Mean** | | | | **0.8450** | **0.8517** | |

- Epochs took about 6.5 min each, the same as without dropout.
- The wall time of `_s1` (5 h 07 min) includes a stall of about 4.4 h during its first epoch, probably because the machine went to sleep. All its other epochs took the usual ~6.5 min. The stall doesn't affect the results.

**Pair AUC: the late decline does not go away.** Validation pair AUC, peak (epoch) → last epoch:

| Seed | Dropout 0.1 | No dropout |
|---|---|---|
| 0 | 0.8575 (2) → 0.8475 (−0.010) | 0.8563 (2) → 0.8451 (−0.011) |
| 1 | 0.8586 (2) → 0.8281 (−0.031) | 0.8585 (4) → 0.8533 (−0.005) |
| 2 | 0.8521 (4) → 0.8394 (−0.013) | 0.8625 (4, last epoch) → 0.8625 (0.000) |

**Clustering under the final pipeline** (`cosine+energy_cal100_merge`; B³-F1):

| | Seed 0 | Seed 1 | Seed 2 | Mean [min–max] |
|---|---|---|---|---|
| val: dropout / none | 0.8766 / 0.8720 | 0.8770 / 0.8785 | 0.8598 / 0.8708 | **0.8711 / 0.8738** |
| test_full: dropout / none | 0.8780 / 0.8719 | 0.8928 / 0.9032 | 0.8677 / 0.8682 | 0.880 [0.868–0.893] / 0.881 [0.868–0.903] |
| test_all: dropout / none | 0.8766 / 0.8673 | 0.8639 / 0.8832 | 0.8702 / 0.8649 | 0.870 / 0.872 |
| test_250: dropout / none | 0.9079 / 0.9120 | 0.9222 / 0.9262 | 0.9029 / 0.9009 | 0.911 / 0.913 |
| test_100: dropout / none | 0.9462 / 0.9513 | 0.9490 / 0.9524 | 0.9423 / 0.9326 | 0.946 / 0.945 |

Error profile on test_full (3-seed mean, final pipeline):

| Design | B³ P | B³ R | False-merge | False-split | Frag/SKU | Pred clusters | NMI | ARI |
|---|---|---|---|---|---|---|---|---|
| no dropout | 0.910 | 0.855 | 0.283 | 0.541 | 2.89 | 799 | 0.951 | 0.851 |
| dropout 0.1 | 0.918 | 0.844 | 0.280 | 0.579 | 3.19 | 897 | 0.949 | 0.849 |

**Readings.**
- **The rule fails on both counts.**
  - (a) Mean validation B³ is lower: 0.8711 vs 0.8738.
  - (b) Dropout is ahead on test_full in only 1 of 3 seeds (seed 0, +0.006). It is behind in seed 1 (−0.010) and seed 2 (−0.0005).
  - **Dropout is not adopted.** The final design stays as in §7.13.
- The pilot effect was a single-seed fluctuation. Its +0.004 was within seed noise, and at full length dropout is lower on best validation B³ in all 3 seeds (−0.005 to −0.009). Its pair AUC still peaks around epochs 2–4 and then declines, by up to −0.031.
- Dropout makes the model slightly more conservative. It has higher precision (+0.008) and lower recall (−0.011), with about 100 more predicted clusters and more split products (0.579 vs 0.541). The net effect on B³ is about zero.
- The merge pass behaves the same on these models. It chose a merge threshold of 0.8 for all 3, raised validation B³ by +0.014 on average, and on test raised B³ in 12 of 12 model × corpus cases (+0.012 to +0.021 over the 100/SKU calibration without merge). The clustering-stage result of §7.12 therefore holds on a third set of models.

### 7.15 E14 — Reaching the remaining fragments: centroid candidates vs repeated merge rounds
**Question.** After the merge pass, products are still split into 2.9 clusters on average on test_full (§7.12). Which of the remaining fragments can still be reached, and how?

**Diagnostic 1: cluster-level (centroid kNN) candidates.** Scratch analysis on the cached embeddings of `full_b4_nojepa{,_s1,_s2}`, using the final calibration (100/SKU, merge pass):
- In the first-pass clustering, 9.5–13.1% of test_full images (8.7–11.5% on validation) lie outside their product's largest cluster. 77–80% of that fragment mass (72–73% on validation) has a direct candidate edge to the main cluster. The merge pass can only see these.
- For the 20–28% that has no edge, the main cluster is the **nearest** centroid in only 5–9% of cases on test (9–17% on validation). It is among the 10 nearest centroids in 24–36% of cases on test (34–50% on validation).
- Adding the 10 nearest centroids as candidates would add 6,600–7,900 cluster pairs on test_full, on top of the 3,100–3,800 edge-linked pairs, and nearly all of them are negatives.
- Best case: if every reachable fragment were merged perfectly, about 1% of images would move, for a B³ gain of roughly +0.005 at most, with false merges certain. **Not implemented.**

**Diagnostic 2: what the merge pass leaves behind.** After one merge round on test_full:
- 7.8–11.0% of images are still in fragments, and 78–83% of that mass still has a direct edge to its product's main cluster.
- Among same-product cluster pairs linked by an edge, the merge probability recomputed on the merged clusters is above the 0.8 threshold for 64–94 pairs (10–15%). Merging grew the clusters, so features such as edge counts and average linkage changed.
- So many fragments are reachable, and a second application of the same merge model can take them. This motivated **merge rounds** (§3.5).

**Method.** `merge_max_rounds: 5`. The merge model is fitted once on the first-pass validation cluster pairs. Each further round recomputes the features on the merged clusters and merges again, stopping early when nothing merges. The threshold and the number of rounds are chosen jointly on validation, with fewer rounds winning ties.

**Decision rule**, fixed before the audit: one round is always a candidate, so validation B³ can't get worse. Adopt only if validation picks more than one round **and** gains, in all 3 seeds of the final design.

**Audit:** `configs/audit_rounds.yaml`, variant `cosine+energy_cal100_merge_rounds`, all 9 trained models, about 45 min. Rows are appended to `results/audit_final/audit.csv`; the earlier table is kept as `results/rounds/audit_before.csv`.

Validation (chosen threshold 0.8 in all 9):

| Model | val B³, 1 round | val B³, rounds | Rounds chosen |
|---|---|---|---|
| `full_b4_nojepa` | 0.8720 | 0.8747 | 2 |
| `full_b4_nojepa_s1` | 0.8785 | 0.8826 | 3 |
| `full_b4_nojepa_s2` | 0.8708 | 0.8774 | 5 |
| `full_b4_v2` / `_s1` / `_s2` | 0.8831 / 0.8745 / 0.8789 | 0.8853 / 0.8773 / 0.8834 | 5 / 4 / 5 |
| `full_b4_nojepa_drop0.1` / `_s1` / `_s2` | 0.8766 / 0.8770 / 0.8598 | 0.8826 / 0.8830 / 0.8638 | 5 / 5 / 5 |

- **The rule holds:** for the final design, validation picks 2, 3 and 5 rounds and gains +0.003, +0.004 and +0.007. Over all 9 models the gain is +0.002 to +0.007. **Merge rounds are adopted.**
- 6 of 9 models chose 5 rounds, the top of the allowed range. A validation-only sweep of up to 12 rounds on the final-design seeds shows the curve flattening after 3–5 rounds. Allowing more than 5 rounds adds at most +0.0011 on validation, so the cap stays at 5.

Test B³-F1, mean [min–max] over 3 seeds:

| Design | Variant | test_100 | test_250 | test_all | test_full |
|---|---|---|---|---|---|
| no I-JEPA (final) | 1 round | 0.945 [0.933–0.952] | 0.913 [0.901–0.926] | 0.872 [0.865–0.883] | 0.881 [0.868–0.903] |
| no I-JEPA (final) | **rounds** | **0.952** [0.944–0.957] | **0.920** [0.910–0.934] | **0.874** [0.868–0.885] | **0.887** [0.874–0.911] |
| I-JEPA | 1 round | 0.947 [0.935–0.954] | 0.911 [0.903–0.916] | 0.880 [0.870–0.887] | 0.883 [0.875–0.891] |
| I-JEPA | rounds | 0.953 [0.942–0.959] | 0.919 [0.911–0.923] | 0.881 [0.869–0.888] | 0.890 [0.882–0.900] |
| no I-JEPA + dropout | 1 round | 0.946 [0.942–0.949] | 0.911 [0.903–0.922] | 0.870 [0.864–0.877] | 0.880 [0.868–0.893] |
| no I-JEPA + dropout | rounds | 0.954 [0.951–0.958] | 0.921 [0.912–0.932] | 0.873 [0.866–0.880] | 0.888 [0.874–0.901] |

- Rounds improve **35 of 36** model × corpus cases, by up to +0.011. The exception is `full_b4_v2_s2` on test_all, at −0.0001. On test_full the gain is +0.0025 to +0.0108, in all 9 models.
- The gain is smallest on test_all, which has at most 20 images per product and therefore small clusters with few edges between fragments. It is largest on the dense corpora.

Error profile on test_full, final design (3-seed mean):

| Variant | B³ P | B³ R | False-merge | False-split | Frag/SKU | Pred clusters (true 358) | NMI | ARI |
|---|---|---|---|---|---|---|---|---|
| 1 round | 0.910 | 0.855 | 0.283 | 0.541 | 2.89 | 799 | 0.951 | 0.851 |
| rounds | 0.907 | 0.868 | 0.312 | 0.524 | 2.58 | 679 | 0.954 | 0.859 |

The trade is the expected one: recall +0.013 against precision −0.003. Predicted clusters fall by 120, but the false-merge rate rises (0.28 → 0.31). The precision-side counterpart, a purity check, is now the next lever (§10).

**Earlier decisions, rechecked under rounds** (validation means over 3 seeds):
- Dropout: 0.8765 vs 0.8782 without. It is still lower, so still not adopted.
- I-JEPA: 0.8820 vs 0.8782 (+0.004). On test_full it scores 0.890 vs 0.887 and is ahead in 2 of 3 seeds, the same picture as §7.12. That is not enough to pay for 2× VRAM and 1.4× training time, so the design is unchanged.
- The chosen model is unchanged too: `full_b4_nojepa_s1` is still the best of its design on validation (0.8826).

**Final evaluation with rounds** (`results/final_rounds/`, `scripts/evaluate.py`, `full_b4_nojepa_s1`):

Calibration chose a first-pass threshold of 0.15, a merge threshold of 0.8 and 3 rounds. Every number matches the corresponding `audit_final` row exactly. The `graph` rows match §7.13 exactly as well.

| Corpus | Method | Images | B³-F1 | B³ P | B³ R | NMI | ARI | False-merge | False-split | Frag/SKU | Pred / true clusters |
|---|---|---|---|---|---|---|---|---|---|---|---|
| test_100 | graph (cos+E) | 15,099 | 0.937 | 0.990 | 0.890 | 0.962 | 0.950 | 0.103 | 0.640 | 3.99 | 378 / 100 |
| test_100 | graph_merge, 1 round (§7.13) | 15,099 | 0.952 | 0.988 | 0.919 | 0.974 | 0.964 | 0.159 | 0.470 | 2.31 | 203 / 100 |
| test_100 | **graph_merge, rounds (final)** | 15,099 | **0.957** | 0.987 | 0.928 | 0.977 | 0.968 | 0.170 | 0.440 | 2.03 | 175 / 100 |
| test_250 | graph (cos+E) | 31,194 | 0.911 | 0.963 | 0.864 | 0.956 | 0.925 | 0.159 | 0.620 | 4.08 | 924 / 250 |
| test_250 | graph_merge, 1 round | 31,194 | 0.926 | 0.959 | 0.895 | 0.966 | 0.942 | 0.234 | 0.528 | 2.66 | 543 / 250 |
| test_250 | **graph_merge, rounds (final)** | 31,194 | **0.934** | 0.958 | 0.911 | 0.970 | 0.951 | 0.253 | 0.488 | 2.38 | 472 / 250 |
| test_all | graph (cos+E) | 5,858 | 0.870 | 0.889 | 0.852 | 0.961 | 0.808 | 0.156 | 0.483 | 1.90 | 598 / 358 |
| test_all | graph_merge, 1 round | 5,858 | 0.883 | 0.879 | 0.888 | 0.966 | 0.818 | 0.183 | 0.369 | 1.63 | 488 / 358 |
| test_all | **graph_merge, rounds (final)** | 5,858 | **0.885** | 0.873 | 0.897 | 0.966 | 0.815 | 0.194 | 0.346 | 1.57 | 464 / 358 |
| **test_full** | graph (cos+E) | 43,112 | 0.890 | 0.937 | 0.847 | 0.950 | 0.880 | 0.198 | 0.631 | 4.22 | 1,327 / 358 |
| **test_full** | graph_merge, 1 round | 43,112 | 0.903 | 0.931 | 0.877 | 0.958 | 0.893 | 0.278 | 0.536 | 2.78 | 775 / 358 |
| **test_full** | **graph_merge, rounds (final)** | 43,112 | **0.911** | 0.929 | 0.893 | 0.962 | 0.902 | 0.297 | 0.517 | 2.52 | 676 / 358 |

As in §7.13, this single model is the best of three seeds on validation and also on test, so its numbers are optimistic. **The figure to quote is the 3-seed mean: 0.887 [0.874–0.911] on test_full.**

### 7.16 E15 — Purity split after the merge pipeline
**Question.** Merge rounds raised the false-merge rate to 0.31 on test_full (§7.15). Can mixed clusters be cut apart again?

**Method** (`split_pass`, evaluate method `graph_merge_split`):
- After the merge pass, every cluster with at least 4 images is cut in two by seeded 2-means on `z_inv`. The larger half keeps the cluster id.
- The already-calibrated merge model scores the two halves as if they were a merge candidate. The cut is kept when P(same) is below the split threshold.
- The threshold is chosen on validation from {0.05, …, 0.7}. "No split" is a candidate that wins ties, so validation B³ can't get worse.
- Code: `split_candidates` and `apply_splits` in `clustering.py`; `_fit_split` and `apply_split` in `scoring.py`.

**Decision rule**, fixed before the audit: adopt if validation picks the split and gains in all 3 seeds of the final design.

**Audit:** `configs/audit_split.yaml`, 9 models, rows in `results/audit_final/audit.csv`.

| Model | val B³ without → with split | Split threshold |
|---|---|---|
| `full_b4_nojepa` / `_s1` / `_s2` | 0.8747 → 0.8934 / 0.8826 → 0.8940 / 0.8774 → 0.8863 | 0.5 / 0.4 / 0.5 |
| `full_b4_v2` / `_s1` / `_s2` | 0.8853 → 0.8930 / 0.8773 → 0.8871 / 0.8834 → 0.8834 | 0.45 / 0.4 / none |
| `full_b4_nojepa_drop0.1` / `_s1` / `_s2` | 0.8826 → 0.8860 / 0.8830 → 0.8974 / 0.8638 → 0.8746 | 0.4 / 0.5 / 0.5 |

- **The rule passes:** +0.019, +0.011 and +0.009 on validation for the final design. Validation picks the split in 8 of 9 models.
- **Test is mixed** (final design, mean [min–max]):

  | | test_100 | test_250 | test_all | test_full |
  |---|---|---|---|---|
  | without split | 0.952 | 0.920 | 0.874 | 0.887 [0.874–0.911] |
  | with split | **0.941** | 0.923 | 0.878 | 0.894 [0.887–0.907] |

  - Per seed on test_full the change is +0.015, −0.004 and +0.010; on test_100 it is −0.017, −0.015 and 0.
  - Over all 9 models, 19 of 36 model × corpus cases improve, ranging from −0.017 to +0.015.
  - On test_full the split raises precision from 0.907 to 0.934 and purity from 0.936 to 0.956, at a recall cost of −0.010.

**Diagnosis** (scratch analysis, `full_b4_nojepa` and `_s1`):
- On validation, the kept splits are almost always right: 10 of 11 and 5 of 5. Typically they separate two products of about 100 images each that the merge pass had joined.
- On test_100 the split keeps exactly one cut per seed, and it is wrong. It halves a single product of about 1,000 images (655 + 369 and 681 + 335). The same product is wrongly halved in test_full for `_s1`.
- **Cause: calibration range.** Validation is capped at 100 images per product, so the largest validation clusters hold a few hundred images. The calibration never saw a pure cluster of 500–2,000 images, and the merge model's features for the two halves of such a cluster are out of range. The full validation split does contain such products: 21 with ≥ 500 images, the largest with 1,642.

**Decision: not adopted yet.** The pre-declared rule passed, but the diagnosis shows the split is calibrated on cluster sizes that don't cover the sizes it is applied to. Rather than patch it with a rule motivated by test, the fix is tested on validation only: calibrate on all validation images, decided by cross-validation within validation (E19, §10).

### 7.17 E16 — Test-time multi-crop embedding averaging (TTA)
**Method** (`embedding.tta`):
- Each image is embedded 6 times: the full view, plus crops of 85% of the side (centre and four corners) resized back. These lie inside the training crop range (0.6–1.0).
- `z_inv` and `z_dis` are averaged and re-normalised. Validation and test use the same embedding, so the calibration sees what it is applied to.
- Embedding takes about 6× as long (about 70 images/s on the 4 GB GPU). Averaged and plain embeddings agree closely: mean cosine 0.988 for `z_inv` and 0.992 for `z_dis`.

**Decision rule:** adopt if validation gains in all 3 seeds of the final design.

**Audit:** `configs/audit_tta.yaml`, `results/audit_tta/`, 3 seeds of the final design.

| | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| val B³, final pipeline: plain → TTA | 0.8747 → 0.8830 | 0.8826 → 0.8908 | 0.8774 → 0.8783 | 0.8782 → 0.8840 |
| test_full, final pipeline: plain → TTA | 0.8744 → 0.8916 | 0.9105 → 0.9124 | 0.8771 → 0.8796 | 0.887 → **0.895** |
| val B³, original graph (10/SKU) | 0.8527 → 0.8591 | 0.8535 → 0.8629 | 0.8438 → 0.8491 | 0.8500 → 0.8570 |

Test B³ means, plain → TTA:

| Pipeline | test_100 | test_250 | test_all | test_full |
|---|---|---|---|---|
| original graph | 0.909 → 0.910 | 0.876 → 0.884 | 0.858 → 0.868 | 0.849 → 0.860 |
| final pipeline | 0.952 → 0.949 | 0.920 → 0.921 | 0.874 → 0.885 | 0.887 → 0.895 [0.880–0.912] |

- **The rule passes** (+0.008, +0.008, +0.001), so **TTA is adopted**. The gain on seed 2 is small.
- Under the final pipeline, TTA raises precision on test_full from 0.907 to 0.922 at equal recall (0.868). The false-merge rate falls from 0.31 to 0.27: averaged embeddings separate look-alike products better.
- The gain is largest where clusters are small or mixed (test_all +0.011, test_full +0.007). test_100 dips by −0.003.

### 7.18 E17 — Checkpoint selection by validation pair AUC
**Question.** Pair AUC peaks early (epochs 2–4) and then declines, while B³ keeps rising (§7.7). Is a checkpoint chosen by pair AUC better for the final pipeline?

**Setup:** the final design with `checkpoint.monitor=val/pair_auc`, which drives both the top-3 checkpoints and early stopping. 3 seeds, `full_b4_nojepa_auc{,_s1,_s2}`, audit `configs/audit_auc.yaml`. Decision rule: higher mean validation B³ under the final pipeline **and** ahead on test_full in at least 2 of 3 seeds.

| | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| chosen epoch (pair AUC) | 1 (0.8574) | 3 (0.8603) | 4 (0.8586) | |
| val B³, final pipeline: AUC-selected / B³-selected | 0.8772 / 0.8747 | 0.8834 / 0.8826 | 0.8685 / 0.8774 | 0.8764 / 0.8782 |
| test_full, final pipeline | 0.8721 / 0.8744 | 0.9009 / 0.9105 | 0.8726 / 0.8771 | 0.882 / 0.887 |

- **Not adopted.** Validation is lower and test_full is behind in 3 of 3 seeds.
- The AUC-selected checkpoints are earlier and produce more false merges on test_full: 0.36 vs 0.31.
- A higher pair AUC does not mean better clustering. B³ remains the right selection metric.

### 7.19 E18 — Preservation at weaker weights (ablation 8b)
**Setup:** the final design with `loss.preservation.weight` λ ∈ {0.1, 0.3} (cosine, CLS level, online frozen-DINOv2 suffix), 3 seeds each. λ = 0 is `full_b4_nojepa{,_s1,_s2}`. Audit: `configs/audit_preservation.yaml`. Peak VRAM rises from 1,554 to 1,594 MB.

| | λ = 0 | λ = 0.1 | λ = 0.3 |
|---|---|---|---|
| best val B³ during training (mean of 3) | 0.8517 | **0.8552** | 0.8487 |
| feature drift: val cosine to frozen DINOv2, last epoch | 0.39–0.42 | 0.71–0.77 | 0.86–0.87 |
| val B³, final pipeline (seeds 0 / 1 / 2) | 0.8747 / 0.8826 / 0.8774 | 0.8857 / 0.8888 / 0.8729 | 0.8784 / 0.8808 / 0.8663 |
| val B³, final pipeline (mean) | 0.8782 | **0.8825** | 0.8752 |
| test_full, final pipeline (seeds 0 / 1 / 2) | 0.8744 / 0.9105 / 0.8771 | 0.8901 / 0.9050 / 0.8744 | 0.8794 / 0.9011 / 0.8707 |
| test means: test_100 / 250 / all / full | 0.952 / 0.920 / 0.874 / 0.887 | 0.961 / 0.921 / 0.873 / 0.890 | 0.951 / 0.921 / 0.872 / 0.884 |

- **λ = 0.3: not adopted.** It is lower on validation and ahead on test_full in only 1 of 3 seeds.
- **λ = 0.1: not adopted, but the best training-side variant so far.**
  - It is the first training change that wins on validation: +0.004 under the final pipeline, +0.0035 in best training B³, and ahead in 2 of 3 seeds.
  - Its test means are higher on test_100 and test_full.
  - But on test_full it is ahead in only 1 of 3 seeds (+0.016, −0.006, −0.003), and the rule needs 2.
  - Under the original clustering it is ahead in 2 of 3 seeds. The effect is about the size of the seed spread.
- This revises the λ = 1 result from the 2-block pilots (§7.4). Strong preservation hurts, but a light anchor (λ = 0.1, drift cosine about 0.74 instead of 0.40) is neutral to slightly positive. Establishing it would take more seeds.

### 7.20 E19 — Calibration on all validation images, decided by cross-validation
**Question.** The validation calibration corpus is capped at 100 images per product, while test products reach 2,252 images. Does calibrating on all 46,161 validation images (up to 1,642 per product) do better? And does it make the purity split (§7.16) safe to adopt?

**Method** (`configs/audit_calall.yaml` → `results/audit_tta/audit.csv`; adopted TTA embeddings; 3 seeds of the final design):
- Four variants: {100/SKU, all images} × {merge rounds, + purity split}. All share the threshold grid (extended down to 0.02), up to 5 merge rounds, and the split grid of §7.16.
- In-sample validation B³ can't compare the two calibrations, because each is scored on its own corpus. So every variant is also scored by **product-level 2-fold cross-validation inside validation** (`val_cv_bcubed_f1`, `cross_validate` in `clustering_audit.py`):
  - the validation products are split into two seeded folds;
  - the variant is calibrated on one fold at its own image cap and scored on the other fold's products with all their images;
  - the two fold scores are averaged.

  Both calibrations are therefore scored on identical held-out corpora, and nothing is scored in-sample.
- **Decision rules, fixed before the run** (§10):
  - (a) all-image calibration replaces 100/SKU if its CV B³ is higher in all 3 seeds;
  - (b) within the chosen calibration, the split is adopted if CV B³ with the split beats CV B³ without it in all 3 seeds.

  Test results are reported, not used.

**Validation, 2-fold CV B³:**

| | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| 100/SKU, merge rounds (final pipeline) | 0.9037 | 0.9151 | 0.9215 | 0.9134 |
| 100/SKU + split | 0.9133 | 0.9131 | 0.9123 | 0.9129 |
| all images, merge rounds | 0.9084 | 0.9146 | 0.9236 | 0.9156 |
| all images + split | 0.9120 | 0.9191 | 0.9287 | 0.9200 |

The CV scores are for held-out products with all their images, so they are not comparable with the in-sample validation B³ elsewhere in this document.

Calibrations fitted on the whole validation split:
- first-pass threshold 0.15 (100/SKU) vs 0.05 (all images);
- merge threshold 0.8 and 5 rounds in every case;
- split threshold 0.45 / 0.45 / 0.5 (100/SKU) and 0.5 / 0.45 / 0.3 (all images).

The 100/SKU merge-rounds variant reproduces the §7.17 rows exactly.

- **Rule (a) fails.** All-image calibration is ahead in 2 of 3 seeds: +0.005, −0.0005, +0.002. The seed-1 deficit is tiny, but the rule is strict on purpose. Comparing the split variants instead gives the same verdict (−0.001, +0.006, +0.017). **The 100/SKU calibration stays.**
- **Rule (b) fails.** Within 100/SKU, the split is ahead in only 1 of 3 seeds: +0.010, −0.002, −0.009.
  - In-sample, the same split gained in all 3 seeds: +0.011, +0.007, +0.007 (validation 0.8830 → 0.8945, 0.8908 → 0.8982, 0.8783 → 0.8850). This is how it passed the in-sample rule in §7.16.
  - Under cross-validation the mean gain disappears (−0.0005), consistent with the test_100 regression found in §7.16.
  - **The split is not adopted.**
- **Post-hoc observation, not a rule outcome.** With the all-image calibration, the split gains in all 3 seeds (+0.004, +0.005, +0.005). All images + split beats the final pipeline in all 3 seeds (+0.008, +0.004, +0.007). This comparison was not declared before the run, and test doesn't clearly support it (below). It is recorded as a candidate, not adopted (§10).

**Test (reported, not used).** Mean [min–max] over 3 seeds:

| | test_100 | test_250 | test_all | test_full | test_full B³ P / R |
|---|---|---|---|---|---|
| **100/SKU, merge rounds (final pipeline)** | 0.949 | 0.921 | 0.885 | 0.895 [0.880–0.912] | 0.922 / 0.868 |
| 100/SKU + split | 0.934 | 0.913 | 0.890 | 0.899 [0.892–0.909] | 0.946 / 0.855 |
| all images, merge rounds | 0.955 | 0.931 | 0.872 | 0.895 [0.883–0.919] | 0.884 / 0.908 |
| all images + split | 0.957 | 0.933 | 0.874 | 0.898 [0.888–0.917] | 0.892 / 0.904 |

- **The image cap moves the operating point. It doesn't make the scorer better.**
  - With all images, the dense validation clusters favour a lower first-pass threshold (0.05 instead of 0.15), which trades precision for recall.
  - On test_full, precision falls from 0.922 to 0.884 and recall rises from 0.868 to 0.908, leaving B³ unchanged (0.895 vs 0.895).
  - It helps the dense corpora (test_100 +0.006, test_250 +0.010). It hurts test_all, which has at most 20 images per product (−0.013; precision 0.877 → 0.847).
  - Cross-validation, which like test_full scores products with all their images, also finds nearly a tie (+0.002).
- **The calibration-range diagnosis of §7.16 is supported.** Calibrated on all images, the split no longer damages test_100: 0.955 → 0.957, against 0.949 → 0.934 under the 100/SKU calibration.
- Cost: TTA-embedding the full validation split takes about 11 minutes per model.

**Decision:** the final pipeline is unchanged from §7.17:
- TTA embeddings;
- 100/SKU validation calibration;
- graph clustering plus the merge pass with up to 5 rounds (`graph_merge`).

The split remains available as method `graph_merge_split`, off by default.

**Final evaluation of the final pipeline** (`results/final_tta/`, `scripts/evaluate.py` with the `configs/evaluate.yaml` defaults, `full_b4_nojepa_s1`):
- Calibration on 17,777 validation images (100/SKU, 358 products) chose a first-pass threshold of 0.15, a merge threshold of 0.8 and 5 rounds. Validation B³ is 0.891 (0.879 without the merge pass).
- Every `graph_merge` number matches the corresponding `audit_tta` row exactly.
- The no-TTA run of §7.15 (`results/final_rounds/`) is the comparison.

| Corpus | Method | Images | B³-F1 | B³ P | B³ R | NMI | ARI | False-merge | False-split | Frag/SKU | Pred / true clusters |
|---|---|---|---|---|---|---|---|---|---|---|---|
| test_100 | graph (cos+E), TTA | 15,099 | 0.934 | 0.993 | 0.882 | 0.960 | 0.949 | 0.068 | 0.630 | 3.91 | 376 / 100 |
| test_100 | graph_merge, rounds, no TTA (§7.15) | 15,099 | 0.957 | 0.987 | 0.928 | 0.977 | 0.968 | 0.170 | 0.440 | 2.03 | 175 / 100 |
| test_100 | **graph_merge, rounds, TTA (final)** | 15,099 | **0.958** | 0.991 | 0.927 | 0.978 | 0.972 | 0.152 | 0.400 | 1.94 | 170 / 100 |
| test_250 | graph (cos+E), TTA | 31,194 | 0.914 | 0.963 | 0.869 | 0.958 | 0.927 | 0.135 | 0.600 | 3.74 | 860 / 250 |
| test_250 | graph_merge, rounds, no TTA | 31,194 | 0.934 | 0.958 | 0.911 | 0.970 | 0.951 | 0.253 | 0.488 | 2.38 | 472 / 250 |
| test_250 | **graph_merge, rounds, TTA (final)** | 31,194 | **0.935** | 0.958 | 0.913 | 0.972 | 0.955 | 0.227 | 0.448 | 2.18 | 442 / 250 |
| test_all | graph (cos+E), TTA | 5,858 | 0.875 | 0.896 | 0.854 | 0.963 | 0.814 | 0.127 | 0.458 | 1.84 | 593 / 358 |
| test_all | graph_merge, rounds, no TTA | 5,858 | 0.885 | 0.873 | 0.897 | 0.966 | 0.815 | 0.194 | 0.346 | 1.57 | 464 / 358 |
| test_all | **graph_merge, rounds, TTA (final)** | 5,858 | **0.890** | 0.879 | 0.901 | 0.968 | 0.822 | 0.156 | 0.327 | 1.50 | 452 / 358 |
| **test_full** | graph (cos+E), TTA | 43,112 | 0.893 | 0.941 | 0.849 | 0.952 | 0.881 | 0.174 | 0.603 | 3.88 | 1,239 / 358 |
| **test_full** | graph_merge, rounds, no TTA | 43,112 | 0.911 | 0.929 | 0.893 | 0.962 | 0.902 | 0.297 | 0.517 | 2.52 | 676 / 358 |
| **test_full** | **graph_merge, rounds, TTA (final)** | 43,112 | **0.912** | 0.933 | 0.892 | 0.964 | 0.899 | 0.249 | 0.480 | 2.30 | 644 / 358 |

- For this seed, TTA mainly reduces errors rather than raising B³ much (test_full +0.002). On test_full the false-merge rate falls from 0.297 to 0.249, the false-split rate from 0.517 to 0.480, and fragments per product from 2.52 to 2.30.
- As in §7.13 and §7.15, this single model is the best of three seeds on validation and also on test, so its numbers are optimistic. **The figure to quote is the 3-seed mean: 0.895 [0.880–0.912] on test_full.**

---

## 8. Answers to the research questions

| Question | Answer | Evidence |
|---|---|---|
| Does fine-tuning beat frozen DINOv2? | **Yes, by a wide margin**: B³ 0.620 → 0.887 on test_full (same calibration and clustering pipeline, no TTA; 3-seed mean), and 0.895 with TTA | §7.12, §7.13, §7.15, §7.17 |
| Does adaptation depth matter? | Yes. 0 → 2 → 4 trainable blocks: validation B³ 0.735 → 0.826 → 0.846 at equal budget | §7.4 |
| Does SupCon + EBM beat either alone? | The EBM score is the key part. Energy-only ≈ cosine+energy; cosine-only is 0.03–0.04 lower. SupCon still helps the backbone and the candidate graph | §7.5, §7.8 |
| Does I-JEPA help? | **Not enough to justify it.** Over 3 seeds: +0.003 to +0.005 validation; +0.01 on test with the original clustering, +0.001 on test_full with the final pipeline; the sign varies by seed. Its gradient is about 10–55× smaller than the others'. Costs 2× VRAM and 1.4× time. Dropped from the final design | §7.3, §7.10, §7.12 |
| Does preservation against frozen DINOv2 help? | **Not established.** λ=1 hurts (validation B³ −0.015, 2 blocks), and λ=0.3 is slightly worse. λ=0.1 is +0.004 on validation but ahead on test_full in only 1 of 3 seeds | §7.4, §7.19 |
| Is there harmful gradient conflict? Is PCGrad needed? | **No.** SupCon↔EBM conflict only at initialisation; I-JEPA is unrelated in direction (cosine about 0) | §7.3 |
| Can the clustering stage still be improved? | **Yes, at cluster level.** Image-level graph variants (linkage, k, threshold) move B³ by ≤0.01. A learned cluster-level merge pass calibrated on dense validation clusters adds +0.025 to +0.032 on test_full, in every model; repeating it on the merged clusters adds +0.006 to +0.008 more. Centroid-kNN candidates for the fragments with no edge are not worth it (best case about +0.005) | §7.6, §7.12, §7.15 |
| What is the main error mode? | **Over-segmentation**, now reduced: split SKUs on test_full fall from 66–68% to 52%, fragments per SKU from 4.5–4.6 to 2.6. The false-merge rate rises from 0.20 to 0.31, so the remaining trade-off is between the two | §7.9, §7.12, §7.15 |
| Does training longer help? | No. Plateau from about 3k steps; pair AUC declines afterwards (EBM overfits). Dropout 0.1 on the energy head removed the decline in a single-seed pilot, but **not at full length over 3 seeds**: best val B³ −0.007 on average, val −0.003 and test_full −0.001 under the final pipeline. Not adopted | §7.1, §7.7, §7.11, §7.14 |
| Can test-time augmentation help an open-world clusterer? | **Yes.** Averaging 6 views (full + 5 crops) gives validation +0.006 and test_full +0.007, mostly precision. Adopted | §7.17 |
| Does calibrating on more validation images help? | **No.** All 46,161 validation images instead of 100 per product: product-level CV B³ is ahead in only 2 of 3 seeds (+0.002 on average). It lowers the threshold and trades precision for recall (test_full 0.895 vs 0.895). The purity split doesn't survive cross-validation under the 100/SKU calibration either. Neither is adopted | §7.20 |
| Does it fit in 4 GB? | Yes. Peak reserved 3.0 GB for the full design; 1.55 GB without I-JEPA | §7.2 |

---

## 9. Limitations

- **Seeds.** The three full-length designs (I-JEPA, no I-JEPA, no I-JEPA + dropout) have 3 seeds each. Seed-to-seed spread on test_full is up to 0.037 B³ (0.874–0.911 for the final pipeline), so differences under about 0.01 are not meaningful. All pilots (E3, E10) are single-seed.
- **Early stopping shortened two seed runs.** `full_b4_v2_s2` stopped at 9 epochs and `full_b4_nojepa_s2` at 5 (best epoch 0). Both were kept, because early stopping is part of the protocol.
- **Short pilots.** Pilots used 2,000 steps. Rankings at that budget matched the full runs where both exist (4 blocks > 2 blocks), but this was not verified for every pilot.
- **Preservation was tested at λ=1 (2 blocks, single seed) and λ ∈ {0.1, 0.3} (4 blocks, 3 seeds each).** λ=0.1's validation gain (+0.004) is about the size of the seed spread, so whether it helps remains open (§7.19).
- **The merge pass is calibrated on a pseudo-labelling of validation clusters (majority SKU).** On very impure first-pass clusters this label is noisy. It also can't reach fragments with no candidate edge to their product's main cluster (about 20–23% of the fragment mass on test_full). Later merge rounds reuse a merge model fitted on first-round pairs, so their features drift from its training distribution as clusters grow. Validation picks the number of rounds, which keeps this in check.
- **The validation calibration corpus is capped at 100 images per product**, while test products reach 2,252 images.
  - E19 (§7.20) tested calibrating on all validation images (up to 1,642 per product) under product-level cross-validation. It moved the precision/recall operating point without raising B³, so the cap stays.
  - Decisions that depend on cluster size, like the purity split, can still extrapolate badly to products larger than any in validation.
  - The cross-validation is 2-fold, so each fold calibrates on about 179 products, half of what the final calibration uses.
- **Benchmark console output was not saved.** §7.2 benchmark numbers were recorded from the console during the session.
- **Test corpora overlap.** test_20 ⊂ test_100 ⊂ test_250 ⊂ test_full, and test_all is drawn from the same 358 SKUs, so they are not independent samples.
- **Only ViT-S/14 at 196 px was studied.** Larger backbones and resolutions were not tested because of the 4 GB budget.

---

## 10. Recommended next steps

Done since the previous version of this list:
- merge rounds (§7.15);
- purity split (§7.16, held back);
- TTA (§7.17, adopted);
- checkpoint selection by pair AUC (§7.18, negative);
- preservation λ 0.1 / 0.3 (§7.19, not adopted);
- calibration on all validation images, decided by product-level CV (§7.20, not adopted; the split stays out too);
- final evaluation of the selected pipeline with TTA (§7.20);
- `configs/cluster.yaml`, the folder-export defaults, aligned with the final pipeline.

The training recipe and the clustering pipeline are settled for this backbone. What remains is optional:

1. **All-image calibration + split, as a pre-declared candidate.** E19 found it ahead of the final pipeline in all 3 seeds under CV, but only post hoc (§7.20). Re-scoring the same validation products can't confirm it.
   - A fair test: train 3 new seeds of the final design (seeds 3–5).
   - **Rule, fixed here before any such run:** adopt it only if its CV B³ beats the final pipeline's in all 3 new seeds.
2. **More seeds of preservation λ = 0.1** (§7.19), to settle whether its +0.004 validation gain is real. The new final-design seeds from item 1 can serve as its λ = 0 side.
3. Larger backbones or resolutions are outside the 4 GB budget.

---

## 11. Reproducing

```powershell
# environment
.venv\Scripts\activate
python -m unittest discover -s tests -t .                         # 43 tests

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

# seed replicates (E9) and energy-head pilots (E10)
python scripts/train.py experiment.name=full_b4_v2_s1 seed=1 trainer.max_epochs=10 early_stopping.patience=4 gradient_diagnostics.every_n_steps=100
python scripts/train.py experiment.name=full_b4_nojepa_s1 seed=1 trainer.max_epochs=10 early_stopping.patience=4 gradient_diagnostics.every_n_steps=100 model.ijepa.enabled=false loss.ijepa.weight=0
#   (same two with seed=2 / _s2)
python scripts/train.py experiment.name=pilot_b4_ebm_drop0.1 model.discrimination_head.dropout=0.1 trainer.max_epochs=4 data.sampler.batches_per_epoch=500 optimizer.warmup_epochs=0.5 early_stopping.patience=10 model.ijepa.enabled=false loss.ijepa.weight=0

# merge pass + denser calibration, 6 models x 4 corpora (E11), then the seed summary
python scripts/audit_clustering.py configs/audit_final.yaml
python scripts/summarize_seeds.py results/audit_final/audit.csv

# energy-head dropout at full length, 3 seeds (E13; whole chain: bash results/dropout/run.sh, resumable)
python scripts/train.py experiment.name=full_b4_nojepa_drop0.1 seed=0 trainer.max_epochs=10 early_stopping.patience=4 gradient_diagnostics.every_n_steps=100 model.ijepa.enabled=false loss.ijepa.weight=0 model.discrimination_head.dropout=0.1 checkpoint.resume=auto
#   (same with seed=1 / _s1 and seed=2 / _s2)
python scripts/audit_clustering.py configs/audit_dropout.yaml     # appends to results/audit_final/audit.csv
python scripts/summarize_seeds.py results/audit_final/audit.csv

# merge rounds (E14): 9-model audit, then the final evaluation with rounds (evaluate.yaml default merge_max_rounds: 5)
python scripts/audit_clustering.py configs/audit_rounds.yaml
python scripts/evaluate.py output_dir=results/final_rounds "methods=[graph, graph_merge]" "models=[{name: full_b4_nojepa_s1, checkpoint: best}]" "corpora=[{name: test_100, split: test, max_skus: 100, max_images_per_sku: null}, {name: test_250, split: test, max_skus: 250, max_images_per_sku: null}, {name: test_all, split: test, max_skus: null, max_images_per_sku: 20}, {name: test_full, split: test, max_skus: null, max_images_per_sku: null}]"

# purity split (E15), TTA (E16), pair-AUC selection (E17), preservation 0.1 / 0.3 (E18)
python scripts/audit_clustering.py configs/audit_split.yaml
python scripts/audit_clustering.py configs/audit_tta.yaml
python scripts/train.py experiment.name=full_b4_nojepa_auc seed=0 trainer.max_epochs=10 early_stopping.patience=4 gradient_diagnostics.every_n_steps=100 model.ijepa.enabled=false loss.ijepa.weight=0 checkpoint.monitor=val/pair_auc
#   (same with seed=1 / _auc_s1 and seed=2 / _auc_s2)
python scripts/audit_clustering.py configs/audit_auc.yaml
python scripts/train.py experiment.name=full_b4_nojepa_pres0.1 seed=0 trainer.max_epochs=10 early_stopping.patience=4 gradient_diagnostics.every_n_steps=100 model.ijepa.enabled=false loss.ijepa.weight=0 loss.preservation.weight=0.1
#   (same with seeds 1 / 2, and with loss.preservation.weight=0.3 as full_b4_nojepa_pres0.3{,_s1,_s2})
python scripts/audit_clustering.py configs/audit_preservation.yaml

# calibration on all validation images, decided by product-level 2-fold CV inside validation (E19)
python scripts/audit_clustering.py configs/audit_calall.yaml

# final evaluation of the selected pipeline (E19, §7.20; evaluate.yaml defaults: TTA, 100/SKU calibration, merge_max_rounds 5)
python scripts/evaluate.py output_dir=results/final_tta "methods=[graph, graph_merge]" "models=[{name: full_b4_nojepa_s1, checkpoint: best}]" "corpora=[{name: test_100, split: test, max_skus: 100, max_images_per_sku: null}, {name: test_250, split: test, max_skus: 250, max_images_per_sku: null}, {name: test_all, split: test, max_skus: null, max_images_per_sku: 20}, {name: test_full, split: test, max_skus: null, max_images_per_sku: null}]"

# folder export with the final pipeline (configs/cluster.yaml; reuses the calibration written by the line above)
python scripts/cluster.py                                          # 20 test products, scored against their SKU ids
python scripts/cluster.py input.image_dir=path/to/images           # any folder, no labels

# final evaluation of the 1-round pipeline (E12; run before merge_max_rounds existed, i.e. merge_max_rounds=1; evaluate.yaml defaults = 100/SKU calibration + graph_merge)
python scripts/evaluate.py output_dir=results/final "methods=[graph, graph_merge, graph_cosine]" "models=[{name: full_b4_nojepa_s1, checkpoint: best}, {name: dinov2_vits14_frozen, checkpoint: null, backbone: {name: vit_small_patch14_dinov2.lvd142m, checkpoint: ~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth, pretrained: true, pooling: cls}, data: {image_size: 196, resize: pad}}]" "corpora=[{name: test_100, split: test, max_skus: 100, max_images_per_sku: null}, {name: test_250, split: test, max_skus: 250, max_images_per_sku: null}, {name: test_all, split: test, max_skus: null, max_images_per_sku: 20}, {name: test_full, split: test, max_skus: null, max_images_per_sku: null}]"

# first evaluation (E8; ran with the earlier evaluate.yaml: 10/SKU calibration, grid 0.3-0.9)
python scripts/evaluate.py "models=[{name: full_b4_v2, checkpoint: best}, {name: dinov2_vits14_frozen, checkpoint: null, backbone: {name: vit_small_patch14_dinov2.lvd142m, checkpoint: ~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth, pretrained: true, pooling: cls}, data: {image_size: 196, resize: pad}}]" "corpora=[{name: test_100, split: test, max_skus: 100, max_images_per_sku: null}, {name: test_250, split: test, max_skus: 250, max_images_per_sku: null}, {name: test_all, split: test, max_skus: null, max_images_per_sku: 20}, {name: test_full, split: test, max_skus: null, max_images_per_sku: null}]"
```

Staged configs: `configs/train_stage1_frozen.yaml`, `train_stage1_ebm_only.yaml`, `train_stage2_protected.yaml`, `train_stage2_unprotected.yaml`, `train_stage3_jepa.yaml`, `train_stage4_pcgrad.yaml`. Each inherits from `configs/train.yaml` through `base:`, and command-line overrides take precedence over the file chain.

MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db`, experiment `rp2k-product-clustering`.
