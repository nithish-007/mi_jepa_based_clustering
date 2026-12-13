# Open-World Retail Product Clustering

Code for the paper *(title and link to be added after review)*.

The task is to group product images into one cluster per product (SKU) when the products have never been seen in training and their number is unknown. The method has two parts:

- **Representation.** A partially fine-tuned DINOv2 encoder with two heads. One head gives an embedding for finding neighbours. The other is an energy-based head that scores whether two images show the same product.
- **Clustering.** A calibrated pair graph, followed by a learned cluster-level merge pass that is repeated over several rounds.

Every weight and threshold of the clustering stage is fitted on a held-out validation split of *different* products. No test label, and no number of clusters, is used at test time.

## Method

**Encoder and heads** (`src/models/`, `src/losses/`)
- **Backbone:** DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`) at 196 px with aspect-preserving padding. The last 4 of 12 blocks are trainable, and the CLS token is the image feature.
- **Invariance head:** MLP 384→512→128, trained with supervised contrastive loss (τ = 0.1). Its output `z_inv` is used for kNN candidate search.
- **Discrimination head:** MLP 384→512→128 giving `z_dis`, plus an energy MLP E(z_dis_i, z_dis_j) of sizes 256 and 64. It is trained with a margin ranking loss (hardest positive vs hardest negative, margin 1.0) plus a binary same/different loss.
- **Sampling and optimisation:** P×K sampling (16 products × 4 images), with size and flavour siblings mixed in as hard negatives. Mixed precision, AdamW (backbone 2e-5, heads 5e-4), cosine schedule.
- **Model selection:** at most 10 epochs, early stopping on validation B³-F1, and the top-3 checkpoints are kept.
- **Cost:** peak training memory is 1.55 GB, so a 4 GB GPU is enough.

**Clustering** (`src/inference/`)
1. **Embedding with test-time augmentation.** Each image is embedded as the full view plus 5 crops at 85% of the side. `z_inv` and `z_dis` are averaged and re-normalised.
2. **Candidate graph.** k = 10 nearest neighbours on `z_inv`.
3. **Calibrated pair probability.** P(same) = σ(w · [cos(z_inv_i, z_inv_j), −E(z_dis_i, z_dis_j)] + b), fitted by logistic regression on validation pairs (100 images per validation product).
4. **Union-find with an average-linkage check.** Edges are taken in order of P(same) while it stays above a threshold chosen on validation. Two multi-image clusters are joined only if the mean P(same) over up to 32 sampled cross pairs also clears the threshold.
5. **Cluster-level merge pass.** A second logistic model scores pairs of clusters from 5 features: max and mean edge logit, edge density, centroid cosine, and average-link logit. It is trained on validation cluster pairs labelled by their majority product. The merge is repeated on the merged clusters for up to 5 rounds. Its threshold and the number of rounds are chosen on validation.

## Results

RP2K, split by product: 1,671 training, 358 validation and 358 test products. The metric is B³-F1, as the mean over 3 training seeds, with [min–max] across seeds for the full test set. All calibration is done on validation.

| Pipeline | test_100 | test_250 | test_all | test_full |
|---|---|---|---|---|
| Frozen DINOv2 ViT-S/14, calibrated cosine graph | 0.742 | 0.670 | 0.617 | 0.620 |
| Fine-tuned encoder + SupCon + EBM, image-level graph | 0.909 | 0.876 | 0.858 | 0.849 |
| + dense validation calibration + cluster-level merge pass | 0.945 | 0.913 | 0.872 | 0.881 |
| + repeated merge rounds | 0.952 | 0.920 | 0.874 | 0.887 |
| **+ test-time multi-crop embedding (full method)** | **0.949** | **0.921** | **0.885** | **0.895** [0.880–0.912] |

| Corpus | Products | Images | Description |
|---|---|---|---|
| test_100 | 100 | 15,099 | the first 100 test products in a fixed seeded order, all images |
| test_250 | 250 | 31,194 | the first 250 products in the same order (contains test_100), all images |
| test_all | 358 | 5,858 | every test product, at most 20 images each (seeded order) |
| test_full | 358 | 43,112 | the whole test split |

## Setup

Tested with Python 3.13, PyTorch 2.11 (CUDA 13.0), Lightning 2.6.5 and timm 1.0.26 on a single 4 GB GPU.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision      # pick the build for your CUDA version from pytorch.org
pip install -r requirements.txt
```

`configs/train.yaml` loads the DINOv2 weights from `~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth`. To download them from the Hugging Face hub instead, pass `model.backbone.checkpoint=null`.

## Data

```bash
python scripts/download_rp2k.py    # Kaggle dataset khyeh0719/rp2k-dataset (needs Kaggle credentials)
```

Place or link the dataset so that `data/raw/rp2k/all/train/<sku>/` and `data/raw/rp2k/all/test/<sku>/` exist. Then build the product-disjoint split:

```bash
python scripts/prepare_data.py     # writes data/splits/rp2k/manifest.csv
```

The split assigns 70/15/15% of products to train/val/test, with seed 0. It drops the catch-all `others` folder, files that cannot be decoded, and byte-identical duplicates. The result is 359,834 images.

## Training

```bash
python scripts/train.py experiment.name=final_b4_nojepa_s1 seed=1
```

- The defaults in `configs/train.yaml` are the full method. Any value can be overridden on the command line as `key.subkey=value`.
- Checkpoints go to `checkpoints/<experiment.name>/`. Re-running the same command resumes from `last.ckpt`.
- Metrics are logged to MLflow (`sqlite:///mlflow.db`). To browse them, run `mlflow ui --backend-store-uri sqlite:///mlflow.db` and open the *Model training* view.

## Evaluation

```bash
python scripts/evaluate.py output_dir=results/final "models=[{name: final_b4_nojepa_s1, checkpoint: best}]" "methods=[graph, graph_merge]"
```

- Calibration is fitted on the validation split. It is then applied unchanged to every test corpus in `configs/evaluate.yaml`. Calibrating on a test split is refused.
- `graph_merge` is the full method. `graph`, `graph_cosine`, `graph_energy` and `hdbscan` are baselines and ablations.
- `kmeans_oracle` is given the true number of products and is a diagnostic only.
- Outputs go to `results/final/evaluation_<model>/`: `metrics.csv`, `calibration.json`, plots, and test embeddings.

## Clustering a folder of images

```bash
python scripts/cluster.py input.image_dir=path/to/images model.name=final_b4_nojepa_s1 \
    calibration=results/final/evaluation_final_b4_nojepa_s1/calibration.json
```

- The output is `results/cluster_<model>/1, 2, …` (largest cluster first), plus `unassigned/`, `assignments.csv` and `summary.json`.
- `calibration=validation` fits the calibration on the validation split instead.
- A calibration only matches the embedding it was fitted with, so keep `embedding.tta` as in the evaluation.

## Ablations and analyses

| Study | How to run |
|---|---|
| Staged ablations: frozen encoder, 2 trainable blocks with/without feature preservation, + I-JEPA, + PCGrad | `python scripts/train.py configs/train_stage*.yaml` |
| I-JEPA branch on the full design | `model.ijepa.enabled=true loss.ijepa.weight=1.0` |
| Feature preservation against frozen DINOv2 | `loss.preservation.weight=0.1` |
| Energy-head dropout | `model.discrimination_head.dropout=0.1` |
| Checkpoint selection by pair AUC | `checkpoint.monitor=val/pair_auc` |
| Clustering-stage studies: pair-score variants, calibration density, merge pass, merge rounds, purity split, TTA, cross-validated calibration | `python scripts/audit_clustering.py configs/audit_<study>.yaml` (models are listed by `experiment.name`) |
| Summary over seeds | `python scripts/summarize_seeds.py <audit.csv>` |
| Peak memory and throughput | `python scripts/benchmark_memory.py` |
| Gradient conflict between objectives | `python scripts/diagnose_gradients.py` |

## Tests

```bash
python -m unittest discover -s tests -t .
```

The 43 tests run on CPU with a tiny model in about 30 seconds.

## Repository layout

```
configs/   training, evaluation, clustering, data, staged-ablation and audit configs
scripts/   entry points: download, prepare, train, evaluate, cluster, audits, diagnostics
src/
  data/        manifest, product-disjoint splits, P×K sampler, transforms
  models/      DINOv2 backbone, heads, energy MLP, optional I-JEPA branch, frozen reference
  losses/      supervised contrastive, energy ranking + BCE, feature preservation
  training/    Lightning module, checkpoints and resume, gradient diagnostics
  inference/   embedding (with TTA), pair scoring and calibration, graph clustering, merge pass, export
  evaluation/  open-world metrics, evaluation pipeline, clustering audits, plots
tests/     unit and end-to-end tests
```

## Citation

To be added after the review period.
