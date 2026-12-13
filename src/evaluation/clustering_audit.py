"""Audit of the open-world graph-clustering stage, independent of training.

Embeddings of the validation split and the test corpora are computed once per model and
cached (keyed by checkpoint, manifest and preprocessing). Clustering variants are then swept
on the cached embeddings, each one calibrated on validation identities only and applied,
frozen, to the test corpora. Test labels are used for scoring and nothing else.

    python scripts/audit_clustering.py                      # configs/audit.yaml
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import resolve_path
from src.data.dataset import encode_labels
from src.data.splits import load_manifest, select_records
from src.evaluation.metrics import clustering_metrics, open_world_metrics
from src.inference.embedding import extract_embeddings, load_model, pick_device
from src.inference.scoring import PairScorer, cluster_with_scorer, fit_calibration


def _sha(path: Path | None) -> str:
    if path is None:
        return "none"
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()[:16]


def embed_cached(model, frame: pd.DataFrame, root: Path, cache_dir: Path, tag: str, emb_cfg: dict, device,
                 manifest_sha: str) -> dict:
    """Embeddings of ``frame`` rows, cached on disk. The key covers model weights, images and preprocessing."""
    fields = {
        "model": model.name, "checkpoint": _sha(model.checkpoint), "manifest": manifest_sha, "tag": tag,
        "images": hashlib.sha256("\n".join(frame["image_path"]).encode()).hexdigest()[:16],
        "image_size": model.data_cfg["image_size"], "resize": model.data_cfg.get("resize", "pad"),
    }
    tta = emb_cfg.get("tta")
    if tta:  # only added when set, so caches written without test-time augmentation stay valid
        fields["tta"] = tta
    key = json.dumps(fields, sort_keys=True)
    path = cache_dir / f"{tag}_{hashlib.sha256(key.encode()).hexdigest()[:12]}.npz"
    if path.is_file():
        data = np.load(path, allow_pickle=False)
        return {k: data[k] for k in data.files if k not in ("image_path",)}
    start = time.perf_counter()
    emb = extract_embeddings(model, [root / p for p in frame["image_path"]], int(emb_cfg["batch_size"]),
                             int(emb_cfg["num_workers"]), device, tta=tta)
    print(f"  embedded {tag}: {len(frame)} images in {time.perf_counter() - start:.0f}s", flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, image_path=frame["image_path"].to_numpy().astype(str), **emb)
    return emb


def _scorer(variant: dict, emb: dict, head) -> PairScorer:
    return PairScorer(emb[variant.get("candidate_embedding", "z_inv")], emb.get("z_dis"), head,
                      features=variant["features"])


def cross_validate(variant: dict, model, cal_frame: pd.DataFrame, full_frame: pd.DataFrame, position: pd.Series,
                   val_all: dict, folds: int, seed: int) -> dict:
    """Product-level k-fold cross-validation inside the validation split.

    Validation products are dealt into ``folds`` seeded folds. For each fold the variant is calibrated on
    the other folds' products (at the variant's own image cap, ``cal_frame``) and applied frozen to the
    held-out products with *all* their images (``full_frame``). Every variant is therefore scored on the
    same held-out corpora, so calibrations fitted at different densities compare fairly and no score is
    in-sample. Test data is not involved.
    """
    head = getattr(model.net, "discrimination_head", None)
    skus = np.sort(full_frame["sku_id"].unique())
    order = np.random.default_rng(seed).permutation(len(skus))
    fold_of = pd.Series(np.arange(len(skus)) % folds, index=skus[order])
    scores = []
    for fold in range(folds):
        train = cal_frame[cal_frame["sku_id"].map(fold_of).to_numpy() != fold]
        held = full_frame[full_frame["sku_id"].map(fold_of).to_numpy() == fold]
        train_emb = {k: v[position.loc[train["image_path"]].to_numpy()] for k, v in val_all.items()}
        held_emb = {k: v[position.loc[held["image_path"]].to_numpy()] for k, v in val_all.items()}
        calibration, _ = fit_calibration(_scorer(variant, train_emb, head), encode_labels(train["sku_id"])[0], variant, seed)
        scorer = _scorer(variant, held_emb, head)
        scorer.calibration = calibration
        pred, _ = cluster_with_scorer(scorer, variant, seed)
        scores.append(clustering_metrics(encode_labels(held["sku_id"])[0], pred))
    out = {f"val_cv_{m}": float(np.mean([s[m] for s in scores])) for m in ("bcubed_f1", "bcubed_precision", "bcubed_recall")}
    print(f"  {variant['name']:<28} val {folds}-fold CV F1={out['val_cv_bcubed_f1']:.4f} "
          f"(folds {', '.join(f'{s['bcubed_f1']:.4f}' for s in scores)})", flush=True)
    return {**out, "val_cv_folds": folds}


def run_variant(variant: dict, model, val_emb: dict, val_labels: np.ndarray, corpora: dict, seed: int,
                extra_fields: dict | None = None) -> list[dict]:
    head = getattr(model.net, "discrimination_head", None)
    calibration, diag = fit_calibration(_scorer(variant, val_emb, head), val_labels, variant, seed)
    rows = []
    for name, (emb, labels) in corpora.items():
        scorer = _scorer(variant, emb, head)
        scorer.calibration = calibration
        start = time.perf_counter()
        pred, extra = cluster_with_scorer(scorer, variant, seed)
        seconds = time.perf_counter() - start
        rows.append({
            "model": model.name, "variant": variant["name"], "corpus": name, "seconds": round(seconds, 2),
            "threshold": calibration["threshold"], "linkage_threshold": calibration.get("linkage_threshold"),
            "merge_threshold": (calibration.get("merge") or {}).get("threshold"),
            "merge_rounds": (calibration.get("merge") or {}).get("rounds"),
            "split_threshold": (calibration.get("split") or {}).get("threshold"),
            "val_bcubed_f1": diag["best"]["bcubed_f1"], "val_pair_auc": diag["pair_auc"], **(extra_fields or {}),
            **clustering_metrics(labels, pred), **open_world_metrics(labels, pred, extra["edges"]),
        })
        r = rows[-1]
        print(f"  {variant['name']:<28} {name:<9} F1={r['bcubed_f1']:.4f} P={r['bcubed_precision']:.4f} "
              f"R={r['bcubed_recall']:.4f} clusters={r['n_pred_clusters']}/{r['n_true_clusters']} "
              f"oracleR={r['oracle_bcubed_recall']:.4f} t={r['threshold']} tl={r['linkage_threshold']}", flush=True)
    return rows


def audit(config: dict) -> pd.DataFrame:
    device = pick_device(config.get("device", "auto"))
    manifest_path = resolve_path(config["data"]["manifest"])
    manifest = load_manifest(manifest_path)
    manifest_sha = _sha(manifest_path)
    root = resolve_path(config["data"]["root"])
    out_dir = resolve_path(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["seed"])
    rows = []
    previous = out_dir / "audit.csv"
    if previous.is_file() and config.get("resume", True):  # an interrupted audit continues where it stopped
        rows = pd.read_csv(previous).to_dict("records")
    done = {(r["model"], r["variant"]) for r in rows}
    for entry in config["models"]:
        model = load_model(entry, config["checkpoint_root"], device)
        cache_dir = out_dir / "embeddings" / model.name
        cal = config["calibration"]
        val_frames = {}
        caps = {v.get("val_max_images_per_sku") for v in config["variants"]}
        if any(v.get("val_cv_folds") for v in config["variants"]):
            caps.add(None)  # cross-validation scores held-out products with all their images
        for cap in sorted(caps, key=lambda c: (c is None, c)):
            frame = select_records(manifest, cal["split"], cal.get("max_skus"), cap)
            val_frames[cap] = frame
        largest_val = val_frames[None] if None in val_frames else max(val_frames.values(), key=len)
        val_all = embed_cached(model, largest_val, root, cache_dir, "val", config["embedding"], device, manifest_sha)
        position = pd.Series(np.arange(len(largest_val)), index=largest_val["image_path"])

        test_frames = {c["name"]: select_records(manifest, c["split"], c.get("max_skus"), c.get("max_images_per_sku"))
                       for c in config["corpora"]}
        union = pd.concat(test_frames.values()).drop_duplicates("image_path").reset_index(drop=True)
        test_all = embed_cached(model, union, root, cache_dir, "test", config["embedding"], device, manifest_sha)
        test_pos = pd.Series(np.arange(len(union)), index=union["image_path"])
        corpora = {}
        for name, frame in test_frames.items():
            idx = test_pos.loc[frame["image_path"]].to_numpy()
            corpora[name] = ({k: v[idx] for k, v in test_all.items()}, encode_labels(frame["sku_id"])[0])

        for variant in config["variants"]:
            if (model.name, variant["name"]) in done:
                continue
            variant = {**copy.deepcopy(config["clustering"]), **variant}
            if "energy" in variant["features"] and getattr(model.net, "discrimination_head", None) is None:
                continue
            if variant.get("candidate_embedding", "z_inv") not in test_all:
                continue
            frame = val_frames[variant.get("val_max_images_per_sku")]
            idx = position.loc[frame["image_path"]].to_numpy()
            val_emb = {k: v[idx] for k, v in val_all.items()}
            cv = {}
            if variant.get("val_cv_folds"):
                cv = cross_validate(variant, model, frame, val_frames[None], position, val_all, int(variant["val_cv_folds"]), seed)
            rows.extend(run_variant(variant, model, val_emb, encode_labels(frame["sku_id"])[0], corpora, seed, cv))
            pd.DataFrame(rows).to_csv(out_dir / "audit.csv", index=False)
    return pd.DataFrame(rows)
