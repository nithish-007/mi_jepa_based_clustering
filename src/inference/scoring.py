"""Pair scoring and validation calibration.

P(same | i, j) = sigmoid(w . f(i, j) + b)   with f chosen by ``features``:

    cosine          [cos(z_i, z_j)]                         (z = candidate embedding, z_inv by default)
    energy          [-E(z_dis_i, z_dis_j)]                  (EBM alone, for the ablation)
    cosine+energy   [cos(z_i, z_j), -E(z_dis_i, z_dis_j)]   (proposed)

The weights are fit with class-balanced logistic regression on kNN candidate pairs of the
validation split, and the merge threshold (and, optionally, a separate linkage threshold for
the cluster-merge check) is the one that maximises B-cubed F1 when the validation split
itself is clustered. Test labels are never used here.

With ``merge_pass: true`` a second, cluster-level model is fitted on the same validation
clustering: each pair of first-pass clusters joined by a candidate edge is labelled "same
product" when the two clusters' majority SKUs agree, a class-balanced logistic regression is fit
on ``MERGE_FEATURES``, and the merge threshold is chosen by validation B-cubed F1 (with "no merge"
as a candidate, so the pass is switched off when it does not help on validation).
With ``merge_max_rounds: R > 1`` the merge can be repeated: features are recomputed on the merged
clusters and the same merge model is applied again, until nothing merges or R rounds are done.
The number of rounds is chosen jointly with the merge threshold on validation (fewest rounds win ties).

With ``split_pass: true`` (needs the merge pass) a purity split follows: each cluster with at least
``split_min_size`` members is cut in two by 2-means, the merge model scores the two halves, and the
cut is kept when that probability is below the split threshold. The threshold is chosen on
validation from ``split_threshold_grid``, with "no split" as a candidate that wins ties.
"""
from __future__ import annotations

import copy
import itertools

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.evaluation.metrics import clustering_metrics, open_world_metrics
from src.inference.clustering import (MERGE_FEATURES, apply_splits, candidate_edges, cluster_pair_features, graph_cluster,
                                      knn, merge_clusters, split_candidates)

FEATURE_MODES = {"cosine": ["cosine"], "energy": ["neg_energy"], "cosine+energy": ["cosine", "neg_energy"]}


def _mode_from_names(names: list[str]) -> str:
    for mode, cols in FEATURE_MODES.items():
        if list(names) == cols:
            return mode
    raise ValueError(f"Unknown calibration features {names}")


class PairScorer:
    """Scores arbitrary pairs from cached embeddings. Runs on CPU so union-find can call it cheaply.

    ``z_inv`` is the candidate embedding (kNN and the cosine feature). ``use_energy`` is the
    legacy switch (True -> cosine+energy, False -> cosine); ``features`` takes precedence.
    """

    def __init__(self, z_inv: np.ndarray, z_dis: np.ndarray | None = None, discrimination_head=None,
                 use_energy: bool | None = None, calibration: dict | None = None, features: str | None = None):
        self.z_inv = np.asarray(z_inv, dtype=np.float32)
        norms = np.linalg.norm(self.z_inv, axis=1, keepdims=True)
        if not np.allclose(norms, 1.0, atol=1e-3):  # e.g. raw pooled features
            self.z_inv = self.z_inv / np.clip(norms, 1e-12, None)
        if features is None:
            features = "cosine+energy" if use_energy is None or use_energy else "cosine"
        if calibration is not None and calibration.get("features"):
            features = _mode_from_names(calibration["features"])
        if features not in FEATURE_MODES:
            raise ValueError(f"features must be one of {list(FEATURE_MODES)}, got {features!r}")
        has_energy = z_dis is not None and discrimination_head is not None
        if "energy" in features and not has_energy:
            if use_energy is None and features == "cosine+energy" and calibration is None:
                features = "cosine"  # legacy default for models without an energy head
            else:
                raise ValueError(f"features={features!r} needs z_dis and a discrimination head")
        self.mode = features
        self.use_energy = "energy" in features
        if self.use_energy:
            self.z_dis = torch.as_tensor(np.asarray(z_dis, dtype=np.float32))
            self.head = copy.deepcopy(discrimination_head).cpu().float().eval()
        self.calibration = calibration

    @property
    def feature_names(self) -> list[str]:
        return FEATURE_MODES[self.mode]

    @torch.inference_mode()
    def energy(self, i: np.ndarray, j: np.ndarray, chunk: int = 65536) -> np.ndarray:
        out = []
        for start in range(0, len(i), chunk):
            a = self.z_dis[i[start : start + chunk]]
            b = self.z_dis[j[start : start + chunk]]
            out.append(self.head.energy(a, b).numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def cosine(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return (self.z_inv[i] * self.z_inv[j]).sum(axis=1)

    def features(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        cols = []
        if "cosine" in self.feature_names:
            cols.append(self.cosine(i, j))
        if "neg_energy" in self.feature_names:
            cols.append(-self.energy(i, j))
        return np.stack(cols, axis=1)

    def prob(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        if self.calibration is None:
            raise RuntimeError("PairScorer has no calibration. Fit one on validation first.")
        logits = self.features(i, j) @ np.asarray(self.calibration["weights"]) + self.calibration["bias"]
        return 1.0 / (1.0 + np.exp(-logits))


def _cluster(scorer: PairScorer, n: int, edges: np.ndarray, probs: np.ndarray, threshold: float,
             linkage_threshold: float | None, cfg: dict, seed: int) -> np.ndarray:
    return graph_cluster(n, edges, probs, float(threshold), scorer.prob, cfg.get("linkage_check", "average"),
                         int(cfg.get("max_check_pairs", 32)), seed, linkage_threshold=linkage_threshold)


def fit_calibration(scorer: PairScorer, labels: np.ndarray, cfg: dict, seed: int = 0) -> tuple[dict, dict]:
    """Fit pair weights and merge threshold(s) on labelled *validation* embeddings."""
    neighbors, _ = knn(scorer.z_inv, cfg["k_neighbors"])
    edges = candidate_edges(neighbors, cfg.get("mutual", False))
    feats = scorer.features(edges[:, 0], edges[:, 1])
    same = (labels[edges[:, 0]] == labels[edges[:, 1]]).astype(int)
    if same.min() == same.max():
        raise RuntimeError("Validation candidate pairs are all positive or all negative; cannot calibrate.")
    model = LogisticRegression(class_weight="balanced", max_iter=1000).fit(feats, same)
    scorer.calibration = {
        "weights": model.coef_[0].tolist(),
        "bias": float(model.intercept_[0]),
        "features": scorer.feature_names,
        "k_neighbors": int(cfg["k_neighbors"]),
        "mutual": bool(cfg.get("mutual", False)),
        "linkage_check": cfg.get("linkage_check", "average"),
    }
    probs = scorer.prob(edges[:, 0], edges[:, 1])
    grid = [float(t) for t in cfg["threshold_grid"]]
    linkage_grid = cfg.get("linkage_threshold_grid")
    if linkage_grid and cfg.get("linkage_check", "average") == "average":
        combos = [(t, float(tl)) for t, tl in itertools.product(grid, linkage_grid) if float(tl) <= t]
    else:
        combos = [(t, None) for t in grid]
    sweep = []
    for threshold, linkage_threshold in combos:
        pred = _cluster(scorer, len(labels), edges, probs, threshold, linkage_threshold, cfg, seed)
        sweep.append({"threshold": threshold, "linkage_threshold": linkage_threshold, **clustering_metrics(labels, pred)})
    best = max(sweep, key=lambda row: row["bcubed_f1"])  # first maximum: deterministic
    scorer.calibration["threshold"] = best["threshold"]
    scorer.calibration["linkage_threshold"] = best["linkage_threshold"]
    scorer.calibration["threshold_at_grid_edge"] = bool(best["threshold"] in (min(grid), max(grid)))
    best_pred = _cluster(scorer, len(labels), edges, probs, best["threshold"], best["linkage_threshold"], cfg, seed)
    merge_diag = {}
    if cfg.get("merge_pass"):
        merge_cal, merge_diag, merged = _fit_merge(scorer, labels, best_pred, edges, probs, cfg, seed)
        scorer.calibration["merge"] = merge_cal
        if merge_cal["threshold"] is not None:
            best = {**best, **clustering_metrics(labels, merged)}
            best_pred = merged
        if cfg.get("split_pass"):
            split_cal, split_diag, split = _fit_split(scorer, labels, best_pred, edges, probs, merge_cal, cfg, seed)
            scorer.calibration["split"] = split_cal
            merge_diag.update(split_diag)
            if split_cal["threshold"] is not None:
                best = {**best, **clustering_metrics(labels, split)}
                best_pred = split
    diagnostics = {
        "candidate_pairs": int(len(edges)),
        "candidate_positive_rate": float(same.mean()),
        "candidate_recall_of_positives": _candidate_recall(labels, edges),
        "pair_auc": float(roc_auc_score(same, probs)),
        "pair_auc_cosine_only": float(roc_auc_score(same, scorer.cosine(edges[:, 0], edges[:, 1]))),
        "threshold_sweep": sweep,
        "best": {**best, **open_world_metrics(labels, best_pred, edges)},
        "edge_probs": probs,
        "edge_same": same,
        "edge_features": feats,
        "neighbors": neighbors,
        **merge_diag,
    }
    return scorer.calibration, diagnostics


def _merge_probs(merge_cal: dict, features: np.ndarray) -> np.ndarray:
    logits = features @ np.asarray(merge_cal["weights"]) + merge_cal["bias"]
    return 1.0 / (1.0 + np.exp(-logits))


def _merge_round(scorer: PairScorer, labels: np.ndarray, edges: np.ndarray, probs: np.ndarray, merge_cal: dict,
                 threshold: float, cfg: dict, seed: int) -> np.ndarray:
    """One cluster-level merge round on the current clustering. Label-free."""
    pairs, feats = cluster_pair_features(labels, edges, probs, scorer.z_inv, scorer.prob,
                                         int(cfg.get("max_check_pairs", 32)), seed)
    if len(pairs) == 0:
        return labels
    return merge_clusters(labels, pairs, _merge_probs(merge_cal, feats), threshold)


def apply_merge(scorer: PairScorer, labels: np.ndarray, edges: np.ndarray, probs: np.ndarray, merge_cal: dict,
                cfg: dict, seed: int = 0) -> np.ndarray:
    """Apply a frozen merge calibration: ``rounds`` rounds (default 1), stopping early at a fixed point."""
    for _ in range(int(merge_cal.get("rounds", 1))):
        merged = _merge_round(scorer, labels, edges, probs, merge_cal, merge_cal["threshold"], cfg, seed)
        if merged.max() == labels.max():  # nothing merged: later rounds would be identical
            break
        labels = merged
    return labels


def _fit_merge(scorer: PairScorer, labels: np.ndarray, base_pred: np.ndarray, edges: np.ndarray, probs: np.ndarray,
               cfg: dict, seed: int) -> tuple[dict, dict, np.ndarray]:
    """Cluster-level merge model, threshold and number of rounds, fitted on the labelled validation clustering.

    The merge model is fitted once, on the cluster pairs of the first-pass clustering; later rounds
    reuse it on features recomputed from the merged clusters.
    """
    pairs, feats = cluster_pair_features(base_pred, edges, probs, scorer.z_inv, scorer.prob,
                                         int(cfg.get("max_check_pairs", 32)), seed)
    off = {"weights": None, "bias": None, "features": MERGE_FEATURES, "threshold": None, "rounds": 0}
    base = clustering_metrics(labels, base_pred)
    sweep = [{"merge_threshold": None, **base}]
    if len(pairs) == 0:
        return off, {"merge_sweep": sweep, "merge_pairs": 0}, base_pred
    majority = pd.Series(labels).groupby(base_pred).agg(lambda s: s.value_counts().idxmax()).to_numpy()
    same = (majority[pairs[:, 0]] == majority[pairs[:, 1]]).astype(int)
    diag = {"merge_pairs": int(len(pairs)), "merge_positive_rate": float(same.mean()), "merge_sweep": sweep}
    if same.min() == same.max():
        return off, diag, base_pred
    model = LogisticRegression(class_weight="balanced", max_iter=1000).fit(feats, same)
    merge_cal = {"weights": model.coef_[0].tolist(), "bias": float(model.intercept_[0]), "features": MERGE_FEATURES}
    mprobs = _merge_probs(merge_cal, feats)
    diag["merge_pair_auc"] = float(roc_auc_score(same, mprobs))
    sweep[0]["merge_rounds"] = 0
    max_rounds = max(1, int(cfg.get("merge_max_rounds", 1)))
    preds = {}
    for t in [float(t) for t in cfg.get("merge_threshold_grid", [0.5, 0.6, 0.7, 0.8, 0.9, 0.95])]:
        current = merge_clusters(base_pred, pairs, mprobs, t)  # round 1 reuses the fitted features
        for r in range(1, max_rounds + 1):
            if r > 1:
                merged = _merge_round(scorer, current, edges, probs, merge_cal, t, cfg, seed)
                if merged.max() == current.max():  # fixed point: more rounds change nothing
                    break
                current = merged
            preds[(t, r)] = current
            sweep.append({"merge_threshold": t, "merge_rounds": r, **clustering_metrics(labels, current)})
    best = max(sweep, key=lambda row: row["bcubed_f1"])  # first maximum: "no merge", then fewest rounds win ties
    merge_cal["threshold"] = best["merge_threshold"]
    merge_cal["rounds"] = best["merge_rounds"]
    merged = base_pred if best["merge_threshold"] is None else preds[(best["merge_threshold"], best["merge_rounds"])]
    return merge_cal, diag, merged


def _split_proposals(scorer: PairScorer, labels: np.ndarray, edges: np.ndarray, probs: np.ndarray, merge_cal: dict,
                     cfg: dict, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Proposed 2-way splits and, per split, the merge model's P(same) for its two halves. Label-free."""
    refined, parents = split_candidates(labels, scorer.z_inv, int(cfg.get("split_min_size", 4)), seed)
    if len(parents) == 0:
        return refined, parents, np.zeros(0)
    pairs, feats = cluster_pair_features(refined, edges, probs, scorer.z_inv, scorer.prob,
                                         int(cfg.get("max_check_pairs", 32)), seed)
    lookup = dict(zip(map(tuple, pairs.tolist()), _merge_probs(merge_cal, feats)))
    # halves with no candidate edge between them cannot be judged: keep them together (P = 1)
    return refined, parents, np.array([lookup.get((int(c), int(n)), 1.0) for c, n in parents])


def apply_split(scorer: PairScorer, labels: np.ndarray, edges: np.ndarray, probs: np.ndarray, merge_cal: dict,
                split_cal: dict, cfg: dict, seed: int = 0) -> np.ndarray:
    """Apply a frozen split calibration (after the merge pass)."""
    refined, parents, half_prob = _split_proposals(scorer, labels, edges, probs, merge_cal,
                                                   {**cfg, "split_min_size": split_cal.get("min_size", 4)}, seed)
    if len(parents) == 0:
        return labels
    return apply_splits(labels, refined, parents, half_prob < split_cal["threshold"])


def _fit_split(scorer: PairScorer, labels: np.ndarray, pred: np.ndarray, edges: np.ndarray, probs: np.ndarray,
               merge_cal: dict, cfg: dict, seed: int) -> tuple[dict, dict, np.ndarray]:
    """Split threshold on the labelled validation clustering; "no split" is a candidate and wins ties."""
    min_size = int(cfg.get("split_min_size", 4))
    off = {"threshold": None, "min_size": min_size}
    sweep = [{"split_threshold": None, "splits": 0, **clustering_metrics(labels, pred)}]
    if merge_cal.get("weights") is None:  # the split reuses the merge model
        return off, {"split_sweep": sweep, "split_candidates": 0}, pred
    refined, parents, half_prob = _split_proposals(scorer, pred, edges, probs, merge_cal, cfg, seed)
    diag = {"split_sweep": sweep, "split_candidates": int(len(parents))}
    if len(parents) == 0:
        return off, diag, pred
    preds = {}
    for t in [float(t) for t in cfg.get("split_threshold_grid", [0.05, 0.1, 0.2, 0.3, 0.4, 0.5])]:
        keep = half_prob < t
        preds[t] = apply_splits(pred, refined, parents, keep)
        sweep.append({"split_threshold": t, "splits": int(keep.sum()), **clustering_metrics(labels, preds[t])})
    best = max(sweep, key=lambda row: row["bcubed_f1"])  # first maximum: "no split" wins ties
    split_cal = {**off, "threshold": best["split_threshold"]}
    return split_cal, diag, pred if best["split_threshold"] is None else preds[best["split_threshold"]]


def _candidate_recall(labels: np.ndarray, edges: np.ndarray) -> float:
    """Fraction of all same-product pairs that kNN proposes at all (the ceiling for pair recall)."""
    sizes = np.bincount(np.unique(labels, return_inverse=True)[1]).astype(np.float64)
    total = (sizes * (sizes - 1) / 2).sum()
    found = float((labels[edges[:, 0]] == labels[edges[:, 1]]).sum())
    return found / total if total else 1.0


def cluster_with_scorer(scorer: PairScorer, cfg: dict, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Label-free clustering with a frozen calibration. Uses the calibration's own k / mutual when stored."""
    cal = scorer.calibration
    k = int(cal.get("k_neighbors", cfg["k_neighbors"]))
    mutual = bool(cal.get("mutual", cfg.get("mutual", False)))
    neighbors, _ = knn(scorer.z_inv, k)
    edges = candidate_edges(neighbors, mutual)
    probs = scorer.prob(edges[:, 0], edges[:, 1])
    labels = _cluster(scorer, len(scorer.z_inv), edges, probs, cal["threshold"], cal.get("linkage_threshold"),
                      {**cfg, "linkage_check": cal.get("linkage_check", cfg.get("linkage_check", "average"))}, seed)
    merge = cal.get("merge") or {}
    if merge.get("threshold") is not None:
        labels = apply_merge(scorer, labels, edges, probs, merge, cfg, seed)
    split = cal.get("split") or {}
    if split.get("threshold") is not None and merge.get("weights") is not None:
        labels = apply_split(scorer, labels, edges, probs, merge, split, cfg, seed)
    return labels, {"edges": edges, "edge_probs": probs, "neighbors": neighbors}
