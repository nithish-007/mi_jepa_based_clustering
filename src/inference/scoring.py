"""Pair scoring and validation calibration.

P(same | i, j) = sigmoid(w . f(i, j) + b)   with f chosen by ``features``:

    cosine          [cos(z_i, z_j)]                         (z = candidate embedding, z_inv by default)
    energy          [-E(z_dis_i, z_dis_j)]                  (EBM alone, for the ablation)
    cosine+energy   [cos(z_i, z_j), -E(z_dis_i, z_dis_j)]   (proposed)

The weights are fit with class-balanced logistic regression on kNN candidate pairs of the
validation split, and the merge threshold (and, optionally, a separate linkage threshold for
the cluster-merge check) is the one that maximises B-cubed F1 when the validation split
itself is clustered. Test labels are never used here.
"""
from __future__ import annotations

import copy
import itertools

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.evaluation.metrics import clustering_metrics, open_world_metrics
from src.inference.clustering import candidate_edges, graph_cluster, knn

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
    }
    return scorer.calibration, diagnostics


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
    return labels, {"edges": edges, "edge_probs": probs, "neighbors": neighbors}
