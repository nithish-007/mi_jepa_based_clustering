"""Clustering methods behind one interface, shared by evaluation and the folder export.

graph          kNN candidates + calibrated P(same) from cosine and energy + union-find  (proposed)
graph_cosine   same graph, but P(same) from cosine only                                 (ablation: no EBM)
graph_energy   same graph, but P(same) from the energy only                             (ablation: EBM alone)
graph_merge    graph + cluster-level merge pass calibrated on validation                (against over-segmentation)
graph_merge_split  graph_merge + purity split of mixed clusters, calibrated on validation (against false merges)
hdbscan        density clustering on z_inv                                              (baseline)
kmeans_oracle  k-means given the true number of products         (DIAGNOSTIC ONLY: not open-world)

All graph methods share the candidate policy (kNN on ``clustering.candidate_embedding``, z_inv by
default) so that only the pair score differs between them. None of them sees labels or K.
"""
from __future__ import annotations

import numpy as np

from src.inference.clustering import hdbscan_cluster, kmeans_cluster
from src.inference.embedding import LoadedModel
from src.inference.scoring import PairScorer, cluster_with_scorer, fit_calibration

GRAPH_FEATURES = {"graph": "cosine+energy", "graph_cosine": "cosine", "graph_energy": "energy",
                  "graph_merge": "cosine+energy", "graph_merge_split": "cosine+energy"}
MERGE_METHODS = {"graph_merge", "graph_merge_split"}
SPLIT_METHODS = {"graph_merge_split"}
GRAPH_METHODS = tuple(GRAPH_FEATURES)


def supports(method: str, model: LoadedModel) -> bool:
    return "energy" not in GRAPH_FEATURES.get(method, "") or model.has_energy


def make_scorer(method: str, model: LoadedModel, embeddings: dict, calibration: dict | None = None,
                candidate_embedding: str = "z_inv") -> PairScorer:
    features = GRAPH_FEATURES[method]
    head = model.net.discrimination_head if "energy" in features else None
    z = embeddings.get(candidate_embedding)
    if z is None:
        raise KeyError(f"clustering.candidate_embedding={candidate_embedding!r} is not available for {model.name}")
    return PairScorer(z, embeddings.get("z_dis"), head, features=features, calibration=calibration)


def calibrate(method: str, model: LoadedModel, val_embeddings: dict, val_labels: np.ndarray, cfg: dict, seed: int):
    scorer = make_scorer(method, model, val_embeddings, candidate_embedding=cfg.get("candidate_embedding", "z_inv"))
    return fit_calibration(scorer, val_labels, {**cfg, "merge_pass": method in MERGE_METHODS,
                                                 "split_pass": method in SPLIT_METHODS}, seed)


def predict(method: str, model: LoadedModel, embeddings: dict, cfg: dict, seed: int,
            calibration: dict | None = None, n_true: int | None = None) -> tuple[np.ndarray, dict]:
    """Cluster labels for one corpus. ``-1`` means unassigned (scored as a singleton).

    ``n_true`` is consumed by ``kmeans_oracle`` only; open-world methods never receive it.
    """
    if method in GRAPH_METHODS:
        scorer = make_scorer(method, model, embeddings, calibration, cfg.get("candidate_embedding", "z_inv"))
        return cluster_with_scorer(scorer, cfg, seed)
    if method == "hdbscan":
        return hdbscan_cluster(embeddings["z_inv"], cfg.get("hdbscan", {})), {}
    if method == "kmeans_oracle":
        if n_true is None:
            raise ValueError("kmeans_oracle needs the true number of products")
        return kmeans_cluster(embeddings["z_inv"], n_true, seed), {}
    raise ValueError(f"Unknown clustering method {method!r}")
