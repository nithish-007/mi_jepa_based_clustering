"""Open-world clustering: the number of products is never given.

graph method:
  1. kNN on z_inv proposes candidate pairs (cheap, high recall).
  2. A calibrated pair scorer turns (cosine, energy) into P(same product).
  3. Pairs above the threshold are merged in descending probability with union-find.
     With ``linkage_check: average`` a merge of two existing clusters is accepted only if
     sampled cross pairs also score above the threshold, which stops long chains.
  Items that never merge stay singletons.
  4. Optional cluster-level merge pass (``merge_pass``): every pair of first-pass clusters joined
     by at least one candidate edge is described by cluster-level features
     (``MERGE_FEATURES``), scored by a second calibrated model, and merged with union-find
     (again with an average-linkage check, now over fragment pairs). It targets
     over-segmentation: fragments of one product that are linked by a few strong edges but
     fail the image-level average-linkage check. With several rounds (``merge_max_rounds``) the
     features are recomputed on the merged clusters and the pass repeats until nothing merges.
  5. Optional purity split (``split_pass``, after the merge pass): every cluster with at least
     ``split_min_size`` members is cut in two by 2-means, and the cut is kept when the calibrated
     merge model, applied to the two halves, says they would *not* be merged (P < split threshold).
     It targets false merges: two products joined into one cluster.
"""
from __future__ import annotations

import faiss
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans

MERGE_FEATURES = ["max_edge_logit", "mean_edge_logit", "log_edge_density", "centroid_cosine", "avg_link_logit"]
from sklearn.decomposition import PCA


def knn(z: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine kNN on L2-normalised rows. Returns ``(neighbors, similarities)`` without self."""
    z = np.ascontiguousarray(z, dtype=np.float32)
    k = min(int(k), len(z) - 1)
    index = faiss.IndexFlatIP(z.shape[1])
    index.add(z)
    sims, neighbors = index.search(z, k + 1)
    keep = neighbors != np.arange(len(z))[:, None]
    neighbors = np.stack([row[mask][:k] for row, mask in zip(neighbors, keep)])
    sims = np.stack([row[mask][:k] for row, mask in zip(sims, keep)])
    return neighbors, sims


def candidate_edges(neighbors: np.ndarray, mutual: bool = False) -> np.ndarray:
    """Unique undirected ``(i, j)`` pairs with ``i < j`` from a kNN table."""
    n, k = neighbors.shape
    src = np.repeat(np.arange(n), k)
    dst = neighbors.reshape(-1)
    edges = np.stack([np.minimum(src, dst), np.maximum(src, dst)], axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    if mutual:
        edges = edges[counts > 1]
    return edges


class _UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)
        self.members = {i: [i] for i in range(n)}

    def find(self, i: int) -> int:
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:
            self.parent[i], i = root, self.parent[i]
        return root

    def union(self, a: int, b: int) -> None:
        if len(self.members[a]) < len(self.members[b]):
            a, b = b, a
        self.parent[b] = a
        self.members[a].extend(self.members.pop(b))


def graph_cluster(n: int, edges: np.ndarray, probs: np.ndarray, threshold: float, pair_prob=None,
                  linkage_check: str = "average", max_check_pairs: int = 32, seed: int = 0,
                  linkage_threshold: float | None = None) -> np.ndarray:
    """Labels ``0..C-1`` (singletons included). ``pair_prob(i_idx, j_idx)`` scores arbitrary pairs.

    An edge is a merge candidate when its probability is >= ``threshold``. With
    ``linkage_check: average`` the merge of two multi-image clusters is accepted only if the mean
    probability of sampled cross pairs is >= ``linkage_threshold`` (default: ``threshold``), so one
    bad edge cannot chain two clusters together. Edges are visited in descending probability with a
    stable sort and a seeded sampler, so the result is deterministic. No labels are used.
    """
    if linkage_check not in ("average", "single"):
        raise ValueError(f"linkage_check must be average or single, got {linkage_check!r}")
    link_t = threshold if linkage_threshold is None else float(linkage_threshold)
    rng = np.random.default_rng(seed)
    forest = _UnionFind(n)
    order = np.argsort(-probs, kind="stable")
    for e in order:
        if probs[e] < threshold:
            break
        a, b = forest.find(int(edges[e, 0])), forest.find(int(edges[e, 1]))
        if a == b:
            continue
        left, right = forest.members[a], forest.members[b]
        if linkage_check == "average" and pair_prob is not None and len(left) * len(right) > 1:
            m = min(max_check_pairs, len(left) * len(right))
            i = rng.choice(left, m)
            j = rng.choice(right, m)
            if pair_prob(i, j).mean() < link_t:
                continue
        forest.union(a, b)
    roots = np.array([forest.find(i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def cluster_pair_features(labels: np.ndarray, edges: np.ndarray, probs: np.ndarray, z: np.ndarray, pair_prob,
                          max_check_pairs: int = 32, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Features of every pair of clusters joined by at least one candidate edge. Label-free.

    ``labels`` are first-pass cluster ids ``0..C-1``; ``z`` is the (unit-norm) candidate embedding.
    Returns ``(pairs, features)`` with ``pairs[:, 0] < pairs[:, 1]`` and columns ``MERGE_FEATURES``:
    max / mean logit of the cross edges, log(1 + cross edges / smaller cluster size), cosine of the
    two cluster centroids, and the logit of the mean P(same) over ``max_check_pairs`` sampled
    cross pairs (the image-level average linkage).
    """
    labels = np.asarray(labels)
    a, b = labels[edges[:, 0]], labels[edges[:, 1]]
    cross = a != b
    if not cross.any():
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0, len(MERGE_FEATURES)))
    frame = pd.DataFrame({"lo": np.minimum(a, b)[cross], "hi": np.maximum(a, b)[cross], "logit": _logit(probs[cross])})
    grouped = frame.groupby(["lo", "hi"], sort=True)["logit"].agg(["max", "mean", "size"]).reset_index()
    pairs = grouped[["lo", "hi"]].to_numpy(dtype=np.int64)
    sizes = np.bincount(labels)
    density = np.log1p(grouped["size"].to_numpy() / np.minimum(sizes[pairs[:, 0]], sizes[pairs[:, 1]]))

    z = np.asarray(z, dtype=np.float64)
    centroids = np.zeros((len(sizes), z.shape[1]))
    np.add.at(centroids, labels, z)
    centroids /= np.clip(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12, None)
    centroid_cos = (centroids[pairs[:, 0]] * centroids[pairs[:, 1]]).sum(axis=1)

    rng = np.random.default_rng(seed)
    members = np.split(np.argsort(labels, kind="stable"), np.cumsum(sizes)[:-1])
    m = int(max_check_pairs)
    left = np.concatenate([rng.choice(members[x], m) for x in pairs[:, 0]])
    right = np.concatenate([rng.choice(members[y], m) for y in pairs[:, 1]])
    avg_link = _logit(pair_prob(left, right).reshape(len(pairs), m).mean(axis=1))
    features = np.stack([grouped["max"].to_numpy(), grouped["mean"].to_numpy(), density, centroid_cos, avg_link], axis=1)
    return pairs, features


def merge_clusters(labels: np.ndarray, pairs: np.ndarray, merge_probs: np.ndarray, threshold: float) -> np.ndarray:
    """Second-pass union-find over first-pass clusters. Label-free.

    Cluster pairs are visited in descending ``merge_probs``; a pair is merged when its probability is
    >= ``threshold`` and, if either side already holds several fragments, the mean probability over
    all scored fragment pairs between the two sides is >= ``threshold`` too (average linkage at the
    cluster level, so one strong pair cannot chain two products).
    """
    labels = np.asarray(labels)
    n = int(labels.max()) + 1 if len(labels) else 0
    forest = _UnionFind(n)
    lookup = {(int(x), int(y)): float(p) for (x, y), p in zip(pairs, merge_probs)}
    for e in np.argsort(-np.asarray(merge_probs), kind="stable"):
        if merge_probs[e] < threshold:
            break
        ra, rb = forest.find(int(pairs[e, 0])), forest.find(int(pairs[e, 1]))
        if ra == rb:
            continue
        left, right = forest.members[ra], forest.members[rb]
        if len(left) * len(right) > 1:
            scored = [lookup[(min(x, y), max(x, y))] for x in left for y in right if (min(x, y), max(x, y)) in lookup]
            if np.mean(scored) < threshold:
                continue
        forest.union(ra, rb)
    roots = np.array([forest.find(c) for c in range(n)])
    return np.unique(roots, return_inverse=True)[1][labels]


def split_candidates(labels: np.ndarray, z: np.ndarray, min_size: int = 4, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Propose one 2-way split of every cluster with at least ``min_size`` members. Label-free.

    Each eligible cluster is cut by seeded 2-means on its (unit-norm) embeddings. The larger half keeps
    the cluster id and the smaller half gets a new id ``>= C``. Returns ``(refined, parents)``: the refined
    labels with every proposed split applied and the ``(cluster, new id)`` pairs. Whether a split is
    kept is decided elsewhere (by the calibrated merge model run in reverse).
    """
    import warnings

    labels = np.asarray(labels)
    refined = labels.copy()
    n_clusters = int(labels.max()) + 1 if len(labels) else 0
    sizes = np.bincount(labels, minlength=n_clusters)
    members = np.split(np.argsort(labels, kind="stable"), np.cumsum(sizes)[:-1])
    z = np.asarray(z, dtype=np.float32)
    parents, next_id = [], n_clusters
    for c in np.flatnonzero(sizes >= max(2, int(min_size))):
        idx = members[c]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # duplicate points: fewer distinct points than clusters
            assign = KMeans(2, n_init=3, random_state=seed).fit_predict(z[idx])
        if assign.min() == assign.max():
            continue
        minority = 1 if (assign == 1).sum() <= (assign == 0).sum() else 0
        refined[idx[assign == minority]] = next_id
        parents.append((int(c), next_id))
        next_id += 1
    return refined, np.asarray(parents, dtype=np.int64).reshape(-1, 2)


def apply_splits(labels: np.ndarray, refined: np.ndarray, parents: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Labels ``0..K-1`` with the proposed splits ``parents[keep]`` applied and the others undone."""
    out = np.asarray(labels).copy()
    new_ids = parents[np.asarray(keep, dtype=bool), 1]
    mask = np.isin(refined, new_ids)
    out[mask] = refined[mask]
    return np.unique(out, return_inverse=True)[1]


def hdbscan_cluster(z: np.ndarray, cfg: dict) -> np.ndarray:
    """HDBSCAN baseline. Noise points (-1) are returned as -1 and scored as singletons."""
    x = np.asarray(z, dtype=np.float32)
    if cfg.get("pca_dim") and x.shape[1] > int(cfg["pca_dim"]):
        x = PCA(int(cfg["pca_dim"]), random_state=0).fit_transform(x)
    return HDBSCAN(min_cluster_size=int(cfg.get("min_cluster_size", 2)), min_samples=cfg.get("min_samples"),
                   metric="euclidean", copy=False).fit_predict(x)


def kmeans_cluster(z: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Diagnostic only: uses the true number of products, which open-world clustering never has."""
    return KMeans(n_clusters=int(k), n_init=3, random_state=seed).fit_predict(np.asarray(z, dtype=np.float32))
