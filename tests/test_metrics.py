import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.evaluation.metrics import clustering_metrics, expand_unassigned, open_world_metrics, recall_at_k
from src.inference.clustering import candidate_edges, graph_cluster, knn
from src.inference.export import export_clusters, folder_names


def _brute_force(true, pred):
    n = len(true)
    precision = np.mean([np.mean(true[pred == pred[i]] == true[i]) for i in range(n)])
    recall = np.mean([np.mean(pred[true == true[i]] == pred[i]) for i in range(n)])
    pairs = list(itertools.combinations(range(n), 2))
    tp = sum(true[i] == true[j] and pred[i] == pred[j] for i, j in pairs)
    pp = sum(pred[i] == pred[j] for i, j in pairs)
    ap = sum(true[i] == true[j] for i, j in pairs)
    return precision, recall, tp / pp, tp / ap


class MetricTests(unittest.TestCase):
    def test_metrics_match_brute_force(self):
        rng = np.random.default_rng(0)
        true, pred = rng.integers(0, 5, 60), rng.integers(0, 7, 60)
        m = clustering_metrics(true, pred)
        expected = _brute_force(true, pred)
        for key, value in zip(("bcubed_precision", "bcubed_recall", "pairwise_precision", "pairwise_recall"), expected):
            self.assertAlmostEqual(m[key], value)

    def test_perfect_clustering_and_unassigned_singletons(self):
        true = np.array([0, 0, 1, 1, 2])
        perfect = clustering_metrics(true, np.array([5, 5, 7, 7, 9]))
        self.assertAlmostEqual(perfect["bcubed_f1"], 1.0)
        self.assertAlmostEqual(perfect["cluster_accuracy"], 1.0)
        self.assertEqual(list(expand_unassigned(np.array([0, -1, 0, -1]))), [0, 1, 0, 2])
        self.assertAlmostEqual(clustering_metrics(true, np.array([-1] * 5))["bcubed_precision"], 1.0)


class OpenWorldMetricTests(unittest.TestCase):
    def test_error_decomposition(self):
        true = np.array([0, 0, 0, 1, 1, 2])
        pred = np.array([0, 0, 1, 1, 1, -1])  # SKU 0 split, cluster 1 mixes SKUs 0 and 1, image 5 unassigned
        m = open_world_metrics(true, pred, edges=np.array([[0, 1], [3, 4], [2, 3]]))
        self.assertAlmostEqual(m["false_merge_rate"], 0.5)   # clusters {0,1} pure, {2,3,4} mixed
        self.assertAlmostEqual(m["false_split_rate"], 0.5)   # SKU 0 split, SKU 1 whole (SKU 2 has one image)
        self.assertAlmostEqual(m["unassigned_fraction"], 1 / 6)
        self.assertAlmostEqual(m["candidate_edge_recall"], 2 / 4)  # (0,1), (3,4) of 3 + 1 same-SKU pairs
        # oracle: components {0,1}, {2}, {3,4}, {5} -> B-cubed recall (2*2/3 + 1/3 + 2*1 + 1) / 6
        self.assertAlmostEqual(m["oracle_bcubed_recall"], (4 / 3 + 1 / 3 + 2 + 1) / 6)


class OpenWorldInferenceTests(unittest.TestCase):
    def test_graph_methods_never_see_labels_or_k(self):
        import inspect

        from src.inference.pipeline import predict
        from src.inference.scoring import cluster_with_scorer

        self.assertNotIn("labels", inspect.signature(cluster_with_scorer).parameters)
        rng = np.random.default_rng(0)
        z = np.eye(3, 8)[np.repeat(np.arange(3), 4)] + 0.05 * rng.normal(size=(12, 8))
        z /= np.linalg.norm(z, axis=1, keepdims=True)

        class Model:
            name, net, has_energy = "m", type("N", (), {"discrimination_head": None})(), False

        cfg = {"k_neighbors": 4, "linkage_check": "average", "max_check_pairs": 8}
        calibration = {"weights": [10.0], "bias": -5.0, "features": ["cosine"], "threshold": 0.5}
        a, _ = predict("graph_cosine", Model, {"z_inv": z}, cfg, 0, calibration, n_true=None)
        b, _ = predict("graph_cosine", Model, {"z_inv": z}, cfg, 0, calibration, n_true=99)
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(len(np.unique(a)), 3)

    def test_calibration_split_cannot_be_a_scored_split(self):
        from src.evaluation.pipeline import evaluate_model

        config = {"data": {"root": "x"}, "output_dir": tempfile.gettempdir(), "checkpoint_root": "x", "seed": 0,
                  "clustering": {}, "methods": [], "calibration": {"split": "test"},
                  "corpora": [{"name": "t", "split": "test"}]}
        with self.assertRaises(ValueError):
            evaluate_model({"name": "never_loaded", "checkpoint": None, "backbone": {}, "data": {"image_size": 64}},
                           config, None, "cpu")


class ClusteringTests(unittest.TestCase):
    def test_graph_clustering_recovers_separated_groups(self):
        rng = np.random.default_rng(0)
        labels = np.repeat(np.arange(4), 5)
        z = np.eye(4, 16)[labels] + 0.05 * rng.normal(size=(20, 16))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        neighbors, _ = knn(z, 6)
        self.assertEqual(recall_at_k(neighbors, labels)["recall_at_1"], 1.0)
        edges = candidate_edges(neighbors)
        probs = (z[edges[:, 0]] * z[edges[:, 1]]).sum(1)
        pred = graph_cluster(20, edges, probs, 0.5, lambda i, j: (z[i] * z[j]).sum(1))
        self.assertAlmostEqual(clustering_metrics(labels, pred)["bcubed_f1"], 1.0)

    def test_folders_are_numbered_by_size_and_overwrite_is_guarded(self):
        labels = np.array([3, 3, 1, 1, 1, 7, 9])
        self.assertEqual(list(folder_names(labels, "unassigned")), ["2", "2", "1", "1", "1", "unassigned", "unassigned"])
        self.assertEqual(list(folder_names(labels, "own_folder"))[-2:], ["3", "4"])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            paths = []
            for i in range(len(labels)):
                path = tmp / "in" / f"img{i}.jpg"
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b"x")
                paths.append(path)
            out = tmp / "results" / "cluster_demo"
            summary = export_clusters(paths, labels, {}, {"overwrite": True}, out, {"model": "demo"})
            self.assertEqual((summary["clusters"], summary["unassigned_images"]), (2, 2))
            self.assertEqual(len(list((out / "1").iterdir())), 3)
            export_clusters(paths, labels, {}, {"overwrite": True}, out, {"model": "demo"})
            (out / "summary.json").unlink()
            with self.assertRaises(FileExistsError):
                export_clusters(paths, labels, {}, {"overwrite": True}, out, {"model": "demo"})


if __name__ == "__main__":
    unittest.main()
