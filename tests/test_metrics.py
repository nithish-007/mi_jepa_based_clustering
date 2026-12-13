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

    def test_merge_clusters_joins_fragments_but_does_not_chain(self):
        from src.inference.clustering import merge_clusters

        fragments = np.repeat(np.arange(4), 2)
        pairs = np.array([[0, 1], [1, 2], [2, 3]])
        pred = merge_clusters(fragments, pairs, np.array([0.9, 0.6, 0.9]), 0.8)
        self.assertEqual(len(np.unique(pred)), 2)  # 0+1 and 2+3; the weak 1-2 link is not used
        self.assertEqual(pred[0], pred[2])
        # {0,1} + {2}: the strong 1-2 pair alone would merge; a weak 0-2 pair vetoes it (average linkage)
        pairs = np.array([[0, 1], [1, 2], [0, 2]])
        chained = merge_clusters(fragments[:6], pairs, np.array([0.9, 0.85, 0.1]), 0.8)
        self.assertEqual(len(np.unique(chained)), 2)
        self.assertNotEqual(chained[0], chained[4])

    def test_merge_pass_is_fitted_on_validation_and_never_worse_there(self):
        import inspect

        from src.inference.scoring import PairScorer, cluster_with_scorer, fit_calibration

        rng = np.random.default_rng(0)
        products, views, per_view = 6, 2, 8
        product = np.repeat(np.arange(products), views * per_view)
        view = np.repeat(np.arange(products * views), per_view)
        z = np.eye(products, 32)[product] + 0.9 * np.eye(products * views, 32, k=products)[view] \
            + 0.08 * rng.normal(size=(len(product), 32))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        cfg = {"k_neighbors": 20, "linkage_check": "average", "max_check_pairs": 16,
               "threshold_grid": [0.97], "merge_pass": True, "merge_threshold_grid": [0.3, 0.5, 0.7, 0.9]}
        # a strict first pass splits every product into its two views; the merge pass must rejoin them
        cal, diag = fit_calibration(PairScorer(z, features="cosine"), product, cfg)
        base = diag["merge_sweep"][0]
        self.assertIsNone(base["merge_threshold"])
        self.assertLess(base["bcubed_f1"], 0.8)
        self.assertIsNotNone(cal["merge"]["threshold"])
        self.assertGreater(diag["best"]["bcubed_f1"], base["bcubed_f1"])
        # when the first pass is already right the pass switches itself off ("no merge" wins ties)
        easy, _ = fit_calibration(PairScorer(z, features="cosine"), product, {**cfg, "threshold_grid": [0.5]})
        self.assertIsNone(easy["merge"]["threshold"])
        self.assertNotIn("labels", inspect.signature(cluster_with_scorer).parameters)
        test = PairScorer(z, features="cosine", calibration=cal)
        pred, _ = cluster_with_scorer(test, cfg)
        again, _ = cluster_with_scorer(PairScorer(z, features="cosine", calibration=cal), cfg)
        self.assertTrue(np.array_equal(pred, again))  # deterministic
        self.assertAlmostEqual(clustering_metrics(product, pred)["bcubed_f1"], diag["best"]["bcubed_f1"], places=6)
        self.assertEqual(cal["merge"]["rounds"], 1)  # default: one round, as before

    def test_merge_rounds_are_chosen_on_validation_and_reproduced_frozen(self):
        from src.inference.scoring import PairScorer, apply_merge, cluster_with_scorer, fit_calibration

        rng = np.random.default_rng(1)
        products, views, per_view = 5, 4, 6
        product = np.repeat(np.arange(products), views * per_view)
        view = np.repeat(np.arange(products * views), per_view)
        z = np.eye(products, 48)[product] + 1.1 * np.eye(products * views, 48, k=products)[view] \
            + 0.08 * rng.normal(size=(len(product), 48))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        cfg = {"k_neighbors": 30, "linkage_check": "average", "max_check_pairs": 16,
               "threshold_grid": [0.97], "merge_pass": True, "merge_threshold_grid": [0.5, 0.7, 0.9]}
        one, d1 = fit_calibration(PairScorer(z, features="cosine"), product, cfg)
        many, dm = fit_calibration(PairScorer(z, features="cosine"), product, {**cfg, "merge_max_rounds": 4})
        # the multi-round sweep contains every one-round candidate, so it is never worse on validation
        self.assertGreaterEqual(dm["best"]["bcubed_f1"], d1["best"]["bcubed_f1"])
        self.assertIn(many["merge"]["rounds"], (1, 2, 3, 4))
        self.assertTrue(all(r["merge_rounds"] <= 4 for r in dm["merge_sweep"]))
        pred, _ = cluster_with_scorer(PairScorer(z, features="cosine", calibration=many), cfg)
        self.assertAlmostEqual(clustering_metrics(product, pred)["bcubed_f1"], dm["best"]["bcubed_f1"], places=6)
        # at a fixed point extra rounds change nothing
        scorer = PairScorer(z, features="cosine", calibration=many)
        from src.inference.clustering import candidate_edges, knn
        edges = candidate_edges(knn(scorer.z_inv, 30)[0])
        probs = scorer.prob(edges[:, 0], edges[:, 1])
        fixed = apply_merge(scorer, pred, edges, probs, {**many["merge"], "rounds": 10}, cfg)
        self.assertTrue(np.array_equal(apply_merge(scorer, fixed, edges, probs, {**many["merge"], "rounds": 3}, cfg), fixed))

    def test_split_candidates_cut_a_mixed_cluster_and_splits_can_be_undone(self):
        from src.inference.clustering import apply_splits, split_candidates

        rng = np.random.default_rng(2)
        z = np.concatenate([np.eye(8)[0] + 0.05 * rng.normal(size=(10, 8)), np.eye(8)[1] + 0.05 * rng.normal(size=(6, 8)),
                            np.eye(8)[2] + 0.05 * rng.normal(size=(3, 8))])
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        labels = np.array([0] * 16 + [1] * 3)  # cluster 0 mixes two products; cluster 1 is too small to split
        refined, parents = split_candidates(labels, z, min_size=4)
        self.assertEqual(parents.tolist(), [[0, 2]])
        self.assertTrue((refined[:10] == 0).all() and (refined[10:16] == 2).all())  # larger half keeps the id
        self.assertTrue(np.array_equal(apply_splits(labels, refined, parents, [False]), labels))
        self.assertEqual(len(np.unique(apply_splits(labels, refined, parents, [True]))), 3)

    def test_split_pass_is_calibrated_on_validation_and_reproduced_frozen(self):
        from src.inference.scoring import PairScorer, cluster_with_scorer, fit_calibration

        rng = np.random.default_rng(0)
        products, views, per_view = 6, 2, 8
        product = np.repeat(np.arange(products), views * per_view)
        view = np.repeat(np.arange(products * views), per_view)
        z = np.eye(products, 32)[product] + 0.9 * np.eye(products * views, 32, k=products)[view] \
            + 0.08 * rng.normal(size=(len(product), 32))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        cfg = {"k_neighbors": 20, "linkage_check": "average", "max_check_pairs": 16, "threshold_grid": [0.97],
               "merge_pass": True, "merge_threshold_grid": [0.3, 0.5, 0.7], "split_pass": True,
               "split_threshold_grid": [0.05, 0.2, 0.5]}
        merged, dm = fit_calibration(PairScorer(z, features="cosine"), product, {**cfg, "split_pass": False})
        cal, diag = fit_calibration(PairScorer(z, features="cosine"), product, cfg)
        self.assertIn("split", cal)
        self.assertIsNone(diag["split_sweep"][0]["split_threshold"])
        self.assertGreaterEqual(diag["best"]["bcubed_f1"], dm["best"]["bcubed_f1"])  # "no split" is a candidate
        pred, _ = cluster_with_scorer(PairScorer(z, features="cosine", calibration=cal), cfg)
        again, _ = cluster_with_scorer(PairScorer(z, features="cosine", calibration=cal), cfg)
        self.assertTrue(np.array_equal(pred, again))
        self.assertAlmostEqual(clustering_metrics(product, pred)["bcubed_f1"], diag["best"]["bcubed_f1"], places=6)

    def test_tta_views_are_deterministic_crops_of_the_same_size(self):
        import torch

        from src.inference.embedding import tta_views

        images = torch.arange(2 * 3 * 14 * 14, dtype=torch.float32).reshape(2, 3, 14, 14)
        self.assertEqual(len(tta_views(images, None)), 1)
        self.assertIs(tta_views(images, None)[0], images)  # no augmentation: the batch is untouched
        views = tta_views(images, {"scale": 0.5, "crops": ["center", "tl", "tr", "bl", "br"]})
        self.assertEqual(len(views), 6)
        self.assertTrue(all(v.shape == images.shape for v in views))
        again = tta_views(images, {"scale": 0.5, "crops": ["center", "tl", "tr", "bl", "br"]})
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(views, again)))
        self.assertFalse(torch.equal(views[2], views[5]))  # top-left and bottom-right crops differ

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
