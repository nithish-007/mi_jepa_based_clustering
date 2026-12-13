"""Audit the graph-clustering stage on cached embeddings with configs/audit.yaml."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    from src.config import load_config
    from src.evaluation.clustering_audit import audit

    table = audit(load_config("configs/audit.yaml", sys.argv[1:]))
    columns = ["model", "variant", "corpus", "bcubed_precision", "bcubed_recall", "bcubed_f1", "n_pred_clusters",
               "n_true_clusters", "oracle_bcubed_recall", "threshold", "linkage_threshold"]
    print(table[columns].to_string(index=False, float_format="%.4f"))
