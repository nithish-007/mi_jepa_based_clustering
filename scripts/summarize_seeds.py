"""Seed-level summary of a clustering audit: mean / min / max over seeds per design and variant.

    python scripts/summarize_seeds.py results/audit_final/audit.csv

A model name ``<design>`` or ``<design>_s<k>`` is seed ``0`` or ``k`` of ``<design>``. Writes
``seed_summary.csv`` (long table) and ``seed_pairs.csv`` (per-seed differences between designs)
next to the audit file and prints the tables.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

METRICS = ["bcubed_f1", "bcubed_precision", "bcubed_recall", "false_merge_rate", "false_split_rate",
           "fragments_per_sku", "n_pred_clusters", "val_bcubed_f1"]


def main(path: str) -> None:
    audit = pd.read_csv(path)
    seed = audit["model"].str.extract(r"_s(\d+)$")[0]
    audit["seed"] = seed.fillna("0").astype(int)
    audit["design"] = audit["model"].str.replace(r"_s\d+$", "", regex=True)
    summary = (audit.groupby(["design", "variant", "corpus"])[METRICS]
               .agg(["mean", "min", "max", "count"]).round(4))
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    out = Path(path).parent
    summary.reset_index().to_csv(out / "seed_summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    view = summary[[c for c in summary.columns if c.startswith(("bcubed_f1", "val_bcubed_f1_mean"))]]
    print(view.to_string())
    pivot = audit.pivot_table(index=["variant", "corpus", "seed"], columns="design", values="bcubed_f1")
    designs = list(pivot.columns)
    if len(designs) == 2:
        pivot["diff"] = pivot[designs[0]] - pivot[designs[1]]
        pivot.round(4).to_csv(out / "seed_pairs.csv")
        print(f"\nper-seed B3-F1 difference {designs[0]} - {designs[1]}")
        print(pivot["diff"].unstack("seed").round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/audit_final/audit.csv")
