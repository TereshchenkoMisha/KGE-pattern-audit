"""Combine per-seed per-relation MRR files into a mean-across-seeds table for each model.

Reads results/kge/<model>/seed<k>_<split>_relation_mrr.csv for every seed and writes
  results/kge/<model>/<split>_relation_mrr_mean.csv   (relation_id, mrr, n_queries, ...)
  results/kge/<split>_relation_mrr_all_models.csv     (same, one block per model)
`mrr` is the mean across seeds (the confirmatory target); mrr_std, mrr_min and mrr_max
describe between-seed variation. The per-model file can be passed to
scripts/compare_ridge.py via --mrr.

Usage (from the repository root):
    python -m scripts.aggregate_seeds --split test
"""

import argparse
from pathlib import Path

import pandas as pd

from src.models.kge import MODEL_NAMES

RESULTS_DIR = Path("results") / "kge"


def aggregate_model(model: str, seeds: list[int], split: str) -> pd.DataFrame:
    frames = []
    for seed in seeds:
        path = RESULTS_DIR / model / f"seed{seed}_{split}_relation_mrr.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run training and evaluation for {model} seed {seed}")
        frames.append(pd.read_csv(path).assign(seed=seed))
    runs = pd.concat(frames, ignore_index=True)

    # Query counts depend only on the split, so they must agree across seeds.
    per_relation = runs.groupby("relation_id")
    if (per_relation["n_queries"].nunique() != 1).any():
        raise ValueError(f"{model}: n_queries differ across seeds for some relations")
    if (per_relation["seed"].nunique() != len(seeds)).any():
        raise ValueError(f"{model}: some relations are missing from some seeds")

    table = per_relation.agg(
        mrr=("mrr", "mean"),
        mrr_std=("mrr", "std"),
        mrr_min=("mrr", "min"),
        mrr_max=("mrr", "max"),
        n_queries=("n_queries", "first"),
        n_seeds=("seed", "nunique"),
    ).reset_index()
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--split", choices=("val", "test"), default="test")
    args = parser.parse_args()

    tables = []
    for model in args.models:
        table = aggregate_model(model, args.seeds, args.split)
        path = RESULTS_DIR / model / f"{args.split}_relation_mrr_mean.csv"
        table.to_csv(path, index=False, float_format="%.8f")
        print(f"{model}: {len(table)} relations, mean of relation MRRs {table['mrr'].mean():.4f} -> {path}")
        tables.append(table.assign(model=model))

    combined = pd.concat(tables, ignore_index=True)
    combined = combined[["model", *[c for c in combined.columns if c != "model"]]]
    combined_path = RESULTS_DIR / f"{args.split}_relation_mrr_all_models.csv"
    combined.to_csv(combined_path, index=False, float_format="%.8f")
    print(f"Combined table: {combined_path}")


if __name__ == "__main__":
    main()
