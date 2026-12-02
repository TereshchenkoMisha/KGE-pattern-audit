"""Combine per-seed per-relation MRR files into a mean-across-seeds table for each model.

Reads one per-seed result file per requested dataset/model and writes per-model and
combined mean-across-seed tables. FB15k-237 retains the legacy results/kge/<model>/
layout; WN18RR uses results/kge/WN18RR/<model>/.
`mrr` is the mean across seeds (the confirmatory target); mrr_std, mrr_min and mrr_max
describe between-seed variation. The per-model file can be passed to
scripts/compare_ridge.py via --mrr.

Usage (from the repository root):
    python -m scripts.aggregate_seeds --split test
"""

import argparse
from pathlib import Path

import pandas as pd

from src.dataset.loader import DATASET_NAMES, normalize_dataset_name
from src.models.kge import MODEL_NAMES

RESULTS_DIR = Path("results") / "kge"
DEFAULT_SEEDS = {
    "FB15k-237": [0, 1, 2, 3, 4],
    "WN18RR": [0, 1, 2],
}
DEFAULT_MODELS = {
    "FB15k-237": list(MODEL_NAMES),
    "WN18RR": list(MODEL_NAMES),
}


def _dataset_component(dataset: str) -> Path:
    dataset = normalize_dataset_name(dataset)
    return Path() if dataset == "FB15k-237" else Path(dataset)


def default_seeds(dataset: str) -> list[int]:
    """Return the predeclared aggregation seeds for the requested dataset."""
    dataset = normalize_dataset_name(dataset)
    return list(DEFAULT_SEEDS[dataset])


def default_models(dataset: str) -> list[str]:
    """Return the models included in the default analysis for a dataset."""
    dataset = normalize_dataset_name(dataset)
    return list(DEFAULT_MODELS[dataset])


def aggregate_model(
    model: str, seeds: list[int], split: str, dataset: str = "FB15k-237",
    results_dir: Path | None = None,
) -> pd.DataFrame:
    dataset = normalize_dataset_name(dataset)
    dataset_component = _dataset_component(dataset)
    model_dir = (RESULTS_DIR if results_dir is None else Path(results_dir)) / dataset_component / model
    frames = []
    for seed in seeds:
        path = model_dir / f"seed{seed}_{split}_relation_mrr.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run training and evaluation for {model} seed {seed}")
        frame = pd.read_csv(path)
        if frame["relation_id"].duplicated().any():
            raise ValueError(f"{path}: relation_id must be unique within each seed file")
        if "dataset" in frame and set(frame["dataset"].astype(str)) != {dataset}:
            raise ValueError(f"{path}: dataset metadata does not match {dataset}")
        if "model" in frame and set(frame["model"].astype(str)) != {model}:
            raise ValueError(f"{path}: model metadata does not match {model}")
        if "seed" in frame and set(frame["seed"].astype(int)) != {seed}:
            raise ValueError(f"{path}: seed metadata does not match {seed}")
        frames.append(frame.assign(seed=seed))
    runs = pd.concat(frames, ignore_index=True)
    if not runs["mrr"].between(0, 1).all() or runs["n_queries"].le(0).any():
        raise ValueError(f"{model} on {dataset}: MRR and query counts must be valid")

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
    table.insert(0, "dataset", dataset)
    table.insert(1, "model", model)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--dataset", choices=DATASET_NAMES, default="FB15k-237")
    args = parser.parse_args()
    models = args.models if args.models is not None else default_models(args.dataset)
    seeds = args.seeds if args.seeds is not None else default_seeds(args.dataset)

    dataset_component = _dataset_component(args.dataset)
    tables = []
    for model in models:
        table = aggregate_model(model, seeds, args.split, args.dataset)
        path = RESULTS_DIR / dataset_component / model / f"{args.split}_relation_mrr_mean.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, float_format="%.8f")
        print(f"{model}: {len(table)} relations, mean of relation MRRs {table['mrr'].mean():.4f} -> {path}")
        tables.append(table)

    combined = pd.concat(tables, ignore_index=True)
    combined_path = RESULTS_DIR / dataset_component / f"{args.split}_relation_mrr_all_models.csv"
    combined_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(combined_path, index=False, float_format="%.8f")
    print(f"Combined table: {combined_path}")


if __name__ == "__main__":
    main()
