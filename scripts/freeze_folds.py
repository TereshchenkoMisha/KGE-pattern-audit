"""Freeze the relation-to-fold map using training features, before test outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def freeze_folds(features_path: Path, output_path: Path, seed: int = 0) -> pd.DataFrame:
    features = pd.read_csv(features_path)
    required = {"relation_id", "train_count"}
    if missing := required - set(features.columns):
        raise ValueError(f"Feature table is missing columns: {sorted(missing)}")
    if features["relation_id"].duplicated().any():
        raise ValueError("Feature table must contain one row per relation_id")
    features["train_count"] = pd.to_numeric(features["train_count"], errors="raise")
    eligible = features.loc[features["train_count"].ge(50), ["relation_id"]].copy()
    eligible = eligible.sort_values("relation_id", kind="stable").reset_index(drop=True)
    if len(eligible) < 10:
        raise ValueError("At least 10 eligible relations are required for five-fold Ridge CV")

    shuffled = np.random.RandomState(seed).permutation(len(eligible))
    fold = np.empty(len(eligible), dtype=int)
    fold[shuffled] = np.arange(len(eligible)) % 5 + 1
    assignment = eligible.assign(fold=fold)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    assignment.to_csv(output_path, index=False)

    metadata = {
        "feature_table": str(features_path),
        "feature_table_sha256": hashlib.sha256(features_path.read_bytes()).hexdigest(),
        "n_feature_relations": int(len(features)),
        "n_fold_relations": int(len(assignment)),
        "minimum_unique_train_triples": 50,
        "folds": 5,
        "seed": seed,
        "assignment": "sort relation_id, shuffle with NumPy RandomState(seed), assign round-robin",
        "fold_assignment": str(output_path),
    }
    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return assignment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("results/fb15k237_val_ridge/relation_features.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/fb15k237_confirmatory/fold_assignment.csv"),
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    assignment = freeze_folds(args.features, args.output, args.seed)
    print(f"Frozen {len(assignment)} relation folds in {args.output}")
    print(assignment.groupby("fold").size().to_dict())


if __name__ == "__main__":
    main()
