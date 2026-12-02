"""Nested, paired Ridge comparison on held-out relation types."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scripts.freeze_folds import validate_frozen_folds


FEATURES = ["symmetry", "inversion", "composition", "one_to_n"]
NUMERIC = ["train_count", *FEATURES, "filtered_mrr", "n_queries"]
ALPHAS = np.logspace(-4, 4, 33)


def load_inputs(features_path: Path, mrr_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = pd.read_csv(features_path)
    mrr = pd.read_csv(mrr_path)
    # Normalize column names emitted by the feature and TransE pipeline scripts.
    if "one_to_n" not in features and "tails_per_head" in features:
        features = features.rename(columns={"tails_per_head": "one_to_n"})
    if "filtered_mrr" not in mrr and "mrr" in mrr:
        mrr = mrr.rename(columns={"mrr": "filtered_mrr"})
    if "n_queries" not in mrr and "validation_queries" in mrr:
        mrr = mrr.rename(columns={"validation_queries": "n_queries"})
    required_features = {"relation_id", "train_count", *FEATURES}
    required_mrr = {"relation_id", "filtered_mrr", "n_queries"}
    if missing := required_features - set(features.columns):
        raise ValueError(f"relation_features.csv is missing columns: {sorted(missing)}")
    if missing := required_mrr - set(mrr.columns):
        raise ValueError(f"relation_mrr_val.csv is missing columns: {sorted(missing)}")
    features = features[["relation_id", "train_count", *FEATURES]]
    mrr = mrr[["relation_id", "filtered_mrr", "n_queries"]]
    for name, frame in (("relation_features.csv", features), ("relation_mrr_val.csv", mrr)):
        # Reject duplicate keys before joining so relations cannot be multiplied.
        duplicate_ids = frame.loc[frame["relation_id"].duplicated(keep=False), "relation_id"]
        if not duplicate_ids.empty:
            raise ValueError(
                f"{name} contains duplicate relation IDs; join would multiply rows: "
                f"{sorted(duplicate_ids.astype(str).unique())}"
            )

    joined = features.merge(
        mrr, how="outer", on="relation_id", validate="one_to_one", indicator=True
    )
    joined[NUMERIC] = joined[NUMERIC].apply(pd.to_numeric, errors="coerce")
    joined["exclusion_reason"] = ""

    def add_reason(mask: pd.Series, reason: str) -> None:
        prior = joined.loc[mask, "exclusion_reason"]
        joined.loc[mask, "exclusion_reason"] = np.where(prior.eq(""), reason, prior + ";" + reason)

    add_reason(joined["_merge"].eq("left_only"), "missing_relation_mrr_row")
    add_reason(joined["_merge"].eq("right_only"), "missing_relation_features_row")
    add_reason(joined["train_count"].notna() & joined["train_count"].lt(50), "fewer_than_50_unique_train_triples")
    add_reason(
        joined["n_queries"].notna() & joined["n_queries"].lt(1),
        "no_queries_in_evaluated_split",
    )
    bad_values = joined[NUMERIC].isna().any(axis=1) & joined["_merge"].eq("both")
    add_reason(bad_values, "missing_or_non_numeric_required_value")
    eligible = joined.loc[joined["exclusion_reason"].eq("")].copy()
    if (eligible["train_count"] <= 0).any():
        raise ValueError("Eligible train_count values must be positive")
    if not eligible["filtered_mrr"].between(0, 1).all():
        raise ValueError("filtered_mrr values must be between 0 and 1")
    return joined.drop(columns="_merge"), eligible


def synthetic_input() -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    n = 25
    count = rng.integers(60, 900, n)
    pattern = rng.uniform(0, 1, (n, 3))
    one_to_n = rng.uniform(1, 7, n)
    log_count = np.log(count)
    mrr = np.clip(
        0.38 - 0.025 * (log_count - log_count.mean()) + 0.09 * pattern[:, 0]
        + 0.05 * pattern[:, 1] + 0.08 * pattern[:, 2] - 0.015 * (one_to_n - 4)
        + rng.normal(0, 0.035, n),
        0.03,
        0.95,
    )
    return pd.DataFrame(
        {
            "relation_id": [f"synthetic_relation_{i:02d}" for i in range(n)],
            "train_count": count,
            "symmetry": pattern[:, 0],
            "inversion": pattern[:, 1],
            "composition": pattern[:, 2],
            "one_to_n": one_to_n,
            "filtered_mrr": mrr,
            "n_queries": rng.integers(10, 300, n),
        }
    )


def _predict_nested(
    x: np.ndarray, y: np.ndarray, outer_splits: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, list[float]]:
    predictions = np.full(len(y), np.nan)
    alphas: list[float] = []
    for train, held_out in outer_splits:
        inner_k = min(5, len(train))
        if inner_k < 2:
            raise ValueError("Outer training folds need at least two relations for alpha tuning")
        # Keeping scaling in the pipeline refits it inside every inner CV split.
        model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge())])
        search = GridSearchCV(
            model,
            {"ridge__alpha": ALPHAS},
            scoring="neg_mean_absolute_error",
            cv=KFold(n_splits=inner_k, shuffle=True, random_state=0),
        )
        search.fit(x[train], y[train])
        predictions[held_out] = search.predict(x[held_out])
        alphas.append(float(search.best_params_["ridge__alpha"]))
    if not np.isfinite(predictions).all():
        raise AssertionError("Every relation must have exactly one out-of-fold prediction")
    return predictions, alphas


def _bootstrap_improvement(
    y: np.ndarray,
    baseline: np.ndarray,
    pattern: np.ndarray,
    query_counts: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired percentile intervals, resampling relation rows as the unit."""
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(y), size=(n_resamples, len(y)))
    differences = np.abs(y - baseline)[sampled] - np.abs(y - pattern)[sampled]
    weighted = differences * query_counts[sampled]
    return {
        "bootstrap_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
        "mae_improvement_ci95_low": float(np.quantile(differences.mean(axis=1), 0.025)),
        "mae_improvement_ci95_high": float(np.quantile(differences.mean(axis=1), 0.975)),
        "query_weighted_mae_improvement_ci95_low": float(
            np.quantile(weighted.sum(axis=1) / query_counts[sampled].sum(axis=1), 0.025)
        ),
        "query_weighted_mae_improvement_ci95_high": float(
            np.quantile(weighted.sum(axis=1) / query_counts[sampled].sum(axis=1), 0.975)
        ),
    }


def compare(
    data: pd.DataFrame,
    seed: int = 0,
    fold_map: pd.DataFrame | None = None,
    run_ablations: bool = False,
    leave_one_out: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame, pd.DataFrame]:
    data = data.sort_values("relation_id", kind="stable").reset_index(drop=True)
    n = len(data)
    if leave_one_out and n < 3:
        raise ValueError(f"Leave-one-relation-out needs at least 3 eligible relations; got {n}")
    if not leave_one_out and n < 10:
        raise ValueError(f"Need at least 10 eligible relations for five-fold nested CV; got {n}")
    if data["relation_id"].duplicated().any():
        raise ValueError("Eligible input must contain one row per relation_id")
    y = data["filtered_mrr"].to_numpy(float)
    query_counts = data["n_queries"].to_numpy(float)
    if not np.isfinite(query_counts).all() or (query_counts <= 0).any():
        raise ValueError("Every evaluated relation must have a positive query count")
    frequency = np.log(data[["train_count"]].to_numpy(float))
    pattern = np.column_stack([frequency, data[FEATURES].to_numpy(float)])
    if leave_one_out:
        if fold_map is not None:
            raise ValueError("Leave-one-relation-out cannot use the frozen five-fold map")
        fold_id = np.arange(1, n + 1, dtype=int)
        indices = np.arange(n)
        outer = [(indices[indices != held_out], np.array([held_out])) for held_out in range(n)]
    elif fold_map is None:
        shuffled = np.random.RandomState(seed).permutation(n)
        fold_id = np.empty(n, dtype=int)
        fold_id[shuffled] = np.arange(n) % 5 + 1
    else:
        if not {"relation_id", "fold"}.issubset(fold_map.columns):
            raise ValueError("Fold map must contain relation_id and fold columns")
        if fold_map["relation_id"].duplicated().any():
            raise ValueError("Fold map contains duplicate relation IDs")
        mapping = fold_map.set_index("relation_id")["fold"]
        fold_id = data["relation_id"].map(mapping).to_numpy()
        if pd.isna(fold_id).any():
            missing = data.loc[pd.isna(fold_id), "relation_id"].tolist()
            raise ValueError(f"Fold map is missing eligible relation IDs: {missing[:10]}")
        fold_id = fold_id.astype(int)
        if not set(fold_id).issubset({1, 2, 3, 4, 5}):
            raise ValueError("Fold values must be integers from 1 through 5")
    if not leave_one_out:
        outer = [(np.flatnonzero(fold_id != f), np.flatnonzero(fold_id == f)) for f in range(1, 6)]
    baseline_pred, baseline_alpha = _predict_nested(frequency, y, outer)
    pattern_pred, pattern_alpha = _predict_nested(pattern, y, outer)

    predictions = data[["relation_id", "filtered_mrr", "n_queries"]].rename(
        columns={"filtered_mrr": "true_mrr"}
    )
    predictions.insert(1, "fold", fold_id)
    predictions["baseline_prediction"] = baseline_pred
    predictions["pattern_prediction"] = pattern_pred
    predictions["baseline_abs_error"] = np.abs(y - baseline_pred)
    predictions["pattern_abs_error"] = np.abs(y - pattern_pred)
    predictions["paired_abs_error_improvement"] = (
        predictions["baseline_abs_error"] - predictions["pattern_abs_error"]
    )
    if predictions["relation_id"].duplicated().any():
        raise AssertionError("Each relation must occur once in the prediction table")
    if predictions[["true_mrr", "baseline_prediction", "pattern_prediction"]].isna().any().any():
        raise AssertionError("Both models must predict every row with a target")

    baseline_mae = float(mean_absolute_error(y, baseline_pred))
    pattern_mae = float(mean_absolute_error(y, pattern_pred))
    weighted_baseline_mae = float(mean_absolute_error(y, baseline_pred, sample_weight=query_counts))
    weighted_pattern_mae = float(mean_absolute_error(y, pattern_pred, sample_weight=query_counts))
    metrics = {
        "n_relations": n,
        "baseline_mae": baseline_mae,
        "pattern_mae": pattern_mae,
        "mae_improvement": baseline_mae - pattern_mae,
        "baseline_r2": float(r2_score(y, baseline_pred)),
        "pattern_r2": float(r2_score(y, pattern_pred)),
        "query_weighted_baseline_mae": weighted_baseline_mae,
        "query_weighted_pattern_mae": weighted_pattern_mae,
        "query_weighted_mae_improvement": weighted_baseline_mae - weighted_pattern_mae,
        "query_weighted_baseline_r2": float(r2_score(y, baseline_pred, sample_weight=query_counts)),
        "query_weighted_pattern_r2": float(r2_score(y, pattern_pred, sample_weight=query_counts)),
        **_bootstrap_improvement(y, baseline_pred, pattern_pred, query_counts),
    }
    folds = pd.DataFrame(
        {
            "fold": range(1, len(outer) + 1),
            "held_out_relations": [
                ";".join(predictions.loc[predictions["fold"].eq(f), "relation_id"].astype(str))
                for f in range(1, len(outer) + 1)
            ],
            "baseline_alpha": baseline_alpha,
            "pattern_alpha": pattern_alpha,
        }
    )
    ablations = []
    ablation_predictions = []
    if run_ablations:
        for removed_feature in FEATURES:
            retained = [feature for feature in FEATURES if feature != removed_feature]
            x_ablation = np.column_stack([frequency, data[retained].to_numpy(float)])
            ablation_pred, alphas = _predict_nested(x_ablation, y, outer)
            ablation_mae = float(mean_absolute_error(y, ablation_pred))
            ablation_predictions.append(pd.DataFrame({
                "relation_id": data["relation_id"],
                "fold": fold_id,
                "removed_feature": removed_feature,
                "true_mrr": y,
                "n_queries": query_counts,
                "baseline_prediction": baseline_pred,
                "ablation_prediction": ablation_pred,
                "baseline_abs_error": np.abs(y - baseline_pred),
                "ablation_abs_error": np.abs(y - ablation_pred),
                "paired_abs_error_improvement": np.abs(y - baseline_pred) - np.abs(y - ablation_pred),
            }))
            ablations.append({
                "removed_feature": removed_feature,
                "n_relations": n,
                "mae": ablation_mae,
                "mae_improvement_vs_baseline": baseline_mae - ablation_mae,
                "query_weighted_mae": float(mean_absolute_error(y, ablation_pred, sample_weight=query_counts)),
                "alpha_by_fold": ";".join(map(str, alphas)),
                **_bootstrap_improvement(y, baseline_pred, ablation_pred, query_counts),
            })
    ablation_rows = pd.concat(ablation_predictions, ignore_index=True) if ablation_predictions else pd.DataFrame()
    return predictions, folds, metrics, pd.DataFrame(ablations), ablation_rows


def run_synthetic(output_dir: Path, run_ablations: bool = False) -> dict:
    started = time.perf_counter()
    source = synthetic_input()
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        source[["relation_id", "train_count", *FEATURES]].to_csv(tmp / "relation_features.csv", index=False)
        source[["relation_id", "filtered_mrr", "n_queries"]].to_csv(
            tmp / "relation_mrr_val.csv", index=False
        )
        joined, eligible = load_inputs(tmp / "relation_features.csv", tmp / "relation_mrr_val.csv")
    if len(joined) != len(source) or len(eligible) != len(source):
        raise AssertionError("Synthetic one-to-one join changed the row count")
    predictions, folds, metrics, ablations, ablation_rows = compare(
        eligible, run_ablations=run_ablations
    )
    common = predictions.dropna(subset=["true_mrr", "baseline_prediction", "pattern_prediction"])
    if len(common) != metrics["n_relations"]:
        raise AssertionError("Both MAEs must be calculated on the same relation rows")
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    folds.to_csv(output_dir / "folds.csv", index=False)
    if run_ablations:
        ablations.to_csv(output_dir / "ablations.csv", index=False)
        ablation_rows.to_csv(output_dir / "ablation_predictions.csv", index=False)
    metrics.update(
        {
            "runtime_seconds": round(time.perf_counter() - started, 3),
            "fold_seed": 0,
            "joined_relations": int(len(joined)),
        }
    )
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def run_real(
    features: Path,
    mrr: Path,
    output_dir: Path,
    seed: int,
    fold_map_path: Path | None = None,
    run_ablations: bool = False,
    leave_one_out: bool = False,
) -> dict:
    started = time.perf_counter()
    joined, eligible = load_inputs(features, mrr)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Keep eligibility evidence even if model fitting later finds too few relations.
    joined.loc[joined["exclusion_reason"].ne("")].to_csv(output_dir / "exclusions.csv", index=False)
    eligible.to_csv(output_dir / "eligible_relations.csv", index=False)
    counts = {
        "n_relations_before_filter": int(len(joined)),
        "n_relations_after_filter": int(len(eligible)),
        "n_excluded": int(len(joined) - len(eligible)),
    }
    (output_dir / "eligibility.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    fold_map = validate_frozen_folds(features, fold_map_path) if fold_map_path else None
    predictions, folds, metrics, ablations, ablation_rows = compare(
        eligible, seed, fold_map=fold_map, run_ablations=run_ablations,
        leave_one_out=leave_one_out,
    )
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    folds.to_csv(output_dir / "folds.csv", index=False)
    if run_ablations:
        ablations.to_csv(output_dir / "ablations.csv", index=False)
        ablation_rows.to_csv(output_dir / "ablation_predictions.csv", index=False)
    metrics.update({
        **counts,
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "fold_seed": seed,
        "outer_cv": "leave_one_relation_out" if leave_one_out else "five_fold",
    })
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--mrr", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fold-map", type=Path)
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--leave-one-out", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    if args.synthetic:
        if args.leave_one_out:
            parser.error("--leave-one-out applies only to real analysis")
        output_dir = args.output_dir or Path("results/synthetic_ridge")
        result = run_synthetic(output_dir, args.ablations)
    else:
        if args.features is None or args.mrr is None:
            parser.error("--features and --mrr are required unless --synthetic is set")
        result = run_real(
            args.features,
            args.mrr,
            args.output_dir or Path("results/fb15k237_val_ridge"),
            args.seed,
            fold_map_path=args.fold_map,
            run_ablations=args.ablations,
            leave_one_out=args.leave_one_out,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
