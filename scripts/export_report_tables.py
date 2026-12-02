"""Export publication tables, rejecting stale seed means and OOF analysis."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from scripts.aggregate_seeds import aggregate_model, default_seeds
from scripts.compare_ridge import _bootstrap_improvement
from src.dataset.loader import DATASET_NAMES
from src.models.kge import MODEL_NAMES


def _validate_predictions(prediction: pd.DataFrame, means: pd.DataFrame, context: str) -> None:
    if prediction.empty or prediction.relation_id.duplicated().any():
        raise ValueError(f"Invalid OOF relation coverage: {context}")
    expected = prediction.relation_id.map(means.set_index("relation_id").mrr)
    if not np.allclose(prediction.true_mrr, expected, rtol=0, atol=5.1e-9):
        raise ValueError(f"Stale OOF targets: {context}; rerun Ridge analysis")


def build_tables(repo: Path, datasets=DATASET_NAMES, models=MODEL_NAMES) -> dict[str, pd.DataFrame]:
    repo = Path(repo).resolve()
    coverage, exclusions, metrics, predictions, ablations, wn_rows, seed_rows = ([] for _ in range(7))
    for dataset in datasets:
        component = Path() if dataset == "FB15k-237" else Path(dataset)
        analysis_root = repo / "results" / ("fb15k237_confirmatory" if dataset == "FB15k-237" else "wn18rr_descriptive")
        features = pd.read_csv(repo / "results/features" / dataset / "relation_features.csv").rename(columns={"tails_per_head": "one_to_n"})
        excluded = pd.read_csv(analysis_root / models[0] / "exclusions.csv")
        excluded.insert(0, "dataset", dataset)
        exclusions.append(excluded)
        for model in models:
            context = f"{dataset} {model}"
            analysis = analysis_root / model
            model_dir = repo / "results/kge" / component / model
            means = pd.read_csv(model_dir / "test_relation_mrr_mean.csv")
            current = aggregate_model(model, default_seeds(dataset), "test", dataset, results_dir=repo / "results/kge")
            left, right = means.set_index("relation_id").sort_index(), current.set_index("relation_id").sort_index()
            if not left.index.equals(right.index):
                raise ValueError(f"Stale seed relation coverage: {context}")
            for column in ["mrr", "mrr_std", "mrr_min", "mrr_max", "n_queries", "n_seeds"]:
                tolerance = 0 if column in ["n_queries", "n_seeds"] else 5.1e-9
                if column not in left or not np.allclose(left[column], right[column], rtol=0, atol=tolerance):
                    raise ValueError(f"Stale seed means ({column}): {context}; rerun aggregation")
            prediction = pd.read_csv(analysis / "predictions.csv")
            _validate_predictions(prediction, means, context)
            eligible_ids = set(features.loc[features.train_count.ge(50), "relation_id"]) & set(means.relation_id)
            if set(prediction.relation_id) != eligible_ids:
                raise ValueError(f"Stale eligible relation coverage: {context}")
            eligible = pd.read_csv(analysis / "eligible_relations.csv").set_index("relation_id")
            expected_features = features.set_index("relation_id").loc[prediction.relation_id]
            for column in ["train_count", "symmetry", "inversion", "composition", "one_to_n"]:
                if not np.allclose(eligible.loc[prediction.relation_id, column], expected_features[column], rtol=0, atol=1e-10):
                    raise ValueError(f"Stale Ridge input features ({column}): {context}")
            queries = prediction.relation_id.map(means.set_index("relation_id").n_queries)
            if not np.array_equal(prediction.n_queries, queries):
                raise ValueError(f"Stale OOF query counts: {context}")
            if dataset == "FB15k-237":
                folds = pd.read_csv(analysis_root / "fold_assignment.csv").set_index("relation_id").fold
                if not np.array_equal(prediction.fold, prediction.relation_id.map(folds)):
                    raise ValueError(f"OOF folds differ from the frozen assignment: {context}")
            row = json.loads((analysis / "metrics.json").read_text(encoding="utf-8"))
            if len(prediction) != row["n_relations"]:
                raise ValueError(f"Prediction/metric row count differs: {context}")
            for column, metric in [("baseline_prediction", "baseline_mae"), ("pattern_prediction", "pattern_mae")]:
                error = float(np.abs(prediction.true_mrr - prediction[column]).mean())
                if not np.isfinite(error) or abs(error - row[metric]) > 1e-10:
                    raise ValueError(f"Inconsistent metric {metric}: {context}")
            if abs(row["baseline_mae"] - row["pattern_mae"] - row["mae_improvement"]) > 1e-10:
                raise ValueError(f"Inconsistent improvement: {context}")
            intervals = _bootstrap_improvement(
                prediction.true_mrr.to_numpy(), prediction.baseline_prediction.to_numpy(),
                prediction.pattern_prediction.to_numpy(), prediction.n_queries.to_numpy())
            for name, value in intervals.items():
                if not np.isfinite(row[name]) or abs(row[name] - value) > 1e-10:
                    raise ValueError(f"Inconsistent bootstrap interval/settings ({name}): {context}")
            status = ("exploratory_rerun" if model in ["transe", "rotate"] else "prospective_per_protocol") if dataset == "FB15k-237" else "descriptive"
            metrics.append({"dataset": dataset, "model": model, "analysis_status": status, **row})
            if model == models[0]:
                coverage.append({"dataset": dataset, "feature_relations": len(features),
                                 "unique_train_triples": int(features.train_count.sum()),
                                 "relations_train_ge_50": int(features.train_count.ge(50).sum()),
                                 "relations_with_test_queries": len(means),
                                 "eligible_relations": row["n_relations"], "excluded_relations": len(excluded),
                                 "test_queries_all_relations": int(means.n_queries.sum()),
                                 "seeds_per_model": len(default_seeds(dataset))})
            if dataset == "FB15k-237":
                prediction.insert(0, "model", model)
                predictions.append(prediction)
                ablation = pd.read_csv(analysis / "ablations.csv")
                ablation_predictions = pd.read_csv(analysis / "ablation_predictions.csv")
                required = {"symmetry", "inversion", "composition", "one_to_n"}
                if len(ablation) != 4 or set(ablation.removed_feature) != required:
                    raise ValueError(f"Incomplete ablations: {context}")
                for feature in required:
                    subset = ablation_predictions[ablation_predictions.removed_feature.eq(feature)]
                    _validate_predictions(subset, means, f"{context}, without {feature}")
                    if set(subset.relation_id) != set(prediction.relation_id):
                        raise ValueError(f"Ablation relation coverage differs: {context}")
                    error = float(np.abs(subset.true_mrr - subset.ablation_prediction).mean())
                    recorded = float(ablation.loc[ablation.removed_feature.eq(feature), "mae"].iloc[0])
                    if abs(error - recorded) > 1e-10:
                        raise ValueError(f"Inconsistent ablation MAE: {context}, {feature}")
                ablation.insert(0, "model", model)
                ablation["full_pattern_mae"] = row["pattern_mae"]
                ablation["mae_without_minus_full"] = ablation.mae - row["pattern_mae"]
                ablations.append(ablation)
            else:
                if prediction.fold.nunique() != len(prediction):
                    raise ValueError(f"WN18RR requires leave-one-relation-out predictions: {context}")
                wn_rows.append(means.merge(features, on="relation_id", validate="one_to_one"))
            for seed in default_seeds(dataset):
                seed_rows.append(pd.read_csv(model_dir / f"seed{seed}_test_relation_mrr.csv"))
    all_metrics = pd.DataFrame(metrics)
    tables = {
        "fb15k237_main_results.csv": all_metrics[all_metrics.dataset.eq("FB15k-237")],
        "wn18rr_loo_metrics.csv": all_metrics[all_metrics.dataset.eq("WN18RR")],
        "data_coverage.csv": pd.DataFrame(coverage),
        "exclusions.csv": pd.concat([frame for frame in exclusions if not frame.empty], ignore_index=True)
        if any(not frame.empty for frame in exclusions) else exclusions[0].copy(),
        "all_seed_test_results.csv": pd.concat(seed_rows, ignore_index=True),
    }
    for name, frames in [("fb15k237_oof_predictions.csv", predictions),
                         ("fb15k237_ablations.csv", ablations),
                         ("wn18rr_relation_summary.csv", wn_rows)]:
        if frames:
            tables[name] = pd.concat(frames, ignore_index=True)
    return tables


def export_tables(repo: Path, output: Path) -> dict[str, pd.DataFrame]:
    tables = build_tables(repo)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / name, index=False)
    revision = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    inputs = {repo / "results/fb15k237_confirmatory/fold_assignment.csv"}
    for dataset in DATASET_NAMES:
        inputs.add(repo / "results/features" / dataset / "relation_features.csv")
        component = Path() if dataset == "FB15k-237" else Path(dataset)
        analysis_root = repo / "results" / ("fb15k237_confirmatory" if dataset == "FB15k-237" else "wn18rr_descriptive")
        for model in MODEL_NAMES:
            inputs.update((repo / "results/kge" / component / model).glob("*.csv"))
            inputs.update((analysis_root / model).glob("*.csv"))
            inputs.add(analysis_root / model / "metrics.json")
    manifest = {"source_commit": revision.stdout.strip() if revision.returncode == 0 else None,
                "note": "Generated from canonical seed means and OOF analysis; freshness checks passed.",
                "source_input_sha256": {path.relative_to(repo).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                                        for path in sorted(inputs)},
                "table_sha256": {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in tables}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--check", action="store_true", help="Validate inputs without writing outputs")
    args = parser.parse_args()
    tables = build_tables(args.repo) if args.check else export_tables(args.repo, args.output_dir)
    for name, table in tables.items():
        print(f"{name}: {len(table)} rows")


if __name__ == "__main__":
    main()
