"""Validate final-run artifacts without downloading data or training models.

Exit 0 only when every requested run is complete and consistent. Exit 1 means
missing or invalid artifacts; existing test tables are counted separately.
"""

import argparse
import hashlib
import json
import math
import pickle
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch

from scripts.aggregate_seeds import default_seeds
from scripts.evaluate_kge import FILTER_SPLITS, read_checkpoint
from scripts.train_kge import load_config, run_paths
from src.dataset.loader import DATASET_NAMES, normalize_dataset_name, portable_path
from src.models.kge import MODEL_NAMES


EXPECTED_TRIPLES = {
    "FB15k-237": {"val": 17535, "test": 20466},
    "WN18RR": {"val": 3034, "test": 3134},
}


def canonical_config(config: dict) -> dict:
    config = dict(config)
    config["dataset_dir"] = portable_path(config["dataset_dir"]).as_posix()
    config["dataset"] = normalize_dataset_name(config.get("dataset"), config["dataset_dir"])
    return config


def selected_config(dataset: str, model: str, project_root: Path = Path(".")) -> dict:
    component = Path() if dataset == "FB15k-237" else Path(dataset)
    return canonical_config(load_config(project_root / "configs" / "kge" / component / f"{model}_selected.yaml"))


def validate_result(csv_path: Path, summary_path: Path, dataset: str, model: str,
                    seed: int, split: str, config: dict, expected_triples: int) -> dict:
    frame = pd.read_csv(csv_path)
    required = {"dataset", "model", "seed", "relation_id", "mrr", "n_queries"}
    if required - set(frame.columns) or frame.empty or frame["relation_id"].duplicated().any():
        raise ValueError(f"{csv_path}: missing columns, empty table or duplicate relations")
    for key, value in (("dataset", dataset), ("model", model), ("seed", seed)):
        if not frame[key].eq(value).all():
            raise ValueError(f"{csv_path}: incorrect {key} metadata")
    counts = frame["n_queries"]
    if (not frame["mrr"].between(0, 1).all() or not counts.gt(0).all()
            or not counts.mod(2).eq(0).all() or not counts.map(math.isfinite).all()):
        raise ValueError(f"{csv_path}: invalid MRR or head/tail query counts")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key, value in (("dataset", dataset), ("model", model), ("seed", seed), ("split", split),
                       ("filter_splits", list(FILTER_SPLITS[split])), ("n_triples", expected_triples),
                       ("n_queries", 2 * expected_triples), ("n_relations", len(frame))):
        if summary.get(key) != value:
            raise ValueError(f"{summary_path}: incorrect {key}")
    if int(counts.sum()) != 2 * expected_triples:
        raise ValueError(f"{csv_path}: query count does not equal twice the split size")
    weighted = float((frame["mrr"] * counts).sum() / counts.sum())
    # CSVs round each relation MRR to eight decimal places.
    if not math.isfinite(float(summary["mrr"])) or abs(weighted - summary["mrr"]) > 5.1e-9:
        raise ValueError(f"{summary_path}: global MRR differs from the weighted relation MRR")
    if canonical_config(summary["config"]) != config:
        raise ValueError(f"{summary_path}: configuration differs from the selected trial")
    return summary


def audit_run(dataset: str, model: str, seed: int, output_root: Path = Path("."),
              project_root: Path = Path("."), expected_triples: dict | None = None) -> dict:
    config = selected_config(dataset, model, project_root)
    paths = run_paths(model, seed, dataset, output_root)
    required = {key: paths[key] for key in ("checkpoint", "config", "log")}
    for split in ("val", "test"):
        required[f"{split}_csv"] = paths["results"] / f"seed{seed}_{split}_relation_mrr.csv"
        required[f"{split}_summary"] = paths["results"] / f"seed{seed}_{split}_summary.json"
    missing = [key for key, path in required.items() if not path.is_file()]
    errors = []
    summaries = {}
    sizes = expected_triples or EXPECTED_TRIPLES[dataset]
    for split in ("val", "test"):
        if f"{split}_csv" in missing or f"{split}_summary" in missing:
            continue
        try:
            summaries[split] = validate_result(required[f"{split}_csv"], required[f"{split}_summary"],
                                               dataset, model, seed, split, config, sizes[split])
        except (ValueError, KeyError, TypeError, OSError) as exc:
            errors.append(str(exc))
    checkpoint = None
    if "checkpoint" not in missing:
        try:
            checkpoint = read_checkpoint(paths["checkpoint"], torch.device("cpu"))
            if canonical_config(checkpoint["config"]) != config or checkpoint["seed"] != seed:
                raise ValueError("Checkpoint identity/configuration differs from the requested run")
            seconds = checkpoint["training_seconds"]
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError("Checkpoint has invalid training_seconds")
            for key in ("python_version", "torch_version", "torch_geometric_version", "device"):
                if not checkpoint.get(key):
                    raise ValueError(f"Checkpoint lacks {key}")
            digest = hashlib.sha256(paths["checkpoint"].read_bytes()).hexdigest()
            for split, summary in summaries.items():
                # Training's validation is calculated before checkpoint serialization.
                if split == "test" and summary.get("checkpoint_sha256") != digest:
                    raise ValueError("Test summary is not linked to this checkpoint; re-evaluate it")
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, pickle.UnpicklingError, EOFError) as exc:
            errors.append(f"checkpoint: {exc}")
    if "config" not in missing:
        try:
            metadata = json.loads(paths["config"].read_text(encoding="utf-8"))
            if canonical_config(metadata["config"]) != config or metadata["seed"] != seed:
                raise ValueError("Configuration sidecar has the wrong identity")
            if checkpoint is not None and metadata["training_seconds"] != checkpoint["training_seconds"]:
                raise ValueError("Sidecar/checkpoint training times differ")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            errors.append(f"config: {exc}")
    if "log" not in missing:
        lines = paths["log"].read_text(encoding="utf-8").splitlines()
        if sum(line.startswith("Epoch ") for line in lines) != config["epochs"]:
            errors.append("Training log does not contain every configured epoch")
        if not lines or not lines[-1].startswith("training_seconds="):
            errors.append("Training log lacks the completion time")
    return {"dataset": dataset, "model": model, "seed": seed,
            "complete": not missing and not errors, "test_results_valid": "test" in summaries,
            "missing": missing, "errors": errors,
            "paths": {key: path.as_posix() for key, path in required.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*DATASET_NAMES, "all"), default="all")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--output-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, help="Write the machine-readable audit")
    parser.add_argument("--allow-missing", action="store_true", help="Check existing files; allow unfinished runs in CI")
    args = parser.parse_args()
    datasets = DATASET_NAMES if args.dataset == "all" else (args.dataset,)
    runs = [audit_run(dataset, model, seed, args.output_root) for dataset in datasets
            for model in args.models for seed in (args.seeds if args.seeds is not None else default_seeds(dataset))]
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "n_expected": len(runs), "n_complete": sum(run["complete"] for run in runs),
              "n_valid_test_tables": sum(run["test_results_valid"] for run in runs), "runs": runs}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for run in runs:
        detail = "; ".join([*(f"missing {key}" for key in run["missing"]), *run["errors"]])
        print(f"{run['dataset']} {run['model']} seed {run['seed']}: {'complete' if run['complete'] else detail}")
    print(f"Complete: {report['n_complete']}/{len(runs)}; valid test tables: {report['n_valid_test_tables']}/{len(runs)}")
    acceptable = report["n_complete"] == len(runs) or (args.allow_missing and not any(run["errors"] for run in runs))
    raise SystemExit(0 if acceptable else 1)


if __name__ == "__main__":
    main()
