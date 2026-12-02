"""Tune one KGE model on FB15k-237 or WN18RR with the shared budget.

For each model: sample the configured number of grid points, train each with the
tuning seed, score global filtered validation MRR, and write the best configuration to
configs/kge/<model>_selected.yaml. Finished trials are kept in
results/tuning/<model>/trials.csv, so an interrupted run resumes where it stopped.

Usage (from the repository root):
    python -m scripts.tune_kge --model transe --dataset FB15k-237
    python -m scripts.tune_kge --model transe --dataset WN18RR
"""

import argparse
import csv
import itertools
import json
import random
import math
from pathlib import Path

import yaml

from scripts.evaluate_kge import evaluate_relations, summarize
from scripts.train_kge import get_device, load_config, load_graph, train
from src.dataset.loader import DATASET_NAMES, normalize_dataset_name
from src.models.kge import MODEL_NAMES


def sample_trials(grid: dict, n_trials: int, sampling_seed: int) -> list[dict]:
    names = sorted(grid)
    combinations = [dict(zip(names, values)) for values in itertools.product(*(grid[n] for n in names))]
    if n_trials > len(combinations):
        raise ValueError(f"trials_per_model={n_trials} exceeds grid size {len(combinations)}")
    return random.Random(sampling_seed).sample(combinations, n_trials)


def read_finished(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    finished = {int(row["trial"]): row for row in rows}
    if len(finished) != len(rows):
        raise ValueError(f"{path}: duplicate trial IDs")
    return finished


def validate_finished(finished: dict[int, dict], trials: list[dict]) -> None:
    """Never select extra trials left behind by a previous, larger budget."""
    for index, row in finished.items():
        if index < 0 or index >= len(trials) or json.loads(row["params"]) != trials[index]:
            raise ValueError("Saved trials do not match the current tuning budget")
        score = float(row["val_mrr"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid validation MRR in trial {index}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--dataset", choices=DATASET_NAMES, default="FB15k-237")
    parser.add_argument("--tuning-config", type=Path, default=Path("configs/tuning.yaml"))
    args = parser.parse_args()

    dataset_name = normalize_dataset_name(args.dataset)
    tuning = load_config(args.tuning_config)
    base_config = load_config(Path("configs/kge") / f"{args.model}.yaml")
    base_config["dataset"] = dataset_name
    base_config["dataset_dir"] = (Path("data") / dataset_name).as_posix()
    dataset_tuning = tuning.get("dataset_overrides", {}).get(dataset_name, {})
    trials_per_model = dataset_tuning.get("trials_per_model", tuning["trials_per_model"])
    trials = sample_trials(tuning["grids"][args.model], trials_per_model, tuning["sampling_seed"])
    seed = tuning["tuning_seed"]
    device = get_device()

    dataset_component = Path() if dataset_name == "FB15k-237" else Path(dataset_name)
    out_dir = Path("results") / "tuning" / dataset_component / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    trials_path = out_dir / "trials.csv"
    finished = read_finished(trials_path)
    validate_finished(finished, trials)
    budget = {"base_config": base_config, "trials": trials, "tuning_seed": seed,
              "sampling_seed": tuning["sampling_seed"], "selection_metric": "global_filtered_validation_mrr"}
    budget_path = out_dir / "budget.json"
    if budget_path.exists() and json.loads(budget_path.read_text(encoding="utf-8")) != budget:
        raise ValueError("Saved tuning settings differ from this run; use a separate results directory")
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")
    fields = ["trial", "params", "val_mrr", "val_hits@10", "n_queries"]

    if len(finished) < len(trials):
        splits, num_entities, _ = load_graph(base_config["dataset_dir"], dataset_name)

    for index, params in enumerate(trials):
        if index in finished:
            if json.loads(finished[index]["params"]) != params:
                raise ValueError(f"{trials_path} was made with a different budget; move it away first")
            print(f"Trial {index} already done: {finished[index]['params']}")
            continue

        config = {**base_config, **params}
        print(f"\n=== {args.model} trial {index + 1}/{len(trials)}: {params} ===")
        model, _ = train(config, seed, device, log_path=out_dir / f"trial{index}.log")
        _, all_ranks = evaluate_relations(model, splits, "val", num_entities)
        summary = summarize(all_ranks)
        print(f"Validation MRR: {summary['mrr']:.5f}")

        write_header = not trials_path.exists()
        with trials_path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if write_header:
                writer.writeheader()
            writer.writerow({
                "trial": index,
                "params": json.dumps(params, sort_keys=True),
                "val_mrr": f"{summary['mrr']:.8f}",
                "val_hits@10": f"{summary['hits@10']:.8f}",
                "n_queries": summary["n_queries"],
            })

    finished = read_finished(trials_path)
    best = max((finished[i] for i in range(len(trials))), key=lambda row: float(row["val_mrr"]))
    selected = {**base_config, **json.loads(best["params"])}

    selected_dir = Path("configs/kge") / dataset_component
    selected_path = selected_dir / f"{args.model}_selected.yaml"
    selected_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Selected by scripts/tune_kge.py: trial {best['trial']} of {len(trials)}, "
        f"validation MRR {float(best['val_mrr']):.5f} (dataset {dataset_name}, tuning seed {seed}).\n"
    )
    selected_path.write_text(header + yaml.safe_dump(selected, sort_keys=False), encoding="utf-8")
    print(
        f"\nBest {dataset_name} trial {best['trial']}: {best['params']} "
        f"(val MRR {float(best['val_mrr']):.5f})"
    )
    print(f"Selected config written to: {selected_path}")


if __name__ == "__main__":
    main()
