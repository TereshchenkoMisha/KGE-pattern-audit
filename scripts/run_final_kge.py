"""Plan or execute selected final runs, stopping immediately on any failed command.

Default: print a plan. Add --execute to train/evaluate. Completed runs are skipped;
existing test outputs without a checkpoint require recovery or a new output root.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from scripts.aggregate_seeds import default_seeds
from scripts.check_final_runs import audit_run
from scripts.train_kge import run_paths
from src.dataset.loader import DATASET_NAMES
from src.models.kge import MODEL_NAMES


def commands_for_run(dataset: str, model: str, seed: int, output_root: Path,
                     restart_training: bool = False) -> list[list[str]]:
    paths = run_paths(model, seed, dataset, output_root)
    common = ["--model", model, "--dataset", dataset, "--seed", str(seed),
              "--output-root", str(output_root)]
    commands = []
    needs_training = not paths["checkpoint"].exists()
    if needs_training:
        # A saved outcome must not silently acquire a different model checkpoint.
        if (paths["results"] / f"seed{seed}_test_relation_mrr.csv").exists():
            raise FileNotFoundError(f"Recover {paths['checkpoint']} for the existing test output, "
                                    "or use a separate --output-root for an explicit rerun")
        component = Path() if dataset == "FB15k-237" else Path(dataset)
        config = Path("configs/kge") / component / f"{model}_selected.yaml"
        command = [sys.executable, "-m", "scripts.train_kge", "--config", str(config),
                   "--seed", str(seed), "--output-root", str(output_root)]
        if restart_training:
            command.append("--overwrite")
        commands.append(command)
    # New training already evaluates validation. Only recovery needs it again.
    for split in (("test",) if needs_training else ("val", "test")):
        commands.append([sys.executable, "-m", "scripts.evaluate_kge", *common, "--split", split])
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--output-root", type=Path, default=Path("."))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--restart-training", action="store_true", help="Replace logs from an interrupted training")
    args = parser.parse_args()
    seeds = args.seeds if args.seeds is not None else default_seeds(args.dataset)
    # Validate the entire plan before starting the first expensive command.
    plan = []
    for seed in seeds:
        status = audit_run(args.dataset, args.model, seed, args.output_root)
        if status["complete"]:
            print(f"Already complete: {args.dataset} {args.model} seed {seed}")
            continue
        commands = commands_for_run(args.dataset, args.model, seed, args.output_root, args.restart_training)
        plan.append((seed, commands))
    for seed, commands in plan:
        for command in commands:
            print(shlex.join(command), flush=True)
            if args.execute:
                subprocess.run(command, check=True)
        if args.execute:
            status = audit_run(args.dataset, args.model, seed, args.output_root)
            if not status["complete"]:
                raise RuntimeError(f"Run is incomplete after execution: {status}")


if __name__ == "__main__":
    main()
