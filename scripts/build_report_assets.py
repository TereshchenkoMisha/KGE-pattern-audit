"""Build issue 24 tables and figures; optionally refresh issues 20–23 first."""

import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys

from scripts.export_report_tables import export_tables
from src.dataset.loader import DATASET_NAMES
from src.models.kge import MODEL_NAMES


def refresh_analysis(repo: Path) -> None:
    def run(module, *arguments):
        subprocess.run([sys.executable, "-m", module, *arguments], cwd=repo, check=True)

    run("scripts.freeze_folds", "--check")
    for dataset in DATASET_NAMES:
        run("scripts.aggregate_seeds", "--dataset", dataset, "--split", "test")
    for model in MODEL_NAMES:
        run("scripts.compare_ridge",
            "--features", "results/fb15k237_val_ridge/relation_features.csv",
            "--mrr", f"results/kge/{model}/test_relation_mrr_mean.csv",
            "--fold-map", "results/fb15k237_confirmatory/fold_assignment.csv",
            "--output-dir", f"results/fb15k237_confirmatory/{model}", "--ablations")
        run("scripts.compare_ridge",
            "--features", "results/features/WN18RR/relation_features.csv",
            "--mrr", f"results/kge/WN18RR/{model}/test_relation_mrr_mean.csv",
            "--output-dir", f"results/wn18rr_descriptive/{model}", "--leave-one-out")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--tables-only", action="store_true", help="No plotting dependencies required")
    parser.add_argument("--refresh-analysis", action="store_true",
                        help="Recompute seed means, nested Ridge and ablations; no KGE training")
    args = parser.parse_args()
    if not args.tables_only and importlib.util.find_spec("matplotlib") is None:
        parser.error("Install requirements-figures.txt first, or use --tables-only")
    repo = args.repo.resolve()
    tables_dir, figures_dir = repo / args.tables_dir, repo / args.figures_dir
    if args.refresh_analysis:
        refresh_analysis(repo)
    tables = export_tables(repo, tables_dir)
    if args.refresh_analysis:
        tables["wn18rr_relation_summary.csv"].to_csv(
            repo / "results/wn18rr_descriptive/relation_summary.csv", index=False)
    for name, table in tables.items():
        print(f"{name}: {len(table)} rows")
    if not args.tables_only:
        from scripts.plot_results import plot_tables
        plot_tables(tables_dir, figures_dir)


if __name__ == "__main__":
    main()
