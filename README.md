# KGE Pattern Audit

This project measures four training-only relation features and tests whether they predict relation-level KGE performance beyond training frequency. The study uses FB15k-237 for the confirmatory analysis and WN18RR for descriptive analysis. Feature definitions and evaluation rules are in [protocol.md](protocol.md); final results are in [reports/final_analysis.md](reports/final_analysis.md).

## Current Result Files

- Per-seed and mean test-MRR tables: `results/kge/`.
- FB15k-237 five-fold Ridge comparisons and feature ablations: `results/fb15k237_confirmatory/`.
- WN18RR leave-one-relation-out analyses: `results/wn18rr_descriptive/`.
- Per-relation feature tables and support audits: `results/features/`.
- Final-run inventory: `results/final_run_audit.json`.

The audit in this checkout reports 32 valid test tables and 0 complete runs because the 32 final `.pt` checkpoint files are absent. Configuration JSON, logs, validation tables, and test tables are present. The audit checks required artifact presence and test-table validity.

## Environment and Data

Use Python 3.12 and install the pinned dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

Load the standard PyG FB15k-237 splits (the first run downloads and processes the dataset):

```bash
python -m src.dataset.loader_fb15k_237
```

## Feature Extraction

Extract relation counts and structural features from training triples only:

```bash
python -m scripts.extract_features --dataset FB15k-237
python -m scripts.extract_features --dataset WN18RR
```

Each command writes relation features, support counts, below-threshold relations, best composition bodies, and a composition audit under `results/features/<dataset>/`. Definitions and thresholds are specified in [protocol.md](protocol.md); measured coverage and support results are in [reports/feature_audit.md](reports/feature_audit.md).

## Train and Evaluate KGE Models

Model settings are in `configs/kge/`; trial budgets are in `configs/tuning.yaml`. The final-run commands support FB15k-237 seeds 0–4 and WN18RR seeds 0–2. For example, preview and execute a WN18RR TransE run with:

```bash
python -m scripts.run_final_kge --model transe --dataset WN18RR
python -m scripts.run_final_kge --model transe --dataset WN18RR --execute
```

Replace the model or dataset to select another run group. Final-run outputs use `checkpoints/final/<dataset>/`, `logs/final/<dataset>/`, and `results/kge/`. The matching `.pt` checkpoints are not present in this checkout. See the run inventory at `results/final_run_audit.json`.

## Rebuild Issues 20–23

Aggregate per-relation test MRR across the configured seeds:

```bash
python -m scripts.aggregate_seeds --split test
python -m scripts.aggregate_seeds --split test --dataset WN18RR
```

Rebuild the four FB15k-237 Ridge comparisons on the frozen shared folds:

```bash
python -m scripts.freeze_folds --check
python -m scripts.compare_ridge --features results/fb15k237_val_ridge/relation_features.csv --mrr results/kge/transe/test_relation_mrr_mean.csv --fold-map results/fb15k237_confirmatory/fold_assignment.csv --output-dir results/fb15k237_confirmatory/transe --ablations
```

Use `distmult`, `complex`, and `rotate` in place of `transe` to rebuild the other model outputs. The comparison writes out-of-fold predictions, eligibility and exclusion tables, fold details, paired bootstrap intervals, weighted sensitivity metrics, and feature-ablation outputs.

Rebuild the WN18RR descriptive leave-one-relation-out comparison for each model:

```bash
python -m scripts.compare_ridge --features results/features/WN18RR/relation_features.csv --mrr results/kge/WN18RR/transe/test_relation_mrr_mean.csv --output-dir results/wn18rr_descriptive/transe --leave-one-out
```

Replace `transe` with each of the other three model names. The combined per-relation feature and MRR table is `results/wn18rr_descriptive/relation_summary.csv`.

## Documentation and Checks

- [Original project proposal](Proposal.pdf). The executed seed counts and protocol deviations are recorded in [protocol.md](protocol.md).
- [Study protocol](protocol.md)
- [Final analysis](reports/final_analysis.md)
- [Midway check](reports/midway_check.md)
- [Feature audit](reports/feature_audit.md)
- [Issues 12–17 implementation record](reports/issues_12_17.md)

Run the test suite and the clean-checkout checks from the repository root:

```bash
python -m unittest discover -s tests -v
python -m scripts.compare_ridge --synthetic
python -m scripts.freeze_folds --check
python -m scripts.check_final_runs --allow-missing --output results/final_run_audit.json
```

The CI workflow is defined in `.github/workflows/ci.yml`.
