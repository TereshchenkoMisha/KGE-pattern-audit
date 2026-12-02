# Implementation and Artifact Inventory (Issues 12–17)

## Protocol and Implementation Files

| Issue | Repository evidence |
|---|---|
| 12 | Feature definitions, thresholds, folds, tuning budget, bootstrap settings, and success criterion are recorded in `protocol.md` and `configs/confirmatory_fb15k237.yaml`. |
| 13 | Filtered head- and tail-ranking evaluation is implemented in `scripts/evaluate_kge.py`. |
| 14 | KGE training, checkpoint writing, loading, and evaluation entry points are in `scripts/train_kge.py`, `scripts/evaluate_kge.py`, and `scripts/run_final_kge.py`. |
| 15 | Feature, support, composition-body, below-threshold, and audit tables are present under `results/features/FB15k-237/` and `results/features/WN18RR/`. |
| 16 | Trial results and selected configurations are present under `results/tuning/` and `configs/kge/`. FB15k-237 uses eight trials per model; WN18RR uses three. |
| 17 | Per-seed configuration JSON, logs, validation tables, test tables, and summaries are present for TransE and RotatE on both datasets. Original FB15k-237 TransE/RotatE test tables are preserved in `results/archive/issue17_original_fb15k237/`. |

## Final-Run Audit

The current audit at `results/final_run_audit.json` checks 32 configured runs: 20 FB15k-237 runs (four models, five seeds) and 12 WN18RR runs (four models, three seeds). It records 32 valid test tables and 0 complete runs. Each run is missing its final `.pt` checkpoint. Configuration JSON, logs, validation tables, test tables, and summaries are present.

The canonical FB15k-237 TransE and RotatE tables contain outcomes from the explicit later runs recorded in `logs/final/FB15k-237/`. Those outcomes remain exploratory because the earlier test results were inspected before the fold map and complete analysis settings were frozen. The earlier tables remain unchanged in the archive directory.

## Audit Command

Run the inventory from the repository root:

```bash
python -m scripts.check_final_runs --dataset all --output results/final_run_audit.json --allow-missing
```

The command reports missing artifacts and validates existing test tables. It does not create checkpoint files or evaluate a model.
