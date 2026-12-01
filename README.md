# KGE-pattern-audit

This project tests whether training-only relation patterns predict per-relation knowledge graph embedding performance beyond training frequency. Feature definitions and evaluation choices are recorded in [protocol.md](protocol.md).

## Environment and data

From the repository root, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Load the standard PyG FB15k-237 splits (the first run downloads and processes the dataset):

```bash
python -m src.dataset.loader_fb15k_237
```

## Extract relation features

Calculate train-only counts and structural features on either benchmark:

```bash
python -m scripts.extract_features --dataset FB15k-237
python -m scripts.extract_features --dataset WN18RR
```

For each dataset, this writes `relation_features.csv`, `relation_support.csv`,
`relations_below_50.csv`, `best_composition_bodies.csv`, and
`composition_audit.json` under `results/features/<dataset>/`. The audit records
the distinct-pair support check, composition runtime, and a manual verification
of a saved best body. The full feature definitions are in `protocol.md`; a
summary of the measured coverage and composition results is in
`reports/feature_audit.md`.

## Train and evaluate TransE

Train the configured TransE model and save its checkpoint:

```bash
python -m scripts.train_transe
```

Evaluate filtered validation MRR by relation using the saved checkpoint:

```bash
python -m scripts.evaluate_transe
```

This writes `relation_mrr_val.csv` in the project root.

## Ridge comparison on held-out relations

The comparison uses five shared relation-level folds. The frequency baseline uses `log(train_count)`; the pattern model adds symmetry, inversion, composition, and 1-to-N. Alpha is tuned within each outer training fold, with `StandardScaler` in the pipeline so scaling is refit inside each inner fold.

Run the deterministic synthetic pipeline check:

```bash
python -m scripts.compare_ridge --synthetic
```

Run the FB15k-237 validation pilot after extracting the feature and TransE MRR tables:

```bash
python -m scripts.compare_ridge --features data/FB15k-237/relation_features.csv --mrr relation_mrr_val.csv
```

The script accepts the feature column names `one_to_n` or `tails_per_head` and MRR columns `filtered_mrr` or `mrr`, `validation_queries` or `n_queries`. It checks for unique relation IDs before the one-to-one join. Ridge eligibility requires at least 50 unique training triples and one or more validation queries. Outputs under `results/fb15k237_val_ridge/` include a snapshot of the feature table used, eligibility counts, exclusion reasons, the fold-to-relation mapping, per-relation true MRR and both predictions, and unweighted and query-count-weighted MAE. The latter is a sensitivity analysis because relation MRR estimates have different query counts.

The midway report is in [reports/midway_check.md](reports/midway_check.md). The confirmatory FB15k-237 analysis covers all four KGE models with five seeds. WN18RR is descriptive: all four models are tuned and reported with three seeds.

## Confirmatory KGE runs (TransE, DistMult, ComplEx, RotatE)

All commands run from the repository root as modules (`python -m ...`), so `src` and `scripts` are importable. Model settings live in `configs/kge/<model>.yaml`; the shared tuning budget is in `configs/tuning.yaml`. The common pipeline accepts `FB15k-237` and `WN18RR`; WN18RR uses PyG's shared-ID split masks.

Check the models, the filtered evaluator, seed aggregation and Ridge analysis from a clean checkout:

```bash
python -m unittest discover -s tests -v
python -m scripts.compare_ridge --synthetic
python -m scripts.compare_ridge --features results/fb15k237_val_ridge/relation_features.csv --mrr relation_mrr_val.csv --output-dir results/ci_ridge
```

1. Tune each model on filtered validation MRR. FB15k-237 uses 8 trials per model; WN18RR uses 3 descriptive trials per model, as recorded in `configs/tuning.yaml`. FB15k-237 writes to `results/tuning/<model>/` and selects `configs/kge/<model>_selected.yaml`; WN18RR uses `results/tuning/WN18RR/<model>/` and `configs/kge/WN18RR/<model>_selected.yaml`. Interrupted runs resume from completed trials:

   ```bash
   python -m scripts.tune_kge --model transe
   python -m scripts.tune_kge --model transe --dataset WN18RR
   ```

2. Train and evaluate all four selected configurations on FB15k-237 for seeds 0-4 and on WN18RR for seeds 0-2. Training records config, package versions, device and elapsed time, and writes per-relation validation MRR before test evaluation. FB15k-237 checkpoints and logs use the existing root paths; WN18RR uses dataset-specific subdirectories. Evaluation writes per-relation CSV rows with `dataset, model, seed, relation_id, mrr, n_queries` and a JSON summary with global MRR and Hits@1/3/10:

   ```bash
   for seed in 0 1 2 3 4; do
       python -m scripts.train_kge --config configs/kge/transe_selected.yaml --seed "$seed"
       python -m scripts.evaluate_kge --model transe --seed "$seed" --split test
   done
   ```

   For PowerShell, use:

   ```powershell
   0..4 | ForEach-Object {
       python -m scripts.train_kge --config configs/kge/transe_selected.yaml --seed $_
       python -m scripts.evaluate_kge --model transe --seed $_ --split test
   }
   ```

   For WN18RR, use seeds `0, 1, 2`, replace the config with `configs/kge/WN18RR/<model>_selected.yaml`, and add `--dataset WN18RR` to evaluation. For PowerShell, use `0..2` in the same loop.

3. Combine the configured results. The aggregator defaults to all four models and five seeds for FB15k-237, and all four models with three seeds for WN18RR; pass `--models` or `--seeds` only when intentionally overriding them. `mrr` is the per-relation mean test MRR across seeds; `mrr_std`, `mrr_min` and `mrr_max` describe between-seed variation:

   ```bash
   python -m scripts.aggregate_seeds --split test
   python -m scripts.aggregate_seeds --split test --dataset WN18RR
   ```

The per-model table `results/kge/<model>/test_relation_mrr_mean.csv` is the FB15k-237 `--mrr` input for `scripts/compare_ridge.py`; WN18RR tables are under `results/kge/WN18RR/<model>/`. The fold assignment is derived only from the training feature table and is saved with its SHA-256 sidecar:

   ```bash
   python -m scripts.freeze_folds --features results/fb15k237_val_ridge/relation_features.csv
   ```

Then pass `--features results/fb15k237_val_ridge/relation_features.csv --fold-map results/fb15k237_confirmatory/fold_assignment.csv` to each model's Ridge comparison. The map includes all feature relations with at least 50 training triples, even if a relation has no query in a particular evaluated split; such relations remain in the map and are excluded from that outcome with a recorded reason. Its JSON sidecar records a SHA-256 digest of the feature snapshot. Use `--ablations` to write the four leave-one-feature-out results and paired bootstrap intervals.

For example, after seed aggregation:

```bash
python -m scripts.compare_ridge --features results/fb15k237_val_ridge/relation_features.csv --mrr results/kge/transe/test_relation_mrr_mean.csv --fold-map results/fb15k237_confirmatory/fold_assignment.csv --output-dir results/fb15k237_confirmatory/transe --ablations
```

The confirmatory point estimates are unweighted across eligible relations. Report query-count-weighted MAE and its paired relation-bootstrap interval as a sensitivity analysis; each relation remains the resampling unit, and query counts are used as weights within each resample. The prediction CSVs retain both absolute errors and their paired difference; `--ablations` also writes one out-of-fold row per relation and removed feature.

The saved TransE and RotatE test outputs predate the final protocol/fold freeze. Treat these two sets of test results as late-frozen exploratory outcomes; the protocol does not retroactively label them confirmatory. Apply the frozen design prospectively to test outcomes that have not yet been produced or inspected.

Filtering removes other true answers known from train+val for validation queries and from train+val+test for test queries; each triple gives one head and one tail query. The target score is taken from the same score matrix as the candidates, so the target never outranks itself through floating-point differences between separately computed scores (this happened with `scripts/evaluate_transe.py` on MPS).
