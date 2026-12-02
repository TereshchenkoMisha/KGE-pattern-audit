# KGE-pattern-audit

This project tests whether training-only relation patterns predict per-relation knowledge graph embedding performance beyond training frequency. Feature definitions and evaluation choices are recorded in [protocol.md](protocol.md).

## Environment and data

Use Python 3.12 and install the pinned, tested dependencies from the repository root.
Historical runs retain the package versions recorded in their own logs:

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

This writes `relation_mrr_val.csv` in the project root. The pilot retains
`checkpoints/transe_seed0.pt`; final runs use `checkpoints/final/<dataset>/`
and cannot overwrite this pilot checkpoint. Both evaluators use the same ranking code.

## Ridge comparison on held-out relations

The comparison uses five shared relation-level folds. The frequency baseline uses `log(train_count)`; the pattern model adds symmetry, inversion, composition, and 1-to-N. Alpha is tuned within each outer training fold, with `StandardScaler` in the pipeline so scaling is refit inside each inner fold.

Run the deterministic synthetic pipeline check:

```bash
python -m scripts.compare_ridge --synthetic
```

Run the FB15k-237 validation pilot after extracting the feature and TransE MRR tables:

```bash
python -m scripts.compare_ridge --features results/features/FB15k-237/relation_features.csv --mrr relation_mrr_val.csv --output-dir results/pilot_recomputed
```

The script accepts the feature column names `one_to_n` or `tails_per_head` and MRR columns `filtered_mrr` or `mrr`, `validation_queries` or `n_queries`. It checks for unique relation IDs before the one-to-one join. Ridge eligibility requires at least 50 unique training triples and one or more validation queries. The historical `results/fb15k237_val_ridge/` directory retains the source feature snapshot. New comparison runs write eligibility counts, exclusion reasons, folds, per-relation true MRR and both predictions, and unweighted and query-count-weighted MAE to their output directory. The latter is a sensitivity analysis because relation MRR estimates have different query counts.

The midway report is in [reports/midway_check.md](reports/midway_check.md).
The planned FB15k-237 analysis covers four models with five seeds; existing
TransE/RotatE outcomes are exploratory because of the late protocol freeze.
WN18RR is descriptive with three seeds per model. The current issue status and
artifact recovery requirements are in [reports/issues_12_17.md](reports/issues_12_17.md).

## Confirmatory KGE runs (TransE, DistMult, ComplEx, RotatE)

All commands run from the repository root as modules (`python -m ...`), so `src` and `scripts` are importable. Model settings live in `configs/kge/<model>.yaml`; the shared tuning budget is in `configs/tuning.yaml`. The common pipeline accepts `FB15k-237` and `WN18RR`; WN18RR uses PyG's shared-ID split masks.

Check the models, the filtered evaluator, seed aggregation and Ridge analysis from a clean checkout:

```bash
python -m unittest discover -s tests -v
python -m scripts.compare_ridge --synthetic
python -m scripts.compare_ridge --features results/fb15k237_val_ridge/relation_features.csv --mrr relation_mrr_val.csv --output-dir results/ci_ridge
python -m scripts.freeze_folds --check
python -m scripts.check_final_runs --allow-missing
```

1. Tune each model on filtered validation MRR. FB15k-237 uses 8 trials per model; WN18RR uses 3 descriptive trials per model, as recorded in `configs/tuning.yaml`. FB15k-237 writes to `results/tuning/<model>/` and selects `configs/kge/<model>_selected.yaml`; WN18RR uses `results/tuning/WN18RR/<model>/` and `configs/kge/WN18RR/<model>_selected.yaml`. Interrupted runs resume from completed trials:

   ```bash
   python -m scripts.tune_kge --model transe
   python -m scripts.tune_kge --model transe --dataset WN18RR
   ```

2. Train and evaluate selected configurations on FB15k-237 for seeds 0-4 and
   WN18RR for seeds 0-2. Preview the commands first, then execute them:

   ```bash
   python -m scripts.run_final_kge --model transe --dataset WN18RR
   python -m scripts.run_final_kge --model transe --dataset WN18RR --execute
   ```

   These Python commands also work in PowerShell. Substitute `rotate`, `distmult`
   or `complex` and the required dataset. Default seed counts follow the protocol.
   The runner stops on the first failure and skips complete runs. An old test table
   without its checkpoint requires recovery. Use a separate `--output-root` for an
   explicit rerun or alternative configuration. `--restart-training` allows retrying
   interrupted training logs. For a single new run:

   ```bash
   python -m scripts.train_kge --config configs/kge/WN18RR/transe_selected.yaml --seed 0
   python -m scripts.evaluate_kge --model transe --dataset WN18RR --seed 0 --split test
   ```

   Checkpoints and human-readable JSON metadata are saved to
   `checkpoints/final/<dataset>/<model>_seed<seed>.{pt,json}`; logs go to
   `logs/final/<dataset>/`. Training saves the checkpoint immediately after the
   last epoch, then adds validation metadata after successful validation. An
   existing training run requires a separate output root or explicit `--overwrite`.
   A recovered checkpoint can be evaluated with `--checkpoint /path/to/file.pt`;
   dataset, model and seed must match. Older `TorchVersion` metadata is supported
   with weights-only loading. Pilot checkpoints are rejected by the final evaluator.

   Results retain the existing `results/kge/<model>/` FB15k-237 layout and
   `results/kge/WN18RR/<model>/` WN18RR layout. Each seed has validation/test CSV
   rows `dataset, model, seed, relation_id, mrr, n_queries` and JSON summaries.
   Test summaries include a checkpoint SHA-256 linking the scores to the weights.

   Check issue 17 (16 expected runs) or all final runs (32 expected runs):

   ```bash
   python -m scripts.check_final_runs --models transe rotate --output results/issue17_audit.json
   python -m scripts.check_final_runs --output results/final_run_audit.json
   ```

   Exit status 1 means missing/invalid artifacts. `--allow-missing` is for CI:
   unfinished runs are allowed, but inconsistent existing artifacts still fail.

3. Combine the configured results. The aggregator defaults to all four models and five seeds for FB15k-237, and all four models with three seeds for WN18RR; pass `--models` or `--seeds` only when intentionally overriding them. `mrr` is the per-relation mean test MRR across seeds; `mrr_std`, `mrr_min` and `mrr_max` describe between-seed variation:

   ```bash
   python -m scripts.aggregate_seeds --split test
   python -m scripts.aggregate_seeds --split test --dataset WN18RR
   ```

The per-model table `results/kge/<model>/test_relation_mrr_mean.csv` is the FB15k-237 `--mrr` input for `scripts/compare_ridge.py`; WN18RR tables are under `results/kge/WN18RR/<model>/`. Verify the historical fold freeze without recreating it:

   ```bash
   python -m scripts.freeze_folds --check
   ```

Then pass `--features results/fb15k237_val_ridge/relation_features.csv --fold-map results/fb15k237_confirmatory/fold_assignment.csv` to each model's Ridge comparison. The map includes all feature relations with at least 50 training triples, even if a relation has no query in a particular evaluated split; such relations remain in the map and are excluded from that outcome with a recorded reason. Its JSON sidecar records a SHA-256 digest of the feature snapshot. Use `--ablations` to write the four leave-one-feature-out results and paired bootstrap intervals.

For example, after seed aggregation:

```bash
python -m scripts.compare_ridge --features results/fb15k237_val_ridge/relation_features.csv --mrr results/kge/transe/test_relation_mrr_mean.csv --fold-map results/fb15k237_confirmatory/fold_assignment.csv --output-dir results/fb15k237_confirmatory/transe --ablations
```

The confirmatory point estimates are unweighted across eligible relations. Report query-count-weighted MAE and its paired relation-bootstrap interval as a sensitivity analysis; each relation remains the resampling unit, and query counts are used as weights within each resample. The prediction CSVs retain both absolute errors and their paired difference; `--ablations` also writes one out-of-fold row per relation and removed feature.

The saved TransE and RotatE test outputs predate the final protocol/fold freeze. Treat these two sets of test results as late-frozen exploratory outcomes; the protocol does not retroactively label them confirmatory. Apply the frozen design prospectively to test outcomes that have not yet been produced or inspected.

Filtering removes other true answers known from train+val for validation queries and from train+val+test for test queries; each triple gives one head and one tail query. The target score comes from the same score matrix as the candidates and is restored after masking. Ties use the optimistic rank, `1 + count(score > target_score)`.

Fold metadata hashes the feature snapshot and assignment after UTF-8/LF
normalization. Windows line endings therefore do not invalidate the freeze.
Ridge checks both hashes before using a supplied map. The original CRLF hash is
retained as provenance; no relation assignment or predictor value was changed.

## Overnight queue for issues 18 and 19 (macOS)

From the activated Python 3.12 environment and repository root:

```bash
mkdir -p logs
nohup caffeinate -i bash scripts/run_issues_18_19.sh >> logs/nightly_18_19.log 2>&1 < /dev/null &
```

This sequentially runs DistMult and ComplEx on both datasets. It skips complete
runs, uses the selected configurations and protocol seed counts, stops on the
first error, and finishes with a 16-run artifact audit in
`results/issues_18_19_audit.json`. `nohup` lets the queue survive closing Terminal;
`caffeinate -i` prevents idle sleep while it runs. Leave the Mac connected to power
with the lid open. A switched-off display does not require stopping the queue.

Follow the combined output from another terminal:

```bash
tail -f logs/nightly_18_19.log
```

Ctrl+C stops `tail`, leaving the queue running. A lock directory at
`logs/issues_18_19.lock` prevents starting this queue twice and is removed on normal
exit or an ordinary error. After a reboot/forced termination, confirm the queue is
no longer running before removing a leftover lock with
`rmdir logs/issues_18_19.lock`. An interrupted training run may require the existing
`--restart-training` recovery option; completed seeds do not need retraining.
