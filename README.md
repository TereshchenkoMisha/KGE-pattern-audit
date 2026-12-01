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

Calculate train counts, symmetry, inversion, and mean tails per head:

```bash
python -m src.features.relation_features
```

Then add composition and its availability flag:

```bash
python -m src.features.composition
```

The complete table is written to `data/FB15k-237/relation_features.csv`. It includes the best body's relation IDs, matched-pair count, distinct-pair support, and composition availability for audit.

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

The midway report is in [reports/midway_check.md](reports/midway_check.md). After the check, the next stages are four KGE models with five seeds, the confirmatory FB15k-237 comparison, and descriptive WN18RR analysis.

## Confirmatory KGE runs (TransE, DistMult, ComplEx, RotatE)

All commands run from the repository root as modules (`python -m ...`), so `src` and `scripts` are importable. Model settings live in `configs/kge/<model>.yaml`; the shared tuning budget is in `configs/tuning.yaml`.

Check the models, the filtered evaluator, seed aggregation and Ridge analysis from a clean checkout:

```bash
python -m unittest discover -s tests -v
python -m scripts.compare_ridge --synthetic
python -m scripts.compare_ridge --features results/fb15k237_val_ridge/relation_features.csv --mrr relation_mrr_val.csv --output-dir results/ci_ridge
```

1. Tune each model on filtered validation MRR (same budget for every model). This writes `results/tuning/<model>/trials.csv` and the selected configuration `configs/kge/<model>_selected.yaml`; an interrupted run resumes from the finished trials:

   ```bash
   python -m scripts.tune_kge --model transe
   ```

2. Train and evaluate the selected configuration for seeds 0-4. Training writes `checkpoints/<model>_seed<k>.pt` and `logs/<model>_seed<k>.log`; evaluation writes `results/kge/<model>/seed<k>_test_relation_mrr.csv` (`relation_id, mrr, n_queries`) and a JSON summary with global MRR and Hits@1/3/10:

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

3. Combine the five seeds. `mrr` is the per-relation mean test MRR across seeds; `mrr_std`, `mrr_min` and `mrr_max` describe between-seed variation:

   ```bash
   python -m scripts.aggregate_seeds --split test
   ```

The per-model table `results/kge/<model>/test_relation_mrr_mean.csv` is the `--mrr` input for `scripts/compare_ridge.py`. Before looking at test MRR, create and commit the relation fold assignment from training features:

   ```bash
   python -m scripts.freeze_folds --features results/fb15k237_val_ridge/relation_features.csv
   ```

Then pass `--features results/fb15k237_val_ridge/relation_features.csv --fold-map results/fb15k237_confirmatory/fold_assignment.csv` to each model's Ridge comparison. The map includes all feature relations with at least 50 training triples, even if a relation has no query in a particular evaluated split; such relations remain in the map and are excluded from that outcome with a recorded reason. Its JSON sidecar records a SHA-256 digest of the feature snapshot. Use `--ablations` to write the four leave-one-feature-out results and paired bootstrap intervals.

For example, after seed aggregation:

```bash
python -m scripts.compare_ridge --features results/fb15k237_val_ridge/relation_features.csv --mrr results/kge/transe/test_relation_mrr_mean.csv --fold-map results/fb15k237_confirmatory/fold_assignment.csv --output-dir results/fb15k237_confirmatory/transe --ablations
```

The confirmatory point estimates are unweighted across eligible relations. Report query-count-weighted MAE and its paired relation-bootstrap interval as a sensitivity analysis; each relation remains the resampling unit, and query counts are used as weights within each resample. The prediction CSVs retain both absolute errors and their paired difference; `--ablations` also writes one out-of-fold row per relation and removed feature.

Filtering removes other true answers known from train+val for validation queries and from train+val+test for test queries; each triple gives one head and one tail query. The target score is taken from the same score matrix as the candidates, so the target never outranks itself through floating-point differences between separately computed scores (this happened with `scripts/evaluate_transe.py` on MPS).
