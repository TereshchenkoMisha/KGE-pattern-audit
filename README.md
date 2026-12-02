# KGE Pattern Audit

This project measures four training-only relation features and tests whether they predict relation-level KGE performance beyond training frequency. The study uses FB15k-237 for the confirmatory analysis and WN18RR for descriptive analysis. Feature definitions and evaluation rules are in [protocol.md](protocol.md); final results are in [reports/final_analysis.md](reports/final_analysis.md).

## Results and Artifacts

- Per-seed and mean test-MRR tables: `results/kge/`.
- FB15k-237 five-fold Ridge comparisons and feature ablations: `results/fb15k237_confirmatory/`.
- WN18RR leave-one-relation-out analyses: `results/wn18rr_descriptive/`.
- Per-relation feature tables and support audits: `results/features/`.
- Final-run inventory: `results/final_run_audit.json`.

All 32 final weight files are published separately in the [Google Drive weights folder](https://drive.google.com/drive/folders/1ftI-olC0e49NJT_4xfmWPCOMqMfVNoHe?usp=sharing). Binary weights are excluded from Git; configuration JSON, logs, validation tables, and test tables are versioned. The committed inventory reflects a checkout without downloaded weights. Follow the restoration steps below to check local completeness.

Choose the reproduction path for your goal. Run commands from the repository root in an activated Python 3.12 environment.

| Goal | Required inputs | Instructions |
|---|---|---|
| Reproduce the main tables, Ridge analysis, and figures | Versioned feature and per-seed result CSVs; plotting dependencies | [Build tables and figures](#build-tables-and-figures); use `--refresh-analysis` to refit Ridge |
| Recompute KGE test MRR from saved models | Published weights and standard dataset splits | [Download weights](#download-and-verify-final-weights), then [evaluate them](#evaluate-published-kge-weights) |
| Train KGE models again | Standard dataset splits and selected configurations | [Train from scratch](#train-kge-models-from-scratch), using a separate output directory |

The first path reproduces the key analysis tables without KGE training, dataset downloads, or checkpoint downloads. The second reruns evaluation, and the third reruns training and evaluation.

## Download and Verify Final Weights

Download [checkpoints.zip](https://drive.google.com/file/d/1Gmf-f8FuH6rwTc2hG3OG6zULrs9iuy8R/view?usp=drivesdk) into the repository root. The archive contains 20 FB15k-237 weights (four models, seeds 0–4) and 12 WN18RR weights (four models, seeds 0–2). Its size is 790,796,330 bytes and its SHA-256 is:

```text
5962d7a76c66d657b38dcee1984aeb98c34cefe6881cde4d6648714dd333bea4
```

Verify the archive and restore the weights:

```bash
python -m scripts.verify_checkpoint_archive --archive checkpoints.zip --extract
python -m scripts.check_final_runs --output results/final_run_audit.json
```

The first command checks the archive and all 32 weight hashes against [the manifest](checkpoints/final/manifest.json), then restores only `.pt` files to `checkpoints/final/<dataset>/`. Matching existing files are retained; different existing weights cause an error before extraction. It can verify the archive without extraction by omitting `--extract`. The full local inventory should report `Complete: 32/32; valid test tables: 32/32`. This inventory checks artifact presence and recorded checksums; it does not rerun model evaluation.

## Environment and Data

Use Python 3.12 and install the pinned dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

If the active environment has no `pip`, use the standalone `uv` command instead: `uv pip install -r requirements.txt`.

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

## Evaluate Published KGE Weights

After restoring the published weights and installing `requirements.txt`, recompute test MRR for one saved model:

```bash
python -m scripts.evaluate_kge \
  --model distmult --dataset FB15k-237 --seed 0 --split test \
  --checkpoint checkpoints/final/FB15k-237/distmult_seed0.pt \
  --output-root /tmp/kge-evaluation-check
```

This loads the saved model and the standard splits, downloading the dataset if necessary. It writes `seed0_test_relation_mrr.csv` and `seed0_test_summary.json` under `/tmp/kge-evaluation-check/results/kge/distmult/`. Compare these with the matching files under `results/kge/distmult/`. Numerical differences depend on the model and device: the checked DistMult example differed by at most `1e-8` per relation, while a TransE CPU/MPS comparison differed by up to `4.28e-6`. These are observed differences, not universal tolerance bounds; the checked cases and their effect on the analysis are recorded in [the reproducibility report](reports/reproducibility_check.md). The separate output directory preserves the published tables.

Replace the dataset, model, seed, and checkpoint path together to evaluate another saved run. WN18RR result paths include an additional `WN18RR/` component. `scripts.check_final_runs` checks inventory and consistency; it does not perform this evaluation.

## Train KGE Models from Scratch

Model settings are in `configs/kge/`; trial budgets are in `configs/tuning.yaml`. The final-run defaults are FB15k-237 seeds 0–4 and WN18RR seeds 0–2. For example, preview a new WN18RR TransE run with seed 0, then execute it:

```bash
python -m scripts.run_final_kge \
  --model transe --dataset WN18RR --seeds 0 \
  --output-root /tmp/kge-reproduction
python -m scripts.run_final_kge \
  --model transe --dataset WN18RR --seeds 0 \
  --output-root /tmp/kge-reproduction --execute
```

The preview prints commands; `--execute` performs training and evaluation. Use an empty output directory for a new experiment. Outputs use its `checkpoints/final/<dataset>/`, `logs/final/<dataset>/`, and `results/kge/` subdirectories. Omit `--seeds 0` to run the full seed group for the chosen dataset and model. All examples use the selected configurations.

Completed runs in the chosen output directory are skipped. The repository already contains published test tables: with the default output root, missing checkpoints cause an error to protect these outcomes; restored matching checkpoints make complete runs skip. Use the separate output directory above to train again. Repeating KGE training is optional when reproducing the key analysis tables from the saved results.

## Rebuild Seed Aggregation and Ridge Analysis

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

## Build Tables and Figures

This path uses the feature and per-seed test-result CSVs already in Git. From an activated Python 3.12 environment:

```bash
python -m pip install -r requirements-figures.txt
python -m scripts.build_report_assets
```

Use `uv pip install -r requirements-figures.txt` if using standalone uv. This builds eight CSV tables in `results/tables/` and three figures in `results/figures/`, each as a 300-dpi PNG and an SVG:

- `fb15k237_mae_and_improvement`: baseline/pattern MAE and paired bootstrap intervals.
- `fb15k237_oof_predictions`: observed versus held-out predicted MRR for all four models.
- `fb15k237_ablations`: MAE change after removing each structural feature.

Tables include coverage/exclusions, MAE, R², weighted sensitivity metrics, confidence intervals, ablations, all per-seed test results, and the 44-row WN18RR descriptive summary. Figure captions are in [reports/figure_captions.md](reports/figure_captions.md). TransE/RotatE exploratory status and WN18RR descriptive status are preserved. Manifests record source revision and CSV hashes.

The exporter rejects stale seed means, OOF targets, features, query counts, folds, MAE, and bootstrap intervals. To rebuild seed aggregation and all eight Ridge analyses before export, run:

```bash
python -m scripts.build_report_assets --refresh-analysis
```

This refits Ridge and its ablations; it does not train KGE models. To produce only CSV tables without Matplotlib, use `python -m scripts.build_report_assets --tables-only`. To validate inputs without writing outputs, use `python -m scripts.export_report_tables --check`.

## Documentation and Checks

- [Final report](reports/final_report.pdf)
- [Original project proposal](Proposal.pdf). The executed seed counts and protocol deviations are recorded in [protocol.md](protocol.md).
- [Study protocol](protocol.md)
- [Final analysis](reports/final_analysis.md)
- [Weight release and reproducibility check](reports/reproducibility_check.md)
- [Midway check](reports/midway_check.md)
- [Feature audit](reports/feature_audit.md)

Run the test suite and the clean-checkout checks from the repository root:

```bash
python -m unittest discover -s tests -v
python -m scripts.compare_ridge --synthetic
python -m scripts.freeze_folds --check
python -m scripts.check_final_runs --allow-missing --output results/final_run_audit.json
```

The CI workflow is defined in `.github/workflows/ci.yml`. It installs the plotting dependencies, runs the test suite and Ridge checks, verifies the frozen folds and final input tables, builds the report tables and figures in temporary directories, and checks the new-training command in preview mode. Full KGE training and published-weight downloads remain separate reproduction paths.
