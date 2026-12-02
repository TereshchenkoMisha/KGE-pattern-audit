# Final Analysis

## Scope and Input Coverage

The final analysis uses the canonical per-seed result tables in `results/kge/`. FB15k-237 has five test seeds (0–4) for each of TransE, DistMult, ComplEx, and RotatE. WN18RR has three test seeds (0–2) for each model. Seed means and sample standard deviations are in the per-model `test_relation_mrr_mean.csv` files; the combined tables are `results/kge/test_relation_mrr_all_models.csv` and `results/kge/WN18RR/test_relation_mrr_all_models.csv`.

| Dataset | Models | Seeds per model | Mean-MRR rows per model | Combined rows |
|---|---:|---:|---:|---:|
| FB15k-237 | 4 | 5 | 224 | 896 |
| WN18RR | 4 | 3 | 11 | 44 |

The seed aggregation checks relation-ID uniqueness within each input, relation coverage across seeds, valid MRR values, positive query counts, and query-count agreement across seeds.

## FB15k-237 Ridge Results

Each model uses the frozen five-fold relation map in `results/fb15k237_confirmatory/fold_assignment.csv`. Ridge targets require at least 50 unique training triples and a test-MRR row. The comparison retains 223 of 237 feature relations for each model. The 14 exclusions are 13 relations without a test-MRR row and one relation with fewer than 50 unique training triples. Each model has 223 paired baseline and pattern-model predictions on the same held-out relations. Alpha selection is nested within the outer training fold. Bootstrap intervals use 10,000 paired relation resamples with seed 0, conditional on the saved out-of-fold predictions; they do not repeat model fitting. Query-count-weighted results are a sensitivity analysis.

| Model | Baseline MAE | Pattern MAE | Improvement | Unweighted 95% interval | Weighted improvement | Weighted 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| TransE | 0.167700 | 0.157041 | 0.010659 | [0.002918, 0.018490] | −0.000133 | [−0.013620, 0.013731] |
| DistMult | 0.163197 | 0.154342 | 0.008855 | [0.002251, 0.015251] | 0.002678 | [−0.009102, 0.013991] |
| ComplEx | 0.164624 | 0.160058 | 0.004565 | [−0.001065, 0.009812] | −0.001063 | [−0.011566, 0.009589] |
| RotatE | 0.170355 | 0.158945 | 0.011410 | [0.004232, 0.018643] | 0.004468 | [−0.007671, 0.016150] |

Improvement is `baseline MAE − pattern-model MAE`; positive values favor the pattern model. Under the protocol criterion, the unweighted interval is above zero for DistMult. The ComplEx interval includes zero. TransE and RotatE intervals are above zero, but those test outcomes are classified as exploratory because their FB15k-237 results were inspected before the fold map and complete analysis settings were frozen. All four query-count-weighted intervals include zero.

Each model also has four leave-one-feature-out ablations, using the same outer folds and 223 relations: 892 out-of-fold ablation predictions per model. Predictions and summaries are in `results/fb15k237_confirmatory/<model>/`.

## WN18RR Descriptive Results

The WN18RR table `results/wn18rr_descriptive/relation_summary.csv` contains one row for each of 11 relation types and four models (44 rows total), with train support, feature values, mean test MRR, between-seed standard deviation, and test query count. `results/wn18rr_descriptive/<model>/` contains leave-one-relation-out predictions and metrics for each model. Each model has 11 predictions and no excluded relation types. Intervals use 10,000 relation bootstrap resamples with seed 0.

| Model | Baseline MAE | Pattern MAE | Improvement | Unweighted 95% interval | Weighted improvement | Weighted 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| TransE | 0.139573 | 0.138686 | 0.000887 | [−0.013810, 0.017405] | −0.006297 | [−0.018118, 0.005287] |
| DistMult | 0.407325 | 0.101816 | 0.305509 | [0.154035, 0.473495] | 0.484213 | [0.166435, 0.783788] |
| ComplEx | 0.393469 | 0.126601 | 0.266868 | [0.101514, 0.447801] | 0.463355 | [0.129343, 0.774803] |
| RotatE | 0.361804 | 0.162019 | 0.199785 | [0.048348, 0.337229] | 0.266414 | [0.113559, 0.301189] |

These are descriptive results over 11 relation types. They are reported as observed; WN18RR is not used to evaluate the FB15k-237 confirmatory criterion.

## Artifact Inventory

The repository contains 32 valid per-seed test tables, configurations, logs, validation tables, and summaries. All 32 matching binary weights are published in the [Google Drive folder](https://drive.google.com/drive/folders/1ftI-olC0e49NJT_4xfmWPCOMqMfVNoHe?usp=sharing). The [weight manifest](../checkpoints/final/manifest.json) records archive and individual checkpoint SHA-256 values. The committed `results/final_run_audit.json` describes a checkout without downloaded weights; follow the README restoration steps and rerun the inventory to check local completeness. An inventory check does not constitute model re-evaluation from saved weights.

Publication tables and figures can be rebuilt with `python -m scripts.build_report_assets`; captions are in [figure_captions.md](figure_captions.md).

## Reproduce the Analysis

Rebuild the seed means:

```bash
python -m scripts.aggregate_seeds --split test
python -m scripts.aggregate_seeds --split test --dataset WN18RR
```

For FB15k-237, run `scripts.compare_ridge` for each model with the frozen fold map and `--ablations`. For WN18RR, run it for each model with `--leave-one-out` and no frozen FB15k-237 fold map. Full commands are listed in `README.md`.
