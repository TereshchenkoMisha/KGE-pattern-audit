# Midway Check

This document records the validation pilot used at the midway stage. Final test
results and their interpretation are reported in [final_analysis.md](final_analysis.md).

## Project Question

Do training-only relation-pattern measurements predict per-relation KGE performance on held-out relation types beyond training frequency?

## Pilot Design

The pilot compared two Ridge models on five shared relation-level folds. The baseline used `log(train_count)`. The pattern model added symmetry, inversion, composition, and 1-to-N. Alpha was selected within each outer training fold, with scaling fitted inside the inner folds.

The target was TransE filtered validation MRR with `seed=0`. Of 237 feature relations, 222 met Ridge eligibility. The 15 exclusions were 14 relations without a validation-MRR row and one relation with fewer than 50 unique training triples. The join retained one row per relation. The five fold sizes were 45, 45, 44, 44, and 44.

## Pilot Results

The unweighted baseline MAE was **0.12396** and the pattern-model MAE was **0.12242**, for `baseline MAE − pattern MAE` of **0.00153**. The query-count-weighted MAEs were **0.09061** and **0.09435**, respectively; the weighted improvement was **−0.00374**.

The paired 95% relation-bootstrap intervals were **[−0.00377, 0.00673]** unweighted and **[−0.01304, 0.00541]** weighted (10,000 resamples, seed 0). Both intervals include zero. The initial comparison took **9.49 seconds**; the comparison with four feature ablations took **30.32 seconds**.

| Feature removed | Ablation MAE | Baseline MAE minus ablation MAE |
|---|---:|---:|
| Symmetry | 0.12134 | 0.00262 |
| Inversion | 0.12242 | 0.00154 |
| Composition | 0.12676 | −0.00280 |
| 1-to-N | 0.12291 | 0.00105 |

Each ablation's 95% bootstrap interval included zero. These pilot values are validation results for one TransE seed; they are separate from the final test analyses.

## Composition Example

For target relation `r=22` (`/education/educational_institution/students_graduates./education/education/student`), the ordered body `(p=81, q=22)` supported 1,672 distinct pairs. All 1,672 pairs were present under the target relation; confidence was **1.000**. This support exceeds the 10-pair minimum.

## Pilot Artifacts and Commands

Pilot features and predictions are in `results/fb15k237_val_ridge/`. Query-count-weighted pilot outputs are in `results/fb15k237_val_ridge_weighted/`. The target table is `relation_mrr_val.csv` at the repository root.

```bash
python -m scripts.compare_ridge --features results/fb15k237_val_ridge/relation_features.csv --mrr relation_mrr_val.csv --output-dir /tmp/kge-validation-pilot --ablations
```

This command repeats the comparison and all four feature ablations in a separate
directory, preserving the published pilot artifacts and their recorded runtimes.

The frozen fold map and final results are documented in [protocol.md](../protocol.md) and [final_analysis.md](final_analysis.md). The commands for the final analyses are in [README.md](../README.md).
