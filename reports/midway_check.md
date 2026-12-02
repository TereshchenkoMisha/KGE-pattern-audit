# C1 - Midway check

## Project question

Do training-only relation-pattern measurements predict per-relation KGE performance on held-out relation types beyond training frequency?

## Pilot status

The Ridge comparison is implemented for five shared relation-level folds. It compares a frequency baseline using `log(train_count)` with a pattern model that adds symmetry, inversion, composition, and 1-to-N. Both models use the same held-out relations. `alpha` is selected within each outer training fold, with standardization inside the cross-validation pipeline.

The FB15k-237 TransE validation table contains per-relation filtered MRR from one seed (`seed=0`). After joining it to the training-only feature table, **222 relations** met both Ridge eligibility conditions out of **237 feature rows**. The 15 exclusions were 14 relations without a validation-MRR row and one relation with fewer than 50 unique training triples. The one-to-one join retained 237 rows, with one row per relation. The saved out-of-fold prediction table has exactly one row and one prediction from each model for every included relation; the shared fold sizes are **45, 45, 44, 44, and 44**.

The five-fold nested Ridge comparison gave unweighted baseline MAE **0.12396**, pattern-model MAE **0.12242**, and `baseline MAE - pattern MAE` **0.00153**. The query-count-weighted MAEs were **0.09061** and **0.09435**, respectively, for weighted improvement **−0.00374**. Thus, the small unweighted gain reverses under query weighting. Paired 95% relation-bootstrap intervals were **[−0.00377, 0.00673]** unweighted and **[−0.01304, 0.00541]** weighted (10,000 resamples, seed 0). Both include zero. Alpha was selected separately inside each outer training fold, with scaling refit in each inner training split. The baseline-pattern comparison took **9.49 seconds**; all four additional ablations brought the full run to **30.32 seconds**. This is a sensitivity analysis on validation MRR for TransE with one seed, not confirmatory evidence.

Pilot leave-one-feature-out ablations use the same validation rows and folds. The table reports unweighted MAE and improvement over the frequency baseline (`baseline MAE - ablation MAE`): symmetry **0.12134 / +0.00262**, inversion **0.12242 / +0.00154**, composition **0.12676 / −0.00280**, and 1-to-N **0.12291 / +0.00105**. Each 95% bootstrap interval includes zero. These pilot values do not select or remove features from the frozen confirmatory model.

One training-data composition example is target relation `r=22` (`/education/educational_institution/students_graduates./education/education/student`) and ordered body `(p=81, q=22)`. The body supported **1,672 distinct pairs**, all 1,672 also present under the target relation, for confidence **1.000**. This exceeds the 10-pair minimum support.

## Reproduction

The clean-checkout checks can be run from the repository root with:

```bash
python -m unittest discover -s tests -v
python -m scripts.compare_ridge --synthetic
python -m scripts.compare_ridge --features results/fb15k237_val_ridge/relation_features.csv --mrr relation_mrr_val.csv --output-dir results/ci_pilot
```

These commands are also configured in `.github/workflows/ci.yml`. The CI job was added locally; its remote GitHub Actions result will appear after the branch is pushed.

Dataset preparation, feature extraction, TransE training/evaluation, and the real pilot command are documented in [README.md](../README.md). The exact feature table used and the pilot outputs are saved under `results/fb15k237_val_ridge/`; the fold mapping, exclusions, eligibility summary, per-relation predictions and error deltas, metrics, and ablations are retained there. The corresponding validation-MRR input is [relation_mrr_val.csv](../relation_mrr_val.csv). The confirmatory fold assignment and its source checksum are saved under `results/fb15k237_confirmatory/`.

## Work after the midway check

The frozen fold map and analysis settings are saved in `results/fb15k237_confirmatory/` and `configs/confirmatory_fb15k237.yaml`; the trial budget is recorded in `configs/tuning.yaml`. The repository now has eight FB15k-237 validation tuning trials for each model and five final test seeds each for TransE and RotatE. DistMult and ComplEx final test runs remain pending. WN18RR feature artifacts and three-trial tuning results for all four models are now available; WN18RR final test runs remain pending (three seeds per model). The final checkpoints, validation outputs and training logs for the existing FB15k-237 TransE/RotatE test results also need recovery. See `reports/issues_12_17.md` for current status. The TransE/RotatE test outputs predate the final protocol freeze (see [protocol.md](../protocol.md)); report those outcomes as late-frozen and exploratory. The frozen protocol applies prospectively to the pending test outcomes.
