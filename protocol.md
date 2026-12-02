# C1 - The pattern audit, at scale

## Research question

Do training-only relation-pattern measurements predict per-relation KGE test MRR for relation types held out from the performance-prediction model, beyond training frequency?

## Data and stages

The study uses the standard PyG train, validation, and test splits of `FB15k_237` and `WordNet18RR`. All relation features are calculated from training triples only.

The pilot is conducted on FB15k-237 with TransE (`seed=0`) and per-relation filtered validation MRR as the target. It uses five relation-level folds shared by both Ridge models. The pilot establishes the feature and evaluation pipeline before the midway check.

At the midway check, the pilot outputs, feature support counts, and composition availability are reviewed. WN18RR analysis begins after this check. WN18RR is used for descriptive exploratory analysis: per-relation feature values, support counts and MRRs are reported, and leave-one-relation-out results are described without claims of reliable meta-prediction, given its 11 relation types. All four models are tuned on WN18RR with three sampled trials per model from the same grids, sampling seed, training seed, 100-epoch limit, and validation-MRR selection rule. Final WN18RR test MRR is reported for all four models with three fixed seeds (0-2). The confirmatory FB runs use five fixed seeds (0-4). WN18RR does not determine or revise the FB15k-237 confirmatory criterion.

The confirmatory experiment is conducted on FB15k-237 for TransE, DistMult, ComplEx, and RotatE. Each model uses the same predeclared tuning budget, with hyperparameters selected on global validation filtered MRR, and five fixed seeds (0-4). The frozen budget is **8 trials from a 16-combination grid per model**, sampled without replacement with seed `0`; each trial uses training seed `0`, 100 epochs, and no early stopping. The selected trial is the one with the highest global validation MRR; ties keep the earliest sampled trial. The trial grids and seeds are in `configs/tuning.yaml`, and the complete analysis settings are in `configs/confirmatory_fb15k237.yaml`. The primary target is per-relation mean filtered test MRR across seeds; between-seed variation is reported separately. Standard filtered test MRR covers head- and tail-prediction queries, and the number of test queries is recorded for each relation. Validation MRR is used for tuning and the pilot, while test MRR is used only as the confirmatory outcome.

**Freeze timing deviation:** the TransE and RotatE FB15k-237 test-result artifacts were committed at 08:21 UTC+03 on 2026-12-01; the fold map and complete confirmatory analysis settings were committed at 13:19 UTC+03 the same day. Therefore, their existing test outcomes are late-frozen and must be described as exploratory, not as prospectively confirmed results. This protocol applies prospectively to test outcomes not yet produced or inspected, including pending FB15k-237 DistMult and ComplEx test runs. The deviation is not repaired retroactively.

**WN18RR tuning deviation:** during execution on 2026-12-01, after the first completed WN18RR validation trials for TransE and DistMult had been observed, the WN18RR budget was reduced from eight to three trials per model to bound compute for its descriptive analysis. FB15k-237 remains at eight trials per model. Treat WN18RR tuning and selected configurations as descriptive and exploratory; this does not change the confirmatory FB15k-237 budget or success criterion.

**WN18RR seed deviation:** summaries are planned for seeds 0-2 (three per model); any additional completed WN seeds remain source artifacts but are outside the agreed summary budget. This applies to all four models, including issues 17-19. FB15k-237 retains five seeds (0-4) for all four models. WN18RR seed means and variation are descriptive and are not compared as confirmatory evidence. The initial 2026-12-02 repository audit found no WN18RR final test outputs or final checkpoints; issue 17 was incomplete at that point. The earlier statement that WN18RR test results were already included was unsupported by this checkout.

**Artifact recovery:** ten existing FB15k-237 TransE/RotatE test tables are retained as exploratory source outcomes. At the initial audit, their final checkpoints, training logs and validation outputs were absent; the sole legacy TransE checkpoint was the pilot configuration. Recover original weights or document explicit new runs with matching weights and outcomes before claiming reproducible completion. A rerun preserves original outputs in a separate archive or uses a separate output root, and remains exploratory for these already inspected outcomes.

**Subsequent execution update:** issue 17 has now been completed through explicit
new TransE/RotatE runs on both datasets. Original FB15k-237 CSV/JSON outcomes are
preserved in `results/archive/issue17_original_fb15k237/`; canonical output paths
contain the new reruns and their matching final artifacts. The complete local
inventory passes 32/32. The FB TransE/RotatE reruns remain exploratory because
those test outcomes had already been inspected; this does not restore a
prospective freeze. `.pt` availability to collaborators must be documented
separately from local completeness.

## Filtered ranking convention

Each evaluated triple produces one head query and one tail query, ranked over all entity IDs. Validation filters other known true answers from train+validation; test filters train+validation+test. The target score is obtained from the same candidate-score matrix and the target remains among the candidates after filtering. Ties use the optimistic rank `1 + number of strictly higher scores`. Per-relation MRR is the mean reciprocal rank over both directions, with `n_queries` recorded. The query-count-weighted mean of relation MRR equals global MRR; CSV comparisons allow eight-decimal rounding.

## Feature definitions

Counts use sets of distinct triples or pairs. For target relation `r`, `T_r` denotes its distinct training triples and `P_r = {(h,t): (h,r,t) is in training}` its distinct training pairs.

1. **Symmetry:** the fraction of triples `(h,r,t)` in `T_r` whose reverse `(t,r,h)` is also in training.
2. **Inversion:** the maximum, over `s != r`, of the fraction of pairs `(h,t)` in `P_r` for which `(t,s,h)` is in training. If no other relation has an inverse match, the value is `0`.
3. **Composition:** for each ordered body `(p,q)`, a pair `(h,t)` is body-supported when training contains `(h,p,z)` and `(z,q,t)` for at least one `z`. A body is eligible when it supports at least **10 distinct `(h,t)` pairs**. Its confidence is the fraction of distinct body-supported pairs that also occur in `P_r`; the composition feature is the maximum confidence across eligible bodies. The relation-level flag `composition_body_available` is `1` when at least one eligible body has a positive match with the target relation; otherwise composition is recorded as `0` and the flag is `0`. The flag is retained for reporting and is not a predictor in either Ridge model.
4. **1-to-N:** the mean number of distinct tails per distinct head for relation `r` in training.

The frequency predictor is `log(train_count)`, where `train_count = |T_r|` is the number of distinct training triples for the relation.

## Relation eligibility and held-out folds

Relations with fewer than **50 distinct training triples** are excluded as target relations from Ridge analysis, and their IDs and counts are reported. The threshold applies to Ridge target eligibility; descriptive feature values and support counts remain reportable for other relations.

On FB15k-237, feature relation IDs with at least 50 unique training triples are sorted by `relation_id`, shuffled once with a separate fold-assignment seed of `0`, and assigned round-robin to five folds for relation-level cross-validation. The resulting 236-row assignment is saved in `results/fb15k237_confirmatory/fold_assignment.csv`; its JSON sidecar records the source feature-table SHA-256. The map is frozen from training features and remains fixed across outcomes. Each fold holds out its relation types while Ridge is fitted on the other four folds. The same map is used for both Ridge models and all four KGE outcomes. Relations below the 50-triple threshold and relations without queries in the evaluated split are excluded from that outcome's Ridge evaluation; IDs and reasons are recorded separately. A relation without queries is not assigned a fabricated MRR, and the remaining relations keep their preassigned fold numbers.

WN18RR relation types are deferred until after the midway check. Its descriptive feature and MRR reporting includes per-relation support counts; any leave-one-relation-out Ridge results apply the same 50-triple eligibility threshold and are interpreted as exploratory.

On 2026-12-02 the fold sidecar paths and hash convention were made portable:
UTF-8 text with LF endings is hashed for the feature snapshot and assignment;
the original Windows/CRLF source hash is retained. The historical CSVs and fold
membership are unchanged. Current feature extraction corrects reporting-only
availability flags for four FB15k-237 relations; the historical snapshot is
retained, and those flags are not Ridge predictors.

## Pilot models and evaluation

The pilot compares two Ridge regressions on FB15k-237, predicting TransE per-relation filtered validation MRR (`seed=0`):

1. **Frequency baseline:** `log(train_count)`.
2. **Pattern model:** `log(train_count)` plus symmetry, inversion, composition, and 1-to-N.

Predictors are standardized within each training fold, and Ridge regularization is tuned within that fold. Out-of-fold MAE and R-squared are reported for both models, along with paired MAE improvement, defined as baseline MAE minus pattern-model MAE (positive values favor patterns). Both models use identical held-out relations.

## Confirmatory analysis and success criterion

For each of the four KGE models on FB15k-237, the frequency baseline and pattern model predict per-relation mean filtered test MRR across seeds 0-4. The primary metrics are unweighted out-of-fold MAE and R-squared over eligible relations, with relation-level support and query counts and paired MAE improvement also reported. Because per-relation MRR estimates have unequal query counts, report query-count-weighted MAE and R-squared as sensitivity analyses; the weight is each relation's `n_queries`. Feature ablations remove one pattern feature at a time from the pattern model using the same outer folds.

For each KGE model, calculate paired percentile bootstrap intervals from the out-of-fold predictions: draw **10,000** resamples of eligible relation rows with replacement, using bootstrap seed **0**. In each resample, compute `MAE baseline - MAE pattern model` from the same sampled relations for both models. The 2.5th and 97.5th percentiles form the 95% interval. The resampling unit is the relation, not the query or seed. Also report the query-count-weighted improvement and its paired interval; resample relations uniformly, then use `n_queries` as the within-resample weights. Apply the same bootstrap procedure to each leave-one-feature-out ablation as a secondary analysis. Improvement is confirmed for a KGE model only when the unweighted primary interval's lower bound is above zero; otherwise the result is inconclusive. Apply this criterion separately to TransE, DistMult, ComplEx, and RotatE. R-squared is secondary. Test MRR is not used to select KGE models or features.

## Reporting and reproducibility

The released analysis records the dataset split/version, feature table, composition availability flag, excluded relations, fold-to-relation mapping, model configurations, seeds, filtered MRR query counts, out-of-fold predictions, absolute errors, and paired per-relation error differences. Any protocol deviation is documented; for not-yet-run outcomes, deviations must be recorded before evaluation. Feature definitions, thresholds, fold assignment, tuning budget, bootstrap settings, and the success criterion remain fixed during evaluation.
