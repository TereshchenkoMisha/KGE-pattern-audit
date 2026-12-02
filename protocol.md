# KGE Pattern Audit — Study Protocol

## Research Question

Do training-only relation-pattern measurements predict per-relation KGE test MRR for relation types held out from the performance-prediction model, beyond training frequency?

## Data and Stages

The study uses the standard PyG train, validation, and test splits of `FB15k_237` and `WordNet18RR`. All relation features are calculated from training triples only.

The pilot is conducted on FB15k-237 with TransE (`seed=0`) and per-relation filtered validation MRR as the target. It uses five relation-level folds shared by both Ridge models. The pilot establishes the feature and evaluation pipeline before the midway check.

At the midway check, the pilot outputs, feature support counts, and composition availability are reviewed. WN18RR analysis begins after this check. WN18RR is used for descriptive analysis: per-relation feature values, support counts, and MRRs are reported, including leave-one-relation-out comparisons across its 11 relation types. All four models are tuned on WN18RR with three sampled trials per model from the same grids, sampling seed, training seed, 100-epoch limit, and validation-MRR selection rule. Final WN18RR test MRR is reported for all four models with three fixed seeds (0-2). The confirmatory FB runs use five fixed seeds (0-4). WN18RR does not determine or revise the FB15k-237 confirmatory criterion.

FB15k-237 is the primary benchmark for TransE, DistMult, ComplEx, and RotatE. DistMult and ComplEx outcomes are prospective under the recorded freeze chronology; TransE and RotatE outcomes, including reruns, are exploratory as documented below. Each model uses the same tuning budget, with hyperparameters selected on global validation filtered MRR, and five fixed seeds (0-4). The frozen budget is **8 trials from a 16-combination grid per model**, sampled without replacement with seed `0`; each trial uses training seed `0`, 100 epochs, and no early stopping. The selected trial is the one with the highest global validation MRR; ties keep the earliest sampled trial. The trial grids and seeds are in `configs/tuning.yaml`, and the complete analysis settings are in `configs/confirmatory_fb15k237.yaml`. The primary target is per-relation mean filtered test MRR across seeds; between-seed variation is reported separately. Standard filtered test MRR covers head- and tail-prediction queries, and the number of test queries is recorded for each relation. Validation MRR is used for tuning and the pilot; test MRR is used only as the final evaluation outcome.

**Freeze timing deviation:** the original TransE and RotatE FB15k-237 test-result artifacts were committed at 08:21 UTC+03 on 2026-12-01; the fold map and complete confirmatory analysis settings were committed at 13:19 UTC+03 the same day. Their original outcomes and the later TransE/RotatE reruns are classified as exploratory. The DistMult and ComplEx FB15k-237 test-result artifacts were committed at 11:30 UTC+03 on 2026-12-02, after the fold map and analysis settings were frozen. The deviation for TransE and RotatE is not repaired retroactively.

**WN18RR tuning deviation:** during execution on 2026-12-01, after the first completed WN18RR validation trials for TransE and DistMult had been observed, the WN18RR budget was reduced from eight to three trials per model to bound compute for its descriptive analysis. FB15k-237 remains at eight trials per model. Treat WN18RR tuning and selected configurations as descriptive and exploratory; this does not change the confirmatory FB15k-237 budget or success criterion.

**WN18RR seed deviation:** the reported seed range is 0-2 (three per model); any additional completed WN seeds remain outside the summary budget. This applies to the final runs of all four models. FB15k-237 uses five seeds (0-4) for all four models. WN18RR seed means and variation are descriptive and are not compared as confirmatory evidence.

**FB15k-237 TransE/RotatE timing:** the original test tables are preserved in
`results/archive/issue17_original_fb15k237/`. The canonical TransE and RotatE
tables are from the later runs recorded in `logs/final/FB15k-237/`; their test
outcomes remain exploratory because the earlier test outcomes had been inspected
before the fold map and complete analysis settings were frozen.

**Checkpoint availability:** the current repository contains the per-seed
configuration JSON, logs, validation tables, test tables, and summaries for all
32 configured runs. Binary `.pt` files are distributed in the
[published weights folder](https://drive.google.com/drive/folders/1ftI-olC0e49NJT_4xfmWPCOMqMfVNoHe?usp=sharing),
with archive and per-file hashes in `checkpoints/final/manifest.json`.
The committed `results/final_run_audit.json` describes a checkout before weight
restoration: 32 valid test tables and 0 complete runs. Restoring the matching
weights and rerunning the audit gives 32 complete runs; commands and separate
evaluation/training paths are in `README.md`.

## Filtered Ranking Convention

Each evaluated triple produces one head query and one tail query, ranked over all entity IDs. Validation filters other known true answers from train+validation; test filters train+validation+test. The target score is obtained from the same candidate-score matrix and the target remains among the candidates after filtering. Ties use the optimistic rank `1 + number of strictly higher scores`. Per-relation MRR is the mean reciprocal rank over both directions, with `n_queries` recorded. The query-count-weighted mean of relation MRR equals global MRR; consistency checks within a saved run allow eight-decimal CSV rounding. Cross-device reevaluation can introduce larger per-relation differences; the observed differences and numerical-sensitivity checks are documented in [the reproducibility report](reports/reproducibility_check.md).

## Feature Definitions

Counts use sets of distinct triples or pairs. For target relation `r`, `T_r` denotes its distinct training triples and `P_r = {(h,t): (h,r,t) is in training}` its distinct training pairs.

1. **Symmetry:** the fraction of triples `(h,r,t)` in `T_r` whose reverse `(t,r,h)` is also in training.
2. **Inversion:** the maximum, over `s != r`, of the fraction of pairs `(h,t)` in `P_r` for which `(t,s,h)` is in training. If no other relation has an inverse match, the value is `0`.
3. **Composition:** for each ordered body `(p,q)`, a pair `(h,t)` is body-supported when training contains `(h,p,z)` and `(z,q,t)` for at least one `z`. The body relations may coincide with one another or with target relation `r`. A body is eligible when it supports at least **10 distinct `(h,t)` pairs**. Its confidence is the fraction of distinct body-supported pairs that also occur in `P_r`; the composition feature is the maximum confidence across eligible bodies. The relation-level flag `composition_body_available` is `1` when at least one eligible body has a positive match with the target relation; otherwise composition is recorded as `0` and the flag is `0`. The flag is retained for reporting and is not a predictor in either Ridge model.
4. **1-to-N:** the mean number of distinct tails per distinct head for relation `r` in training.

The frequency predictor is `log(train_count)`, where `train_count = |T_r|` is the number of distinct training triples for the relation.

## Relation Eligibility and Held-Out Folds

Relations with fewer than **50 distinct training triples** are excluded as target relations from Ridge analysis, and their IDs and counts are reported. The threshold applies to Ridge target eligibility; descriptive feature values and support counts remain reportable for other relations.

On FB15k-237, feature relation IDs with at least 50 unique training triples are sorted by `relation_id`, shuffled once with a separate fold-assignment seed of `0`, and assigned round-robin to five folds for relation-level cross-validation. The resulting 236-row assignment is saved in `results/fb15k237_confirmatory/fold_assignment.csv`; its JSON sidecar records the source feature-table SHA-256. The map is frozen from training features and remains fixed across outcomes. Each fold holds out its relation types while Ridge is fitted on the other four folds. The same map is used for both Ridge models and all four KGE outcomes. Relations below the 50-triple threshold and relations without queries in the evaluated split are excluded from that outcome's Ridge evaluation; IDs and reasons are recorded separately. A relation without queries is not assigned a fabricated MRR, and the remaining relations keep their preassigned fold numbers.

WN18RR analysis followed the midway check. Its descriptive feature and MRR reporting includes per-relation support counts; leave-one-relation-out Ridge results apply the same 50-triple eligibility threshold and are interpreted as exploratory.

On 2026-12-02 the fold sidecar paths and hash convention were made portable:
UTF-8 text with LF endings is hashed for the feature snapshot and assignment;
the original Windows/CRLF source hash is retained. The historical CSVs and fold
membership are unchanged. Current feature extraction corrects reporting-only
availability flags for four FB15k-237 relations; the historical snapshot is
retained, and those flags are not Ridge predictors.

## Pilot Models and Evaluation

The pilot compares two Ridge regressions on FB15k-237, predicting TransE per-relation filtered validation MRR (`seed=0`):

1. **Frequency baseline:** `log(train_count)`.
2. **Pattern model:** `log(train_count)` plus symmetry, inversion, composition, and 1-to-N.

Predictors are standardized within each training fold, and Ridge regularization is tuned within that fold. Out-of-fold MAE and R-squared are reported for both models, along with paired MAE improvement, defined as baseline MAE minus pattern-model MAE (positive values favor patterns). Both models use identical held-out relations.

## Confirmatory Analysis and Success Criterion

For each of the four KGE models on FB15k-237, the frequency baseline and pattern model predict per-relation mean filtered test MRR across seeds 0-4. The primary metric is unweighted out-of-fold MAE over eligible relations; R-squared is secondary. Relation-level support, query counts, and paired MAE improvement are also reported. Query-count-weighted MAE and R-squared are sensitivity analyses because per-relation MRR estimates have unequal query counts; the weight is each relation's `n_queries`. Feature ablations remove one pattern feature at a time from the pattern model using the same outer folds.

Paired percentile bootstrap intervals use **10,000** resamples of eligible relation rows with replacement and bootstrap seed **0**. Each resample computes `MAE baseline - MAE pattern model` from the same sampled relations for both models. The 2.5th and 97.5th percentiles form the 95% interval. The resampling unit is the relation, not the query or seed. The query-count-weighted improvement and interval use uniformly resampled relations with `n_queries` as the within-resample weights. The same bootstrap procedure applies to each leave-one-feature-out ablation as a secondary analysis. Predictions are held fixed during resampling; the intervals do not include refitting the outer folds, retuning alpha, or retraining KGE models.

Under the predeclared per-model criterion, an unweighted primary interval with a lower bound above zero supports improvement; an interval including zero is inconclusive. The criterion is evaluated separately for all four KGE outcomes. Confirmatory interpretation applies to the prospective DistMult and ComplEx outcomes. TransE and RotatE retain exploratory status even when their intervals are above zero. Test MRR is not used to select KGE models or features.

## Recorded Outputs and Analysis Settings

The analysis files record the dataset split, feature table, composition availability flag, excluded relations, fold-to-relation mapping, model configurations, seeds, filtered-MRR query counts, out-of-fold predictions, absolute errors, and paired per-relation error differences. Protocol deviations and unavailable artifacts are stated in the reports. Feature definitions, thresholds, fold assignment, tuning budget, bootstrap settings, and the success criterion are specified in this protocol.
