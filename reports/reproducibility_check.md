# Reproducibility check — updated 2026-12-03

The latest complete-project audit checked a clean clone of `main` at
`db451ee98543e17bf6bf8b983d89cfa7ae66461d` on 2026-12-03. Its code, feature CSVs,
per-seed results, report tables, figures, and expanded CI workflow were committed.
Earlier checks on 2026-12-02 used
`2344b212d25308e0a16065cc69f9ae6f9750cd94`. This note consolidates those checks
with the additional feature, ranking, and saved-weight checks reported in the
updated final report.

## Environment and clean-checkout commands

A new Python 3.12.15 environment was prepared on 2026-12-02 by installing
`requirements-figures.txt`, including the core project dependencies, from PyPI.
All 47 resolved packages installed successfully. The same environment was used
for the 2026-12-03 audit. The pinned project and plotting versions are in
[requirements.txt](../requirements.txt) and
[requirements-figures.txt](../requirements-figures.txt).

In that environment, the complete test suite passed **41 tests** and
`python -m scripts.build_report_assets` rebuilt all eight CSV tables and the
three PNG/SVG figures in the clean clone. The 2026-12-02 comparison found all
three PNG files byte-identical to the published figures. The latest audit again
passed all 41 tests and rebuilt the figures. Source CSV hashes, figure input
hashes, frozen folds, and the local 32-run artifact inventory also passed.

The latest verified GitHub Actions run for the audited commit
[completed successfully](https://github.com/TereshchenkoMisha/KGE-pattern-audit/actions/runs/46966498569).
The workflow covers report-figure construction and a preview of the README
training command with a separate output root. Its checks also passed locally in
the clean checkout, including the 41-test suite, synthetic Ridge comparison,
validation pilot, frozen folds, report construction, training preview, and final
artifact inventory.

The README now documents three reproduction paths: rebuild analysis from saved
CSVs, evaluate published weights into a separate directory, and train into a
new output root. The new-training example is checked in preview mode; short
train/save/reload/evaluate cases are covered by the test suite. Full KGE training
was not repeated during this audit.

The exact README saved-weight evaluation example was also executed in a separate
checkout with the restored DistMult FB15k-237 seed-0 weight and cached raw data.
It produced 224 relation rows and 40,932 queries in `/tmp/kge-evaluation-check`.
Relation IDs and query counts matched the published results; the maximum
per-relation MRR difference was `1e-8`. The published tables were preserved.

## Features

Both datasets' features were recalculated from cached standard raw splits after
rebuilding the PyG processed data in the clone. All five checked feature CSVs
per dataset matched the published values within `1e-12`; independent saved-body
composition checks passed. This verifies processing and extraction from the
cached raw data, rather than a new dataset download. Details and repeat timings
are in [feature_audit.md](feature_audit.md).

An additional independent reference check used NumPy RNG seed `20261203` to
generate **100 small random graphs** with six entities and four nonempty relation
types each. Distinct edges were sampled with probability `0.2`; empty relation
sets were given a self-loop. The composition support threshold was sampled from
`1`, `3`, and `10`. A brute-force reference enumerated endpoint pairs and all
intermediate entities for every ordered body `(p, q)`, deduplicated the supported
pairs, and computed the maximum target-match fraction. Symmetry, inversion, and
1-to-N were also checked directly against set-based definitions, and duplicate
input triples were checked to leave the grouped pair sets unchanged.

All **400 relation cases** matched the reference within `1e-14`. These random-graph
checks were separate audit diagnostics; they are not additional tests in the
41-test suite and are not currently CI steps.

## Independent filtered-ranking check

For all four KGE scoring models, an independent reference scored all seven
candidate entities for 12 query triples from a small known-triple graph with
three relation types. It excluded other known true answers, retained the target,
and counted strictly higher scores to obtain the optimistic rank. Head and tail
predictions were checked separately, with model initialization seed `7`.

The evaluator matched this reference for candidate chunk sizes `1`, `3`, and `7`
for every model and query. This diagnostic checks filtering, target retention,
both prediction directions, and agreement across these chunk sizes. It is
separate from the existing unit tests for filtered evaluation.

## Tuning-log consistency

All eight model/dataset combinations had their complete configured trial sets:
eight trials per FB15k-237 model and three per WN18RR model, or 44 trials in total.
Saved trial IDs and parameters matched the sampled grids. For each combination,
the selected configuration matched the highest saved validation-MRR trial under
the earliest-trial tie rule, after normalizing portable dataset paths. This check
did not use test MRR for selection or repeat KGE tuning.

## Published weights

The [Drive folder](https://drive.google.com/drive/folders/1ftI-olC0e49NJT_4xfmWPCOMqMfVNoHe?usp=sharing)
contains `checkpoints.zip` (790,796,330 bytes). The Drive-reported SHA-256 matches
the local archive:

```text
5962d7a76c66d657b38dcee1984aeb98c34cefe6881cde4d6648714dd333bea4
```

All 32 `.pt` members matched the checkpoint SHA-256 recorded in their canonical
per-seed test summaries: 20 FB15k-237 weights and 12 WN18RR weights. The
[manifest](../checkpoints/final/manifest.json) records every path, size, and hash.
The remote archive was identified by its server-reported size and SHA-256;
its identical local copy was used for extraction without downloading it again.

The restoration script extracted all 32 verified weights into a separate checkout.
`scripts.check_final_runs` then reported:

```text
Complete: 32/32; valid test tables: 32/32
```

Four saved-weight evaluations, one seed per model, were repeated on CPU in the
independent Python 3.12 environment using cached standard dataset splits.
DistMult and ComplEx were checked in the earlier audit; TransE and RotatE were
checked in the latest audit. Outputs were written to temporary directories,
preserving the published results.

| Dataset | Model / seed | Relations | Queries | Maximum per-relation MRR difference | Global MRR difference |
|---|---|---:|---:|---:|---:|
| FB15k-237 | TransE / 0 | 224 | 40,932 | 4.28e-6 | 6.92e-10 |
| FB15k-237 | DistMult / 0 | 224 | 40,932 | 1.0e-8 | 3.10e-11 |
| WN18RR | ComplEx / 0 | 11 | 6,268 | 0 | 6.96e-12 |
| WN18RR | RotatE / 0 | 11 | 6,268 | 0 | 7.90e-11 |

Relation IDs, query counts, and checkpoint hashes matched exactly. The TransE
source run records device `mps`; the repeat used CPU. Ten of its 224 relation rows
changed, with maximum difference `4.28e-6`; the overall MRR changed by only
`6.92e-10`. The DistMult row difference is one unit at the CSV's eight-decimal
precision. These observations show that `1e-8` is not a universal per-relation
reproduction tolerance across models and devices. No single cause for the
TransE differences was isolated by this check.

The remaining **28 runs** were checked for artifact completeness, configuration
identity, and linkage to test summaries; their test evaluations were not repeated.
Full KGE training and fresh dataset downloads were not repeated.

### TransE numerical sensitivity

A separate diagnostic replaced only the FB15k-237 TransE seed-0 per-relation CSV
with the CPU reevaluation, retaining the published seeds 1–4. It regenerated the
five-seed mean target and refitted the main Ridge comparison with the same frozen
fold map and nested alpha-selection procedure. This diagnostic did not replace
the published target, predictions, or metrics and did not rerun feature ablations.

| Metric | Published | Diagnostic | Difference |
|---|---:|---:|---:|
| Baseline MAE | 0.16770044898391454 | 0.1677004428555926 | -6.13e-9 |
| Pattern MAE | 0.1570414049174157 | 0.15704139852761295 | -6.39e-9 |
| MAE improvement | 0.01065904406649884 | 0.01065904432797965 | +2.61e-10 |
| Improvement CI lower bound | 0.002917610948839335 | 0.0029176106444309727 | -3.04e-10 |
| Improvement CI upper bound | 0.018489972260718208 | 0.018489972703177683 | +4.42e-10 |

The unweighted interval remains above zero, and the weighted interval continues
to include zero. The interpretation is unchanged for this diagnostic. It does
not establish cross-device invariance for every seed, model, or ablation;
TransE's exploratory status is also unchanged.

The Drive metadata readback during the 2026-12-03 audit confirmed **Viewer** access
for anyone with the link on both the folder and archive. Owner access was retained,
and the server-reported archive size and SHA-256 matched the manifest.

## Tables and figures

The refresh command rebuilt seed means and all eight Ridge analyses from the
committed scripts in the clean clone, using the regenerated features:

```bash
python -m scripts.build_report_assets --refresh-analysis
```

All eight exported tables agreed with the published tables within `1e-10`,
excluding the expected differences in recorded runtime. Outputs comprise:

- 4 FB15k-237 main-result rows and 4 WN18RR descriptive metric rows;
- 2 coverage rows and 14 excluded FB15k-237 relation rows;
- 4,612 per-seed relation-MRR rows;
- 892 FB15k-237 out-of-fold predictions and 16 ablation summaries;
- 44 WN18RR relation/model summary rows.

Table manifests contain source revision, input hashes, and output CSV hashes.
Three PNG/SVG figures were rendered using Matplotlib 3.11.2 in the newly installed
environment. The published figures had also been visually inspected. Install
the optional plotting requirements before running the plotting command in
another environment. TransE/RotatE exploratory status and WN18RR descriptive status are
retained in tables, figures, and captions.

The complete test suite passed **41 tests**, including checks that reject stale
seed statistics, OOF targets, frozen fold assignments and confidence intervals,
and checks that prevent invalid archives from replacing existing weights.

During review of the updated five-page final report, all **80 numeric values**
in Table 1 matched the source metrics within their printed rounding. The added
global MRR means and sample standard deviations, mean within-relation standard
deviations, and WN18RR relation examples were also checked against the saved
summaries and CSVs. The presentation's eight plotted improvement points and 16
interval endpoints matched the source values within its rounded drawing geometry.

## Protocol chronology and interpretation

The feature definitions and snapshot, fold assignment, tuning budget, and paired
10,000-resample relation bootstrap are recorded in the protocol and configuration
files. The complete freeze preceded the committed DistMult/ComplEx FB15k-237
test artifacts but followed the original TransE/RotatE test artifacts. Some
feature, fold-generation, and bootstrap rules had already been described earlier;
the timing limitation concerns the complete freeze. TransE and RotatE retain
exploratory status, including their reruns. Rerunning the same experiment does
not remove the prior availability of those initial outcomes. WN18RR remains
descriptive.

The complete confirmatory settings and fold map were committed on 2026-12-01 at
13:19 UTC+03. The final FB15k-237 checkpoint metadata records DistMult creation
on 2026-12-02 at 00:13–00:23 UTC and ComplEx creation at 00:52–01:07 UTC. Their
matching test summaries reference the checkpoint SHA-256 values. This provides
artifact evidence for the later DistMult/ComplEx evaluation, alongside the
commit chronology; the original TransE/RotatE outcomes had already been seen.

Both unweighted and query-count-weighted MAE, R², improvement, and paired
bootstrap intervals are saved in the result tables. Independent recalculation
of all 80 point metrics across the eight analyses agreed within `1e-10`.
The unweighted primary interval for DistMult excludes zero; the ComplEx interval
includes zero, and all four FB15k-237 weighted intervals include zero. These
sensitivity results are reported alongside the primary results in
[final_analysis.md](final_analysis.md).
