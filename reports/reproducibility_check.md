# Reproducibility check — 2026-12-02

The latest audit checked a clean clone of `main` at
`2344b212d25308e0a16065cc69f9ae6f9750cd94`. Its code, feature CSVs, per-seed
results, report tables, and figures were committed. The documentation and CI
updates described below are checked locally against that revision.

## Environment and clean-checkout commands

A new Python 3.12.15 environment installed `requirements-figures.txt`, including
the core project dependencies, from PyPI. All 47 resolved packages installed
successfully. The pinned project and plotting versions are in
[requirements.txt](../requirements.txt) and
[requirements-figures.txt](../requirements-figures.txt).

In that environment, the complete test suite passed **41 tests** and
`python -m scripts.build_report_assets` rebuilt all eight CSV tables and the
three PNG/SVG figures in the clean clone. All three PNG files were byte-identical
to the published figures. Source CSV hashes, figure input hashes, frozen folds,
and the local 32-run artifact inventory also passed their checks.

The latest verified GitHub Actions run for the audited commit
[completed successfully](https://github.com/TereshchenkoMisha/KGE-pattern-audit/actions/runs/46929486290).
The CI updates accompanying this document add report-figure construction and a
preview of the README training command with a separate output root. Their local
checks do not imply that the updated workflow has already run on GitHub.
All seven runnable CI checks passed locally in a separate checkout with the
updated workflow, including the 41-test suite and report-figure construction.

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

Two saved-weight evaluations were repeated on CPU in an independent Python 3.12
environment using the cached standard dataset splits. Outputs were written to
temporary directories, preserving the original results.

| Dataset | Model / seed | Relations | Queries | Maximum per-relation MRR difference | Global MRR difference |
|---|---|---:|---:|---:|---:|
| FB15k-237 | DistMult / 0 | 224 | 40,932 | 1.0e-8 | 3.10e-11 |
| WN18RR | ComplEx / 0 | 11 | 6,268 | 0 | 6.96e-12 |

Relation IDs and query counts matched exactly. The FB15k-237 difference is one
unit at the CSV's eight-decimal precision. The other 30 models were checked for
artifact completeness, configuration identity, and linkage to test summaries;
their test evaluations were not repeated during this check. KGE training and
fresh dataset downloads were not repeated.

The latest Drive metadata readback confirms **Viewer** access for anyone with
the link on both the folder and archive. Owner access is retained. The archive's
server-reported size and SHA-256 are unchanged. Earlier checks had observed
Editor access; the latest readback supersedes that finding. No sharing mutation
was needed during this documentation update.

## Tables and figures

The refresh command rebuilt seed means and all eight Ridge analyses from the
committed scripts in the clean clone, using the regenerated features:

```bash
python -m scripts.build_report_assets --refresh-analysis --tables-only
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

## TA feedback and interpretation

Clean-checkout installation, the test suite, the pilot, frozen-fold checks, and
final-table consistency are covered by CI. The accompanying workflow changes
also cover report figures and the separate-output training preview.

The feature definitions and snapshot, fold assignment, tuning budget, and paired
10,000-resample relation bootstrap are recorded in the protocol and configuration
files. Their timing precedes the committed DistMult/ComplEx FB15k-237 test
artifacts, but follows the original TransE/RotatE test artifacts. Consequently,
the latter models retain exploratory status, including their reruns. This
deviation cannot be repaired retroactively by freezing files or rerunning the
same experiment. WN18RR remains descriptive.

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
includes zero, and all four FB15k-237 weighted intervals include zero. Report
these sensitivity results alongside the primary results, as in
[final_analysis.md](final_analysis.md).
