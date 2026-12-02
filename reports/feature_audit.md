# Feature Audit

## Training-Split Coverage

Both feature tables use the standard PyG training split. Counts are based on distinct triples and entity pairs. No duplicate training triples were present in either loaded split.

| Dataset | Relations | Unique training triples | Relations with at least 50 triples | Below 50 triples |
|---|---:|---:|---:|---|
| FB15k-237 | 237 | 272,115 | 236 | relation 209 (37 triples) |
| WN18RR | 11 | 86,835 | 11 | none |

For each dataset, `results/features/<dataset>/` contains `relation_features.csv`, `relation_support.csv`, `relations_below_50.csv`, `best_composition_bodies.csv`, and `composition_audit.json`. The 50-triple threshold controls Ridge target eligibility; feature values and support counts are retained for all relations.

## Composition Support

An ordered body `(p, q)` is eligible only when it supports at least 10 distinct endpoint pairs after paths through intermediate entities are deduplicated. Candidate path counts are a prefilter; the support threshold is applied to the deduplicated pair set. The saved best-body table records target matches, distinct-pair denominator, confidence, and relation IDs.

| Dataset | Candidate bodies | Eligible after deduplication | Relations with positive best-body score | Recorded runtime |
|---|---:|---:|---:|---:|
| FB15k-237 | 4,884 | 4,752 | 233 | 36.473 s |
| WN18RR | 77 | 77 | 11 | 2.232 s |

The audit records a reconstructed saved best body for each dataset. FB15k-237 relation `0` with body `(228, 0)` has 15 distinct supported pairs, 6 matches, and confidence `0.4`. WN18RR relation `0` with body `(0, 0)` has 1,841 distinct supported pairs, 205 matches, and confidence `0.11135`.

## Data Verification

On 2026-12-02 both datasets were regenerated in a clean clone of `main` at
`2344b212d25308e0a16065cc69f9ae6f9750cd94`. Cached standard raw train/validation/test
files were copied into the clone, and the PyG processed data was rebuilt there.
Features used only the training split. This check supersedes the earlier
incomplete FB15k-237 extraction, whose download had stalled; a new raw-data
download was not part of this verification.

For each dataset, all five checked CSVs matched the published tables with
absolute tolerance `1e-12`: `relation_features_base.csv`, `relation_features.csv`,
`relation_support.csv`, `relations_below_50.csv`, and `best_composition_bodies.csv`.
Independent reconstruction of a saved composition body also passed for both
datasets. In this repeat the composition calculations took 4.192 seconds for
FB15k-237 and 0.266 seconds for WN18RR. The earlier recorded timings in the table
above remain the timings of the published audits; runtime is environment-dependent.

The regenerated feature tables were then used to rebuild seed aggregation and
all eight Ridge analyses. The eight exported result tables matched the published
values within `1e-10`, excluding recorded runtimes. See
[reproducibility_check.md](reproducibility_check.md) for the environment and
analysis checks. The historical FB15k-237 feature snapshot and frozen fold map
were retained.

## Reproduce Feature Tables

```bash
python -m scripts.extract_features --dataset FB15k-237
python -m scripts.extract_features --dataset WN18RR
```
