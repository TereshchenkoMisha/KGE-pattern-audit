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

The five WN18RR feature CSVs were regenerated from the standard PyG training split and matched the saved tables. The verification joins training pairs independently of the composition adjacency/join helpers; its result and runtime are recorded in `results/features/WN18RR/composition_audit.json`.

The existing FB15k-237 feature tables are present and are used by the frozen Ridge analysis. A full fresh FB15k-237 feature extraction was not completed in the recorded audit because the raw training-data download stalled. The saved FB15k-237 feature tables were not replaced by a partial extraction.

## Commands

```bash
python -m scripts.extract_features --dataset FB15k-237
python -m scripts.extract_features --dataset WN18RR
```
