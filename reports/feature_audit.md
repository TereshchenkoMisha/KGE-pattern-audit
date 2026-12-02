# Feature audit

## Coverage and support

Both feature tables use only the PyG standard training split and count distinct triples and entity pairs. No duplicate training triples were present in either loaded split.

| Dataset | Relations | Unique train triples | Relations with at least 50 triples | Below 50 |
|---|---:|---:|---:|---:|
| FB15k-237 | 237 | 272,115 | 236 | relation 209 (37 triples) |
| WN18RR | 11 | 86,835 | 11 | none |

The threshold list and per-relation counts are saved as `relations_below_50.csv` and `relation_support.csv` under `results/features/<dataset>/`. Feature values for every relation remain in `relation_features.csv`; the threshold controls Ridge target eligibility, not descriptive reporting.

## Composition audit

An ordered body `(p, q)` is retained only when it supports at least 10 distinct endpoint pairs after paths through all intermediate entities have been deduplicated. Candidate path counts are used only as a prefilter; the threshold is checked again on the deduplicated pair set. The best body's target matches, distinct-pair denominator, confidence, and relation IDs are saved in `best_composition_bodies.csv`.

| Dataset | Candidate bodies | Eligible after deduplication | Relations with a positive best-body score | Runtime |
|---|---:|---:|---:|---:|
| FB15k-237 | 4,884 | 4,752 | 233 | 36.473 s |
| WN18RR | 77 | 77 | 11 | 2.232 s |

The recorded extraction audit reconstructed one saved best body per dataset from the training pairs. For FB15k-237, relation `0` with body `(228, 0)` has 15 distinct supported pairs, 6 matches, and confidence `0.4`. For WN18RR, relation `0` with body `(0, 0)` has 1,841 distinct supported pairs, 205 matches, and confidence `0.11135`. Both checks passed the minimum support of 10. The executable deduplication tests in `tests/test_composition_audit.py` also verify that many paths to one endpoint pair do not satisfy the threshold, while ten distinct pairs do.

Reproduce the tables and audit JSON from the repository root:

```bash
python -m scripts.extract_features --dataset FB15k-237
python -m scripts.extract_features --dataset WN18RR
```

Machine-readable counts, runtime, output paths, and manual-check details are in each dataset's `composition_audit.json`.

## Verification after the issue 12–17 repair (2026-12-02)

WN18RR was downloaded from the standard PyG source and extracted again. All five
CSV tables matched the saved tables. The verification joins training pairs
independently, without reusing the composition adjacency/join helpers; its result
and runtime are appended as `independent_verification` in the WN18RR audit JSON.
The legacy `manual_best_body_check` key is retained for compatibility; the new
check is automated and records its method explicitly.

The full FB15k-237 rerun could not finish because its raw training download
stalled. Its task-created partial file was removed so it cannot be mistaken for
a complete raw split. Existing FB feature/support/body tables remain unchanged;
their numerator/denominator/confidence consistency and the distinct-pair threshold
are covered by the audit and regression tests. No new full FB extraction is
claimed here.
