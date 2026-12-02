# Reproducibility check — 2026-12-02

Checked the local `main` branch at `aadbc9b1c314d8fdb3323f73ca32e4cedd5ddfc6`
with the report/export and checkpoint-restoration additions in the working tree.
Existing working-tree analysis changes were preserved.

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

At verification time, both the folder and archive granted **Editor** access to
anyone with the link. Change this to **Viewer** when publishing the fixed release.
Sharing permissions were left unchanged.

## Tables and figures

The new refresh command rebuilt seed means and all eight Ridge analyses in a
separate clean local clone of `main`, with the new scripts copied into it:

```bash
python -m scripts.build_report_assets --refresh-analysis --tables-only
```

All eight exported tables agreed with the working-tree export within `1e-10`,
excluding the expected differences in recorded runtime. Outputs comprise:

- 4 FB15k-237 main-result rows and 4 WN18RR descriptive metric rows;
- 2 coverage rows and 14 excluded FB15k-237 relation rows;
- 4,612 per-seed relation-MRR rows;
- 892 FB15k-237 out-of-fold predictions and 16 ablation summaries;
- 44 WN18RR relation/model summary rows.

Table manifests contain source revision, input hashes, and output CSV hashes.
Three PNG/SVG figures were rendered using Matplotlib 3.11.2 with dependencies
available from the local package cache, and visually inspected. Install the
optional plotting requirements before running the plotting command in another
environment. TransE/RotatE exploratory status and WN18RR descriptive status are
retained in tables, figures, and captions.

The complete test suite passed **41 tests**, including checks that reject stale
seed statistics, OOF targets, frozen fold assignments and confidence intervals,
and checks that prevent invalid archives from replacing existing weights.
