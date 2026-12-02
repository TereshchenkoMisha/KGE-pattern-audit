# Issues 12–17: implementation and artifact status

Updated 2026-12-02. This report separates working code from completed benchmark
experiments. The source issue list originally used five seeds on both datasets;
the recorded WN18RR deviation uses three seeds for every model, including issues
17–19. The expected final study therefore has 32 runs: 20 FB15k-237 and 12 WN18RR.

| Issue | Status | Evidence / remaining work |
|---|---|---|
| 12 | Protocol recorded, historical deviations retained | Definitions, eligibility, nested Ridge, fixed folds, bootstrap and success criterion are in `protocol.md` and the analysis YAML. TransE/RotatE FB test outcomes remain late-frozen and exploratory. Hash normalization repairs portability without changing historical fold membership. |
| 13 | Implementation verified | Head/tail ranking over all entities, split-specific filtering, optimistic ties, target preservation and query-count/MRR checks are tested. The pilot and final evaluators share ranking code. |
| 14 | Implementation verified | All four models train, save, reload and evaluate on a tiny graph for both dataset names. Checkpoints survive validation failures. Final paths are isolated from the pilot; existing training runs are protected from accidental overwrite. |
| 15 | Feature extraction implemented and audited | Both datasets have feature/support/exclusion/body tables. The support threshold is applied to distinct endpoint pairs. Verification uses a separate train-pair join. WN18RR tables were independently regenerated and matched all five saved CSVs. |
| 16 | Eight selections available | FB15k-237 has eight validation trials per model, WN18RR three. Saved selections match the maximum validation MRR. Resume rejects duplicate, invalid and out-of-budget trials; new tuning runs snapshot their budget. Historical missing runtime/version records cannot be reconstructed. |
| 17 | Complete locally after explicit reruns | All 16 TransE/RotatE runs now have weights, configuration sidecars, logs and validation/test outputs. Original FB test outputs are preserved under `results/archive/issue17_original_fb15k237/`. New FB runs remain exploratory. Model weights still require a shared distribution location. |

## Runtime fixes

- Import `json` before writing validation summaries.
- Store package versions as plain strings; load legacy PyTorch version strings
  through a narrow weights-only allowlist.
- Save trained weights before validation, then enrich the checkpoint metadata.
- Save a readable configuration/provenance JSON beside every final checkpoint.
- Store final checkpoints under `checkpoints/final/<dataset>/` and logs under
  `logs/final/<dataset>/`; keep the pilot checkpoint at its historical path.
- Normalize saved Windows dataset paths when reading configurations.
- Check requested model, dataset and seed before evaluating a checkpoint; link
  test summaries to the exact checkpoint with SHA-256.

The tested Python 3.12 dependency versions are pinned in `requirements.txt`.
They describe the verification environment, not the historical training
environment. Original package-version records remain authoritative for old runs.

## Completed issue 17 and current artifact status

The full local audit now passes **32/32 complete runs and 32/32 valid test
tables**: 20 FB15k-237 runs (five seeds per model) and 12 WN18RR runs (three per
model). Issues 17, 18 and 19 are complete locally.

The original FB15k-237 TransE/RotatE weights were unavailable. Their original
CSV/JSON outputs were moved intact to
`results/archive/issue17_original_fb15k237/` before explicit retraining. The
canonical `results/kge/transe/` and `results/kge/rotate/` directories now contain
newly generated outcomes linked to the new final weights. These are exploratory
reruns; the original weights were not recovered and the late-freeze deviation
has not been reversed. Use the canonical rerun tables consistently in seed means
and downstream analyses; do not mix the archived outputs into those means.

Checkpoints/configuration JSON are under `checkpoints/final/<dataset>/`, logs
under `logs/final/<dataset>/`, and validation/test CSV/JSON under `results/kge/`.
The issue-specific audit is `results/issue17_audit.json`. Verify them with:

```bash
python -m scripts.check_final_runs --models transe rotate
python -m scripts.check_final_runs
```

The expected completion counts are 16/16 and 32/32 respectively. This is a local
artifact check, not proof that the weights have been uploaded. CSVs,
configuration JSON and logs can be committed separately; the `.pt` files still
need to be published or made available through a shared download link.

## Repeating the runs from the versioned interface

Use the selected configurations and protocol seed counts:

```bash
python -m scripts.run_final_kge --model transe --dataset FB15k-237 --execute
python -m scripts.run_final_kge --model rotate --dataset FB15k-237 --execute
python -m scripts.run_final_kge --model transe --dataset WN18RR --execute
python -m scripts.run_final_kge --model rotate --dataset WN18RR --execute
```

Completed runs are skipped. For independent retraining, add a separate
`--output-root` to each command and to its artifact check. To evaluate the
published outcomes from a fresh checkout, obtain the matching final weights
first; the legacy `checkpoints/transe_seed0.pt` remains a pilot model.

## Validation of the repair

- 31 unit/integration tests pass, including the actual training/evaluation CLI
  entry points for all four models and both dataset names on a tiny graph.
- The synthetic Ridge pipeline and historical validation pilot reproduce; all
  saved pilot metrics agree within 1e-12. The supplied frozen map also runs with
  nested Ridge and all four ablations.
- The historical 236-relation fold freeze passes checksum validation.
- The default completeness check passes for all 32 local final runs; the initial
  pre-training inventory correctly reported the missing artifacts.
- WN18RR's five feature tables were regenerated and matched. The attempted full
  FB15k-237 extraction was stopped after a stalled download; its partial raw file
  was removed. See `reports/feature_audit.md` for the precise verification scope.

## Subsequent issues

Issues 17–19 are complete locally. Issue 20 aggregates five FB15k-237 and three
WN18RR seeds per model from the canonical result directories. The basic Ridge/bootstrap/ablation code exists for issues 21–22.
Issue 23 still needs its separate descriptive leave-one-relation-out workflow;
the existing FB15k-237 five-fold command is not a substitute for that analysis.
