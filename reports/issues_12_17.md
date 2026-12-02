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
| 17 | Incomplete artifacts | Ten valid FB15k-237 test CSV/summary pairs exist for TransE/RotatE. Their final weights, config sidecars, logs and validation outputs are absent. Six WN18RR runs (two models × seeds 0–2) have no final artifacts in this checkout. |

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

## Completing issue 17

1. Obtain the actual final FB15k-237 TransE/RotatE checkpoints, training logs and
   configuration/provenance files from their original execution machines. The
   existing `checkpoints/transe_seed0.pt` is the pilot and must not substitute for
   a final run. Do not invent missing timings or versions.
2. Put recovered weights/sidecars under the documented final paths and logs under
   `logs/final/FB15k-237/`. Verify model, seed and selected configuration. Evaluate
   validation and test from those weights. If recovery is impossible, use a
   separate `--output-root` for explicitly labeled exploratory reruns and retain
   the original test tables as source artifacts.
3. Execute WN18RR TransE/RotatE seeds 0–2 from the selected configurations. The
   runner previews commands by default and starts training only with `--execute`:

   ```bash
   python -m scripts.run_final_kge --model transe --dataset WN18RR --execute
   python -m scripts.run_final_kge --model rotate --dataset WN18RR --execute
   ```

4. Require the issue-specific inventory to exit successfully:

   ```bash
   python -m scripts.check_final_runs --models transe rotate --output results/issue17_audit.json
   ```

   It checks 16 expected runs: 10 FB15k-237 and 6 WN18RR. Each requires a checkpoint,
   config sidecar, completed training log, and both validation/test CSV and JSON
   outputs. It validates metadata, selected settings, query counts, weighted MRR
   agreement and the test/checkpoint fingerprint.

No long final training run was executed as part of the code repair. The initial
inventory has **10 valid test tables out of 32**, and **0 complete artifact sets**.
Use the checker rather than this dated snapshot as new results are added.

## Validation of the repair

- 31 unit/integration tests pass, including the actual training/evaluation CLI
  entry points for all four models and both dataset names on a tiny graph.
- The synthetic Ridge pipeline and historical validation pilot reproduce; all
  saved pilot metrics agree within 1e-12. The supplied frozen map also runs with
  nested Ridge and all four ablations.
- The historical 236-relation fold freeze passes checksum validation.
- Existing test artifacts pass the inventory with `--allow-missing`; the default
  completeness check correctly fails because required artifacts are absent.
- WN18RR's five feature tables were regenerated and matched. The attempted full
  FB15k-237 extraction was stopped after a stalled download; its partial raw file
  was removed. See `reports/feature_audit.md` for the precise verification scope.

## Subsequent issues

Issue 18 requires eight DistMult runs and issue 19 eight ComplEx runs: five
FB15k-237 and three WN18RR each. Issue 20 aggregates five and three seeds,
respectively. The basic Ridge/bootstrap/ablation code exists for issues 21–22.
Issue 23 still needs its separate descriptive leave-one-relation-out workflow;
the existing FB15k-237 five-fold command is not a substitute for that analysis.
