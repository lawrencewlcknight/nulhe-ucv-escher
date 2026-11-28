# Sequential P56 versus the other Limit Hold’em P56 policies

Evaluate the saved protected Sequential P56 against corrected historical Small,
Wide, Deep and Hybrid P56. This is one evaluation-only Google Batch job, with four
predeclared primary comparisons. It uses the established duplicate-deal evaluator
and downloads only five playable policies and their five publication markers.

## Sources

| Policy | Source experiment | Iteration |
|---|---|---:|
| Sequential P56 | hulhe-sequential-p32-plus24-20261127-144740 | 1126 |
| Small P56 | hulhe-p32-plus24-batch-20261118-1105 | 1943 |
| Wide P56 | hulhe-wide-p32-plus24-20261124-112651 | 1703 |
| Deep P56 | hulhe-deep-p32-plus24-20261124-112723 | 1516 |
| Hybrid P56 | hulhe-hybrid-p32-plus48-20261126-053915 | 1347 |

`hulhe_escher/data/sequential_p56_comparison_sources.json` pins every SHA-256,
iteration and actual active-training time. All five cloud policies were downloaded
and checked during implementation. Small, Wide and Deep match the earlier P56
round-robin pins. All exports use corrected objective-mass policy-group sampling.
Small is the production P56 checkpoint, not either corrected P32 refit.

All input hashes are checked before deserialization. The evaluator also verifies
production P56 markers, game and encoder compatibility, architecture types and the
Sequential protected-training protocol/coefficient. Inputs are checked again after
evaluation. Equal active training hours do not imply equal iterations, training
recipes or total compute; these comparisons assess these particular saved policies.
They do not isolate architectural effects, training-seed variance or exploitability.

## Statistical design

- Four tests: Sequential versus Small, Wide, Deep and Hybrid, all at P56.
- Positive **bb/100** favours Sequential; units are big blinds per 100 hands.
- Every fresh deal is played twice per matchup with seats swapped. Each shared
  deal group contains eight hands, and contributes one seat-averaged observation
  per comparison. Hands within a deal are not independent observations.
- **10,000 pilot groups**, excluded from all reported confirmation estimates.
- Select a common **100,000–1,000,000 confirmation-group** budget using the maximum
  requirement across all four comparisons, targeting **80% estimated power for
  2 bb/100** per comparison. Sample caps and achieved precision remain visible.
- Bonferroni familywise alpha **5%**, alpha **0.0125** per test, giving **98.75%**
  intervals. Correlation across matchups does not invalidate this adjustment.
- Freeze the confirmation count after the pilot. No stopping based on outcomes;
  insufficient estimated runtime fails before confirmation, and partial results
  never support confirmatory claims.
- Fresh pilot/confirmation seeds **929561/929562**; smoke seed **929961**.

No opponent-versus-opponent matches, Fell Omen 2 matches, policy fitting, self-play
collection or replay downloads are part of this job. Existing comparisons are not
pooled into the new tests. Reports contain per-matchup estimates, adjusted intervals,
sample counts, power planning, runtime and exact input provenance.

## Runtime and launch

Use **c4-standard-16**, **eight evaluation workers**, a **50 GB disk**, a six-hour
evaluation budget, a six-hour-five-minute process guard and a **seven-hour Batch
ceiling**. These are safety limits, not a duration estimate. Automatic paid retries
are disabled. Batch releases its VM and disk; the source experiments remain intact.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-sequential-p56-vs-all-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_sequential_p56_comparison.py \
  --run-name "$RUN" --output "outputs/${RUN}-launch"

python3 tools/launch_sequential_p56_comparison.py \
  --output "outputs/${RUN}-launch" --submit-prepared
```

Alternatively, add `--execute` to the preparation command to submit immediately.
The launcher checks source/output separation and the prepared archive hash, then
uses create-only uploads to prevent replacing an existing experiment.

```bash
gcloud batch jobs list --project=clever-overview-399515 --location=europe-west1 \
  --filter='name:hulhe-sequential-p56-vs-all' \
  --format='table(name.basename(),status.state)'
```

## Download analytical summaries only

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="REPLACE_WITH_ACTUAL_JOB_NAME"
mkdir -p "outputs/${RUN}-results"
gcloud storage rsync --recursive \
  --exclude='^(?!(?:launch\.json|sources\.json|cloud_status\.json|evaluation/(?:manifest\.json|plan\.json|report\.json|comparison_report\.md))$).*' \
  "gs://clever-overview-399515-fhp-escher-results/hulhe/${RUN}" \
  "outputs/${RUN}-results"
```

This allowlist excludes models, source archives, logs and raw hand journals. Start
with `evaluation/comparison_report.md` and `evaluation/report.json`.

## Validation

Tests cover source hashes, matching game/encoder and architecture, corrected
sampling, protected Sequential provenance, paired sampling and familywise alpha,
pilot exclusion, runtime/sample caps, incomplete-run handling, source replacement,
cloud transfer boundaries, final-status publication and offline Batch packaging.
A spawned-worker smoke test exercises all five architecture loaders; a separate
local smoke run uses the five actual production P56 policies. Smoke outcomes are
not evidence of playing strength.
