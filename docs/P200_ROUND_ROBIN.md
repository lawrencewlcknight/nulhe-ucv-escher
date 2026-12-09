# P200 five-network head-to-head experiment

One evaluation-only Google Batch job plays **every pair** of the Wide, Standard,
Deep, Hybrid and Sequential P200 policies: ten predeclared comparisons. Each policy
faces each of the other four. This uses the existing native Limit Hold'em evaluator
and unchanged production policy exports, with no retraining or search.

## Frozen sources

| Policy | Source experiment | Iteration |
|---|---|---:|
| Wide P200 | hulhe-wide-p176-plus72-20261201-235114 | 5782 |
| Standard P200 | hulhe-p128-plus72-batch-20261202-000500 | 6608 |
| Deep P200 | hulhe-deep-p176-plus72-20261205 | 5398 |
| Hybrid P200 | hulhe-hybrid-p152-plus72-20261205 | 4675 |
| Sequential P200 | hulhe-sequential-p128-plus72-20261205-202213 | 3937 |

`hulhe_escher/data/p200_round_robin_sources.json` pins SHA-256 hashes for five
playable policies and five P200 publication markers, as well as their iterations,
active training times and complete architecture metadata. All ten artifacts were
downloaded and checked during implementation; markers match the completed local
continuation manifests. All five exports use corrected `objective_mass` policy
sampling. Standard means the historical production policy, not a diagnostic refit.

Every file hash is checked before deserialization. The evaluator validates P200
identity, game, encoder, architecture and the Sequential protected-training
protocol, and checks the inputs again after evaluation. Batch downloads only these
ten small inputs, with no replay or full training checkpoint.

P200 matches approximately 200 active training hours, not iterations, visited
nodes or training recipes. These are comparisons of the five saved policies;
they do not isolate architecture effects, quantify training-seed variance or
measure exploitability. Pairwise strength need not give a transitive ranking.

## Statistical design

- **10,000 pilot deal groups**, excluded from confirmation estimates.
- Every group shares an ordered nine-card deal across all ten matchups. Each
  matchup plays two hands with policies swapping seats and cards staying in their
  seats. Independent action streams are used for each matchup and leg.
- The statistical observation is the **mean of those two hands**, measured in
  big blinds. A shared group contains **20 hands**, not 20 independent samples.
- The pilot selects a common **500,000–2,000,000 confirmation groups**, using the
  maximum variance-based requirement among all ten matchups. This gives
  **1–4 million hands per matchup**, **10–40 million confirmation hands overall**,
  plus 200,000 pilot hands.
- Target **90% estimated power to detect 1 bb/100 per matchup**, two-sided.
  This is a planning estimate conditional on the pilot variance, not a guarantee
  that all pairs will differ significantly. Smaller or absent differences can
  remain inconclusive. The cap, estimated power, detectable effect and unresolved
  pilot variances are explicitly reported.
- Bonferroni familywise alpha **5%** across ten comparisons: **99.5% confidence
  intervals per comparison**. Simultaneous coverage is approximately at least 95%
  under the large-sample interval assumptions. Correlation across matchups does
  not invalidate Bonferroni. The two hands in a pair are never treated as
  independent observations.
- Confirmation size is written to `plan.json` before playing confirmation hands.
  It is not changed in response to observed wins or losses. If the full selected
  sample cannot fit the time budget with 20% headroom, confirmation is refused;
  a timeout or error yields descriptive partial results, never a significance
  claim from an unfinished sample.
- Fresh pilot/confirmation seeds **12091001/12091002**; separate smoke seed
  **12091901**. Existing experiment hands are not pooled into this analysis.

The report includes all ten estimates, adjusted intervals, conclusions, pilot
power calculations, sample counts, runtime and exact provenance. A signed 5×5
win-rate matrix gives row-policy performance against column-policy in bb/100;
confidence intervals and conclusions remain in the accompanying report.

## Compute and launch

**c4-standard-16**, **16 evaluation processes**, one Torch thread each,
**100 GB disk**, no automatic paid retries. Expected duration is provisionally
**3–6 hours**, based on earlier direct-policy evaluations; the pilot measures
actual throughput. Limits are **12 hours of evaluation**, a 12-hour-five-minute
child-process guard and a **14-hour Batch task ceiling**, including setup and
publication. Batch releases the VM and disk when the task ends.

The coordinator retains only a compact score matrix (160 MB at the maximum),
while complete pair records are journaled to disk. Small analytical progress
files are uploaded every two minutes. Final results and journals are uploaded
before publishing the successful completion receipt; source policies remain
outside the upload tree.

Prepare locally, inspect `launch.json`, and submit explicitly:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-p200-round-robin-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_p200_round_robin.py \
  --run-name "$RUN" --output "outputs/${RUN}-launch"

python3 tools/launch_p200_round_robin.py \
  --output "outputs/${RUN}-launch" --submit-prepared
```

Alternatively, add `--execute` to the first command. Preparing alone does not
upload files or allocate cloud resources. The launcher verifies archive/job
hashes and uses create-only uploads to protect existing runs.

```bash
gcloud batch jobs list --project=clever-overview-399515 --location=europe-west1 \
  --filter='name:hulhe-p200-round-robin' \
  --format='table(name.basename(),status.state)'
```

## Download analytical summaries only

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="REPLACE_WITH_ACTUAL_JOB_NAME"
mkdir -p "outputs/${RUN}-results"
gcloud storage rsync --recursive \
  --exclude='^(?!(?:launch\.json|sources\.json|cloud_status\.json|evaluation/(?:manifest\.json|plan\.json|pilot_summary\.json|report\.json|winrate_matrix\.json|progress\.json|comparison_report\.md))$).*' \
  "gs://clever-overview-399515-fhp-escher-results/hulhe/${RUN}" \
  "outputs/${RUN}-results"
```

This allowlist excludes models, replay, source archives, logs and raw hand
journals. Start with `evaluation/comparison_report.md`, `evaluation/report.json`
and `evaluation/winrate_matrix.json`. Raw journals remain in cloud storage for
optional deeper paired analysis.

## Validation

Tests cover all ten pairings, shared cards and seat swaps, distinct action streams,
familywise error control, variance-only pilot planning, compact-score equivalence,
source identity, corrected sampling and Sequential provenance. Failure tests
cover partial collection, changing inputs, insufficient time, checksums and final
upload ordering. Spawned-worker smoke tests exercise all five model loaders;
an additional local smoke uses the actual five production P200 policies.
Smoke outcomes are software checks, not playing-strength evidence.
