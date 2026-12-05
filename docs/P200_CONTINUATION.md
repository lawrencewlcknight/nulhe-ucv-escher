# Standard Limit Hold'em: P200 plus 72 hours

Resume the corrected standard (smaller) network from
`hulhe-p128-plus72-batch-20261202-000500`, full recovery **state_006608**,
and add **72 active training hours**, ending at **P272**. This is a continuation
of the standard learner, separate from the Wide architecture experiments.

Preserve the original corrected trainer, model weights, replay, optimizers, actor
random states, training seed, architecture, learning rates and update schedules.
The policy reservoir remains **4,000,000 rows**. Corrected `objective_mass`
grouped-policy sampling remains enabled; no sampler migration is reapplied.

## Recovery and checkpoints

The saved P200 policy, full-state manifest, training contract and original trainer
archive are pinned in `hulhe_escher/data/standard_p200_continuation_source.json`.
Cloud metadata confirms iteration **6,608**, active time **720504.7447759877
seconds**, and a successful full restore with exactly matching playable policy.

The coordinator verifies the pinned recovery manifest before downloading replay,
then checks the production contract and archived trainer before training.
All recovery shards are checksum-verified during actual restoration.
The source run and earlier standard source prefixes cannot be used as output.

| Policy | Additional active training |
|---|---:|
| P200 | Saved baseline |
| P206 | 6 hours |
| P212 | 12 hours |
| P218 | 18 hours |
| P224 | 24 hours |
| P230 | 30 hours |
| P236 | 36 hours |
| P242 | 42 hours |
| P248 | 48 hours |
| P254 | 54 hours |
| P260 | 60 hours |
| P266 | 66 hours |
| P272 | 72 hours |

Targets are cumulative relative to the actual P200 active time. Stages finish
their current iteration. Active training excludes policy extraction, saving,
restoration, transfers and evaluation, which add elapsed time.

Each checkpoint exports a playable policy and full recovery, verifies restoration
in a fresh process, and uploads recovery before publishing its marker. All thirteen
playable policies remain available. Older full recoveries in the new run may be
pruned after successor publication; the final P272 full state and original
`training_source.tar.gz` remain available for continuation. Source runs stay intact.

## Evaluation after training

- **Primary:** P272 versus P200; two-sided 95% confidence interval; target
  **1 bb/100** at 80% estimated power; **400,000–1,000,000 confirmation pairs**.
- **Adjacent comparisons:** each new checkpoint against its predecessor.
- **Fell Omen 2:** all thirteen policies on shared seat-swapped deals, reporting
  absolute performance and twelve paired changes relative to P200. Retain the
  established free-fold-to-check adaptation.
- The 24 secondary comparisons use alpha **0.05/24**, giving **99.7917%**
  intervals. Confirmatory secondary claims require primary success.
- Secondary tests target **2 bb/100**, using **100,000–1,000,000 confirmation
  pairs/groups**. Each 10,000-group pilot is excluded from confirmation estimates.
- Fresh seed offset **15,000,000** gives head-to-head pilot seeds
  **15220301 + 10*i** for i=0..12 and FO2 pilot seed **15221501**;
  confirmation seeds are pilot seeds plus one.

Power is a planning estimate. Report achieved precision and binding time/sample
caps. Inconclusive results do not establish equivalence. This is one continued
training seed; intervals describe evaluation uncertainty, not training-seed variation.

The primary keeps four times each adjacent match's scheduling weight. Initially
20% of the 18-hour evaluation budget is reserved for head-to-head matches, with
3,240 seconds allocated to the primary. Unused time flows to remaining matches
and then FO2. A shortfall in required evaluations preserves the results and fails
the task rather than reporting the experiment complete.

## Google Batch and launch

One **c4-standard-16**, **eight collection workers**, **eight training threads**,
then eight evaluation workers, with a **200 GB disk**. Guards allow **90 hours**
for training/restoration/export and **18 hours** for evaluation, with a **110-hour**
task ceiling including setup and transfers. These are limits, not runtime forecasts.
Storage transfers retain bounded retries. Whole-task automatic retries are disabled.
Batch releases the VM/disk on exit; published results remain in Cloud Storage.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-p200-plus72-batch-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_continuation_batch.py \
  --baseline-hours 200 \
  --run-name "$RUN" \
  --output "outputs/${RUN}-launch" \
  --execute
```

Omit `--execute` to prepare only. Use a fresh run name and output directory for
each preparation. After submission, the job runs independently of the terminal.

```bash
gcloud batch jobs list \
  --project=clever-overview-399515 --location=europe-west1 \
  --filter='labels.experiment=hulhe-p200-plus72' \
  --format='table(name.basename(),status.state)'
```

## Download analytical results only

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="REPLACE_WITH_ACTUAL_JOB_NAME"
mkdir -p "outputs/${RUN}-results"
gcloud storage rsync --recursive \
  --exclude='^(?!(?:(?:launch|continuation|provenance|sampler-verification|P[0-9]+|reload-P[0-9]+)\.json|evaluation/(?:.*/)?(?:report\.json|plan\.json|manifest\.json|design\.json|continuation_report\.md))$).*' \
  "gs://clever-overview-399515-fhp-escher-results/hulhe/${RUN}" \
  "outputs/${RUN}-results"
```

This allowlist excludes model files, replay, logs, source archives and raw hand
journals. Start with `evaluation/continuation_report.md` and `evaluation/report.json`.

## Validation

Tests check production source identity, rejection of altered configuration or
sampling provenance, routing through the pinned trainer, source protection,
twelve-stage Batch packaging, evaluation sample sizes and fresh seed blocks.
A bounded smoke test exercises twelve actual training/restoration/export stages
and all thirteen policy evaluations; it can use the original archived trainer via
`HULHE_STANDARD_ARCHIVE`, with reduced smoke networks and fitting/replay budgets.
