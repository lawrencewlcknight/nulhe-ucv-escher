# Precision Limit Hold’em: P56 plus 72 hours

Resume **Precision P56** from `hulhe-precision56-20261206-124404`, iteration
**1505**, and add **72 active training hours**, finishing at **P128**. This is
a continuation of the completed Precision learner with the same standard
architecture, configuration, replay, optimizer states and random streams.

The archived trainer retains `precision_combined_v1`: auxiliary regret targets
at visited turn/river traverser positions, all root actions, exact terminal
payoffs and bounded exact river continuation, with the existing 64-node guard.
Its private deterministic RNG and replay-free auxiliary calculations are
preserved. The adaptive main traversal and its reach-weighting assumptions are
unchanged. Average-policy fitting retains corrected `objective_mass` group
sampling. No network, learning-rate, batch-size or buffer change is introduced.

## Checkpoints and recovery

The saved baseline is **P56**. New playable policies are **P62, P68, P74, P80,
P86, P92, P98, P104, P110, P116, P122 and P128**, at six-hour intervals.
Targets add these durations to the actual baseline active time,
**201649.76751548957 seconds**. A stage completes its current iteration; its
overshoot is deducted from the following stage. Active time excludes policy
extraction, recovery saving/restoration, uploads and evaluation.

Every endpoint saves a full recovery and verifies restoration in a fresh
process before uploading it. The experiment checks corrected policy sampling
and precision-target diagnostics at each endpoint. All thirteen playable
policies and the latest full recovery are retained. Earlier full recoveries in
the new run may be pruned; the original Precision P56 source remains unchanged.
P128 supports another continuation.

`hulhe_escher/data/precision_p56_continuation_source.json` pins the playable
policy, iteration, actual active time, cumulative main-path nodes, original
trainer archive/fingerprint, training manifest and recovery manifest. The
launcher does not download full replay locally. In the cloud, the job checks
both manifests and the trainer archive before transferring replay, then verifies
shards and restores the learner before training.

The archived **training_source.tar.gz** is the trainer used for all new updates.
The new **source.tar.gz** contains the coordinator. Preserve the training archive
with the recovery for any later continuation; a playable policy alone cannot
resume training.

## Evaluation after training

- **Primary:** Precision P128 versus its own starting Precision P56, with a
  two-sided 95% confidence interval.
- **Twelve adjacent comparisons:** each new policy against its predecessor.
- **Fell Omen 2:** all thirteen policies on shared seat-swapped deals, with
  descriptive absolute scores and twelve paired improvements relative to P56.
  Use the established free-fold-to-check adaptation.
- The 24 secondary comparisons use alpha **0.05/24** and **99.7917% intervals**.
  Confirmatory secondary claims require primary improvement.
- Exclude each 10,000-group pilot from confirmation. Plan
  **100,000–1,000,000 confirmation groups**, targeting 80% estimated power for
  **2 bb/100**. Report achieved precision and any binding sample/time limit.
- Use fresh evaluation seed offset **18,000,000**. Keep interim results out of
  model selection and do not pool these hands with previous experiments.

This measures progress within one Precision training seed. It does not directly
compare Precision P128 with the historical standard P128 or the wide network,
and cannot isolate the causal effect of the precision intervention. Those
would require separate matched comparisons.

`precision-metrics.json` aggregates auxiliary work **only for the additional
training**, subtracting P56's cumulative main-path node count. Auxiliary visits
include repeated work, not unique information states. Worker CPU seconds and
active driver wall time are reported separately. `data-budget.json` reports
regret-row retention, fitting updates and data reuse over the new iterations.

## Google Batch

One **c4-standard-16**, **eight collection workers**, **eight training threads**
and then **eight evaluation workers**, with a **200 GB disk**. Preserve the
standard 96-wide feature branches and two 256-wide layers, the four-million-row
average-policy reservoir, 10,000 trajectories per player per iteration, and
750 regret updates with minibatches of 2,048.

Allow a **90-hour training/restoration/export guard**, **18-hour evaluation
budget**, and **110-hour task ceiling**, including setup and transfers. These
are limits rather than runtime predictions. The experiment requires 72 hours
of active learning plus extraction, persistence and evaluation time.

Bounded upload retries and ordered checkpoint publication use the existing
continuation implementation. Automatic paid task retries are disabled. Batch
releases its VM and disk on exit; reports, policies and the latest full recovery
remain in GCS.

Prepare locally, then submit explicitly:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-precision-p56-plus72-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_precision_p56_continuation_batch.py \
  --run-name "$RUN" --output "outputs/${RUN}-launch"

python3 tools/launch_precision_p56_continuation_batch.py \
  --output "outputs/${RUN}-launch" --submit-prepared
```

Alternatively add `--execute` to the preparation command. After submission,
the job runs independently of the local terminal.

```bash
gcloud batch jobs list --project=clever-overview-399515 --location=europe-west1 \
  --filter='name:hulhe-precision-p56-plus72' \
  --format='table(name.basename(),status.state)'
```

## Download analytical results only

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="REPLACE_WITH_ACTUAL_JOB_NAME"
PREFIX="gs://clever-overview-399515-fhp-escher-results/hulhe/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST/evaluation"
gcloud storage cp "$PREFIX/launch.json" "$PREFIX/continuation.json" \
  "$PREFIX/provenance.json" "$PREFIX/batch-exit.json" \
  "$PREFIX/precision-metrics.json" "$PREFIX/data-budget.json" \
  "$PREFIX/sampler-verification.json" "$DEST/" \
  --project=clever-overview-399515
gcloud storage cp "$PREFIX/evaluation/continuation_report.md" \
  "$PREFIX/evaluation/report.json" "$PREFIX/evaluation/design.json" \
  "$DEST/evaluation/" --project=clever-overview-399515
```

These ten files contain the analysis and provenance. This explicit allowlist
excludes models, replay, logs, source archives and raw hand journals.

## Validation

Tests cover pinned source identities, rejection before large replay transfers,
unchanged archived-trainer routing, estimator diagnostics, Batch packaging,
six-hour cumulative scheduling, evaluation seeds and the 24-test secondary
family. A reduced-budget twelve-stage smoke test exercises actual restoration,
precision learning, policy exports and offline head-to-head evaluation, while
checking the source recovery is unchanged. It uses full-size networks but small
replay and fitting budgets; its outcomes are integration checks, not strength
estimates.
