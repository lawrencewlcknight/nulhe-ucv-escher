# Hybrid Limit Hold’em: P152 plus 72 hours

Continue Hybrid P152 from `hulhe-hybrid-p80-plus72-20261202-074033`,
iteration **3628**, for another **72 active training hours**, ending at **P224**.
Resume the complete learner: networks, replay, optimizers and random states. Use
the unchanged archived trainer and corrected objective-mass policy-group sampling.

## Training and checkpoints

Retain the hybrid residual architecture (`hybrid_residual_v1`):
512–256–512 stem followed by ten 256-wide layers, 128-wide input branches,
1,245,699 parameters per regret/policy network, and 12-million-row policy replay.
Critics, calibration, fitting budgets and collection settings are unchanged.

Export P158, P164, P170, P176, P182, P188, P194, P200, P206, P212, P218 and P224
at six-hour active-training intervals, retaining the starting P152 policy.
Targets are measured from the actual baseline time, **547430.220806312 seconds**;
each stage completes its current iteration. Saving, restoring, transfers and
evaluation do not consume the active-training budget.

The pinned source contract is in
`hulhe_escher/data/scaled_p152_continuation_sources.json`. The production P152
marker, latest pointer, recovery manifest, training contract and full-reload receipt
were checked during preparation. The local original trainer archive also matches
its pinned SHA256. The worker verifies the source again, checks recovery shards
and fully restores before training. No production weights or replay are downloaded
locally to prepare this job.

Every endpoint exports a playable policy and full recovery, verifies restoration
in a fresh process, and uploads recovery before publishing its policy marker.
Retain all thirteen playable policies and the newest verified full recovery in
the new run. Preserve the earlier Hybrid P32, P80 and P152 runs. The original
`training_source.tar.gz` is retained for subsequent continuations. Automatic
recovery remains every six wall-clock hours unless saved within the last hour.

## Evaluation

After training, follow the previous 72-hour experiment's design:

- Primary: **P224 versus P152**, two-sided 95% confidence interval.
- Twelve adjacent checkpoint comparisons.
- All thirteen policies against Fell Omen 2 on shared seat-swapped deals, using
  the established free-fold-to-check adaptation. Absolute scores are descriptive.
- Twelve paired Fell Omen 2 improvements relative to P152. Together with the
  adjacent comparisons, this forms 24 secondary tests with Bonferroni-adjusted
  **99.7917% intervals**; confirmatory claims require primary improvement.
- Exclude 10,000 pilot groups; plan 100,000–1,000,000 confirmation groups,
  targeting 80% estimated power for 2 bb/100. Report any sample/time caps.
- Fresh evaluation seed offset **16,000,000**; do not pool with earlier tests.

This is one continued training seed, not an architecture comparison or an
exploitability estimate. No external online opponent evaluation is included.

## Google Batch

Use **c4-standard-16**, eight collection workers, eight Torch training threads,
eight evaluation workers and a 200 GB disk. Preserve the prior limits: 90 hours
for training/restoration/export, 18 hours for evaluation and a 110-hour task
ceiling including setup/transfers. These are safety limits, not duration estimates.
Automatic paid task retries are disabled. Batch releases compute after completion;
published results and recoveries remain in GCS. No chat automation is needed.

Prepare, then explicitly submit:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-hybrid-p152-plus72-20261205"
python3 tools/launch_hybrid_p152_continuation_batch.py \
  --run-name "$RUN" --output "outputs/${RUN}-launch"

python3 tools/launch_hybrid_p152_continuation_batch.py \
  --output "outputs/${RUN}-launch" --submit-prepared
```

Preparation makes local files only. Submission starts the paid independent job.
If the bundle is already prepared, use only the second command.

## Download analytical results only

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-hybrid-p152-plus72-20261205"
PREFIX="gs://clever-overview-399515-fhp-escher-results/hulhe/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST/evaluation"
gcloud storage cp "$PREFIX/launch.json" "$PREFIX/continuation.json" \
  "$PREFIX/provenance.json" "$DEST/" --project=clever-overview-399515
gcloud storage cp "$PREFIX/evaluation/continuation_report.md" \
  "$PREFIX/evaluation/report.json" "$PREFIX/evaluation/design.json" \
  "$DEST/evaluation/" --project=clever-overview-399515
```

The explicit six-file allowlist excludes models, replay, logs and archives.

## Validation

Tests cover source identity and exact baseline time, original trainer routing,
source protection, rejection before replay transfers, twelve-stage scheduling,
new evaluation seeds, the 24-test secondary family and Batch packaging/submission
guards. An archived-trainer smoke test uses production-shaped Hybrid networks
with reduced replay/fitting budgets, twelve actual restore/train/export stages,
and a thirteen-policy offline evaluation. Smoke results are not playing-strength
evidence.
