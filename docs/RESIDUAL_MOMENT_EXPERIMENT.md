# P128 residual second-moment sampler experiment

This isolated Google Batch diagnostic tests whether using the predicted residual
mean as well as its variance gives more precise regret supervision per CPU second.
It freezes **standard P128**, including both regret networks, both critic folds
and calibration. It does not collect training replay, fit networks, export a
policy, or modify the production sampler.

The pinned source is `hulhe-p104-plus24-batch-20261121-194316`, iteration 4,262.
Inference uses prospective iteration 4,263. The source policy, manifest and
trainer identity are checked against `data/standard_p128_continuation_source.json`.
Only the manifest, model metadata and matching P128 policy are downloaded;
historical replay shards are unnecessary. Source hashes are checked again after
the audit. The saved average policy is used for identity checks, not as the
instantaneous strategy used to generate regret targets.

## Comparison

| Arm | Score before normalisation and uniform mixture |
|---|---|
| A: `current` | Square root of predicted residual variance |
| B: `second_moment` | Square root of predicted variance plus squared predicted residual mean |
| `uniform` | Uniform over legal actions; descriptive reference |

All arms retain the 20% uniform mixture, legal masks, variance floor `1e-5`,
importance correction and **fixed beta = 1**. This matters: the calibrator predicts
`G - Q`, which is the actual control residual with this coefficient. The
calibrator and critics remain frozen. No residual mean is added to the baseline.

This is a candidate variance improvement, not a claim of the mathematically
optimal proposal for every centered regret vector. Historical calibration can
also be imperfect, and changing downstream sampling changes residual variance.
The recursive comparison measures that effect rather than assuming a local
calculation predicts it correctly.

## Correctness gate

Before downloading P128 or doing Hold'em work:

- Reproduce the illustrative total advantage variance **25.3933 → 9.8081** and
  verify identical expected centered advantages.
- Enumerate Leduc chance outcomes and action branches for both players, all
  three samplers, deliberately inaccurate controls/calibration, and policies
  including deterministic actions. Verify recursive value and traverser-regret
  expectations, including zero-probability strategy actions.
- Across three changing strategy/proposal snapshots, enumerate average-policy
  mass and action numerators. For both A and B, multiplying by the prefix ratio
  of fixed-uniform proposal reach to actual proposal reach must reproduce fixed
  collection exactly, including zero strategy reach.

The Hold'em stage is not started if this gate fails. Native production-traversal
parity is additionally covered by local tests for both critic folds and all arms.

## Frozen Hold'em panel

1. Run **20,000 complete diagnostic trajectories for each of A and B**, with
   matched seeds, alternating both traversers and both critic folds. Record
   prefix correction weights at the positions where average-policy replay would
   normally be written. Report unclipped weight quantiles and ESS by street.
   Log ratios are accumulated before the current action. These rows are never
   added to a training buffer.
2. Use A's encounters to choose **96 assessment positions** without looking at
   predictions or returns: 12 preflop, 12 flop, 24 turn and 48 river, balanced
   between seats. An additional eight-position runtime pilot covers each
   street/seat combination. Connected flop/full-board suit orbits stay together;
   preflop uses starting-hand orbits. Pilot orbits and selected pilot deals are
   excluded from assessment. Hash-based selection precedes any target analysis.
3. Enumerate compatible opponent hands and calculate the posterior under the
   opponent's frozen strategy. Draw **64 hidden-hand blocks** from this common
   distribution. All arms, both folds, and references share these draws. Report
   the distance between this range and A's actual proposal-weighted visitation
   range. The comparison does not give B an easier conditional hand distribution.
4. At each position and fold, generate eight independent continuations per
   hidden-hand draw and legal forced action with A below the root. Reuse this bank
   to integrate the root sampling action analytically for A, B and uniform.
   The resulting local comparison has no random root-action allocation imbalance.
5. Separately generate eight paired recursive targets per hidden-hand draw and
   fold for each arm. Here its sampler applies at **every subsequent traverser
   decision**. Opponents always follow the same frozen instantaneous strategy.
   Rotate measurement order to balance warm-cache effects. Measure process CPU,
   nodes, root importance corrections and sampling probabilities.
6. For each sampled river hand enumerate all remaining betting branches under
   the frozen strategies. This is exact **conditional on the sampled hand**, not
   an exact information-set value over every possible hand. On earlier streets
   use eight additional independent terminal-payoff rollouts per hidden hand
   and legal action. These reference rollouts never query the critics or
   calibrator. Their uncertainty is included in paired mean discrepancies.

The population is common positions encountered by frozen P128's current
collection scheme. Encounter weights correct street/seat oversampling within the
assessment partition. This is not a claim about every possible poker position or
about the visitation distribution that B would induce after further training.

## Measurements and decision

The predeclared primary comparison is **B versus A for the recursive estimator**:
the encounter-weighted sum of legal centered-regret variances multiplied by CPU
seconds per target, averaging the two critic folds. A 20% reduction means the
same target precision would take approximately 20% less CPU under the frozen
conditions. Range construction, reference sampling and reporting are excluded
from per-target timing. Root-only amortised cost is approximate and descriptive.

Reports also include:

- Within-hidden-state variance and between-hidden-hand variance, retaining the
  raw between-hand estimate before nonnegative truncation.
- Paired changes in target means, independent-reference discrepancies and their
  uncertainty, predicted versus empirical residual means and second moments.
- Street, seat, fold and decision-family breakdowns, throughput, correction tails
  and complete-trajectory reach ESS.
- The uniform reference and local root-only comparison, separately from the
  primary recursive result.

The paired hierarchical bootstrap resamples connected board/deal components,
then the shared hidden-hand blocks. Each block retains all continuation repeats,
both folds and both sampler arms. Resampling repeats again would double-count
their contribution to uncertain hidden-hand means. Folds and repeated rollouts
are not independent positions. Intervals condition on this checkpoint and panel;
timing under production workload may differ from this diagnostic.

A recommendation for a short continuation requires all of:

- At least **20% point-estimated reduction**, with the primary 95% interval
  entirely above zero, and at least 12 board/deal components.
- Overall and by-street paired A/B mean intervals resolved within **±0.05 bb**.
  Approximate Bonferroni-normal intervals cover 15 overall/street action-coordinate
  checks. This is a conservative screening rule, not proof of unbiasedness.
- No street with more than 10% deterioration in its point estimate.

Insufficient mean precision remains inconclusive, even if variance appears lower.
Subgroup intervals and uniform comparisons are descriptive. There is no
validation-based candidate selection: B is predeclared, and pilot measurements
are excluded from assessment. A reduced smoke run can never recommend adoption.

This audit cannot retrospectively repair policy replay or show stronger poker
play. If successful, the next experiment would be a separate matched short
continuation with fresh average-policy replay and the **same reach correction in
both arms**, followed by fresh policy comparisons. That training experiment and
Fell Omen 2 evaluation are not included here.

## Runtime and safeguards

Google Batch, **c4-standard-16**, eight worker processes, one Torch thread each,
100 GB balanced Hyperdisk, standard provisioning and zero automatic task retries.
The planning estimate is **three to five hours**, not a cloud measurement.
The task emergency ceiling is eight hours; the coordinator has seven hours and
the audit at most 6.5 hours. The excluded pilot extrapolates the complete sample
with a 1.5 safety factor. If it will not fit, the job stops incomplete and uploads
its pilot; it does not silently shrink the assessment sample.

Source download and output publication use the repository's bounded transfer
retries. Partial analytical reports upload every two minutes and on failure;
the final receipt uploads last. Batch releases its worker VM and disk. Reports
and optional raw diagnostic arrays remain in Cloud Storage. No model files are
produced by this experiment.

## Launch

From any terminal:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-residual-moment-p128-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_residual_moment_batch.py \
  --run-name "$RUN" --output "outputs/${RUN}-launch" --execute
```

Omit `--execute` to create a reviewable local bundle without uploading or
submitting. The launcher archives the local source with a checksum and immutable
uploads, so the submitted job runs independently of the terminal. Use a fresh
run name for each submission.

```bash
gcloud batch jobs list --project=clever-overview-399515 --location=europe-west1 \
  --filter='name~hulhe-residual-moment' --format='table(name.basename(),status.state)'
```

## Analytical downloads only

Set `RUN` to the submitted job name. The explicit allowlist excludes models,
logs, source archives and raw arrays. `summary.json` includes the per-position
analysis, so the individual position files are unnecessary for a first review.

```bash
RUN="YOUR-SUBMITTED-JOB-NAME"
DEST="/Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher/outputs/${RUN}-results"
URI="gs://clever-overview-399515-fhp-escher-results/hulhe/${RUN}"
mkdir -p "$DEST/audit"
gcloud storage cp "$URI/cloud_status.json" "$URI/provenance.json" "$URI/exact.json" "$DEST/"
for FILE in summary.json report.md protocol.json panel.json reach.json runtime_projection.json; do
  gcloud storage cp "$URI/audit/$FILE" "$DEST/audit/"
done
```

Incomplete jobs may not have all files; read `cloud_status.json` first. Optional
per-position NPZ files contain only raw diagnostic samples, needed to recompute
statistics. They are not required for the initial analysis.
