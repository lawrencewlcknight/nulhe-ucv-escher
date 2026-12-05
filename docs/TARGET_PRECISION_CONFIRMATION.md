# P128 target-precision confirmation

An independent Google Batch experiment confirms the earlier combined-estimator
finding using frozen standard P128 (iteration 4262). It does not collect learning
replay, fit networks, export a policy, or launch a strength comparison. The
production trainer and earlier experiment remain unchanged.

## Locked comparison

| Setting | Production confirmation |
|---|---|
| Control | Current recursive production estimator |
| Challenger | Previously selected `combined`: all root actions, exact terminal payoffs, bounded river integration, regret-moment proposal |
| Source | Pinned standard P128 metadata/models and policy; no historical replay download |
| Fresh encounter collection | 12,000 diagnostic trajectories starting at index 2,000,000 |
| Excluded pilot | 16 positions, 64 hidden draws, four repeats, 1,024 turn reference rollouts |
| Confirmation panel | 192 positions: 48 per street × player cell |
| Coverage gate | At least 48 board/deal components overall, at least 24 on each street |
| Target sampling | 1,024 posterior hidden draws × 16 continuations × both critic folds, for each arm |
| Reference | Exact river tree for all compatible hands; 16 independent continuations per sampled turn hand (16,384 forced-action rollout vectors per position) |
| Confidence | Paired cluster/hidden-block bootstrap, 4,000 aggregate replicates |
| Machine | c4-standard-16, eight processes, one Torch thread per process, 100 GB disk |
| Runtime | Approximately 2–4 hours; 5.5-hour audit guard and six-hour task ceiling, no automatic task retries |

Each reference rollout evaluates every legal root action. Actions and critic
folds are not counted as independent hidden hands. The candidate and sample are
fixed before confirmation. The excluded pilot reports runtime and approximate
mean precision; it cannot change the candidate, reduce the sample, extend until
significance or trigger early success. If the full sample cannot fit the remaining
guard, the job reports incomplete. Unresolved mean equivalence is inconclusive.

## Coverage, weighting and precision

Positions are sampled uniformly by independent encounter hashes within each
street/player cell. Pilot flop/full-board suit orbits and deals are excluded
before assessment selection. Inverse inclusion weights `N/n` describe encounter
mass within that remaining frame. Coverage is checked before measuring targets;
insufficient coverage fails without trying another panel.

Components connect **selected analytical units** sharing flop/full-board suit
orbits or complete deals. Unmeasured encounters are not transitive bridges between
sampled units. This avoids the original audit's overly broad component
construction while retaining every observed overlap. Effective weighted group
counts are also reported: nominal coverage alone cannot guarantee precision.

Arms share hidden draws and paired private continuation seeds. Reference RNG
streams are independent. Mean checks use the reference for the **same hidden
hand**, removing irrelevant between-hand value variation. River references are
exact; turn Monte Carlo uncertainty remains in the paired hidden blocks.
References never query critics/calibration. Original population target variance
remains the primary measurement, not reference-subtracted residual variance.

Both estimators receive untimed warm-ups, fresh target state clones and balanced
AB/BA order. Reports separate variance, CPU, first/second timing and variance × CPU.
Range/reference setup is excluded from per-target CPU cost. The target uses the
frozen-strategy opponent-reach posterior; this does not repair historical adaptive
replay weights.

Success requires:

- At least 20% estimated variance × CPU improvement, with lower 95% bound above zero.
- Coverage requirements and no street point-estimate regression worse than 10%.
- Mean intervals inside ±0.05 bb against the control and independent reference,
  overall and by street. Bonferroni correction covers all 18 action-coordinate
  checks; illegal coordinates are zero.

Bootstrap blocks retain both folds and all repeats. Arms and references share
block indices; duplicate cluster copies share their measurement resample. Cluster
plus hidden-block resampling is conservative. Pilot precision estimates assume
independent positions and are not guaranteed power. Success supports a separate
short training comparison, not a claim of improved playing strength.

## Launch

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-precision-confirm-p128-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_precision_confirmation_batch.py \
  --run-name "$RUN" \
  --output "outputs/$RUN-launch" \
  --execute
```

Omit `--execute` to prepare a bundle without contacting Google Cloud. Use a new
directory/name for each bundle. The source archive is SHA-256 checked and excludes
outputs, model files and secrets. P128 is verified before measurement and hashed
again afterwards. The job runs independently after submission.

```bash
gcloud batch jobs list --project=clever-overview-399515 \
  --location=europe-west1 --filter='name~hulhe-precision-confirm-p128' \
  --format='table(name.basename(),status.state)'
```

## Download analytical files only

Set `RUN` to the submitted job name. All per-position statistics are already in
the summary; there is no need to download individual measurements, models or logs.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN='REPLACE_WITH_SUBMITTED_JOB_NAME'
SRC="gs://clever-overview-399515-fhp-escher-results/hulhe/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST/audit"
for FILE in cloud_status.json provenance.json audit/summary.json audit/report.md \
  audit/protocol.json audit/panel.json audit/exact.json audit/pilot_summary.json \
  audit/runtime_projection.json audit/confirmation_lock.json; do
  gcloud storage cp "$SRC/$FILE" "$DEST/$FILE" || break
done
```

Early failures may lack later receipts. Raw arrays remain in Cloud Storage for
reproducibility. Periodic publication sends small analytical files; final
publication additionally sends complete raw arrays, with existing storage retry
handling. A statistically inconclusive completed audit is a successful Batch run;
inspect `decision.failed_checks`.

## Local validation

```bash
python3 -m pytest tests/test_precision_confirmation.py tests/test_target_precision.py -q
```

Smoke tests restore a small checkpoint, sample real OpenSpiel positions, run both
estimators, verify the lock precedes assessment and source hashes remain unchanged,
and dry-run the launcher. Smoke results can never qualify for strength testing.
