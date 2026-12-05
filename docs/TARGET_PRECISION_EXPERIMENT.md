# P128 regret-target precision and playing-strength experiment

For the larger, locked two-arm follow-up to the completed audit, see
[P128 target-precision confirmation](TARGET_PRECISION_CONFIRMATION.md).

This experiment tests cheaper, more precise regret supervision before committing
to a long Hold'em training run. It has **two separately submitted Google Batch
phases**: a frozen audit, then a gated short learning/playing-strength follow-up.
Submitting the audit does not automatically submit the follow-up.

It uses the same checksum-pinned **standard P128**, iteration 4,262, as the
residual-moment experiment. Source run:
`hulhe-p104-plus24-batch-20261121-194316`. Only metadata and its matching policy
are downloaded. Historical replay and full recovery shards are unnecessary.

The earlier P104 supervision audit already compared single-sample targets,
four-sample averaging and root all-action estimates. The P128 residual-moment
audit compares variance-only and second-moment proposals. This experiment adds
exact known payoffs, bounded exact river integration, regret-centred proposals,
proper posterior averaging costs, held-out candidate selection, and an
implemented downstream strength test.

Baseline-based variance reduction is motivated by
[Schmid et al., VR-MCCFR](https://arxiv.org/abs/1809.03057). That result motivates
testing these estimators; it does not establish an improvement for this network,
checkpoint or compute budget.

## Frozen audit

All regret networks, critics, calibration and strategies stay frozen. The
control coefficient remains one. Opponents always follow the frozen strategy.

| Arm | Change |
|---|---|
| `current` | Existing recursive UCV target and residual-variance sampler |
| `terminal_exact` | Replace critic values with exact payoffs for all terminal children, including folds and calls ending the hand; return the exact vector when all children are terminal |
| `all_actions` | Evaluate every legal action at the selected turn/river root; use terminal-payoff substitution below it |
| `river_exact` | Integrate remaining river betting under frozen policies when the full subtree has at most 64 nodes; otherwise retain sampled estimation with exact terminal children |
| `hand4` | Average the observed posterior hand and three extra compatible opponent hands drawn from the correct posterior |
| `second_moment` | Use predicted variance plus squared residual mean at all subsequent traverser decisions |
| `regret_moment` | Also account for how the action error enters the centred regret vector |
| `combined` | Root all-action evaluation, exact terminal children, bounded river integration and regret-moment sampling below the root |

Exact river integration includes the opponent's mixed actions. It is an
expectation under the frozen strategies, not a best response. The tree-size
guard depends on topology, not sampled payoffs. Turn chance outcomes remain
sampled; the estimator does not look ahead at an undealt card.

For L legal actions and strategy probability pi(a), the regret-moment proposal
uses the score:

```text
sqrt((predicted_variance(a) + predicted_mean(a)^2)
     * (1 - 2*pi(a) + L*pi(a)^2))
```

The final proposal retains the 20% uniform mixture and variance floor. The second
factor is the squared norm of the action error's contribution to the legal
centred-regret vector. Predicted moments can be inaccurate, especially after
downstream sampling changes, so measured recursive performance decides the result.

Hidden hands are enumerated for compatibility with visible cards. Their posterior
is proportional to the opponent's frozen-strategy likelihood of the observed
action history, with the uniform compatible-card prior. Hero strategy likelihood
is constant within the information set and cancels. All arms use this same
opponent-reach posterior. Distances from the actual adaptive-collection posterior
are reported. This is a conditional supervision study, not a claim about every
history's weight in production replay.

The `hand4` primary cost includes a fresh full posterior construction per target.
The audit reuses precomputed roots to save experimental work, but charges that
construction time to every target. This prevents an artificial win from treating
range computation as free. Four independent estimates alone reduce variance by
four and multiply cost by four; that identity is checked explicitly.

## Positions, references and uncertainty

Collect 12,000 diagnostic trajectories with the frozen production sampling rule.
Select common turn/river encounters by hashes before inspecting target values:

- Four excluded pilot positions, one per street/seat combination.
- 24 validation positions, balanced by street and seat.
- 48 untouched assessment positions, similarly balanced.

Connected flop/full-board suit orbits and entire deals stay in one partition.
Stratum encounter counts supply reporting weights. Position coverage failure
stops the job; it does not quietly substitute a hand-picked panel.

Each position uses 32 common independent hidden-hand blocks, four continuation
repeats and both critic folds. Arms share seeds and hidden blocks. Timing order
rotates. River references enumerate all compatible hands and all remaining
betting branches. Turn references use 2,048 independent terminal-payoff rollouts
with posterior/importance weighting and explicit reference uncertainty.

The primary metric is the encounter-weighted sum of legal regret variances
multiplied by measured CPU seconds per target. Reports also include:

- Within-hidden-state and between-hand variance, including the untruncated
  between-hand estimate.
- Mean target discrepancy against the independent reference and against control.
- Descriptive noise-corrected MSE at the CPU cost of 256 baseline targets.
- CPU per target, posterior concentration, street results and per-position data.

Choose one method on validation variance × CPU; current wins ties. Persist that
decision **before** computing assessment targets. Assessment compares only the
selected method and current. The bootstrap resamples common board/deal components
and hidden-hand blocks, retaining both folds and all repeats together. Turn
reference covariance is included. It does not count folds as independent hands.

Eligibility for the strength phase requires at least a 20% estimated efficiency
gain, a positive lower 95% confidence bound, at least 12 assessment components,
and no street point regression worse than 10%. Overall and street mean checks,
both paired and against the independent reference, must resolve within ±0.05 bb
using conservative simultaneous intervals. Unresolved mean precision remains
inconclusive, even if the variance estimate looks better. Smoke tests never
qualify a production follow-up.

Exhaustive small-tree checks execute the actual experimental estimator for both
players/folds, mixed and zero-probability strategies. Tests also check native
estimator parity, known terminal values, posterior legality, information privacy,
and source preservation.

## Gated learning and playing strength

The second Batch phase requires a completed eligible audit with matching P128
checksums. It retains both predeclared learning seeds, 12052111 and 12052112:
two controls and two candidates, with matched P128 initial weights.

Each run receives **7,200 process CPU seconds** for learning. Four processes run
concurrently, with two Torch threads each. This is eight CPU-hours in total,
not eight VM-hours. Collection is single-process within each run. Final policy
fitting is separately measured. Training may finish the current fit after the
CPU limit; more than 10% mismatch between paired runs invalidates the comparison.
At least four complete outer iterations are required. A budget reached during
collection can leave a partial final iteration; only completed-iteration counts
are reported as such, and the last collected strategies remain valid policy rows.

Both arms use a **fixed-uniform traverser path**. At 25% of turn/river regret
positions, selected independently of outcomes, an independent side calculation
supplies the recorded regret target: current for control, the selected method
for candidate. Side calculations emit no replay, cannot multiply average-policy
rows by their branch count, use private RNGs and do not change the main path's
returned estimates. Exact and hidden-state calculations are confined to target
generation. Playable policies use the unchanged own-information encoder.

Fixed collection controls the changing-prefix issue raised in the previous
audit. It does not repair historical cumulative regrets or prove convergence of
the bootstrapped regret regression. Both arms inherit the same P128 learning.

This is deliberately a **fresh-replay learning diagnostic**, not a full recovery
continuation. It restores model/target weights and critic target history, uses
matched fresh optimizers, and starts empty replay. Both arms use 2,048 trajectories
per player per iteration; capacities are 100,000 regret, 500,000 policy, 250,000
per critic and 250,000 calibration rows. Architectures, regret/critic fitting
settings and learning rates come from the pinned source.

Average-policy extraction uses corrected objective-mass grouping, with the same
validation-selected 2,500/5,000-update budget and matched reset seeds. Each export
averages the newly collected strategy sequence; it is not the historical P128
average with additional rows appended. Export cost is reported separately. No
resumable production checkpoint is produced.

Fresh duplicate deals with seats swapped compare candidate versus matched
control and their difference in performance against Fell Omen 2. Average the
two seed outcomes **within each deal** before estimating uncertainty. Both seeds
are retained. A 10,000-group pilot is excluded and plans 100,000–400,000 confirmation
groups, targeting estimated 80% power for 2 bb/100. Two primary tests use 97.5%
intervals (Bonferroni familywise 5%). Report capped power and detectable effects;
do not claim every run reaches the requested power. The sample is not reduced
to fit remaining time. Absolute FO2 performance is descriptive.

This comparison measures a short-run relative effect under the diagnostic
configuration. It does not establish that the resulting average beats historical
P128 or that the benefit persists through a long continuation.

## Compute, launch and downloads

Both phases use `c4-standard-16`, 100 GB balanced Hyperdisk, standard provisioning
and no automatic task retries. The frozen audit has eight workers. An excluded
pilot checks the full fixed sample against the remaining budget; no silent sample
reduction is allowed.

Planning estimates, pending measurements on the cloud VM:

| Phase | Expected wall time | Emergency task ceiling |
|---|---|---|
| Frozen precision | 3–6 hours | 8 hours |
| Gated learning and strength | 4–9 hours | 12 hours |

The audit's internal budget is 6.5 hours. The follow-up allows four hours for
learning/export and six for evaluation. Partial reports upload periodically and
on failure. Batch releases the VM/disk; cloud results persist. Neither launcher
submits without `--execute`.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-target-precision-p128-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_target_precision_batch.py \
  --run-name "$RUN" --output "outputs/${RUN}-launch" --execute
```

Only after reviewing the completed eligible audit, launch its follow-up:

```bash
AUDIT_RUN="YOUR-COMPLETED-AUDIT-JOB-NAME"
RUN="hulhe-target-strength-p128-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_target_precision_batch.py \
  --phase strength \
  --audit-uri "gs://clever-overview-399515-fhp-escher-results/hulhe/$AUDIT_RUN" \
  --run-name "$RUN" --output "outputs/${RUN}-launch" --execute
```

Analysis-only audit download (no logs, raw arrays, source or models):

```bash
RUN="YOUR-COMPLETED-AUDIT-JOB-NAME"
URI="gs://clever-overview-399515-fhp-escher-results/hulhe/$RUN"
DEST="/Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher/outputs/$RUN/analysis"
mkdir -p "$DEST/audit"
gcloud storage cp "$URI/cloud_status.json" "$URI/provenance.json" "$DEST/"
for FILE in summary.json report.md protocol.json selection.json runtime_projection.json panel.json exact.json; do
  gcloud storage cp "$URI/audit/$FILE" "$DEST/audit/"
done
```

For the strength phase, download `cloud_status.json`, `provenance.json`,
`source_audit.json`, `training/summary.json`, `evaluation/report.json`,
`evaluation/plan.json` and `evaluation/manifest.json` explicitly, preserving those
subdirectories. No recursive download is needed. Early failures may lack later
files. Playable policies and optional raw measurements remain in Cloud Storage.

Local smoke validation: `python -m pytest tests/test_target_precision.py -q`.
