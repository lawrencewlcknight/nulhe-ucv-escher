# Cumulative-regret sampling and weighting audit

This experiment fills the gap between the policy-reach experiment and the
residual-second-moment experiment: it tests **repeated regret learning**, including
target construction, clipping, discounting, replay, fitting and the resulting
strategy updates. It runs on exactly enumerable OpenSpiel Leduc poker. It does
not download, modify or continue any Hold'em checkpoint.

## Why this needs a separate experiment

The earlier policy-reach experiment tests temporal average-policy weighting.
The residual-moment experiment tests conditional estimator expectations and
variance with frozen policies. Neither establishes that a sequence of sampled
regret updates and neural fits has the intended cumulative learning objective.

There is an important distinction in this implementation. The production regret
learner fits fresh per-iteration rows to:

```text
target = max(previous_prediction, 0) * discount(t) + sampled_advantage
discount(t) = (t - 1)^2.3 / ((t - 1)^2.3 + 1.5)
```

It does not directly sum all sampled advantages into a tabular accumulator.
For a perfect-recall information set I, an information-set-only sampling
proposal has the same own prefix reach q(I) at every history in I. Let C(I)
be the summed opponent-and-chance reach, and r(I) the counterfactual regret
increment. Under the experiment's assumptions:

| Quantity | Expected value |
|---|---|
| Visits per trajectory | q(I) C(I) |
| Sum of visited advantage rows per trajectory | q(I) r(I) |
| Conditional mean advantage of a visited row | r(I) / C(I) |
| Sum of advantage / q(I), divided by trajectories | r(I) |

Thus q cancels from the infinite-data, per-information-set conditional MSE
target. It still changes visitation, finite-sample error and the distribution
of the shared network's loss. A discrepancy in unnormalised regret sums alone
does not prove that the neural regression target is biased by q.

Original ESCHER's tabular fixed-sampling argument uses a time-independent
information-set scale and zero contributions on trajectories that miss an
information set. It does not by itself validate this repository's bootstrapped
regression loop. See the [ESCHER paper](https://www.mit.edu/~gfarina/2023/escher_iclr23/2206.04122.pdf).
The conditional-regression distinction above is what this audit checks directly.

## Predeclared arms

Here b(I) is the own prefix reach under fixed uniform sampling. Neither b nor q
includes the action selected at the current information set.

| Arm | Collection | Regret fit |
|---|---|---|
| `fixed_visit` | Fixed uniform | Production visited-row target and unweighted MSE |
| `adaptive_visit` | Residual-variance proposal | Production visited-row target and unweighted MSE |
| `weighted_visit` | Residual-variance proposal | Same target, whole-row MSE weighted by b(I)/q(I) |
| `fixed_sum` | Fixed uniform | Aggregate advantages per information set, divide by trajectory count, fit every information set |
| `cf_sum` | Residual-variance proposal | Aggregate advantage/q(I), divide by trajectory count, fit every information set |

The whole-loss correction matches fixed sampling's expected normalised regression
gradient at a frozen strategy. It does **not** multiply just the new advantage,
and does not turn the conditional regression target into counterfactual regret.
Weights are normalised once across replay, never separately within each minibatch.
Finite replay uses an estimated normalisation; exact population identities do
not imply exact unbiasedness of a finite-sample ratio estimator.

The two sum arms include every player's information set at every update, with
zero new contribution for missed positions. Each old prediction is discounted
once. `fixed_sum` is a positive, time-independent information-set scaling of
the exact reference in expectation. `cf_sum` removes own proposal reach.
These are **small-game diagnostic controls**, not a ready-to-deploy Hold'em
correction: enumerating unseen information sets is practical here only because
the game is small. They also change the distribution and scale of regression
targets, so a neural comparison is not a pure test of sampling alone.

## Stage 1: exact expectations and complete updates

Across 24 prescribed, changing strategy/proposal snapshots, including zero
opponent-reach cases:

- Compare counterfactual increments with an independent OpenSpiel recursion.
- Verify corrected increments, constant fixed-sampling scaling, conditional
  target cancellation and the whole-loss gradient identity for both players.
- Apply the real production positive clipping and discount rule repeatedly;
  compare the resulting cumulative tables with the explicit reference.
- Check production cached targets against the original uncached target method.
- Require deliberately wrong controls to disagree: raw adaptive sums and
  multiplying only the increment by b/q must not silently pass as corrections.

Then run 200 exact-learning iterations for all five arms and an explicit
counterfactual reference. Each arm uses its own evolving strategy, with
alternating player updates. Record exact exploitability of current and average
strategies. Tiny floating-point differences at regret-matching ties can cause
closed-loop paths to diverge; equivalence assertions use matched prescribed
strategies, not independent paths after numerical divergence.

## Stage 2: sampled repeated learning

Run the five arms in two regimes, with four predeclared paired seeds: **40 runs**.

| Setting | Value |
|---|---|
| Game | OpenSpiel `leduc_poker`, 936 information sets |
| Iterations | 80 per run, both players updated each iteration |
| Collection | 256 trajectories per player per iteration |
| Tabular regime | Exact solution of that iteration's empirical weighted MSE |
| Neural regime | Two 64 × 64 MLPs, 128 Adam updates per player per iteration |
| Neural minibatch / learning rate | 256 / 0.001 |
| Regret discount / gradient clipping | Production alpha 2.3 / norm 10 |
| Sampling | Residual standard deviation with 20% uniform mixture |
| Control coefficient | Fixed beta 1 |
| Seeds | 120411–120414, matched initial networks across arms within a seed |

Collection executes the **actual production `UnbiasedControlVariateEscher.dfs`**
through an indexed game-state adapter. Regret targets, regret matching, compact
replay and unweighted cached fitting use production implementations. The neural
regime starts from its initial networks' regret-matched policies and retains
weights and Adam state across iterations. Replay resets for each player update;
its capacity prevents eviction in this diagnostic.

The controls are deliberately simplified: two predictable critic controls use
exact history values with bounded fold-specific errors. A lagged per-information-set
residual-variance table updates after both players have fitted. Therefore the
proposal changes in response to sampled data and evolving strategies, without
neural critic/calibration fitting introducing another unknown. This does not
test critic/calibration optimisation or history-dependent proposals.

All arms use exact own-strategy-reach-weighted averaging with iteration weight
t², applied after both player updates. There is no average-policy network fit.
This removes the average-policy collection bias already addressed by the earlier
experiment and isolates the regret-learning question.

The controls and training budgets are a diagnostic configuration, not an attempt
to reproduce the scale, feature encoder or architecture of production Hold'em.

## Measurements and decisions

The primary checks are the exact identities. Subsequent learning curves measure
the finite-sample and approximation consequences, without assuming that an
unbiased one-step increment implies an unbiased nonlinear accumulated strategy.

Outputs include exact current/average exploitability, sampled-target error versus
the population target, network error versus the empirical mean, error versus
the population target, unobserved-state prediction drift, visitation coverage,
importance-weight effective sample size, maximum correction weights, collection
and fitting time, and nodes visited.

Final paired differences use the same four seeds, with unadjusted Student-t 95%
intervals. They are exploratory and labelled accordingly. No best seed is selected.
Exploitability is reported in **Leduc chips per hand**, where lower is better;
these values are not Hold'em bb/100 or Fell Omen 2 results.

- Exact failure: investigate the update or its stated assumptions before scaling.
- Exact checks pass but neural arms differ: examine loss weighting, visitation,
  optimisation error and correction-weight variance together.
- Conditional-regression arms differ from counterfactual-sum controls: investigate
  the update semantics; do not infer that an action-level importance correction
  is sufficient to repair the full learner.
- A promising sampled arm supports a separately designed Hold'em follow-up; this
  audit does not automatically change production training.

## Runtime and Google Batch

One `c4-standard-16`, eight independent workers with one Torch thread each,
100 GB disk, no checkpoint downloads. Two four-iteration pilots with excluded
seed 120499 estimate runtime before the 40-run matrix starts. The matrix is not
silently reduced to fit the budget: an excessive projection records an incomplete
experiment. The audit has a two-hour ceiling, the exact stage a 20-minute guard,
and the Batch task a three-hour emergency ceiling including setup and publication.
Automatic job retries are disabled; result uploads retain the repository's retries.

Plan for approximately **30–60 minutes**, subject to cloud measurement and queueing.
Short local pilots projected roughly 13 minutes for the sampled matrix on eight
workers, including its safety factor; this excludes the exact stage, cloud setup
and differences between local and cloud CPUs. The cloud pilot records a new
projection. These are estimates, not completed experiment results.

Prepare a dry run by omitting `--execute`. To submit:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-regret-reach-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_regret_reach_batch.py \
  --run-name "$RUN" --output "outputs/${RUN}-launch" --execute
```

The launcher uploads a source-only archive from the local checkout, records its
SHA-256, and submits an independent Batch job. The VM and disk are released by
Batch; analytical results remain in Cloud Storage. No playable policies or
resumable models are exported. Bootstrap logs remain available in the cloud for
failure diagnosis, but are unnecessary for normal analysis.

```bash
gcloud batch jobs list --project=clever-overview-399515 --location=europe-west1 \
  --filter='name~hulhe-regret-reach' --format='table(name.basename(),status.state)'
```

Download only the analysis files after completion, replacing RUN with the job ID:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-regret-reach-YYYYMMDD-HHMMSS"
BASE="gs://clever-overview-399515-fhp-escher-results/hulhe/$RUN"
DEST="outputs/$RUN/analysis"
mkdir -p "$DEST/audit"
gcloud storage cp "$BASE/cloud_status.json" "$DEST/"
gcloud storage cp \
  "$BASE/audit/summary.json" "$BASE/audit/report.md" \
  "$BASE/audit/protocol.json" "$BASE/audit/source_identity.json" \
  "$BASE/audit/runtime_projection.json" "$DEST/audit/"
```

`audit/summary.json` contains every completed run's curves and diagnostics, the
exact checks and comparisons. No recursive download is needed. If the experiment
fails early, consult the status/summary first; later-stage files may not exist.

## Local validation

```bash
python -m pytest tests/test_regret_reach.py -q
python -m hulhe_escher.regret_reach_audit \
  --output outputs/regret-reach-smoke --workers 2 --smoke --max-seconds 180
```

Output directories must be new. Tests cover production traversal expectations
with independent trajectories, prefix correction and missed-state zeros,
discount/clipping, cached targets, weighted Adam update parity, repeated fits,
spawned workers, source preservation, dry-run packaging and failure publication.
The smoke mode tests execution; its three iterations and single seed are not a
scientific result. Production source hashes are checked before and after each audit.
