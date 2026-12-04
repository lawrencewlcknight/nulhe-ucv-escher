# P128 river resolving experiment

This evaluation-only Google Batch job wraps the saved **standard P128 average
policy** with a public river solver. It downloads only `P128.pkl`, verifies its
pinned SHA-256, and performs no training, replay transfer or checkpoint rewrite.
The earlier-street policy remains P128. The solver is a separate inference-time
extension, so this experiment does not test a change to UCV-ESCHER learning.

## Imperfect-information treatment

At river entry, enumerate the complete betting tree and all **1,081** board-compatible
private hands for each player. Each hand has **990** compatible opposing hands.
There is no card abstraction, guessed opposing hand, or critic leaf evaluation.
The public solve receives the board, earlier betting and our seat. Only after
the whole strategy has been computed does the wrapper look up our actual hand.
That strategy is reused throughout the river; there is no nested re-solving.

The CFR+ gadget lets the opponent choose its root hand adversarially. Conditional
chance weights our compatible hands by our **own P128 pre-river action reach**.
It deliberately excludes the opponent's earlier action probabilities. The
opponent's exact counterfactual best-response value against P128 is subtracted
at each root hand. This follows the maxmargin construction in
[Brown and Sandholm, Safe and Nested Subgame Solving](https://arxiv.org/abs/1705.02955).

An independent complete-tree best-response calculation checks **every supported
opponent hand** before deployment. The candidate must not exceed the P128 bound
by more than **1e-7 conditional big blinds**. If needed, a bisection searches a
mixture of entire strategy realization plans with P128. This uses own sequence
reach; averaging action probabilities at each node would not be equivalent.
Mixtures smaller than 1/1,024 revert to P128. Timeout or numerically unsupported
ranges also revert the entire public strategy. Unexpected errors fail the run.

Blueprint bounds use the same singleton network inference and probability
normalization as deployed P128. All payoff and constraint calculations use
float64. The certificate is a numerical, local bound. It is **not** an exact-GTO
claim, a whole-game exploitability measurement, or a guarantee of beating FO2.
In particular, a safer strategy may exploit a fixed weak opponent less well.

## Locked experiment

1. Run independent dense card-removal and OpenSpiel terminal-payoff checks.
   Unit tests additionally compare the imperfect-information solver with exact
   normal-form linear programs, check both seats, privacy and sequence mixtures.
2. Generate **16 validation and 24 assessment river roots** from P128 self-play.
   Retain one per public-board suit orbit, balance seats, and write the complete
   panel before solving. Sampling observes whether the river is reached, but
   never uses showdown outcomes or solver results to choose a position.
   These are fresh diagnostic partitions, not states guaranteed absent from
   P128's historical training.
3. Compare **128, 512 and 2,048 CFR+ updates** on validation roots. Measure exact
   conditional gains versus the original P128 opponent, constraint margins,
   fallback/mixture rates and cold public-table latency. Report uniform,
   strong and weak synthetic opponent ranges as secondary diagnostics. These
   ranges do not enter the solver or select the candidate.
4. A budget qualifies only if at least half the validation roots use a mixture
   of at least 0.01, every returned certificate passes, and mean gain against
   P128 is greater than 0.001 bb per river entry. Select the qualifying budget
   with largest mean gain; a tie favors fewer updates. These are practical
   screening thresholds, not significance tests. No qualifying candidate is a
   completed negative screen and skips the strength test.
5. Freeze the selected budget before opening assessment results. Solve that
   budget on all 24 assessment roots. Publish the deployment recipe in
   `resolver.json`; no new neural weights are produced.
6. Evaluate on fresh full deals against **Fell Omen 2 and P128**. P128 control and
   resolved candidate share their pre-river action stream, because they play
   identically there. For each river reached, integrate all remaining betting
   actions exactly for the actual deal under each policy. This is an unbiased
   full-game score estimator with less action noise, not a perfect-information
   solver: the evaluator uses hidden cards only for settlement; the resolver
   never receives them. It still samples deal and earlier-action randomness.

The **primary endpoint** is improvement against FO2 over unmodified P128,
measured in bb/100. Use **128 excluded pilot deal groups**, then freeze a fresh
confirmation size between **1,000 and 20,000 groups**, targeting estimated 80%
power for 2 bb/100. Each group has two swapped-seat legs per opponent. Calculate
one primary 95% Student interval from the within-group mean score difference.
Zero observed variance and incomplete samples do not yield a confirmatory claim.
The cap can leave the test underpowered; report the estimated detectable effect.
P128 head-to-head scores, changes versus P128, and absolute FO2 scores are
descriptive secondary outcomes. FO2 uses the repository's existing, explicitly
labelled free-fold-to-check adaptation and verified upstream assets.

The pilot measures total throughput for both opponents. Do not begin confirmation
unless its frozen sample-size estimate fits 80% of the remaining time. Do not
reduce the planned sample to obtain a positive or more convenient result.
An infeasible plan produces `INFEASIBLE_WITHIN_BUDGET`; partial confirmation is
`INCOMPLETE`, never a successful strength result. Solver budgets, numerical
tolerance and the 60-second per-public-solve fallback stay fixed during evaluation.

## Compute and launch

Use **c4-standard-16, eight single-threaded workers, 150 GB disk**. Planning range
is **2–6 hours**, provisional until cloud throughput is measured. There is a
seven-hour experiment budget and an eight-hour emergency Batch limit, with no
automatic retries. The first panel can stop the run early; an expensive solver
may yield a useful diagnostic but no affordable strength confirmation. Public
solution and prefix-table caches are bounded. Actual inference mean/p95 latency,
fallback rate and process-tree memory are reported.

Prepare the immutable source archive and job definition without submitting:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-river-p128-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_river_resolving_batch.py \
  --run-name "$RUN" --output "outputs/$RUN-launch"
```

To prepare and submit, use a fresh name/output directory and add `--execute`.
The job runs independently in Google Batch. The source policy is hash-pinned;
outputs are forbidden from overlapping historical source runs. The coordinator
uploads partial reports periodically and performs a mandatory final upload,
including on failure.

After a successful selection, the Python policy interface is:

```python
from hulhe_escher.river_resolving import load_resolver

policy = load_resolver("experiment/resolver.json", "P128.pkl")
probabilities = policy.action_probabilities(open_spiel_state)
```

## Analysis files

The primary files are `experiment/summary.json`, `selection.json`,
`validation.json`, `assessment.json`, `strength/report.json`, `strength/plan.json`,
and `strength/pilot.json`. Also retain `manifest.json`, `panel.json`,
`correctness.json`, `resolver.json`, `opponent.json`, plus top-level
`provenance.json`, `cloud_status.json`, `experiment.resources.json` and launch/job
JSON for provenance. Conditional stages may omit their files.

Download these compact JSON reports without logs or neural weights:

```bash
RUN="hulhe-river-p128-YYYYMMDD-HHMMSS"  # replace with the actual job name
DEST="/Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher/outputs/$RUN-results"
mkdir -p "$DEST"
gcloud storage rsync --recursive \
  --exclude='(^|/)(?![^/]*\.json$)[^/]*$' \
  "gs://clever-overview-399515-fhp-escher-results/hulhe/$RUN" "$DEST"
```

Optional `strength/confirmation.jsonl` and `pilot.jsonl` contain compact paired
scores and solve metrics for independent statistical recomputation; they contain
no models or action-by-action hand logs. They are excluded by the command above.
The archived deployment recipe needs the original pinned P128 weights to play.
