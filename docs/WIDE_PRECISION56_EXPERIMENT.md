# Fresh Wide Precision: 56 active training hours

Repeat `hulhe-precision56-20261206-124404` using the established **wide** training
recipe. This is a new Google Batch job with fresh networks, optimizers, replay
and random states. The completed standard Precision policies are evaluation
comparators; they never initialize training.

## Training specification

| Setting | Wide Precision |
|---|---|
| Regret networks, each player | Three 128-unit feature branches; 512 → 512 → 512 shared layers |
| Average-policy network | Same wide architecture |
| Parameters per regret or average-policy network | 777,731 |
| Policy replay | 12,000,000 rows |
| Policy validation update candidates | 500, 1,000, 2,500, 5,000, 10,000, 20,000 |
| Fresh trajectories per player per iteration | 10,000 |
| Regret minibatch / updates per player | 2,048 / 750 |
| Regret / policy learning rates | 0.001 / 0.003 |
| Policy sampling | Corrected `objective_mass`, from initialization |
| Regret target estimator | `precision_combined_v1`, on visited traverser turn/river decisions |
| Seed | 20261115, as in the original Precision run |
| Checkpoints | P4, P8, P14, P20, P26, P32, P38, P44, P50, P56 |

The configuration is exactly `scaling_config()` plus the Precision regret-target
estimator. Critic and calibration architectures, features, discounting, learning
rates, batch sizes and fitting updates remain unchanged. The critic feature-branch
width is explicitly retained at 96 when the regret/policy branches widen to 128.

This uses the **full established wide recipe**, including its larger policy replay
and earlier policy-validation candidates. It is therefore not an architecture-only
ablation against the original standard Precision run. Policy export keeps the
existing validation selection and training partition; there is no additional
all-replay refit.

The estimator is unchanged: evaluate all legal root actions, use exact terminal
payoffs, integrate eligible frozen-strategy river subtrees up to the 64-node guard,
and use the confirmed regret-moment sampling proposal where continuation sampling
is required. Preflop/flop targets and the main adaptive collector remain unchanged.
Auxiliary samples use a private deterministic random stream and write no replay.

Time is cumulative **active learning time**, including Precision auxiliary work.
Policy export, recovery verification, transfers and evaluation add elapsed time.
Every checkpoint is playable and its full recovery is checked in a fresh process.
The final P56 recovery includes model, optimizer, replay and worker RNG state for
a later continuation. The submitted source archive and runtime contract are saved.

## Evaluation

Retain the original Precision evaluation structure, with fresh evaluation deals:

- Two primary tests: P56 versus historical standard P56, and the difference between
  their win rates against Fell Omen 2 on shared deals. Each uses alpha 0.025, with
  97.5% intervals, controlling the two-test primary family at 5%.
- Nine adjacent checkpoint comparisons, from P8/P4 through P56/P50.
- Nine historical standard comparisons at matching P4–P50. The P32 comparison
  averages per-deal results against both corrected P32 fitting seeds, retaining
  both rather than selecting one.
- Final P56 versus the historical wide P56 without the Precision estimator.
- **Added:** final P56 versus the unchanged standard Precision P56 from
  `hulhe-precision56-20261206-124404`, iteration 1505. The playable policy and its
  publication marker are pinned by SHA-256 and checked against the standard
  Precision training configuration before use.
- Absolute Fell Omen 2 scores for all ten new checkpoints and historical standard
  P56 are descriptive outputs of the shared-deal FO2 panel.

There are **20 secondary tests**, each at alpha 0.0025 (99.75% intervals), controlling
the secondary family separately at 5%. The primary and secondary families are
distinct; this is not a single combined 5% family across all 22 tests.

Each test uses an excluded 10,000-group pilot to choose 100,000–1,000,000 fresh
confirmation groups, targeting 80% estimated power for 2 bb/100. Hands are paired
with seats swapped; the pair mean is one observation. FO2 differences and the
two-reference P32 score are computed within each shared deal group before estimating
uncertainty. Confirmation sample size is frozen before confirmation begins, with
no stopping on favourable outcomes and no reduction to fit a time limit.
Incomplete samples cannot support confirmatory claims.

Evaluation seed base: **12095601**; FO2 pilot seed: **12105601**. No earlier results
are pooled into the new estimates. Comparisons concern fixed saved policies from
one training seed; equal active time does not imply equal samples or FLOPs.
Historical early standard exports also used the older policy-group sampler.

## Cloud execution and recovery

- **c4-standard-16**, eight collection workers and eight fitting/evaluation threads
  or workers, **200 GB disk**; one independent Google Batch task.
- Preflight: fixed-model collection equivalence with the actual wide architecture,
  exact-estimator tests, and full-capacity memory/grouping/recovery checks. A failed
  preflight prevents training; the launcher does not silently increase VM size.
- **56 active training hours**, with a 70-hour wall-time training guard, a 20-hour
  evaluation guard and a **96-hour total task ceiling**, including setup/publication.
  These ceilings are limits, not an expected duration. Export and evaluation make
  total elapsed time longer than 56 hours.
- Automatic paid retries are disabled. Checkpoints and analytical files are
  published throughout training. Batch releases its VM and disk after completion.
- Training outputs survive evaluation failure. Evaluation can be rerun against
  the saved experiment directory using `--network wide`; a wrong architecture or
  incomplete recovery is rejected before any match.

Prepare and submit explicitly:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-wide-precision56-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_wide_precision56_batch.py \
  --run-name "$RUN" --output "outputs/${RUN}-launch"

python3 tools/launch_wide_precision56_batch.py \
  --output "outputs/${RUN}-launch" --submit-prepared
```

Add `--execute` to the preparation command to submit immediately. Preparing alone
does not upload or start compute. The wide launcher requires a separate
`hulhe-wide-precision56-...` prefix and checks the locked configuration, job hash
and source archive before submission.

```bash
gcloud batch jobs list --project=clever-overview-399515 --location=europe-west1 \
  --filter='name:hulhe-wide-precision56' \
  --format='table(name.basename(),status.state)'
```

Download analytical summaries only:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="REPLACE_WITH_ACTUAL_JOB_NAME"
mkdir -p "outputs/${RUN}-results"
gcloud storage rsync --recursive \
  --exclude='^(?!(?:launch\.json|experiment\.json|scaling\.json|scaling-config\.json|data-budget\.json|precision-metrics\.json|memory-gate\.json|memory-preflight\.json|failure\.json|historical/sources\.json|integration/report\.json|evaluation/(?:.*\/)?(?:report|design|plan)\.json)$).*' \
  "gs://clever-overview-399515-fhp-escher-results/hulhe/${RUN}" \
  "outputs/${RUN}-results"
```

This excludes models, full recovery, logs, source archives and raw hand journals.

## Local validation

The offline smoke uses the full wide architecture with tiny collection/fitting
budgets and ten checkpoint stages. It verifies restoration at every stage and
runs the complete evaluation structure, substituting explicitly labelled smoke
policies and a check/call opponent. Its outcomes do not measure playing strength.
Production uses the pinned historical policies and Fell Omen 2.

```bash
python3 -m hulhe_escher.precision56_experiment \
  --output outputs/wide-precision56-smoke --network wide --smoke
```
