# Fresh standard-network precision56 experiment

For the separate repeat using the established wide configuration, see
[Wide Precision 56](WIDE_PRECISION56_EXPERIMENT.md). The standard configuration
and its default launch route remain unchanged.

Train from scratch for **56 active hours**, using the confirmed `combined`
regret-target estimator at every visited traverser turn/river decision. Export
playable policies at **P4, P8, P14, P20, P26, P32, P38, P44, P50 and P56**.
This is one independent Google Batch job, not a continuation of P128.

The frozen-target confirmation at P128 supports testing this estimator in
training. Its measured variance-times-CPU improvement does not establish a
playing-strength gain or an equivalent reduction in total training time.

## Locked training recipe

Use the standard architecture and `baseline_config()`: three 96-wide feature
branches and two 256-wide trunk layers, with 180,867 parameters per regret or
average-policy network. Critic/calibration architecture, features, discounting,
buffers and fitting budgets remain at the standard settings.

| Setting | Value |
| --- | --- |
| Fresh trajectories per player per iteration | 10,000 |
| Regret minibatch / updates per player | 2,048 / 750 |
| Regret learning rate | 0.001 |
| Policy learning rate / maximum fitting updates | 0.003 / 20,000 |
| Policy replay capacity | 4 million rows |
| Policy group sampler | `objective_mass`, from initialization |
| New estimator | `precision_combined_v1` |
| Training seed | 20261115 |

Policy export retains the existing validation selection and training partition.
This experiment does not also introduce the all-replay refitting intervention.
The actual configuration is saved in `scaling-config.json` and every full state.

### What changes in collection

For each eligible turn/river regret row, the extra calculation:

1. Evaluates every legal root action and centers values under the frozen current
   regret strategy.
2. Uses exact terminal payoffs and integrates the frozen strategies through
   river betting subtrees when an outcome-independent topology check finds at
   most 64 nodes and no future chance events.
3. Uses the confirmed regret-moment proposal below the root where sampling is
   needed: residual variance plus squared mean, adjusted for centering, with the
   established uniform floor and fixed control coefficient one.

The resulting target replaces that row's original instantaneous regret. It is
still combined with the existing accumulated-regret supervision during fitting.
Preflop and flop targets retain the current estimator.

The main adaptive trajectory, its returned estimates, and policy/critic/
calibration replay remain unchanged for fixed models. Auxiliary branches write
no replay and do not consume the main random stream. Their private seeds derive
from the restored worker seed, iteration, trajectory and position. No additional
opponent-hand resampling is performed. The simulator's dealt hand can contribute
to a training target; deployed policies still receive only their own information.

This does **not** change the adaptive prefix/reach-weighting assumptions examined
in the separate reach experiments. Later training trajectories will naturally
diverge as the changed regret targets alter the learned strategies.

## Checkpoints and recovery

The active clock includes collection, auxiliary estimation and learner fitting.
Policy export, checkpoint writes, uploads, reload checks and evaluation are
additional elapsed time. Boundaries round up to a completed iteration; overshoot
is deducted from the next cumulative target.

Every checkpoint is exported, reloaded in a fresh interpreter and compared with
the restored policy before publication. All ten playable policies are retained.
The latest verified full recovery contains networks, optimizers, replay, RNG and
worker state, including everything needed to continue after P56. Older full
recoveries are pruned only after successful publication. Intermediate timed local
recovery remains enabled; only checkpoint-boundary recoveries are uploaded.

`precision-metrics.json` reports auxiliary CPU and state visits separately from
main-path nodes. These are repeated work counts, not unique information states.
Worker CPU time must not be added to driver wall time. `data-budget.json`,
`scaling.json` and per-iteration metrics retain trajectories, rows, fits, coverage,
active time and export cost for comparisons by both experience and time.

## Evaluation after training

Two predeclared primary tests each use alpha 0.025 (97.5% confidence intervals):

- **New P56 versus historical standard P56**, directly head to head.
- **New P56 minus historical standard P56 performance against Fell Omen 2**,
  evaluated on the same fresh deals and analyzed as a paired difference.

The nineteen secondary tests use Bonferroni alpha 0.05/19: nine adjacent
checkpoint comparisons, nine earlier checkpoints against their historical
counterparts, and new P56 versus Wide-P56. P32 is compared with **both corrected
historical fitting seeds**; their per-deal results are averaged before calculating
uncertainty. No stronger seed is selected. Absolute Fell Omen 2 scores for all ten
new checkpoints and historical P56 have descriptive 95% intervals.

Each test uses duplicate deals with seats swapped. An excluded 10,000-deal-group
pilot plans 100,000–1,000,000 confirmation groups, targeting 80% estimated power
for 2 bb/100. The Fell Omen 2 panel uses a complete shared deal group across all
eleven policies as its independent unit. Required sizes, caps, estimated
detectable effects, seeds, hashes and completed groups are recorded. Planned
samples are never reduced to fit the runtime, and significance does not stop a
test early. A capped sample does not guarantee the requested power. Incomplete
tests are explicitly non-confirmatory.

Historical policies are downloaded and checksum-verified **before training**.
P4/P8 come from the repaired original run, P14/P20/P26 from its continuation,
P32 from both corrected fits, and P38/P44/P50/P56 from the corrected continuation.
Early historical exports used legacy grouping, and historical P56 inherited
that learning history. With one fresh training seed, these comparisons evaluate
the complete recipe, not a replicated causal estimate of the estimator alone.

Fell Omen 2 retains the established pinned offline build and free-fold-to-check
adaptation; adaptations are counted in the results.

## Resources and safeguards

- **c4-standard-16**, eight collection workers, eight fitting/evaluation threads
  or workers, **200 GB** Hyperdisk Balanced, standard provisioning.
- Before training: frozen collection equivalence/exact-estimator checks, pinned
  historical/FO2 assets, and the existing full-capacity memory/recovery preflight.
- Bounds: one hour integration preflight, two hours memory preflight, **70 wall
  hours** for training stages, **20 hours** for evaluation, **96 hours** overall.
- Primary head-to-head receives 12% of the evaluation allowance; the shared FO2
  panel receives 40%; secondary tests divide the remaining time.
- No automatic reruns of paid training. Existing bounded transfer retries and
  periodic analytical publication remain enabled. Batch releases its VM/disk;
  published results and recoveries remain in Cloud Storage.

Allow roughly **60–72 elapsed hours** as an initial planning estimate, excluding
queueing, with substantial evaluation-throughput uncertainty. The limits are
safeguards, not predictions. A failed evaluation preserves completed training;
retry evaluation without restarting the 56-hour learner.

## Prepare and launch

Prepare a bundle without submitting:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-precision56-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_precision56_batch.py \
  --run-name "$RUN" --output "outputs/${RUN}-launch"
```

Submit that exact bundle:

```bash
python3 tools/launch_precision56_batch.py \
  --output "outputs/${RUN}-launch" --submit-prepared
```

Alternatively add `--execute` to preparation. Use a fresh name and output
directory. The immutable cloud-prefix claim prevents accidental reuse. Status
from any terminal:

```bash
gcloud batch jobs list --project=clever-overview-399515 --location=europe-west1 \
  --filter='name~"hulhe-precision56-"' \
  --format='table(name.basename(),status.state)'
```

## Analytical results only

Set `RUN` to the completed job name. This downloads JSON summaries, plans,
checkpoint markers and iteration metrics, excluding models, replay, logs, hand
histories and archives:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="YOUR-COMPLETED-JOB-NAME"
mkdir -p "outputs/${RUN}-results"
gcloud storage rsync --recursive \
  --exclude '(^|/)(state_[0-9]+|state|fo2-assets)(/|$)|^(?!.*\.json$).*' \
  "gs://clever-overview-399515-fhp-escher-results/hulhe/${RUN}" \
  "outputs/${RUN}-results"
```

Start analysis with `scaling.json`, `precision-metrics.json`, `data-budget.json`,
`integration/report.json`, `memory-gate.json`, and `evaluation/report.json`.

## Recovery and evaluation-only retries

Use the submitted `training_source.tar.gz`, pinned Batch runtime, original
configuration and eight-worker contract for full training recovery. Restore
`training/manifest.json`, `training/latest.json` and the complete state directory
named by that pointer before using `hulhe_escher.train --resume`. A playable
`.pkl` alone cannot resume training. `resume.json` documents this contract.

For evaluation-only work, restore the ten playable policies and markers,
`scaling.json`, the historical policies/provenance and FO2 assets in the original
layout. Historical files can be rebuilt with `prepare_historical(root)` and
FO2 assets with `python -m hulhe_escher.fo2_setup --assets ROOT/fo2-assets`.
Keep the original evaluation intact and supply a fresh result directory:

```bash
python -m hulhe_escher.precision56_evaluate \
  --root /workspace/precision56 --output /workspace/precision56/evaluation-retry \
  --workers 8 --seconds 72000
```

This reuses the declared deal seeds and sample design. It is not another
independent experiment and must not be pooled with its earlier partial results.

## Validation

```bash
python3 -m pytest -q tests/test_precision56.py tests/test_target_precision.py \
  tests/test_precision_confirmation.py tests/test_process_resume.py \
  tests/test_optimization.py tests/test_scaling_experiment.py
HULHE_RUN_RAY_TESTS=1 python3 -m pytest -q tests/test_precision56.py \
  -k 'process_resume_exact and 2'
```

The offline smoke uses the full standard architecture, tiny training budgets,
all ten actual save/resume/export stages, and check/call in place of FO2. It tests
execution, not production memory capacity or learned strength. Exact recovery
checks compare model, optimizer, replay, calibration and RNG states across actual
process exits; collection checks compare unchanged-path replay and randomness.
