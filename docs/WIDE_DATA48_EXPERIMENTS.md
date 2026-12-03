# Fresh wide-network data-budget experiments

Two independent Google Batch experiments start from random initialization and
train for **48 active hours**. Neither loads an earlier checkpoint. Both retain
the established wide architecture: three 128-wide feature branches and three
512-wide trunk layers in each regret and average-policy network (777,731
parameters per network).

## Fixed configurations

| Setting, per player per iteration | Historical wide recipe | More fresh data | More data + larger minibatch |
|---|---:|---:|---:|
| Launcher arm | — | `more_data` | `more_data_large_batch` |
| Trajectories collected | 10,000 | **20,000** | **20,000** |
| Regret minibatch | 2,048 | **2,048** | **4,096** |
| Regret gradient updates | 750 | **750** | **750** |
| Regret example presentations | 1,536,000 | **1,536,000** | **3,072,000** |
| Regret learning rate | 0.001 | **0.001** | **0.001** |

The expected 72,000–80,000 fresh regret rows per player is an extrapolation from
the standard P128 collection, not a guaranteed row count for a fresh wide run.
Actual counts, street breakdowns, discarded rows, example presentations and
dataset-equivalents are recorded in `data-budget.json`. A row is not necessarily
a unique information state or an independent observation.

All other settings match `scaling_config()`: 250,000-row regret buffers per
player, 12-million-row average-policy replay, unchanged critic and calibration
architectures/budgets, unchanged learning rates, discounting and feature encoder.
Average-policy fitting uses the **objective-mass grouping correction** from the
start, with validation budgets 500/1,000/2,500/5,000/10,000/20,000 and the existing
5% information-set holdout. Regret minibatch changes do not change critic,
calibration or average-policy minibatches. Each policy extraction starts fresh.

Both training seeds are 20261115, giving matched initial network weights. The
two experiments subsequently consume different training random streams. This
is one training seed per configuration, not a replicated experiment. Keeping
750 regret updates in both arms means the larger minibatch doubles example
processing per iteration. This tests the combined effect of larger minibatches
and additional fitting work within the same 48-active-hour training budget.

The adaptive reach-weighting and target-precision interventions are **not**
included: those are separate experiments. These jobs isolate the requested
collection/minibatch changes to the existing wide recipe. There is no third,
fresh 10,000-trajectory control. Their direct configuration difference is the
regret minibatch size; historical wide results provide context for extra collection,
not a new randomized estimate of that effect. A direct cross-arm match can use
their exported policies once both jobs finish; these jobs do not wait for each
other or automatically launch another job.

## Time and checkpoint contract

Both runs export **P6, P12, P18, P24, P30, P36, P42 and P48**. These labels are
relative to fresh initialization within each new run prefix.

- The clock includes collection and learner updates. Policy export, checkpoint
  writes, reloads, uploads and evaluation are additional elapsed time.
- Checkpoints use cumulative active-time targets, rounded up to a complete
  iteration. Overshoot is subtracted from the next stage, so it does not compound.
- P6 starts with empty replay and new models/optimizers/RNG state. Later stages
  resume only that experiment's full recovery.
- Every stage checks corrected policy sampling and independently reloads the
  full recovery to verify agreement with the exported playable policy.
- Verified full recovery is uploaded before the policy publication marker. All
  eight playable policies and the exact training source are retained. Only the
  newest full cloud recovery is retained after successful publication, including
  the final P48 state for future continuation.
- Additional timed local recovery uses the existing six-wall-hour schedule and
  recent-save suppression. Those intermediate saves are local; loss of the VM
  can lose work since the last published six-active-hour boundary.

Equal active hours do not imply equal numbers of iterations or trajectories.
Increased collection changes the cadence of regret updates, critic updates,
discounting and policy-replay contributions per hour. Reports retain iterations,
nodes, trajectories, active time and fitting costs so results can be assessed
on time and experience as well as playing strength.

## Evaluation after training

Each job evaluates all eight policies after completing training:

- Primary: **P48 versus its own P6**, with a 95% confidence interval.
- Secondary: the **seven adjacent checkpoint comparisons** and **seven changes
  in performance against Fell Omen 2 relative to P6**. This family uses
  alpha 0.05/14, and confirmatory improvement claims require primary success.
- Absolute Fell Omen 2 scores for all eight policies have descriptive 95%
  intervals. The existing checksum-pinned free-fold-to-check adaptation is used.

Head-to-head tests use fresh duplicate deals with swapped seats. Fell Omen 2
comparisons use the same deals across all eight policies and uncertainty over
the complete 16-hand deal group. A separate 10,000-group pilot is excluded from
confirmation. It plans 100,000–1,000,000 confirmation groups, targeting 80%
estimated power for 2 bb/100 changes, subject to measured throughput and caps.
The report identifies capped or incomplete evaluations; neither significance nor
the requested power is guaranteed. Each arm has an independent evaluation seed
range. No claim that these configurations beat the historical wide recipe is
made merely from an improvement between P6 and P48.

Evaluation is allowed 18 hours per job, with 20% allocated to head-to-head and
the remainder to the joint Fell Omen 2 evaluation. Incomplete evaluation exits
unsuccessfully with training artifacts preserved; it must not trigger retraining.

## Google Batch resources

Each job uses **c4-standard-16**, **eight collection workers**, **eight Torch
threads** and a **200 GB Hyperdisk Balanced** boot disk. The established disposable
full-capacity memory preflight must leave max(8 GiB, 12%) host-memory headroom;
failure stops before training, with no automatic VM upgrade. Its synthetic data
cannot enter either training run. Fell Omen 2 assets are also prepared before
training begins.

Limits are two hours for memory preflight, **60 wall hours for training stages**,
**18 hours for evaluation**, and an **82-hour Batch ceiling** including setup and
publication allowance. These are safeguards, not runtime predictions: 48 active
training hours plus checkpoint/evaluation overhead will exceed 48 elapsed hours.
There are **zero automatic retries** of a paid training job. Storage transfers
retain the existing bounded retry implementation, immutable prefix claim and
mandatory final analytical sync. Batch releases the VM and disk on termination;
published artifacts remain in Cloud Storage.

## Prepare or submit

Run from the Limit Hold'em repository. These commands prepare two independent
bundles without submitting jobs:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
STAMP=$(date -u +%Y%m%d-%H%M%S)
DATA_RUN="hulhe-wide-data48-${STAMP}"
BATCH_RUN="hulhe-wide-batch48-${STAMP}"

python3 tools/launch_wide_data_batch.py \
  --arm more_data --run-name "$DATA_RUN" \
  --output "outputs/${DATA_RUN}-launch"

python3 tools/launch_wide_data_batch.py \
  --arm more_data_large_batch --run-name "$BATCH_RUN" \
  --output "outputs/${BATCH_RUN}-launch"
```

Submit the exact prepared bundles:

```bash
python3 tools/launch_wide_data_batch.py \
  --output "outputs/${DATA_RUN}-launch" --submit-prepared
python3 tools/launch_wide_data_batch.py \
  --output "outputs/${BATCH_RUN}-launch" --submit-prepared
```

Alternatively, add `--execute` to each preparation command. Use fresh names and
directories. Do not resubmit a partially submitted bundle without checking its
Cloud Storage prefix and Batch status. Both jobs run independently after
submission; simultaneous submission requires capacity for two 16-vCPU workers.

Status from any terminal:

```bash
gcloud batch jobs list --project=clever-overview-399515 --location=europe-west1 \
  --filter='name~"hulhe-wide-(data48|batch48)"' \
  --format='table(name.basename(),status.state)'
```

## Analytical results only

Set `RUN` to either completed job name:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="YOUR-COMPLETED-JOB-NAME"
mkdir -p "outputs/${RUN}-results"
gcloud storage rsync --recursive \
  --exclude '(^|/)(state_[0-9]+|state|fo2-assets)(/|$)|^(?!.*\.json$).*' \
  "gs://clever-overview-399515-fhp-escher-results/hulhe/${RUN}" \
  "outputs/${RUN}-results"
```

This excludes weights, replay, logs, hand histories and source archives. Key files
are `scaling.json`, `data-budget.json`, `evaluation/report.json`, the evaluation
plans, checkpoint markers and per-iteration training metrics.

## Local validation

```bash
python3 -m pytest -q tests/test_wide_data_experiment.py \
  tests/test_scaling_experiment.py tests/test_continuation.py
```

Offline smoke runs use the full wide architecture with reduced datasets and
updates, eight real export/restart/reload boundaries, and check/call evaluation.
They verify execution, not 48-hour learning or production-memory sufficiency.
Tests also compare uninterrupted and resumed model, optimizer, replay and RNG
states for both new configurations, and validate that only the requested
configuration fields differ from the historical wide recipe.
