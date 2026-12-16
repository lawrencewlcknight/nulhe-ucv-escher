# Public-state counterfactual supervision: fresh Wide P32

This experiment trains one fresh Wide UCV-ESCHER seed for **32 active learner hours**, exporting playable policies at **P4, P8, P14, P20, P26 and P32**. It evaluates the learned policies without online search. No historical model or replay initializes training.

## What changes

Each player collection generation uses frozen current regret strategies, following the existing alternating-player CFR update order. The strategy is not changed halfway through an individual player's collection. Public positions share evaluation across compatible private holdings. The river evaluates the full legal betting tree under those strategies; turn evaluation samples public river cards with their correct chance weights. Targets enter the actual UCV regret learner and continuation estimates propagate upstream. These are fixed-strategy counterfactual values, not values obtained by improving the strategy with a local equilibrium solver.

Collection uses a fixed public-action proposal with explicit counterfactual and own-reach weighting. This makes the temporal learning objective well defined; it changes the collection recipe as well as target precision. A comparison with historical Wide P32 therefore tests the complete recipe, not an isolated variance-only change. All-hand targets from one public position are correlated observations, not independent poker situations.

The run retains the established Wide feature encoder and three 512-wide shared layers, with 128-wide feature branches, the existing critics, and corrected `objective_mass` average-policy grouping. It does not introduce a second policy student, larger architecture, inference search, or equilibrium-value targets into ordinary regret updates. Residual-calibration-based action selection is disabled because the public proposal is fixed. The configuration is versioned as `public_all_hands_v1`.

The initial collection specification uses 64 public trajectories per player per iteration, one public river-card sample per turn branch, one baseline hand sample and 64 sampled legal critic transition rows per public node, including later streets and terminal river outcomes. A public trajectory carries all-hand work and is not comparable to a single historical private-hand trajectory. Workers dispatch one public episode at a time so temporary all-hand storage is bounded independently of the iteration's trajectory count.

This is a UCV-ESCHER public-state sampling adaptation, drawing on all-hand/public-belief computation also used by ReBeL. It is **not a reproduction of ReBeL**: ReBeL's equilibrium search/value-learning objective is deliberately not substituted for UCV's current-strategy counterfactual objective.

## Training clock, persistence and resources

- Single training seed: `20261115`; full fresh networks, optimizers, replay and random states.
- Checkpoints: 4, 8, 14, 20, 26 and 32 active hours. Checkpoints occur at completed iteration boundaries, so small overshoots are recorded rather than hidden.
- Active time includes collection, all-hand target computation and regret/critic fitting. Average-policy extraction, recovery serialization, uploads and evaluation are additional elapsed time.
- Google Batch: **`c4-standard-16`, eight collection workers, eight fitting/evaluation workers or threads, 200 GB disk**, in project `praxis-citron-391817`, region `us-central1`.
- The 2 GiB Ray object store has 4 GiB container shared memory. One complete all-hand trajectory can exceed the legacy 128 MiB store; both the larger store and worker scratch memory are included in the measured capacity gate.
- Before training: fixed-target correctness/integration gate, FO2 setup, and full-capacity replay/memory/recovery preflight. No automatic machine upsizing or automatic paid retries.
- Every export is verified against a fresh-process full-state restore before cloud publication. All playable policies remain available. The latest full recovery replaces the preceding cloud recovery only after successful publication; the final P32 recovery supports future continuation.
- Guards: one-hour integration gate, two-hour memory gate, 40-hour training/export/recovery envelope, 12-hour evaluation envelope, 56-hour emergency Batch limit. These are limits, not a measured runtime forecast for the new collector.

The archived source tarball and configuration are part of the recovery contract. A playable policy alone cannot resume training. Resume full state with the archived runtime, source, configuration and worker count.

## Predeclared evaluation

Two primary tests use separate **97.5% confidence intervals** (Bonferroni family error at most 5%):

1. New P32 versus archived original **Wide P32** head-to-head.
2. New P32 minus archived Wide P32 performance against **Fell Omen 2**, using the same deals for the two policies.

Five adjacent comparisons—P8/P4, P14/P8, P20/P14, P26/P20 and P32/P26—use 99% intervals as a separate secondary family. All six absolute FO2 scores and the historical Wide P32 FO2 score have descriptive 95% intervals; they are not additional confirmatory tests or a policy-selection procedure.

Every matchup uses duplicate deals with seats swapped. The statistical observation is the pair average, or the paired difference of pair averages when comparing FO2 scores. A 10,000-group pilot is excluded from confirmation and selects 100,000–1,000,000 confirmation groups, targeting estimated 80% power for 2 bb/100. The sample count is frozen before confirmation; there is no significance-based stopping or downward sample-size adjustment to fit remaining time. Capped designs report the larger detectable effect. A stage that cannot finish its planned sample is explicitly incomplete and cannot support a confirmatory claim.

One training seed supplies uncertainty over evaluation deals, not uncertainty over training seeds. Equal active hours do not imply equal samples, iterations, public positions or FLOPs. The diagnostics record replay retention and collector work separately from playing strength.

The original Wide P32 policy and its launch/training records have pinned SHA256 values. Submission stages only these evaluation inputs into the new project, using the submitter's identity; runtime does not require access to the old project's replay or bucket.

## Prepare and submit

Preparation is local and launches nothing. Submission is explicit. Commands contain no shell comments and work in an interactive zsh terminal.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-public-supervision32-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_public_supervision32_batch.py --run-name "$RUN" --output "outputs/$RUN-launch"
python3 tools/launch_public_supervision32_batch.py --output "outputs/$RUN-launch" --submit-prepared
```

The launcher checks active destination project, APIs, bucket ownership and service account before staging. Immutable create-only uploads prevent accidentally reusing a previous experiment's prefix. Cloud resources are created only by the explicit submission command.

```bash
gcloud batch jobs list --project=praxis-citron-391817 --location=us-central1 --filter='name:hulhe-public-supervision32' --format='table(name,status.state)'
```

## Local smoke and evaluation-only retry

The offline smoke retains the full Wide architecture and real collector, but reduces collection/fitting budgets. Its P4/P8/etc labels are plumbing labels, not genuine elapsed-hour policies, and it uses a check/call opponent instead of FO2. It is forbidden from publishing cloud results.

```bash
python3 -m hulhe_escher.public_supervision_experiment --output /tmp/hulhe-public-supervision32-smoke --smoke
```

The focused checks can also run independently:

```bash
python3 -m pytest -q tests/test_public_supervision_experiment.py tests/test_public_supervision_recovery.py
python3 -m hulhe_escher.public_supervision_preflight --output /tmp/hulhe-public-supervision-preflight
```

The preflight compares exact river values with an independent native OpenSpiel enumeration, exercises the full Wide networks and actual all-hand collector through all streets, checks terminal critic targets and reach-weighted replay, then fits and restores full training state. The recovery test compares continuous training with a fresh-process interrupted-and-resumed run. The end-to-end smoke additionally exercises all six checkpoint exports, their restore checks and the complete evaluation workflow. Reduced smoke budgets and substitute opponents test execution and persistence, not playing strength or production throughput.

If evaluation fails after training succeeds, preserve the run. With the trained policies, provenance and FO2 assets present, rerun only evaluation into a new directory:

```bash
python3 -m hulhe_escher.public_supervision_evaluate --root /path/to/completed/run --output /path/to/completed/run/evaluation-retry --workers 8 --seconds 43200
```

## Analytical outputs only

The core analysis requires `experiment.json`, `scaling.json`, checkpoint JSON records, `data-budget.json`, `public-supervision-metrics.json`, and `evaluation/report.json`. Supporting files include integration/memory/recovery reports and the per-comparison statistical plans. These JSON files are small relative to replay and model artefacts. Publication excludes model/replay binaries and hand logs from periodic analytical synchronization; separate ordered publication handles playable policies and recoveries.

`public-supervision-metrics.json` retains every iteration's counters, aggregate public trajectories and dense roots, hand rows, critic rows and sampled chance work. Its street summaries report generated regret rows, mean squared regret-vector norm, and normalized opponent reach mass. Squared target magnitude is not an estimate of within-state target variance. `data-budget.json` reports retained/dropped regret rows and fitting reuse; grouping diagnostics in checkpoint records retain the corrected policy objective's mass. Worker collection durations are summed across workers and must not be added to driver active time. These measurements separate extra supervision from extra independent positions and reveal whether throughput or replay retention limits the new recipe.

After substituting the actual run name, this downloads an explicit analysis-only allowlist. It does not download policies, replay, logs or JSONL hand records.

```bash
(
set -e
REPO="/Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher"
RUN="hulhe-public-supervision32-REPLACE-TIMESTAMP"
URI="gs://praxis-citron-391817-fhp-escher-results/hulhe/$RUN"
DEST="$REPO/outputs/$RUN-results"
for FILE in launch.json experiment.json scaling.json scaling-config.json data-budget.json public-supervision-metrics.json resume.json memory-preflight.json memory-gate.json integration/report.json P4.json P8.json P14.json P20.json P26.json P32.json reload-P4.json reload-P8.json reload-P14.json reload-P20.json reload-P26.json reload-P32.json evaluation/design.json evaluation/report.json evaluation-process.json batch-exit.json
do
  mkdir -p "$DEST/$(dirname "$FILE")"
  gcloud storage cp "$URI/$FILE" "$DEST/$FILE"
done
for MATCH in P32-vs-Wide-P32 P8-vs-P4 P14-vs-P8 P20-vs-P14 P26-vs-P20 P32-vs-P26 fo2
do
  for FILE in design.json plan.json report.json
  do
    mkdir -p "$DEST/evaluation/$MATCH"
    gcloud storage cp "$URI/evaluation/$MATCH/$FILE" "$DEST/evaluation/$MATCH/$FILE"
  done
done
)
```

## Research interpretation

A positive primary result supports this complete supervision recipe for the trained seed. Failure to reject zero is inconclusive when the confidence interval still permits a material gain. A negative result does not by itself identify network capacity as the cause: compare public-position coverage, wall-time throughput, retained target mass and regret fitting diagnostics before attributing it.

References: [ReBeL](https://arxiv.org/abs/2007.13544), [Public Chance Sampling CFR](https://johanson.ca/publications/poker/2012-aamas-pcs/2012-aamas-pcs.pdf).
