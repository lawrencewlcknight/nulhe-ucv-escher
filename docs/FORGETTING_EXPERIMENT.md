# P128 forgetting and historical-position preservation diagnostic

This independent Google Batch experiment tests whether fitting fresh regret data
damages retained knowledge, and whether a small historical-position preservation
loss helps. It uses the **standard P128** checkpoint, not the wide architecture.
Production training defaults, buffers, and saved source files remain unchanged.

## Protocol

The source is pinned by policy hash, full-state manifest hash, iteration 4262,
and trainer fingerprint in `data/standard_p128_continuation_source.json`. Only
metadata, the exported P128 policy, and four average-policy replay shards are
downloaded. Critic/replay recovery buffers are not restored.
Collection and reference continuations use the **instantaneous regret-matched
P128 strategies**. The exported P128 average policy verifies checkpoint identity;
it is not the opponent in these local decision checks.

1. Sample up to **4,096 retained replay rows per player/street**, then deduplicate
   identical encoded information states. Keep their sampled repetition counts.
   Use only features and legal masks: old average-policy targets and old regret
   increments do not become supervision. This is a fixed, street-stratified
   historical panel, not a uniform sample of all possible information states.
2. Hash the full encoded information state and legal mask into **80% training,
   10% validation, 10% assessment**. Duplicates and canonically equivalent
   encoded states cannot cross partitions. This partition applies to historical
   positions, fresh data and river positions. No held-out label enters fitting.
   “Held out” refers to these diagnostic fits: historical positions may have
   contributed to the original P128 training.
3. Collect **four batches of 10,000 trajectories per player** using the actual
   production traversal, with P128 strategies, critics and calibration frozen.
   Preserve every resulting regret row. Chunks and random seeds are fixed
   independently of the number of workers. This is 80,000 diagnostic trajectories,
   not a new production training run.
4. Run **two fitting seeds**, starting from the same P128 weights and saved Adam
   state. Each control performs four successive fits of **750 updates**,
   **2,048-row minibatches**, with the existing learning rate and clipping.
   The control constructs cumulative targets using the production formula:

   `target = max(previous_target_prediction, 0) × age/(age + 1.5) + new_increment`

   where `age = (iteration - 1)^alpha`. Hold the resulting target arrays fixed
   for all preservation comparisons within that seed. The seeds change fresh
   minibatch draws; they are not independent self-play replications.
5. Measure prediction MSE, action-distribution total variation, and modal-action
   changes on the fixed historical panel after every fit, both versus P128 and
   versus the preceding fit. Break these out by street, sampled repetition,
   and whether a matching position was observed in the diagnostic collection.
   Report fresh training/validation target error and fitting CPU/wall time.
6. Independently collect 4,000 frozen-strategy encounter trajectories. Select
   up to **24 validation and 24 assessment river decisions**, without inspecting
   outcomes, at most one per canonical board, and only subtrees with at most
   64 nodes. Enumerate all compatible opponent hands and all remaining actions.
   Compare changed **root actions**, keeping P128 continuation strategies fixed.
   The primary range is the opponent-reach posterior; uniform/strong/weak
   synthetic ranges are secondary. Known-answer capped-river positions are
   also checked. References do not use critic predictions.

## Conditional preservation test

Prediction drift alone does **not** establish harm. The preservation arms run
only if **both seeds, on both of the last two fits**, have:

- Historical validation action TV of at least **0.02**.
- Mean validation river root-value loss of at least **0.005 bb per decision**.
- At least **16** usable validation river positions.

These are predeclared practical screening thresholds, not significance tests.
Insufficient positions or a failed gate gives an inconclusive/negative screen,
not an assertion that forgetting cannot occur over longer training.

The reservoir holds at most **512 distinct training positions per player/street**
(4,096 total). During each fit, exclude anchors that appear anywhere in that
fresh batch. Fresh supervision therefore takes precedence over preservation.
Two arms use regularisation weights **0.1** and **1.0**, with up to 256 anchors
per update and their own sampling RNG. Main minibatch draws, initial model/Adam
states, fresh targets, updates and learning rates are matched to the control.

The extra loss is:

`lambda × mean((masked_current_prediction − discounted_signed_teacher)^2)`

The teacher is a detached snapshot of that arm **immediately before this fit**.
The target is its signed cumulative prediction multiplied by
`age/(age + 1.5)`. Keeping the sign also preserves ordering when regret matching
falls back to the best negative action. Positive scaling preserves the teacher's
action probabilities. The teacher is fixed for the entire fit and refreshed only
between fits. Illegal action coordinates are masked, with the same three-channel
MSE scaling as the fresh-data objective.

This is an explicitly **biased self-distillation regulariser**, not a claim that
unvisited positions have zero true regret. It can impede legitimate changes or
preserve mistakes. It never appends historical regrets to a buffer, and never
adds an old instantaneous increment to a new cumulative target.

Select a weight using validation only, requiring **both seeds** to:

- Improve final mean local river value by at least **0.0025 bb per decision**
  over their matched control.
- Reduce historical validation TV by at least **20%**.
- Increase fresh validation target MSE by no more than **5%**.

Choose the qualifying weight with the larger mean value gain, breaking ties in
favour of the smaller weight. The no-preservation control remains a candidate.
Save `selection.json` before computing assessment references or metrics. Assess
only the control and selected weight, retaining both seeds. Report the original
P128 known-answer probabilities as well as each fitted snapshot.

## Interpretation and limits

The experiment can identify fitting-induced interference and screen a modest
preservation objective. It does not reproduce a live continuation: collection
policies stay frozen, approximately 20% of exact groups have withheld labels,
and all arms fit targets constructed by their matched control. Historical
positions that reappear in collection are reported as “revisited” even when their
labels belong to a held-out partition. Those categories describe observed
collection, not direct fitting exposure.

Historical drift averages are weighted by sampled row counts within a
street-balanced panel. Counts describe a sample of the retained policy replay,
not lifetime visitation. River summaries are descriptive position averages,
not bb/100, exploitability, or independent-hand confidence intervals. Synthetic
ranges change root hand weights; downstream strategies remain P128. A positive
local root-action result does not establish that the complete new regret strategy
or average policy plays stronger poker.

A useful preservation result must improve **untouched assessment decisions**
without sacrificing fresh-target fitting. Only then consider a short live
continuation and average-policy evaluation against P128/Fell Omen 2. No such
continuation is automatically submitted. Four fits cannot rule out slower
forgetting, and the experiment does not resolve the separate adaptive-reach
weighting issue.

## Compute and launch

One **c4-standard-16**, **150 GB** disk, **eight collection/reference workers**,
and **eight Torch fitting threads**. Collection and fitting stages do not overlap.
Planning estimate: **1–3 hours**, unmeasured on the cloud VM; gated candidate fits
and large reference trees may take longer. Diagnostic child ceiling: 4.5 hours.
Coordinator ceiling: 5.5 hours. Batch emergency ceiling: six hours. Zero automatic
retries; no silent reductions in sample or fit counts. Failure preserves partial
reports and fails the job. Existing bounded upload retries remain in use.

Prepare and review a launch bundle without starting compute:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-forgetting-p128-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_forgetting_batch.py \
  --run-name "$RUN" --output "outputs/$RUN-launch"
```

To prepare and submit in one step, choose a new run name and include `--execute`:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-forgetting-p128-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_forgetting_batch.py \
  --run-name "$RUN" --output "outputs/$RUN-launch" --execute
```

The source archive and input identities are recorded in `launch.json`. Uploads
are creation-only; existing launch artifacts cannot be overwritten. The Batch
job runs independently of the launching terminal.

## Analytical results only

Set `RUN` to the submitted job name. This exact allowlist downloads reports,
not model snapshots, raw replay, logs or large arrays:

```bash
RUN="YOUR-SUBMITTED-JOB-NAME"
DEST="/Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher/outputs/$RUN-results"
SOURCE="gs://clever-overview-399515-fhp-escher-results/hulhe/$RUN"
mkdir -p "$DEST/diagnostic"
for FILE in cloud_status.json provenance.json launch.json; do
  gcloud storage cp "$SOURCE/$FILE" "$DEST/$FILE"
done
for FILE in summary.json protocol.json historical_panel.json river_panel.json \
  validation_references.json gate.json selection.json assessment_references.json; do
  gcloud storage cp "$SOURCE/diagnostic/$FILE" "$DEST/diagnostic/$FILE"
done
```

`summary.json` includes per-fit control/candidate validation diagnostics, gate,
selection, independent assessment, timings and source-integrity results. A
non-COMPLETE report or missing files indicate an incomplete analysis. Model-only
`.pt` diagnostic snapshots are preserved separately in cloud storage; they are
neither average-policy exports nor resumable production checkpoints. Raw sampled
arrays remain temporary VM scratch.

Local tests run the same spawned pipeline with a tiny checkpoint, two stages,
two seeds and both auxiliary weights. Smoke mode forces the candidate-fitting
code path for testing, labels that override, and cannot select it when the
production gate fails. Smoke results are not scientific evidence.
