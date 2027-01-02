# Wide P320 Range/DCFR v2 against Fell Omen 2

## Study design

Each evaluation uses one `c4-highcpu-48` with six concurrent matches and eight threads per decision. Each agent played an initial 4,000 hands against Fell Omen 2. Batch requests 48 vCPUs and 90,000 MiB per evaluation. Shared preparation remains on `c4-standard-48` with a 180,000 MiB request. The Wide P320 checkpoint stays frozen.

To add another 8,000 hands per agent, [run the extension](#extend-both-agents-to-12000-hands). Step 3 below repeats the initial 4,000 hands.

The default job prepares both agents and stops for review. A separate command then submits both evaluation jobs concurrently. They share the frozen preparation, with one VM per agent. Only the specialist uses the FO2 calibration offsets.

The [source manifest](../hulhe_escher/data/range_v2_origin.json) records the common inputs verified in the two submitted no-limit archives. The new C++ file is byte-identical to their Range/DCFR kernel. The earlier Combined experiment retains its original kernel and implementation hashes.

## Engineering decision

The completed assessment `hulhe-p320-combined-threads-20261230-104520` ran 240 unscored decisions on one `c4-standard-48`. The following figures give each layout's lowest median update rate relative to 12 threads over four public positions.

| Threads per decision | Simultaneous matches | Lowest relative rate | Fallbacks |
|---:|---:|---:|---:|
| 4 | 12 | 56.8% | 0 |
| 6 | 8 | 76.6% | 0 |
| 8 | 6 | 88.2% | 0 |
| 12 | 4 | 100% | 0 |

Only the 12-thread configuration retained at least 95% of the reference rate on every position. For this exploratory comparison we explicitly chose eight threads. At eight threads, turn opening retained 88.2% of the reference update rate, turn facing a bet retained 98.0%, and both river cases exceeded 100%. The decision favours higher match throughput. The engineering assessment measured no poker outcomes.

The estimated search time per 4,000-hand arm is 15.0 hours, extrapolated from eight-thread timing records and historical FO2 decision frequencies. Allow roughly 20–30 hours for the shared preparation and 15 hours for the concurrent evaluations. The 35–45 hour total excludes the review pause, resource queues, provisioning and transfers. The preparation estimate is provisional. The new preflop policy may change decision frequencies. Use Batch in `us-central1` and the regional `europe-west1` bucket `gs://praxis-citron-391817-fhp-escher-results/hulhe`. The launcher verifies the project, service account and regional bucket location at submission.

## Shared preparation

1. Verify the frozen Wide P320 checkpoint, iteration 9,128, and its continuation manifest. Reuse the same weights throughout.
2. Generate 1,536 turn and 512 river examples using the original Combined agent. Fit the first range predictor to the committed all-hand distributions. Stratify by street and pot size before splitting positions for training, tuning and audit.
3. Prepare the offline preflop strategy with three rounds of continuation fitting and DCFR. Each round adds 128 all-hand teacher decisions from the first Range/DCFR agent. Use four paired boards per ordered starting-class pair on every flop path. Restore the check-down control variate with a separately sampled showdown matrix. Retain the previous accepted continuation correction if a refresh fails validation. Use fresh runouts to audit the final table. The reported best-response gap applies to the resulting restricted preflop game.
4. Train the second range predictor on 4,800 simulated hands against six styles. Keep all prefixes of one hand in the same 80/10/10 partition. The general model uses no Fell Omen 2 data.
5. Freeze the shared files before generating observations for the specialist. Generate 8,000 separate hands of Wide P320 against FO2 with seed 20270129. Fit the offsets on 3,200 hands, choose the adjustment strength on 800, then freeze it before auditing the remaining 4,000. The likelihood sums over one consistent hidden opponent holding per hand. Exclude opponent cards, unplayed action probabilities and rewards. A zero adjustment means the policies coincide and provides no separate specialist treatment. Both arms still complete their prespecified hands. If validation retains the unadjusted first-stage predictor or the original continuation policy, the report records that outcome.

### Fixed-limit adaptations

- Keep all eight preflop decisions, seven distinct flop paths, seven folds and the native four-bet cap. Exact action codes replace no-limit amount interpolation. The 169 starting classes expand to 1,326 committed rows before observing the chosen action.
- Use 12 big blinds as the large-pot threshold. At the first turn decision the highest possible pot is 16 bb. The prior 20 bb requirement would make some samples impossible. In 2,200 independent Wide P320 self-play hands, 67 of 1,374 turn openings reached 12 bb. This check used NumPy seeds `[41203099, i]` for zero-based hand indices and recorded no match scores.
- Use Wide P320 on the flop. Discounted turn updates use exponents (1.5, 0, 2) and all 48 public river cards. Every compatible private pair leaves 44 possible river cards. River decisions retain the original CFR+ solver and certificate. Both arms use the existing 60-second inclusive decision budget.

## Matched evaluation

Use 2,000 duplicate deals per arm, each played in both seats against FO2 with its existing free-fold-to-check rule. Match the Combined evaluation's confirmatory stream, seed 12133202 and group IDs 0 through 1,999. Preserve the same deck and per-seat uniform streams across arms. Carry no opponent learning across hands.

Report each arm's win rate and the paired specialist-minus-general difference in bb/100. When the corresponding Combined rows are available, also report each agent's paired difference from Combined Search. Average the two seats before calculating paired differences and 95% Student intervals across deals. The 4,000-hand comparison is exploratory. It can miss small effects.

## Google Batch

Run each step separately from the Limit repository in zsh or bash. The commands with `--execute` submit paid jobs. To inspect bundles offline, omit that flag. To submit a prepared bundle later, use `python3 tools/launch_wide_p320_range_v2_fo2.py --output PATH --submit-prepared` with its original output directory.

### Extend both agents to 12,000 hands

The two jobs reuse the frozen December 30 preparation, including the specialist's existing FO2 calibration. The launcher verifies both original results from `hulhe-p320-range-general-20261231-130606` and `hulhe-p320-range-specialist-20261231-130606` before submitting either job. Neither agent trains during evaluation.

Each job plays deal IDs 2,000 through 5,999 in both seats using seed 12133202. These 8,000 hands per agent match the first Combined Search extension and exclude every deal in the initial sample. The original jobs took 15.21 and 15.40 hours. Allow roughly 31 hours with both VMs running concurrently, plus queueing and provisioning. Together they request 96 vCPUs in `us-central1`. The launcher verifies regional storage in `europe-west1`.

```sh
PREP="hulhe-p320-range-prepare-20261230-125859"
STAMP="$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_wide_p320_range_v2_fo2.py \
  --stage evaluate --plus8k --prepare-run "$PREP" --evaluation-stamp "$STAMP" \
  --output "outputs/cloud-$PREP/plus8k-$STAMP" --execute
```

Keep `STAMP` for analysis. The two job names are in `outputs/cloud-$PREP/plus8k-$STAMP/pair.json`. A fresh timestamp changes the job names only. Repeating this command will replay the same sample.

After both jobs succeed, download the two compact files. Each includes its verified original scores and both seat scores for every new deal.

```sh
BASE="gs://praxis-citron-391817-fhp-escher-results/hulhe"
DEST="outputs/hulhe-p320-range-paired-plus8k-$STAMP"
mkdir -p "$DEST"
for ARM in general specialist
do
  gcloud storage cp "$BASE/hulhe-p320-range-$ARM-plus8k-$STAMP/$ARM-deals.json" "$DEST/$ARM-deals.json"
done
python3 tools/compare_range_v2_fo2.py \
  --general "$DEST/general-deals.json" --specialist "$DEST/specialist-deals.json" \
  --output "$DEST/comparison.json"
```

The top-level results cover the fresh 8,000 hands. The `pooled` section recomputes win rates, paired differences and intervals over all 6,000 independent deals. Treat the pooled results as descriptive because the decision to extend followed review of the first 4,000 hands. Search diagnostics cover the new sample.

For the optional matched comparisons with Combined Search, use the two archived score journals. No additional play is needed.

```sh
gcloud storage cp "$BASE/hulhe-p320-combined-fo2-20261230-132254/progress.json.gz" "$DEST/combined.json.gz"
gcloud storage cp "$BASE/hulhe-p320-combined-fo2-plus8k-20261231-122533/progress.json.gz" "$DEST/combined-plus8k.json.gz"
python3 tools/compare_range_v2_fo2.py \
  --general "$DEST/general-deals.json" --specialist "$DEST/specialist-deals.json" \
  --combined "$DEST/combined.json.gz" --combined-extension "$DEST/combined-plus8k.json.gz" \
  --output "$DEST/with-combined.json"
```

If a job stops after uploading a recovery index, resume only that agent. For example, to recover the specialist, use the original extension timestamp in `STAMP` and the same `PREP`. Use the replacement job name for its download.

```sh
ARM=specialist
OLD="hulhe-p320-range-$ARM-plus8k-$STAMP"
RUN="hulhe-p320-range-$ARM-plus8k-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_wide_p320_range_v2_fo2.py \
  --stage "$ARM" --plus8k --run-name "$RUN" --prepare-run "$PREP" \
  --resume-from "$OLD" --output "outputs/cloud-$RUN" --execute
```

### 1. Prepare both agents once

The default stage is `prepare`. This single 48-vCPU job stops after saving the frozen models, calibration audit and training diagnostics. Save the printed preparation job name for use in a new terminal.

```sh
PREP="hulhe-p320-range-prepare-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_wide_p320_range_v2_fo2.py --run-name "$PREP" --output "outputs/cloud-$PREP" --execute
```

### 2. Review the training and calibration

After the preparation job succeeds, use the same terminal or set `PREP` to its exact name. These commands read only the status and summary.

```sh
BASE="gs://praxis-citron-391817-fhp-escher-results/hulhe"
gcloud storage cat "$BASE/$PREP/cloud_status.json"
gcloud storage cat "$BASE/$PREP/summary.md"
```

Look for `COMPLETE`, `source_preserved: true` and zero scored hands. Review the held-out range errors, the restricted preflop game and the specialist's log likelihood gain on 4,000 separate audit hands. An inactive FO2 adjustment gives identical policies. A positive gain measures predictive accuracy and does not establish a win-rate improvement. No evaluation starts automatically. Keep the preparation directory in Cloud Storage for future matches.

### 3. Submit both evaluations concurrently

The following command reuses the frozen models from the completed preparation. A fresh UTC timestamp keeps the new job names, local bundles and results separate from the two cancelled standard-VM evaluations. Both agents replay the entire matched sample on the new hardware. No hands from the cancelled runs enter these results.

```sh
PREP="hulhe-p320-range-prepare-20261230-125859"
STAMP="$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_wide_p320_range_v2_fo2.py \
  --stage evaluate --prepare-run "$PREP" --evaluation-stamp "$STAMP" \
  --output "outputs/cloud-$PREP/evaluation-$STAMP" --execute
```

Save `STAMP` for the comparison. Both job names are recorded in `outputs/cloud-$PREP/evaluation-$STAMP/pair.json`. Generating another timestamp starts a new pair, so check Batch before any retry. For a new preparation, substitute its name for `PREP`. Omitting `--evaluation-stamp` reuses the preparation timestamp and would collide with the cancelled jobs for the preparation above.

The launcher checks the completion record and manifest checksum, validates both jobs against a single copy of the references and stages them before requesting compute. Each worker verifies its frozen models against the same manifest. Running both jobs uses 96 vCPUs in `us-central1`. Batch may schedule them at different times.

### 4. Compare the paired results

After both succeed, use the evaluation timestamp from step 3. The following retrieves only the two small paired results files and creates a local comparison.

```sh
BASE="gs://praxis-citron-391817-fhp-escher-results/hulhe"
DEST="outputs/hulhe-p320-range-paired-$STAMP"
mkdir -p "$DEST"
for ARM in general specialist
do
  gcloud storage cp "$BASE/hulhe-p320-range-$ARM-$STAMP/$ARM-deals.json" "$DEST/$ARM-deals.json"
done
python3 tools/compare_range_v2_fo2.py --general "$DEST/general-deals.json" --specialist "$DEST/specialist-deals.json" --output "$DEST/comparison.json"
```

The comparison requires identical preparation and model digests, deal IDs, opponent, seed and thread budget. When an existing Combined evaluation covers all 2,000 matching IDs, the optional `--combined` argument accepts its local `progress.json.gz`. A comparison against the original 12-thread Combined control also changes the computational budget.

### Monitoring and recovery

The launch manifest lists analytical files under `analysis_files`. The status and report files record the VM type, requested memory in MiB and peak memory in bytes (`cgroup_peak_bytes`) when available. Monitor these jobs with the following command.

```sh
gcloud batch jobs list --project=praxis-citron-391817 --location=us-central1 --filter='name~hulhe-p320-range' --format='table(name,status.state)'
```

The application imposes no overall elapsed-time cutoff. Individual searches retain the 60-second decision budget and the original fault watchdog in scored play. The job uploads completed work in incremental recovery archives, typically every ten minutes while results are arriving and at stage boundaries. Keep those archives until the study is complete.

If submission is interrupted, check Batch first. Submit only a missing arm with `--stage general` or `--stage specialist`, a fresh run name and the original `--prepare-run`. To resume a failed job with a recovery journal, also pass `--resume-from` using that job's name. For example, to recover the specialist job after it has started scoring, use the following commands.

```sh
OLD="hulhe-p320-range-specialist-$STAMP"
RUN="hulhe-p320-range-specialist-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_wide_p320_range_v2_fo2.py --stage specialist --run-name "$RUN" --prepare-run "$PREP" --resume-from "$OLD" --output "outputs/cloud-$RUN" --execute
```

Use the replacement job's name for that arm in the comparison download. To recover preparation itself, use `--stage prepare` with a fresh preparation name and `--resume-from` pointing to the failed preparation. Omit `--prepare-run` and use the recovered preparation name for both evaluations. The launcher checks the original solver, input hashes, stage, worker settings and preparation manifest. Work after the last recovery upload may repeat.

The legacy `--stage both` option trains and scores sequentially on a single VM. It starts its own preparation and skips the review pause. Avoid combining it with this workflow.

## Local verification

Run these commands from the Limit repository after downloading the assessment's `cloud_status.json` and `report.json` into the usual results directory.

```sh
python3 tools/prepare_range_v2_fo2.py
python3 -m pytest -q tests/test_range_v2_limit.py tests/test_range_v2_batch.py
```

The first command checks the assessment digest, replays the layout selection against the pinned implementation and prints the proposed design. An optional `--smoke-inputs` argument takes a directory containing the original `P320.pkl` and `continuation.json`. The check uses two local threads, synthetic preflop prices and untrained auxiliary predictors. No files from that check should be used to score either arm.
