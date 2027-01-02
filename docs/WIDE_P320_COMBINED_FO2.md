# Wide P320 Combined Search against Fell Omen 2

The first two samples completed 12,000 hands. Use the
[extension to 20,000 hands](#4-extension-to-20000-hands) for the next sample.
The original Combined agent uses the frozen Wide P320 strategy on preflop
and flop. It runs independently of Range/DCFR training.

## 1. Engineering assessment

The following reproduces the assessment for reference only. Omit `--execute`
to build and inspect a local bundle without contacting Google Cloud.

```bash
ASSESS="hulhe-p320-combined-threads-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_wide_p320_combined_fo2.py \
  --stage assessment --run-name "$ASSESS" \
  --output "outputs/cloud-$ASSESS" --execute
```

All stages use Google Batch in `praxis-citron-391817`, region `us-central1`,
on one 48-vCPU C4 instance with a 100 GB boot disk. Submission verifies
that the destination bucket belongs to the project and is regional in
`europe-west1`. A new run prefix is required. The job uses a single task
with no automatic retry. The assessment has a three-hour emergency limit.

| Threads per decision | Simultaneous decisions | Timed decisions across both passes |
|---:|---:|---:|
| 4 | 12 | 96 |
| 6 | 8 | 64 |
| 8 | 6 | 48 |
| 12 | 4 | 32 |

A barrier starts the same position on all workers using disjoint CPU sets
that keep SMT siblings together. Torch and BLAS use one thread. Each worker
evaluates an opening turn, a turn facing a bet, an opening river and a river
facing a raise. Each decision starts with fresh beliefs reconstructed from
the public history and P320. The second pass reverses the order of both
layouts and positions. The four layouts run in sequence. With 60 seconds per
decision, 4 layouts × 2 passes × 4 simultaneous decision waves take about
32 minutes. **Allow approximately 40–55 minutes after VM allocation** for the
assessment including installation, compilation, numerical checks, worker
startup and uploads. Queue time and unusually slow dependency downloads are
additional. This is a planning estimate.

For each layout and position, take the median completed updates per second
of total decision time across workers, then the median across passes. Select
the smallest thread team retaining at least **95% of the 12-thread rate
on each of the four positions** with all decisions admitted. A turn update
counts once after evaluating both seats on all 48 public rivers. The rate
includes range construction and finalisation. A slower configuration loses
eligibility without interrupting the experiment. If smaller teams fall short,
retain 12 threads. If the reference fails admission, report
`REVIEW_REQUIRED` and refuse match submission. The selection measures these
positions on this machine type. It does not establish an optimum for all
game states or predict playing strength.

Retrieve the small analytical files after completion. Set `RUN` to the actual
job name if opening a new terminal. For the match, retain its own `RUN` instead of assigning `ASSESS`.

```bash
RUN="$ASSESS"
URI="gs://praxis-citron-391817-fhp-escher-results/hulhe/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST"
for FILE in launch.json design.json preflight.json cloud_status.json report.json summary.md
do
  gcloud storage cp "$URI/$FILE" "$DEST/$FILE"
done
cat "$DEST/summary.md"
```

The report contains the 240 individual measurements, worker allocations,
timings, CPU usage, peak resident memory, complete update counts, fallback
counts and selection. The match time projection uses per-street median latency
and the first Limit Advanced FO2 sample's 15,315 turn and 12,472 river decisions.
It excludes early-street work, FO2 calls, queueing and setup. Changes in betting
paths or iteration ceilings can alter the actual duration.

## 2. Eight-thread FO2 match

Assessment `hulhe-p320-combined-threads-20261230-104520` selected 12 threads
under its 95% rule. The match uses **eight threads per hand** by explicit
override, with six concurrent matches. Each deal is played from both seats.
Each worker has eight dedicated logical CPUs. Each turn and river search uses
its worker's allocation. Early decisions use the frozen policy.

All 48 measured eight-thread decisions used search. Relative to the 12-thread
layout, median updates per second were 88.2% for turn opening, 98.0% when
facing a turn bet, 108.1% for river opening and 110.7% when facing a river
raise. With six concurrent matches the measured latencies project **15.0 hours
of search time** for 4,000 hands on the assessed machine. Setup, FO2 calls, early play and uploads add
time. The launcher and worker validate the original measurements and record
the 12-thread selection separately from the eight-thread allocation.

The assessment used the default `c4-standard-48` (180 GiB). For the lower-cost
match, `--machine c4-highcpu-48` keeps 48 vCPUs with 96 GiB. The largest
individual search worker used 1,205 MiB. Summing the six per-worker peaks
in the heavier pass gives 7.06 GiB. This excludes the coordinator, FO2 Java
processes and operating system. Throughput and memory over the full match
remain unmeasured on the smaller VM. When available, `cgroup_peak_bytes` in
the status and report records the Linux memory high-water mark.

From the Limit repository, run the following in zsh or bash. The example
selects the 96 GiB VM. Omit `--machine c4-highcpu-48` to keep the assessed
machine. Omit `--execute` to build an offline bundle.

```bash
RUN="hulhe-p320-combined-fo2-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_wide_p320_combined_fo2.py \
  --stage match --machine c4-highcpu-48 --run-name "$RUN" --output "outputs/cloud-$RUN" --execute
```

The job uses Google Batch in `us-central1` and verifies regional storage in
`europe-west1`. No new training or engineering run is required. The original
FO2 report is checked against its recorded digest to identify the opponent.
Its scores come from a different seed and are excluded from the paired test.

This first match plays **4,000 hands** across 2,000 ordered deals with both seats
and seed `12133202`. Each seat uses the same action streams, deck and solver
seeds as the planned Advanced Search replication. All 2,000 deal IDs (0–1,999)
match the two [Range/DCFR v2 evaluations](WIDE_P320_RANGE_V2_FO2.md). Their
comparison tool accepts this job's `progress.json.gz` via `--combined`.

### Matched controls and inference

The two predeclared primary outcomes are Combined Search against FO2 and its
paired difference from Advanced Search against FO2. Both use two-sided 97.5%
Student intervals across independent deal means with a 5% Bonferroni family
allowance. Joint success requires both lower bounds above zero. The difference
from unmodified P320 and the two control scores have descriptive 95% intervals.
One big blind equals 100 chips. Keep all fallback hands. The experiment requires
every predeclared deal, with no significance stopping or application-level match
cutoff. A policy that never applies search on either required street cannot
establish joint success.

If the [Advanced Search replication](WIDE_P320_ADVANCED_FO2.md) has already
completed, append `--control-run "$CONTROL"` to the initial match command with
its Batch job name. The worker validates the four-hand journal, recalculates
the full 10,000-deal control results and selects only the 2,000 matching deal
IDs for all comparisons, including the individual control win rates. Each
policy contributes 4,000 hands to the matched analysis. Precision is lower
than in a 20,000-hand experiment. Repeating the same job with a new timestamp
reuses the same deals and does not extend the sample.

Otherwise the match reports only Combined Search against FO2. It preserves
the same 97.5% interval and leaves joint success undetermined. After the
replication finishes, set `RUN` to the completed Combined job and `CONTROL`
to the completed replication. Run the following local analysis once.

```bash
python3 tools/compare_combined_fo2.py \
  --match-run "$RUN" --control-run "$CONTROL" \
  --output "outputs/$RUN-paired"
```

The analysis retrieves only reports, metadata and the two deal journals into
temporary storage. It verifies the candidate journal digest, both opponent
builds, policy, configuration, seed and complete deal IDs. It writes
`comparison.json` and `summary.md` without submitting a job or replaying hands.

### Recovery

The match periodically uploads an atomic compressed journal of complete
two-seat groups after the first results and then every 50 groups or roughly
five minutes when work has completed. An interruption can require replaying
work since the last upload. Use a fresh name and the same machine type. Include the original
`--control-run "$CONTROL"` only if it was present at launch. The solver,
thread allocation, reference files, seed and group IDs must match. Only
missing groups are scheduled.

```bash
PREVIOUS="$RUN"
RUN="hulhe-p320-combined-fo2-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_wide_p320_combined_fo2.py \
  --stage match --machine c4-highcpu-48 --run-name "$RUN" --resume-from "$PREVIOUS" \
  --output "outputs/cloud-$RUN" --execute
```

## 3. Extension to 12,000 hands

The `extension` stage completed as `hulhe-p320-combined-fo2-plus8k-20261231-122533`.
The command below previews that design for reference. Repeating it with a
new timestamp would reuse the same hands.

```bash
RUN="hulhe-p320-combined-fo2-plus8k-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_wide_p320_combined_fo2.py \
  --stage extension --run-name "$RUN" \
  --output "outputs/cloud-$RUN"
```

The launcher and VM verify the original completion record, report and compressed
deal journal. They check the policy, FO2 build, solver and allocation, then
recompute the original score and standard error from all 2,000 seat-swapped
deals. The original files stay under their existing prefix.

Seed `12133202` and the absolute deal ID determine the random streams. The first
match used IDs 0–1,999. This job plays IDs **2,000–5,999** in both seats. Each
decision uses the same 60-second budget with eight solver threads. Six workers
share one `c4-highcpu-48`. Allow about **30 hours of play** based on the first
match, plus provisioning and setup. The job runs to the fixed sample size.

The two primary tests use only the 4,000 new independent deal means, with
the same 97.5% intervals as the original experiment. The second test requires
the Advanced Search replication. Pass `--control-run "$CONTROL"` if available
or run the deferred comparison command above with the extension run name.
Controls are paired by absolute ID. No extra control hands are played here.

For analysis, download `cloud_status.json` and `report.json`. The top-level
results cover the new 8,000 hands. The `pooled` section recomputes estimates
and uncertainty from all 6,000 deal means across 12,000 hands. The pooled
intervals are descriptive because the first result informed the extension.

For recovery, set `PREVIOUS` to the interrupted extension's name, choose a
fresh `RUN` with the same prefix, and add `--resume-from "$PREVIOUS"` to the
extension command. Keep any control selection unchanged. The recovery journal
contains only completed new pairs. Changing the timestamp alone repeats the
same sample.

## 4. Extension to 20,000 hands

Run once from the repository root. Omit `--execute` for an offline preview.

```bash
RUN="hulhe-p320-combined-fo2-to20k-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_wide_p320_combined_fo2.py \
  --stage to20k --run-name "$RUN" \
  --output "outputs/cloud-$RUN" --execute
```

| Sample | Deal IDs, inclusive | Hands | Cumulative hands |
|---|---:|---:|---:|
| Initial match | 0–1,999 | 4,000 | 4,000 |
| First extension | 2,000–5,999 | 8,000 | 12,000 |
| New extension | 6,000–9,999 | 8,000 | 20,000 |

The launcher and worker check both archived completion records, reports
and compressed deal journals. They reproduce the separate scores and
standard errors and the pooled 12,000-hand result before starting play.
The frozen Wide P320 policy, FO2 build, seed `12133202`, solver and
60-second decision allowance remain unchanged. Only the final 4,000 deals
are played, once per seat. No model fitting or new control matches occur.

One `c4-highcpu-48` runs six concurrent matches with eight threads per
decision in `us-central1`. Results go to the verified regional bucket in
`europe-west1`. The previous 8,000 hands took 30.5 hours after startup.
Allow roughly 30–32 hours plus queueing and provisioning. Play continues
until all scheduled pairs finish, regardless of elapsed time or winnings.

Download `report.json` for the analysis. The top level reports the fresh
8,000 hands. The two primary outcomes retain 97.5% intervals across fresh
deal means. The paired difference requires the matching Advanced Search
replication. Supply `--control-run "$CONTROL"` at launch or use the deferred
comparison command in section 2 with the new run name. Without that
replication the FO2 score is still available. The `pooled` section uses all
10,000 deal means exactly once and is descriptive because the previous
results informed the extension.

To recover an interrupted job, use a fresh `to20k` run name and append
`--resume-from "$PREVIOUS"` with the interrupted `to20k` job name. Keep the
same control selection. The launcher automatically includes the two completed
samples as historical inputs. A new timestamp alone repeats this stage.

## Implementation and verification

The [origin manifest](../hulhe_escher/data/combined_search_origin.json)
records the original submitted archive of `hunl-p368-combined-search-20261218`.
The C++17 learning and certificate kernels are byte-identical to that archive.
They retain the native worker team, resident buffers, deterministic reductions,
atomic bank switches and cancellation behaviour. The Python port uses the
Wide P320 network at iteration 9,128, the Limit encoder and every legal native
action through the fixed-limit cap. Card and strategic branches are cached
within a hand. Betting interactions are recomputed for each public context.

P320 plays preflop and flop unchanged. Turn linear CFR evaluates a frozen
profile for both seats on all 48 rivers, with blocker masks and the 48/44
chance adjustment. River uses alternating CFR+ and the local NashConv check.
The cap is 1,048,576 updates, the minimum is 64, averaging begins after 16
updates, and the learned mixture weight is updates divided by updates plus 64.
The 60-second decision budget includes finalisation. A separate 75-second
watchdog catches a stalled decision. Only the played strategy supplies future
own-action likelihoods. Opponent likelihoods come from frozen P320. FO2's
private holdings and strategy are unavailable to search.

Preflight compares live regret tables, average strategies and river certificates
against NumPy, injects cancellations, checks the native chance calculation
against 44 explicit OpenSpiel showdowns and validates batched P320 inference
on 4,418 holdings. The focused offline tests require a C++17 compiler.

```bash
python3 -m pytest -q tests/test_combined_fo2.py tests/test_advanced_fo2*.py tests/test_batch_runtime.py
```
