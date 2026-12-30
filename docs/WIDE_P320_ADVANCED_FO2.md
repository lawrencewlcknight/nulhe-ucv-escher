# Wide P320 advanced search against Fell Omen 2

This Google Batch experiment tests the **same Wide P320 advanced search** used
in `hulhe-wide-p320-search-20261209-211626`, now against Fell Omen 2 (FO2).
Unmodified Wide P320 also plays FO2 on the same deals. That control separates
winning against FO2 from improving the underlying policy's FO2 performance.
There is no training, refitting, architecture change or replay download.

## Independent replication

The original match used seed `12133201`. The replication fixes the seed at
`12133202` for 10,000 fresh deals. Both policies play FO2 from both seats on
each deal, adding **20,000 hands with search and 20,000 baseline hands**.
Changing the job timestamp alone repeats the same sample. Submit this
replication once. A retry of the same seed cannot count as additional evidence.

Use the replication alone to test the two predeclared endpoints below. The
decision to replicate followed the original result, so the combined estimates
are descriptive. The combined report includes only the two complete matches,
giving **20,000 independent deals and 40,000 hands per policy**. It calculates
the paired interval from the difference between policies on each deal.
It excludes preliminary tests and any partial run.

## Frozen algorithm and inputs

The source policy is `P320.pkl` from
`hulhe-wide-p248-plus72-20261205-194115`, iteration 9,128. The replication
uses the copies archived by `hulhe-wide-p320-advanced-fo2-retry-20261213-132341`.
That job retained the storage prefix `hulhe-wide-p320-advanced-fo2-20261213-030149`.
The launcher stages the policy, training manifest and original evaluation's
`design.json`, `report.json` and `confirmatory.jsonl` from this prefix.
The VM verifies all five checksums and reconciles the original score and
standard error for each endpoint with the four-hand records before play.
It checks the policy and manifest again after evaluation.

| Input | SHA-256 |
|---|---|
| P320.pkl | `6b655efa4fb5ca0c86a22c034074c93bef89cd407a240fe0e6a38f0176cad207` |
| continuation.json | `beb6ce5185fe00df1232a4684305c54375e5af5535b266e62f4a75f1a3668df1` |

Search, belief updates, game adapter, encoder, checkpoint loader and FO2 adapter
are pinned to the byte-identical files from the earlier submitted search
experiment. Preflop/flop use the blueprint; turn/river use its existing advanced
search, including the 60-second cooperative decision budget and acceptance and
fallback rules. See [the original search design](WIDE_P320_ADVANCED_SEARCH.md).

**FO2's action probabilities are used only to play FO2.** Search retains its
original P320-based opponent likelihood model. It receives its own cards and
public information, never FO2's private hand or unrevealed board cards. This is
a transfer test of the existing search, not a new FO2-specific range model.
FO2 uses the established free-fold-to-check adaptation, recorded separately for
each arm. The FO2 build is verified before and after evaluation.

## Statistical design

Each independent deal group contains **four hands**: search versus FO2 with
seats swapped, and baseline versus FO2 with seats swapped. The arms share the
ordered deal and seat-specific action uniforms within each hero-seat pairing.
Search randomness and deal randomness have separate streams. Each arm's two
returns are averaged within the group; uncertainty is calculated across groups,
not by treating the four hands as independent.

| Item | Specification |
|---|---|
| Primary endpoint 1 | Search policy's absolute FO2 score, bb/100 |
| Primary endpoint 2 | Paired search-minus-baseline FO2 score, bb/100 |
| Sample | Fixed 10,000 groups: 40,000 hands total, 20,000 per policy |
| Pilot | None; the job starts the fixed evaluation directly |
| Formal intervals | Two-sided 97.5% Student intervals for both primary endpoints |
| Multiple testing | Bonferroni family error at most 5% for the two endpoints |
| Secondary result | Baseline's absolute FO2 score, descriptive 95% interval |
| Units | Big blinds per 100 hands; one bb is 100 chips |

The 10,000-group target is fixed before play. There is no pilot, sample-size
selection or power gate. Joint success requires both primary lower confidence
bounds to exceed zero. The run stops when all 10,000 groups finish or the
12-hour evaluation limit is reached; it never stops on statistical significance.

This shorter run does not retain the earlier design's 90% planning-power target
for effects of 2 bb/100. As a rough precision guide, the historical unmodified
P320-versus-FO2 group variance of 2.59446 bb² would give a **97.5% absolute-score
interval approximately ±3.6 bb/100** at 10,000 groups. Search can change that
variance, and the paired uplift has its own variance. The actual intervals must
come from the new results; small differences may remain inconclusive.

All 10,000 groups must finish for confirmatory inference. An interrupted,
corrupt or incomplete evaluation is descriptive only; it cannot claim
significance from the faster-finishing hands. A run in which search never
applies cannot establish the benefit of search.
Report files include coverage, fallbacks, solver diagnostics, adaptation counts
and preservation checks. The conclusions concern this fixed checkpoint and
opponent, not training-seed variation or full-game exploitability.

## Compute and expected duration

- Project `praxis-citron-391817`, region `us-central1`.
- One `c4-standard-32`, 32 evaluation workers, one Torch thread each, 100 GB disk.
- 12-hour evaluation ceiling; 14-hour emergency Batch task ceiling; no automatic retry.
- FO2 setup has a separate 30-minute guard. Batch releases its VM and disk.

Allow **roughly ten hours of evaluation** plus scheduling and setup. The
original matched evaluation took 9 hours 53 minutes on the same VM type.
Throughput varies with the betting paths and search effort on the new deals.

The job ends as soon as the fixed sample completes. The 12-hour limit bounds
evaluation time; the 14-hour emergency task limit also accommodates setup and
publication. Neither limit guarantees a completed sample or significance.

## Prepare or launch the replication

Run from any terminal after the reviewed code is available locally:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-wide-p320-advanced-fo2-rep-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_wide_p320_advanced_fo2.py \
  --replication \
  --run-name "$RUN" \
  --output "outputs/cloud-$RUN" \
  --execute
```

Omit `--execute` for offline preparation only. Inspect `launch.json`, `job.json`
and `batch.sh` in that output directory. A previously prepared, unchanged bundle
can subsequently be submitted with:

```bash
python3 tools/launch_wide_p320_advanced_fo2.py \
  --output "outputs/cloud-$RUN" --submit-prepared
```

Use a fresh run name. Create-only uploads prevent overwriting an experiment.
The submitting login needs read and write access to the current project bucket.
The launcher checks that it is a regional bucket in `europe-west1`, verifies
ownership, services and service account, and runs Batch in `us-central1`.
The Batch service account reads the staged inputs. The launcher snapshots local
source, including uncommitted changes, so commit/push the reviewed code before
the production run for a reproducible repository reference.

The job runs independently in **Google Batch**, not as a Cloud Run service or a
terminal-bound process. Reports upload periodically to
`gs://praxis-citron-391817-fhp-escher-results/hulhe/$RUN/`.

```bash
gcloud batch jobs list --project=praxis-citron-391817 \
  --location=us-central1 --filter='name:hulhe-wide-p320-advanced-fo2' \
  --format='table(name.basename(),status.state)'
```

## Download analytical results only

After successful completion, replace the job name below. This explicit list
downloads no models, logs, source archives or individual-hand journals.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="REPLACE_WITH_JOB_NAME"
URI="gs://praxis-citron-391817-fhp-escher-results/hulhe/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST/evaluation"
for FILE in launch.json cloud_status.json specification.json search_config.json \
  provenance.json fo2_setup.resources.json evaluation.resources.json \
  evaluation/design.json evaluation/plan.json \
  evaluation/confirmatory.json evaluation/report.json evaluation/comparison_report.md \
  evaluation/combined.json evaluation/combined_report.md; do
  gcloud storage cp "$URI/$FILE" "$DEST/$FILE"
done
```

`evaluation/report.json` gives the standalone replication test.
`evaluation/combined_report.md` displays the two matches and pooled results
side by side. `evaluation/combined.json` retains the exact estimates, sample
sizes and both journal checksums.

For an interrupted or failed run, later-stage files may be absent. Start with
`cloud_status.json`, `evaluation/report.json` and `evaluation/plan.json` if
present; they record the fixed target and how many groups finished.
Full group observations remain in the cloud for independent statistical
reanalysis if needed. `COMPLETE` is published only after final uploads succeed.

## Local validation

```bash
python3 -m pytest -q tests/test_advanced_fo2_evaluate.py \
  tests/test_advanced_fo2_replication.py \
  tests/test_advanced_fo2_process.py tests/test_advanced_fo2_cloud.py \
  tests/test_advanced_search_evaluate.py tests/test_advanced_search.py \
  tests/test_search_game.py tests/test_fell_omen2.py
```

Tests cover pairing, payoff direction, hidden-card isolation, random streams,
the fixed sample count, incomplete/failure handling, immutable
inputs, independent Batch packaging and the result upload allowlist. Tests
using local FO2 assets do not download or train a policy.
