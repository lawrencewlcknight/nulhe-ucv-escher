# Wide P320 with advanced search

This Google Batch experiment compares the **frozen Wide P320 policy with
advanced search** against **the identical Wide P320 policy without search**.
It performs no training, policy refitting, or replay download.

The source is `hulhe-wide-p248-plus72-20261205-194115`, iteration 9,128.
Both the continuation manifest and `P320.pkl` have pinned SHA-256 identities
in `hulhe_escher/advanced_search_protocol.py`; the worker verifies the policy
before loading it and again after evaluation.

## Algorithm provenance and minimal adaptation

The implementation comes from the **submitted source archive** of
`hunl-p368-advanced-search-20261206`, not a later experimental search variant.
Upstream file and archive hashes are recorded in
`hulhe_escher/data/advanced_search_origin.json`.

The active algorithm is retained:

- Preflop and flop play the frozen neural policy.
- Turn search uses signed linear CFR with public river-card sampling, full
  private-hand ranges, exact blockers and the original 48/44 chance correction.
- River search uses alternating CFR+, delayed linear averaging, and exact
  terminal payoffs. Its exact local NashConv acceptance check is retained.
- The original 60-second cooperative decision budget, 4,096-sweep maximum,
  maturity and board-coverage gates, prior mixing, range floor, and fallback
  rules remain unchanged. Native feature/inference calls and finalization can
  slightly overrun this cooperative budget, as in the submitted HUNL version.
- Own-action beliefs use immutable all-hand strategies actually committed to
  play; opponent-action likelihoods use the frozen blueprint with its original
  floor. Search receives only the acting player's cards and public history.

The necessary poker changes are confined to an evaluation adapter, the existing
Limit encoder/ranker, and the legal action tree. The no-limit restricted menu
and two-raise search cutoff become **fold, check/call, bet/raise with the full
native fixed-limit cap**. There is no additional pruning: three voluntary raises
preflop and four bets on subsequent streets, with bets of 100/200 chips and
blinds of 50/100. One reported bb is **100 chips**, not the 200-chip big bet.
The disabled early-search implementation is omitted and cannot be enabled in
this experiment. Production training and checkpoint loading are unchanged.

This is the original public-belief search, **not a safe full-game resolving
guarantee**. The river certificate assesses a local continuation profile; it
does not certify the mixed root action or later re-solves as globally safe.
Playing strength must be established by the fresh head-to-head comparison.

## Evaluation and compute

| Item | Design |
|---|---|
| Primary outcome | Search minus unmodified Wide P320, bb/100 |
| Independent observation | Mean search-player payoff across two hands on one deal, seats swapped |
| Variance reduction | Same ordered cards by seat and the same seat-specific action uniforms in both legs; independent search randomness |
| Excluded pilot | 256 duplicate pairs / 512 hands |
| Confirmation | 10,000–250,000 fresh duplicate pairs / 20,000–500,000 hands |
| Planning target | 80% estimated power for 2 bb/100, two-sided alpha 0.05 |
| Primary interval | One 95% Student interval, clustered by duplicate pair |
| Sampling rule | Pilot variance and measured throughput select n; freeze and save n before confirmation |
| Compute | One `c4-standard-16`, 16 evaluation processes, one Torch thread each, 100 GB disk |
| Limits | At most 72 hours evaluation; 76 hours for the Batch task including setup/publication; zero automatic retries |

The independent pilot is excluded from the final win rate. There is no stopping
when a result becomes significant and no selection between search variants.
The same deck/seat coupling was used by the original advanced-search experiment;
identical stochastic policies cancel exactly under this coupling.

The pilot uses 80% of the projected remaining budget for confirmation, leaving
headroom for runtime variability. It reports the number required for the power
target, selected sample size, detectable effect, and power estimate. **Neither
power nor statistical significance is guaranteed.** If the time or pair cap
binds, the completed test is explicitly labelled power-limited. If even the
minimum will not fit, or search is never applied in the pilot, confirmation is
not started. If the frozen confirmation count is not completed, its interval
is descriptive only: finishing shorter hands first could bias a timed sample.

Search/fallback counts by street, solver iteration counts, certificate failures,
range-inference work and elapsed time accompany the result. This distinguishes
an ineffective search from a test in which most decisions reverted to the
blueprint. No Fell Omen 2 comparison is included in this head-to-head experiment.

Local checks on the pinned P320 policy demonstrated an applied turn solve with
1,266 sweeps and all 48 board cards in about 60 seconds, and an applied river
solve with 4,096 sweeps in about 14 seconds. These are two check-through positions
on a laptop, not an estimate of full-game cloud throughput or playing strength.
Plan for an evaluation that can take one to three days; the cloud pilot will
provide the relevant throughput and power estimates.

## Prepare or submit

Run from any terminal:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-wide-p320-search-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_wide_p320_advanced_search.py \
  --run-name "$RUN" \
  --output "outputs/cloud-$RUN" \
  --execute
```

Omit `--execute` to prepare and inspect the source bundle, `launch.json`,
`job.json`, and `batch.sh` without creating cloud resources. Use a new run name
for submission; source/plan/job uploads use generation-zero preconditions and
will not overwrite an existing experiment. The snapshot includes local source
changes, so commit/push the reviewed implementation before the production run.

This creates an independent Google **Batch job**, not a terminal-bound process
or Cloud Run service. Its worker downloads only the small playable policy and
manifest. The VM is managed by Batch; reports are periodically uploaded to
`gs://clever-overview-399515-fhp-escher-results/hulhe/$RUN/`.

```bash
gcloud batch jobs list --project=clever-overview-399515 \
  --location=europe-west1 --filter='name:hulhe-wide-p320-search' \
  --format='table(name.basename(),status.state)'
```

## Download analytical results only

Replace the run name with the submitted job name. These are explicit analytical
files; no policies, model files, source archives, or logs are downloaded.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="REPLACE_WITH_JOB_NAME"
URI="gs://clever-overview-399515-fhp-escher-results/hulhe/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST/evaluation"
for FILE in cloud_status.json specification.json search_config.json provenance.json; do
  gcloud storage cp "$URI/$FILE" "$DEST/$FILE"
done
for FILE in design.json pilot.json plan.json confirmatory.json report.json; do
  gcloud storage cp "$URI/evaluation/$FILE" "$DEST/evaluation/$FILE"
done
```

For an unsuccessful run, `plan.json` or `confirmatory.json` may not exist;
`cloud_status.json` and `report.json` identify how far evaluation progressed.
The optional `pilot.jsonl` and `confirmatory.jsonl` contain analytical pair-level
observations if a later independent statistical reanalysis is needed.

## Local validation

```bash
python3 -m pytest -q tests/test_search_game.py tests/test_advanced_range_search.py \
  tests/test_advanced_search.py tests/test_advanced_search_evaluate.py \
  tests/test_advanced_search_cloud.py
```

Tests cover exact encoder and native-rule parity, all-hand blocker/payoff
reductions, the 48/44 chance correction, atomic interrupted updates, signed turn
regrets, hidden-card isolation, committed own-action beliefs, full native river
action trees, certificates checked against the independent Limit river solver,
duplicate-deal RNG isolation, pilot exclusion, incomplete-sample handling,
source checksum enforcement, and self-contained Batch packaging.
