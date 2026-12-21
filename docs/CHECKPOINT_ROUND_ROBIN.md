# Wide P200–P320 frozen-policy round robin

This evaluation compares the eight requested Wide checkpoints: **P200, P212,
P224, P248, P272, P296, P308 and P320**. All 28 distinct pairs play frozen
average policies. There is no training, forward search, pilot, FO2 play or
historical sample pooling. These results compare saved policies from one
training trajectory; they do not estimate variability across training seeds.

| Setting | Frozen value |
|---|---|
| Experiment | `hulhe_p200_p320_round_robin_v1` |
| Job name | `hulhe-p200-p320-round-robin-YYYYMMDD-HHMMSS` by default, UTC |
| Compute | Project `praxis-citron-391817`, region `us-central1` |
| Worker | One STANDARD `c4-standard-16`, 100 GB disk, no automatic retries |
| Evaluation | 16 processes; one Torch/inter-op/BLAS thread each |
| Storage | `gs://praxis-citron-391817-fhp-escher-results/hulhe/<job-name>` |
| Required bucket location | Regional `EUROPE-WEST1`, checked before submission |
| Sample | 1,000,000 independent shared-deal groups |
| Per matchup | 1,000,000 duplicate pairs / 2,000,000 hands |
| Total target | 56,000,000 hands |
| Main seed | `2027010201` |
| Setup | Up to 1 hour including downloads and all worker initialization |
| Worker initialization | At most 30 minutes and the remaining setup budget |
| Scoring | At most 14 hours, beginning once every worker is ready |
| Finalization | 1-hour reserve for shutdown, reports and publication |
| Batch task cap | 17 hours; no automatic extension |

Queue and provisioning time are additional. The cap is a bound, not a measured
runtime forecast: this preparation does not establish production throughput.
The saved Wide payloads use the archived v5 feature encoder; source validation
checks their exact common encoder, architecture and canonical fixed-limit game.

Each group uses one ordered nine-card deal across all 28 matchups. Cards stay
in their seats while policies swap seats within every matchup. Deal randomness
is separate from action streams, whose identities include the group, matchup,
leg and policy. Matchup and leg execution order rotate deterministically. Policy
inputs contain only the acting player's information.

Only groups completing **all 56 hands** enter any primary estimate. Completed
hands from partial groups remain in the audit journal, with a separate unscored
count; unreturned worker batches are reported explicitly. Every direct matchup
therefore has the same scored sample. The target and allocation never change
with interim scores. A wall-limited, interrupted or smoke run is descriptive.

## Provenance and analysis

`hulhe_escher/data/checkpoint_round_robin_sources.json` pins the playable policy,
publication marker and completed continuation manifest for every checkpoint by
GCS generation, byte count and SHA256. Submission reads original pinned bytes
and stages them into the new run prefix. All staged byte identities and all
production metadata are checked before any policy deserialization, including
the original corrected `objective_mass` fit provenance. Runtime checks exact
iteration, active training time, encoder, game and architecture, then rechecks
the inputs after play. Recovery states, replay buffers and optimizers are not
inputs to this evaluation.

The direct observation is the mean return from its two seat-swapped hands,
expressed in big blinds (100 chips). Reports use **bb/100 hands**; positive direct
scores favor the first, earlier checkpoint. The win-rate matrix is antisymmetric.

All 28 direct comparisons have ordinary 95% intervals and Bonferroni-adjusted
intervals with a 95% family target (99.82143% individual coverage). Equal-opponent
league scores retain the full shared-deal covariance. Ordinary league intervals
are descriptive; simultaneous rank bounds propagate the existing adjusted
direct intervals without introducing another hypothesis family. The observed
leader is distinguished from unresolved competitors, including explicit
comparisons against P320.

Student-t intervals are approximate for non-normal poker payoffs. Zero observed
variance does not establish zero uncertainty. Matchup cycles are possible, and
league performance does not directly establish strength against FO2 or with
forward search.

## Prepare, submit and retrieve

The original `hulhe-p200-p320-round-robin-20261220-183015` failed during
package installation after about eight seconds, before loading the policies or
playing any hands. Its private `umask 077` left Google's public APT keyring
unreadable to APT's `_apt` user. Cloud Logging reported
`NO_PUBKEY C0BA5CE6DC6315A3` and exit code 100. Runtime revision 2 explicitly
sets the public keyring and repository list to mode `0644`, retaining private
experiment-file permissions and repository-signature verification. This is the
same bootstrap correction already used by HUNL.

Prepare a new timestamped bundle for the retry. Revision-1 bundles are rejected
before cloud access, and the failed run's job name and storage prefix remain
historical records. No hands were completed, so the retry starts at deal group
zero with the same policies, seeds, sample size and VM configuration.

Preparation uses only the standard library, freezes a reviewable source archive,
job specification, design and source pins, and makes no cloud changes:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-p200-p320-round-robin-$(date -u +%Y%m%d-%H%M%S)"
PREP="outputs/cloud-$RUN"
python3 -S tools/launch_checkpoint_round_robin.py --run-name "$RUN" --output "$PREP"
```

Read `launch.json` for the generated timestamped job name. Explicit submission
validates the unchanged bundle, rejects an existing job or occupied destination,
verifies regional Storage location and original source identities, and uses
create-only staging writes:

```bash
python3 -S tools/launch_checkpoint_round_robin.py --submit-prepared "$PREP"
```

After final publication, substitute that job name below and use a new local
output directory:

```bash
python3 -S tools/download_checkpoint_round_robin_analysis.py \
  --run-name hulhe-p200-p320-round-robin-YYYYMMDD-HHMMSS \
  --output outputs/round-robin-results
```

The downloader requests only the completion receipt and its explicitly allowed
analytical files: provenance, plan, final report, comparison narrative, win-rate
matrix, league table and cloud status. Each file must match the receipt's size
and checksum. It excludes models, archives, logs and the large
`paired_scores.jsonl`, which remains in Storage for audit. A completion receipt
is published only after the final journal and reports succeed. Its status must
still be checked: final publication can describe an incomplete evaluation.

Focused checks cover provenance tampering, shared-deal/RNG invariants,
incomplete-group exclusion, covariance and ranking, spawned workers, deadline
shutdown, immutable preparation, regional bucket enforcement and publication
ordering. The disjoint-seed smoke checks software, not playing strength.
