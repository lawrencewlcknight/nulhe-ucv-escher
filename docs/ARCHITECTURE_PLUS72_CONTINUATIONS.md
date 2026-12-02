# Deep, Hybrid and Sequential: three further 72-hour continuations

Three independent Google Batch experiments resume the latest full recovery for
each architecture. They add 72 active learner hours without changing the learning
algorithm, architecture, replay capacities, fitting schedules or training seed.

| Variant | Source run | Full recovery | Continuation | Policy replay |
|---|---|---|---|---:|
| Deep | `hulhe-deep-p56-plus48-20261125-192126` | `state_002802` | **P104 → P176** | 12 million rows |
| Hybrid | `hulhe-hybrid-p32-plus48-20261126-053915` | `state_001913` | **P80 → P152** | 12 million rows |
| Sequential | `hulhe-sequential-p32-plus24-20261127-144740` | `state_001126` | **P56 → P128** | 4 million rows |

## Preserve learning already completed

Restore each original archived trainer together with all networks, optimizer
states, replay and actor random states. Preserve corrected `objective_mass`
average-policy group sampling. Sequential also retains its protected selective
training protocol and protection coefficient **0.3** for regret and policy fitting.
No sampler migration or policy refit intervention is introduced.

Policy files alone cannot resume training. The job verifies the pinned playable
policy, original trainer archive, recovery manifest and production contract, then
restores the full state before new training. Metadata is checked before large
replay transfers. These source pins are recorded in:

- `hulhe_escher/data/scaled_p104_continuation_sources.json`: Deep P104.
- `hulhe_escher/data/scaled_p80_continuation_sources.json`: Hybrid P80.
- `hulhe_escher/data/sequential_p56_continuation_source.json`: Sequential P56.

Creation checks confirmed the cloud latest-state pointers, recovery manifests,
successful full-restore receipts and trainer archive hashes for all three runs.
The original trainer fingerprints remain authoritative; the coordinator's
`source.tar.gz` is separate from the archived `training_source.tar.gz`.

## Six-hour checkpoints

| Added active hours | Deep | Hybrid | Sequential |
|---:|---|---|---|
| 0 | P104 | P80 | P56 |
| 6 | P110 | P86 | P62 |
| 12 | P116 | P92 | P68 |
| 18 | P122 | P98 | P74 |
| 24 | P128 | P104 | P80 |
| 30 | P134 | P110 | P86 |
| 36 | P140 | P116 | P92 |
| 42 | P146 | P122 | P98 |
| 48 | P152 | P128 | P104 |
| 54 | P158 | P134 | P110 |
| 60 | P164 | P140 | P116 |
| 66 | P170 | P146 | P122 |
| 72 | P176 | P152 | P128 |

Cumulative targets start from the actual saved active time: **374698.44536457333**
seconds for Deep, **288215.5907325749** for Hybrid and **202009.55700454034** for
Sequential. Stages finish their current iteration. Export, saving, restoration,
uploads and evaluation add wall time to the active-training budget.

Each stage exports a playable policy and full recovery, verifies a fresh-process
restore, and uploads recovery before publishing the policy marker. Retain all
thirteen playable policies and the latest full recovery in each new run. Earlier
full recoveries may be pruned after successful successor publication. The final
states are resumable; source experiments and their artifacts remain unchanged.

## Evaluation after each run

Each experiment retains its previous continuation's evaluation design:

- **Primary:** final policy versus its own starting policy, with a two-sided
  **95% confidence interval**. Deep P176/P104, Hybrid P152/P80, Sequential P128/P56.
- **Twelve adjacent comparisons:** each new policy versus its predecessor.
- **Fell Omen 2:** all thirteen policies on shared seat-swapped deals, retaining the
  established free-fold-to-check adaptation. Report absolute scores and twelve
  paired improvements relative to the starting policy.
- The 24 secondary tests use alpha **0.05/24**, giving **99.7917% intervals**.
  Confirmatory secondary claims are gated by primary improvement.
- Exclude each **10,000-group pilot**. Plan **100,000–1,000,000 confirmation
  pairs/groups**, targeting 80% estimated power for **2 bb/100**. Report actual
  precision and any binding time/sample cap; an inconclusive result is not equivalence.

Fresh evaluation seed offsets are **10,000,000** (Deep), **11,000,000** (Hybrid)
and **12,000,000** (Sequential). Head-to-head pilot seeds start at **10124301**,
**11100301** and **12076301**, respectively, advancing by ten per comparison.
FO2 pilot seeds are **10125501**, **11101501** and **12077501**. Confirmation
seeds are pilot seeds plus one. Do not pool these deals with earlier evaluations.

These are three continuation experiments, each using one existing training seed.
They do not directly compare architectures or measure exploitability. Confidence
intervals describe evaluation uncertainty rather than variation across training seeds.

## Google Batch resources

Each independent job uses **c4-standard-16**, **eight collection workers**, **eight
training threads**, then eight evaluation workers, and a **200 GB disk**. Per-job
guards allow **90 hours** for training/restoration/export and **18 hours** for
evaluation, with a **110-hour** task ceiling including setup and transfers.
These are limits, not runtime forecasts.

Running all three concurrently requests three VMs: **48 vCPUs and 600 GB of disks**.
There is no dependency between their schedules. Automatic whole-task retries are
disabled; storage transfers retain bounded retries. Incomplete evaluation results
are preserved and the task fails instead of claiming successful completion.
Batch releases each VM/disk on exit; published artifacts remain in Cloud Storage.

## Launch

Use the shared launcher with the architecture specified explicitly. Omit
`--execute` to prepare only. Each preparation needs a new run name/output directory.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
STAMP="$(date -u +%Y%m%d-%H%M%S)"

RUN="hulhe-deep-p104-plus72-${STAMP}"
python3 tools/launch_architecture_plus72_batch.py \
  --variant deep --run-name "$RUN" --output "outputs/${RUN}-launch" --execute

RUN="hulhe-hybrid-p80-plus72-${STAMP}"
python3 tools/launch_architecture_plus72_batch.py \
  --variant hybrid --run-name "$RUN" --output "outputs/${RUN}-launch" --execute

RUN="hulhe-sequential-p56-plus72-${STAMP}"
python3 tools/launch_architecture_plus72_batch.py \
  --variant sequential --run-name "$RUN" --output "outputs/${RUN}-launch" --execute
```

Once submitted, all three run independently of the terminal. An offline prepared
bundle can instead be submitted with `--variant VARIANT --output PATH --submit-prepared`.
The launcher rejects a prepared bundle for a different architecture, baseline or duration.

Headline status from any terminal:

```bash
gcloud batch jobs list \
  --project=clever-overview-399515 --location=europe-west1 \
  --filter='labels.experiment=(hulhe-deep-p104-plus72 hulhe-hybrid-p80-plus72 hulhe-sequential-p56-plus72)' \
  --format='table(name.basename(),status.state)'
```

## Download analytical results only

Repeat for each completed run name:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="REPLACE_WITH_ACTUAL_JOB_NAME"
mkdir -p "outputs/${RUN}-results"
gcloud storage rsync --recursive \
  --exclude='^(?!(?:(?:launch|continuation|provenance|sampler-verification|P[0-9]+|reload-P[0-9]+)\.json|evaluation/(?:.*/)?(?:report\.json|plan\.json|manifest\.json|design\.json|continuation_report\.md))$).*' \
  "gs://clever-overview-399515-fhp-escher-results/hulhe/${RUN}" \
  "outputs/${RUN}-results"
```

The allowlist excludes models, replay, logs, source archives and raw hand journals.
Start with `evaluation/continuation_report.md` and `evaluation/report.json`.

## Validation

Tests cover all three source identities, contract/sampler drift, manifest checks
before replay downloads, cloud routing through the archived trainers, source
protection, twelve-stage packaging, fresh evaluation seeds and multiplicity.
Real smoke runs use the original archived trainers with production network shapes
and reduced replay/fitting budgets, checking twelve actual restore/export stages
and thirteen-policy evaluation for each architecture. Offline smoke evaluations use
the check/call opponent; they do not measure poker strength against Fell Omen 2.
