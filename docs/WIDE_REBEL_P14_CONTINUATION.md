# Resume Wide ReBeL32 from verified P14

This experiment resumes `hulhe-wide-rebel32-20261210-083314` from its verified
**P14 full joint checkpoint** and completes the original **P32** target. It adds
approximately **17 hours 57 minutes of active training**, preserving the cycle
overshoot already included in P14. New checkpoints are **P20, P26 and P32**.

It preserves the Wide Precision UCV configuration, corrected objective-mass
average-policy grouping, public search during training, and full compatible-hand
supervision. Both systems' models, optimizer states, replay, actor/collector RNGs,
iteration counts and active clock are restored. This is not fresh training or
fine-tuning from a playable export. Deployment evaluations remain **without online
search**, as in the original experiment.

## Recovery and the original failure

P14 is iteration 184 at 50,604.952344 active seconds, including 29,871.336786
seconds of UCV training. Its original complete-state verification succeeded.
The pinned recovery contains 35 replay-array shards, metadata and its completion
manifest. Including earlier playable policies and provenance, the submission
stages 51 explicitly named objects totaling **30.38 GB (28.29 GiB)**.

P20 training later finished, but fresh-process recovery verification exited with
code 1 after 52.6 seconds. Its detailed child traceback was not uploaded, so the
exact failed assertion remains unknown. There is no evidence here establishing
an out-of-memory failure or a proven numerical root cause.

The old `latest.json` references that unpublished P20 state. This continuation
never uses it: it reconstructs the starting pointer from the pinned P14 record
and manifest. A separate immutable input directory is retained for source checks.

Before any training, the job:

1. Checks every input's pinned size and SHA256, including all recovery shards.
2. Audits the original source archive against its pinned hash and fingerprint.
   Original learning-source files must match; only the reviewed operational
   upload and recovery changes are allowed. The original core training functions
   are also checked for unchanged syntax trees.
3. Requires the original runtime, configuration, game, eight-worker layout and
   eight-thread contract. The only permitted contract migration is the documented
   source identity change for this particular P14 import.
4. Restores the complete P14 state in a fresh process and checks exact exported
   weights and policy predictions, then checks measured memory headroom.

Verification remains exact. It now reports the failing phase/parameter,
prediction discrepancy and traceback when verification fails. Child logs and
failure reports are saved in cloud storage and the failing log tail is forwarded
to Cloud Logging. This improves diagnosis without treating an invalid checkpoint
as valid. A recurrence of the original failure will stop the run visibly.

After each successful stage, a fresh process verifies the new full state. Payloads
are uploaded before completion manifests and pointers. Only after successful
publication are older **working** recovery copies removed. Original source
objects, immutable staged inputs and all new cloud checkpoints are retained.
P32 includes a full resumable joint state and the exact current source archive.

## Evaluation

The original twelve comparisons are retained, using the original P4/P8/P14
playable exports alongside new P20/P26/P32 exports:

- Primary: learned ReBeL P32 versus its same-run UCV-only P32 policy.
- Five adjacent learned-policy comparisons, including P20 versus P14.
- Each of P4, P8, P14, P20, P26 and P32 versus Fell Omen 2.

Each comparison excludes a separate 1,000-duplicate-deal pilot, then fixes a
10,000–1,000,000-group confirmation sample targeting estimated 80% power for
2 bb/100. One group contains two seat-swapped hands. The primary interval uses
alpha 0.05; the eleven secondary intervals use 0.05/11. The sample is not reduced
to fit time, and there is no significance-based stopping. A runtime-limited
comparison can therefore remain inconclusive. Completed training is retained
even if evaluation cannot finish its planned sample.

## Google Batch configuration

| Setting | Value |
|---|---|
| Project | `praxis-citron-391817` |
| Compute region | `us-central1` (Iowa) |
| Machine | On-demand `c4-standard-16`, no GPU |
| Collection / search workers | Eight each, in their existing sequential phases |
| Torch fitting threads | Eight |
| Disk | 200 GB Hyperdisk Balanced |
| Remaining-training wall guard | 24 hours, including stage export/verification/upload |
| Evaluation allowance | 20 hours |
| Batch task ceiling | 48 hours, no automatic retries |

Remaining active training is about 18 hours; allow roughly 20–24 wall hours for
training, export and checkpoint handling, plus evaluation. The 48-hour ceiling
is a guard, not an expected duration or guarantee of significant results.

The existing new-project results bucket is in Europe. Iowa compute will read
about 30 GB from it and upload large full checkpoints back to it. Inter-region
transfer charges therefore apply; `--bucket` can select an existing new-project
Iowa bucket if one is available. The launcher checks ownership and reports the
storage/compute region mismatch. It does not create buckets or alter IAM.

The local submitter copies only pinned object generations from the old project
into this new run's `inputs/` prefix before requesting compute. The runtime
identity only needs the new project's bucket. Transfers are cloud-to-cloud;
full replay is not downloaded to the laptop.

## Prepare and launch

Preparation is local and does not launch paid compute:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-wide-rebel-p14-resume-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_rebel_p14_continuation.py \
  --output "outputs/$RUN-launch" --run-name "$RUN" \
  --project praxis-citron-391817 --region us-central1 \
  --bucket gs://praxis-citron-391817-fhp-escher-results/hulhe \
  --service-account 494844078624-compute@developer.gserviceaccount.com
```

Submit the prepared bundle when ready:

```bash
python3 tools/launch_rebel_p14_continuation.py \
  --output "outputs/$RUN-launch" --submit-prepared
```

Alternatively, append `--execute` to the preparation command. Wait for staging
and successful Batch submission before closing the terminal. The job then runs
independently in the cloud. Prepared settings and code are checksummed; use a new
bundle and run name to change them. A partially staged prefix cannot be reused.

The project requires enabled Batch/Compute APIs and the runtime account's Batch
Agent Reporter (`roles/batch.agentReporter`), logging and storage permissions.
The corrected setup commands are in
[the P14 comparison guide](P14_REBEL_COMPARISON.md#prepare-for-the-new-project).

Headline status from any terminal:

```bash
gcloud batch jobs list --project=praxis-citron-391817 --location=us-central1 \
  --filter='name~hulhe-wide-rebel-p14-resume' \
  --format='table(name.basename(),status.state)'
```

## Analysis-only download

With `RUN` set to the submitted job name, download only the small JSON reports:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
PREFIX="gs://praxis-citron-391817-fhp-escher-results/hulhe/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST/evaluation"
gcloud storage cp "$PREFIX/experiment.json" "$PREFIX/protocol.json" \
  "$PREFIX/source.json" "$PREFIX/resume.json" "$DEST/"
gcloud storage rsync --recursive \
  --exclude='(^|.*/)[^/]*\.(jsonl|log|pt|pkl|npy|gz)$' \
  "$PREFIX/evaluation" "$DEST/evaluation"
```

This command targets only the evaluation directory and root summaries; it never
traverses `inputs/` or training recovery. If the job fails before completion,
`resume.json` or the evaluation directory might not exist. Start with
`experiment.json` and the named `*-failure.json` report to diagnose that failure.
