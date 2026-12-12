# Wide P14 versus Wide ReBeL32 P14

This evaluation compares the original Wide P14 policy with the verified P14
learned public policy from `hulhe-wide-rebel32-20261210-083314`. Neither player
uses online search. The ReBeL player uses its learned policy and frozen UCV prior
to track public beliefs; it does not call the search solver during play.

## Protocol

| Setting | Value |
|---|---|
| Pilot | 256 duplicate deals, excluded from the reported comparison |
| Confirmation | Fixed 5,000 duplicate deals: 10,000 hands, swapping seats |
| Primary result | ReBeL minus original Wide, big blinds per 100 hands |
| Uncertainty | One two-sided 95% paired confidence interval |
| Machine | Google Batch, on-demand `c4-standard-16`, no GPU |
| Parallelism | Eight evaluation workers, one Torch thread each |
| Region | `us-central1` (Iowa) |
| Disk | 100 GB Hyperdisk Balanced |
| Runtime guards | 3.5-hour evaluation allowance; four-hour Batch task ceiling |
| Automatic retries | None |

Each independent observation is the mean return of the two seat-swapped hands
on one deal. Pilot and confirmation use separate fixed seeds. The pilot estimates
throughput and the detectable effect; it never chooses a sample count based on
the observed winner. A 20% throughput margin must fit the full confirmation sample
inside the remaining allowance. Otherwise the job reports insufficient time.
Incomplete samples are descriptive only. No stopping on statistical significance
is permitted. A small true difference may remain inconclusive at this sample size.

Allow roughly two to four hours after scheduling, subject to measured throughput.
There is no training, collection, replay download or Fell Omen 2 evaluation.
ReBeL inference still evaluates compatible private hands at public decisions, so
it is more expensive than a single original Wide network prediction even without
online search.

## Checkpoint identity and interpretation

The five pinned inputs are listed in
[`p14_rebel_sources.json`](../hulhe_escher/data/p14_rebel_sources.json): two
playable policies, their two P14 records and ReBeL's successful P14 verification
record. About 208 MB of playable files are needed, not the full training states.
Every checksum is verified before deserialisation and again after evaluation.

| Source | Active training hours | UCV iteration | UCV nodes |
|---|---:|---:|---:|
| Original Wide P14 | 14.013 | 423 | 135,925,568 |
| Wide ReBeL32 P14 | 14.057 | 184 | 60,288,353 |

ReBeL spent about 8.30 of its 14.06 hours in UCV training, with the remaining
time largely devoted to public search supervision. It also uses the Wide
Precision recipe; original Wide does not. This tests the two complete approaches
at approximately equal total training time, not an isolated ablation of search
during training or a comparison at equal self-play experience. The confidence
interval describes these saved policies, not variation across training seeds.

The ReBeL training job later failed at P20. This comparison uses the independently
verified P14 export and deliberately ignores the failed run's latest pointer.

## Prepare for the new project

The confirmed project is `praxis-citron-391817`. Its existing results bucket is
`praxis-citron-391817-fhp-escher-results`, and its existing Compute service account
is `494844078624-compute@developer.gserviceaccount.com`. The bucket is in Europe;
compute remains in Iowa. The small policy transfer can incur inter-region storage
transfer charges. A new bucket is not required for this evaluation.

Read-only checks on 11 December 2026 found that Batch and Compute APIs were not
enabled in this project. Enable them before submission. The following setup
commands change project configuration but do not start an experiment:

```bash
gcloud services enable batch.googleapis.com compute.googleapis.com \
  --project=praxis-citron-391817
gcloud projects add-iam-policy-binding praxis-citron-391817 \
  --member='serviceAccount:494844078624-compute@developer.gserviceaccount.com' \
  --role=roles/batch.agentReporter --condition=None
gcloud projects add-iam-policy-binding praxis-citron-391817 \
  --member='serviceAccount:494844078624-compute@developer.gserviceaccount.com' \
  --role=roles/logging.logWriter --condition=None
```

The existing account already has project Editor access, including storage
access. These commands make its Batch Agent Reporter and logging roles explicit; they
do not remove or expand its existing storage grants. No setup command has been
executed as part of implementing this experiment.

Preparation is local and starts no paid resources:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-p14-wide-vs-rebel-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_p14_rebel_comparison.py \
  --output "outputs/$RUN-launch" \
  --run-name "$RUN" \
  --project praxis-citron-391817 \
  --region us-central1 \
  --bucket gs://praxis-citron-391817-fhp-escher-results/hulhe \
  --service-account 494844078624-compute@developer.gserviceaccount.com
```

The immutable bundle contains `launch.json`, `job.json`, `batch.sh` and a
checksummed source archive. After reviewing it, submit that same bundle:

```bash
python3 tools/launch_p14_rebel_comparison.py \
  --output "outputs/$RUN-launch" --submit-prepared
```

The launcher verifies project, required APIs, bucket ownership and service account before
writing anything. It rejects the old project as a compute destination. The local
submitter copies only the five pinned inputs from the historical bucket into the
new run's `inputs/` directory. The Batch identity therefore needs access only to
its new project's bucket, not the old project's artifacts. Existing run prefixes
cannot be overwritten: use a fresh run name after a failed partial submission.

The project needs billing, enabled Batch/Compute/Logging/Storage APIs, usable
C4 regional quota and networking. The runtime identity needs Batch Agent Reporter,
Logging writer and bucket object access; the submitter needs permission to
submit Batch jobs and act as that identity. The launcher does not enable APIs,
change IAM or create buckets. Google Batch releases the VM and disk after the
task; saved results and staged inputs remain in the bucket.

Headline status, with no dependency on terminal environment variables:

```bash
gcloud batch jobs list --project=praxis-citron-391817 --location=us-central1 \
  --filter='name~hulhe-p14-wide-vs-rebel' --format='table(name.basename(),status.state)'
```

## Results and analysis-only download

`evaluation/report.json` and `evaluation/comparison_report.md` contain the primary
result. `manifest.json` records the fixed design and input provenance;
`pilot_summary.json` and `plan.json` record measured throughput and estimated
precision. `cloud_status.json` is marked complete only after final results upload.
Tracebacks, resource measurements and pair journals remain in cloud storage for
diagnosis and reproducibility; they are not included in this analysis download.

With `RUN` set to the submitted job name, download only these small summaries
after successful completion:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
PREFIX="gs://praxis-citron-391817-fhp-escher-results/hulhe/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST/evaluation"
gcloud storage cp "$PREFIX/cloud_status.json" "$PREFIX/sources.json" "$DEST/"
gcloud storage cp \
  "$PREFIX/evaluation/report.json" \
  "$PREFIX/evaluation/comparison_report.md" \
  "$PREFIX/evaluation/manifest.json" \
  "$PREFIX/evaluation/pilot_summary.json" \
  "$PREFIX/evaluation/plan.json" \
  "$DEST/evaluation/"
```

If the job fails, `cloud_status.json` and, where available,
`failed_child.json` / `evaluation/error.json` retain the failure reason. The child
log tail is also forwarded to Cloud Logging.
