# Resume the Wide P320 river-learning experiment

This Batch experiment repairs and completes
`hulhe-river-learn-p320-20261210-083250`. It reuses all **2,560 saved teacher
roots** and the original frozen Wide P320 policy. It performs no new self-play,
no new teacher CFR solves and no base-policy training.

The failed run completed teacher generation and one imitation-control fit, then
failed with `UnsupportedRange: No compatible hand-pair mass`. Numerical
cancellation had admitted a descendant with no legal pair of private hands.
The repair uses consistent compatibility checks, with a direct calculation for
numerically uncertain cases, and rebuilds descendant samples from the saved
root ranges and teacher strategies. It records genuinely unreachable branches
rather than fitting them. All regenerated samples must pass validation before
any fitting starts; unexpected corruption still fails the experiment.

The original root panel, training/validation/audit assignments, solved teacher
strategies, fitting seeds and selection rules are preserved. All **four fits**
(two imitation controls and two teacher-supervised candidates) restart from
their original matched initial weights so that they use the same repaired data
and numerical implementation. The earlier single control is not reused.

## Assessment remains the original experiment

Each arm uses the original seeds **104729 and 130363**, learning rate **0.0003**,
and **5, 10 and 20 epoch** candidate budgets. Validation selects the fitting
budget; the locked audit roots and playing results do not select models.

The primary result is the two-seed mean **candidate minus original Wide P320
score against Fell Omen 2**. An excluded 512-group pilot plans a fixed
10,000–100,000 duplicate-deal confirmation sample, targeting 80% estimated power
for 2 bb/100 subject to measured throughput and the remaining time. Both seats
and both fitting seeds are averaged within each independent deal group before
calculating the primary 95% confidence interval. Direct play against P320 and
imitation-control comparisons remain descriptive. Significance is not guaranteed;
a time-limited or insufficiently powered result is reported as such.

Deployment still uses the learned river policy without online CFR search.
See [the original protocol](WIDE_P320_RIVER_LEARNING.md) for the full design.

## Cloud configuration and source protection

The default destination is project **`praxis-citron-391817`**, region
**`us-central1`**, using one on-demand **`c4-standard-16`**, eight workers,
eight fitting threads and a **150 GB Hyperdisk Balanced** disk. The experiment
has a **22-hour guard** inside a **24-hour Batch task ceiling**, with no automatic
retry. Reusing the solved targets avoids the original approximately 1 hour
53 minutes of teacher generation; remaining fitting, audit and evaluation time
still depends on measured throughput. The ceiling is not a runtime forecast.

The launcher stages only the explicit generation-pinned input allowlist into a
fresh destination prefix, including approximately 3.68 GiB of teacher artifacts
and the frozen P320 policy. It batches object copies to avoid thousands of CLI
startups. Your local Google credentials perform these cloud-to-cloud copies;
the Batch service account then needs access only to the new project's bucket.
Each input's size and SHA-256 checksum is verified before it is loaded. The
original source experiment and policy remain unchanged.

The existing destination bucket is in `europe-west1`; running compute in Iowa
can incur cross-region transfer charges. The launcher reports this before
staging. To use European compute instead, prepare a new bundle with
`--region europe-west1`. The launcher does not create buckets, alter billing,
enable APIs or change IAM.

Submission performs read-only checks of project identity, enabled Batch and
Compute APIs, service-account ownership/status and bucket ownership. The runtime
account requires Batch reporting (`roles/batch.agentReporter`), log writing and
object access to the destination bucket; the submitting identity needs Batch
submission, service-account use and source/destination storage access. Existing
broader roles may already provide those permissions.

## Prepare, inspect and submit

Preparation is offline by default:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-river-learn-p320-resume-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_river_learning_resume.py \
  --run-name "$RUN" \
  --output "outputs/$RUN-launch" \
  --project praxis-citron-391817 \
  --region us-central1 \
  --bucket gs://praxis-citron-391817-fhp-escher-results/hulhe \
  --service-account 494844078624-compute@developer.gserviceaccount.com
```

Inspect `launch.json`, `job.json` and `batch.sh` in that output directory. Submit
that exact prepared bundle with:

```bash
python3 tools/launch_river_learning_resume.py \
  --output "outputs/$RUN-launch" --submit-prepared
```

Alternatively, add `--execute` to the preparation command to prepare and submit
in one step. Keep the terminal open until source staging and Batch submission
finish. Once submitted, the experiment runs independently in Google Cloud.

The launcher verifies prepared hashes and protocol settings before contacting
Google. Uploads are create-only. If staging fails partway through, use a fresh
run name and output directory rather than overwriting the claimed prefix.

Check status from any terminal:

```bash
gcloud batch jobs list \
  --project=praxis-citron-391817 \
  --location=us-central1 \
  --filter='name~hulhe-river-learn-p320-resume' \
  --format='table(name.basename(),status.state)'
```

## Results

The recovered run writes repair diagnostics and sample validation before
fitting, and periodically uploads analytical progress. The detailed repair is
in `experiment/dataset/repair.json`; fitting failures retain the root, branch,
seed, fitting stage and traceback in `experiment/fits/failure.json`.
Later reports retain the original `experiment/fits/fits.json`,
`experiment/audit/audit.json`, `experiment/evaluation/report.json` and
`experiment/report.json` structure. Source pins and provenance identify the
original failed run. The source artifacts and repaired targets are kept
separate so the recovery cannot silently mutate its inputs. Student exports and
failure logs are retained in cloud storage but are not necessary for an initial
analytical summary.
