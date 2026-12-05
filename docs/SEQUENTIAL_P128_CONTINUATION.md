# Sequential Limit Hold'em: P128 plus 72 hours

Resume the full Sequential-P128 checkpoint from
`hulhe-sequential-p56-plus72-20261202-074033`, iteration **2,510**, and add **72
active training hours**, ending at **P200**. Preserve the original archived trainer,
weights, replay, optimizer states, actor random states, architecture and configuration.
This extends the protected sequential learner; it does not restart learning.

The regret and average-policy networks retain **1,496,067 parameters each**,
protected selective fitting with coefficient **0.3**, and corrected
`objective_mass` grouped-policy sampling. The average-policy reservoir remains
**4,000,000 rows**. Critics, calibration networks and fitting schedules are unchanged.

## Recovery and checkpoints

The source identity is pinned in
`hulhe_escher/data/sequential_p128_continuation_source.json`: policy checksum,
original trainer archive checksum/fingerprint, recovery manifest checksum,
iteration and actual active time. Cloud metadata identifies **state_002510**;
the completed source experiment verified a full restoration and an exactly
matching playable policy. The trainer archive was downloaded and its identity
and production configuration checked when preparing this continuation.

The job validates pinned metadata before transferring the large replay, verifies
recovery shards, and restores the complete state before training. The launcher
does not download replay locally. Source prefixes from all earlier sequential
experiments are protected against overwrite or pruning.

| Policy | Additional active training |
|---|---:|
| P128 | Saved baseline |
| P134 | 6 hours |
| P140 | 12 hours |
| P146 | 18 hours |
| P152 | 24 hours |
| P158 | 30 hours |
| P164 | 36 hours |
| P170 | 42 hours |
| P176 | 48 hours |
| P182 | 54 hours |
| P188 | 60 hours |
| P194 | 66 hours |
| P200 | 72 hours |

Targets are cumulative relative to the actual P128 active time,
**461324.5505035361 seconds**. The final target is **720524.5505035361 seconds**;
stages finish their current iteration. Active time excludes policy extraction,
persistence, restoration, transfers and evaluation, which add elapsed time.

Each endpoint exports a playable average policy and full recovery, verifies a
fresh process can restore it, and uploads recovery before publishing the marker.
All thirteen playable policies and the latest full recovery remain available.
Earlier full recoveries in the new run may be pruned after successful successor
publication. Final P200 can start another continuation. Preserve its
`training_source.tar.gz` (the original trainer), training manifest and latest
recovery; the coordinator's `source.tar.gz` is a different archive.

## Evaluation after training

Retain the preceding Sequential-P56-to-P128 evaluation design:

- **Primary:** P200 versus P128 on fresh seat-swapped deals; two-sided 95%
  confidence interval.
- **Twelve adjacent comparisons:** each new policy against its predecessor.
- **Fell Omen 2:** all thirteen policies on shared seat-swapped deals, reporting
  descriptive absolute scores and twelve paired improvements relative to P128.
  Retain the established free-fold-to-check adaptation.
- The 24 secondary comparisons use alpha **0.05/24**, giving **99.7917%**
  intervals. Confirmatory secondary claims require primary improvement.
- Exclude a **10,000-group pilot**, then plan **100,000–1,000,000 confirmation
  pairs/groups**, targeting 80% estimated power for **2 bb/100**. Report achieved
  precision and any binding sample/time cap; an inconclusive result does not
  establish equivalence.
- Fresh evaluation seed offset **17,000,000** gives head-to-head pilot seeds
  **17148301 + 10*i**, i=0..12, and FO2 pilot seed **17149501**. Confirmation
  uses pilot seed plus one. Do not pool these hands with the preceding run.

Keep the primary's existing scheduling weight of one. Initially 20% of the
18-hour evaluation budget is allocated to head-to-head matches; unused time
flows to later matches and FO2. Incomplete required evaluations preserve their
results and fail the task rather than claiming full completion.

This is one continued training seed. Confidence intervals quantify evaluation
uncertainty, not variation across training seeds. The experiment does not directly
compare architectures or measure exploitability.

## Google Batch and launch

One **c4-standard-16**, **eight collection workers**, **eight training threads**,
then eight evaluation workers, with a **200 GB disk**. Retain a **90-hour**
training/restoration/export guard, **18-hour** evaluation budget and **110-hour**
task ceiling including setup/transfers. These are limits, not runtime forecasts.
The preceding continuation took approximately 75.8 hours for its training phase;
evaluation and setup add time.

Bounded storage-transfer retries and ordered checkpoint publication use the
existing continuation infrastructure. Whole-task automatic retries are disabled.
Batch releases its VM/disk on exit; published artifacts remain in Cloud Storage.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-sequential-p128-plus72-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_sequential_p128_continuation_batch.py \
  --run-name "$RUN" \
  --output "outputs/${RUN}-launch" \
  --execute
```

Omit `--execute` to prepare offline only. Use a fresh run name/output directory.
Submit a prepared bundle with the same launcher and `--output PATH
--submit-prepared`; it rejects another baseline or duration. After successful
submission, Batch runs independently of the local terminal.

```bash
gcloud batch jobs list \
  --project=clever-overview-399515 --location=europe-west1 \
  --filter='labels.experiment=hulhe-sequential-p128-plus72' \
  --format='table(name.basename(),status.state)'
```

## Download analytical results only

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="REPLACE_WITH_ACTUAL_JOB_NAME"
mkdir -p "outputs/${RUN}-results"
gcloud storage rsync --recursive \
  --exclude='^(?!(?:(?:launch|continuation|provenance|sampler-verification|P[0-9]+|reload-P[0-9]+)\.json|evaluation/(?:.*/)?(?:report\.json|plan\.json|manifest\.json|design\.json|continuation_report\.md))$).*' \
  "gs://clever-overview-399515-fhp-escher-results/hulhe/${RUN}" \
  "outputs/${RUN}-results"
```

This allowlist excludes models, replay, logs, source archives and raw hand journals.
Start with `evaluation/continuation_report.md` and `evaluation/report.json`.

## Validation

Tests cover pinned source identity, altered-configuration rejection, metadata
checks before replay transfers, archived-trainer routing, all twelve stages,
fresh evaluation seeds, the 24-test secondary family, source protection and
offline Batch packaging. A bounded smoke test uses the original archived
sequential trainer with reduced fitting/replay budgets and synthetic data to
exercise actual restoration/export from P128 through P200 and all thirteen
policy evaluations. It preserves the synthetic source checkpoint and does not
run a full production training cycle or contact Fell Omen 2.
