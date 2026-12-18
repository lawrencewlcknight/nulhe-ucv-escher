# Wide P320: public-belief continuation values

This experiment keeps the Wide P320 policy fixed and learns **value functions**, rather than another average-policy network. River subgame solutions supervise every compatible private hand. A second network learns the expected value immediately before the river card is dealt. Turn search can then query this network instead of repeatedly solving its downstream river games. Training positions are refreshed under the resulting search policy.

## Resume the completed target generation and refine difficult solves

Use `--resume-diagnostic` for the latest retry. It restores the verified
`DIAGNOSTIC` recovery from `hulhe-belief-value48-20261217-204030`, including
**12.83 cumulative active hours**, collection, partitions, task seeds and saved
river targets. The earlier run stopped because 87 of 2,304 teaching solves
exceeded the convergence diagnostic. That was not a numerical failure and did
not measure the eventual policy's playing strength.

The v3 retry reuses valid completed targets and spends extra solving effort on
the difficult positions. The CFR-D teaching definition and the existing
0.001-big-blind convergence diagnostic remain unchanged. Failed solves receive
larger budgets of **16,384 and then 65,536 alternating player updates**. A finite
target still exceeding the diagnostic after this additional work is retained
with an explicit warning; it no longer terminates training. The independent
reference solver remains a diagnostic and never replaces CFR-D teaching values.

Value-network validation likewise triggers additional fitting at up to **8,000
and 16,000 total updates**, with selection on validation only. Remaining finite
approximation-quality misses are reported and the experiment continues to audit
and evaluation. This is an exploratory evaluation of the resulting model even
when quality warnings remain, not a claim that its value estimates passed every
engineering threshold. Nonfinite targets or model outputs, corrupted recoveries
and incompatible identities still stop explicitly rather than produce invalid
scientific results.

All scheduling changes from completion v2 remain: **48 hours is a soft cumulative
target**, not 48 additional hours; stages and the current complete generation
finish without elapsed-time aborts. Evaluation remains parallel on the
**32-vCPU, 64-GiB `c4-highcpu-32`**, completing up to 256 deal groups per comparison
or the shared **ten-hour cap**, then aggregating completed paired results.
The original source artifacts are read-only. The new launch verifies the pinned
state and manifest before deserialization and records an explicit v2-to-v3
protocol migration.

```bash
(
set -e
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-belief-value48-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_belief_value48_batch.py --resume-diagnostic --run-name "$RUN" --output "outputs/$RUN-launch"
python3 tools/launch_belief_value48_batch.py --output "outputs/$RUN-launch" --submit-prepared
)
```

The P8 and original launch methods below are preserved for provenance. For the
latest retry, use `--resume-diagnostic` above so completed target generation is
reused rather than repeated.

## Resume the 17 December run from P8

The completion-driven resume uses the verified P8 recovery from
`hulhe-belief-value48-20261217-002307`. That job passed the memory check but its
initial river stage reached the old twelve-hour deadline while generating
labels. P8 preserves 4,192 completed collection episodes and the admitted
positions, partition assignments, task seeds and learner/random state. It is a
collection recovery, not an improved playable policy. Work after P8 must be
repeated because it was not checkpointed.

The resume pins and checks both recovery files before deserialization and
records an explicit source/protocol migration. It preserves the learned state,
sampling, panel quotas, solver updates, fitting configuration and validation
criteria. The following scheduling amendments apply only to this resume:

- No elapsed-time abort limits for training stages, worker tasks, preflight,
  checkpoint verification or the cloud experiment process; no Batch task timeout.
- Forty-eight hours remains a **soft cumulative training target**, including the
  eight hours already saved. Initial stages, at least one refresh generation,
  the current generation and the final audit finish even if this takes longer.
- Recovery is saved hourly at complete-work boundaries and at completed stages.
  Uncommitted partial batches cannot contaminate saved task counters or targets.
  Only after confirmed cloud publication are old local recovery copies pruned;
  at least two remain locally and all published recoveries remain in storage.
- Evaluation uses 32 workers and stops after **256 deal groups per comparison**
  or the shared **ten-hour cap**. This is up to 512 head-to-head hands plus
  1,024 FO2 hands (512 per system), 1,536 total. Completed paired groups are
  aggregated at the cap, with incomplete groups reported separately. This is
  still an exploratory screen, not a promise of statistical significance.
- The matched sixty-second search-decision budget remains part of the deployed
  strategy; its normal fallback does not abort training. Correctness, memory and
  model-quality checks remain active.

Google Batch itself has a non-configurable fourteen-day running limit; omitting
`maxRunDuration` removes our shorter limit, not Google's platform limit. See
[Batch limits](https://docs.cloud.google.com/batch/quotas) and
[task timeout defaults](https://docs.cloud.google.com/batch/docs/set-timeouts).

Prepare and submit the resume with a new timestamp. Preparation does not launch
compute; the second command submits the job and stages the pinned recovery
directly between cloud-storage locations.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-belief-value48-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_belief_value48_batch.py --resume-p8 --run-name "$RUN" --output "outputs/$RUN-launch"
python3 tools/launch_belief_value48_batch.py --output "outputs/$RUN-launch" --submit-prepared
```

The remainder of this guide documents the original v1 experiment for provenance;
its abort deadlines are superseded by the resume specification above.

## Resources and clocks

| Item | Configuration |
| --- | --- |
| Google Cloud project / region | `praxis-citron-391817` / `us-central1` |
| Batch machine | **`c4-highcpu-32`: 32 vCPUs, 64 GiB RAM** |
| Disk | 200 GB |
| Training and audit work budget | 48 hours, one seed (`20261217`) |
| Initial river / boundary stage guards | Up to 12 hours each; advance earlier when complete |
| Refresh | Remaining training budget, reserving the final hour for audit |
| Checkpoint targets | 4, 8, 14, 20, 26, 32, 38, 44 and 48 hours |
| Evaluation | **One shared maximum of 10 hours**, no pilot |
| Evaluation concurrency | 32 single-threaded workers, independent of fitting |
| Automatic paid retries | None |
| Emergency Batch ceiling | 64 hours, including setup, verification and publication |

The runtime probes memory at full production concurrency and requires measured usage below **50 GiB**, leaving headroom within the 64 GiB machine. It measures collection and fitting throughput before selecting worker/thread counts. Fitting and evaluation do not compete for CPUs. Resource checks fail explicitly rather than silently allocating a larger VM. The production preflight must run on the allocated VM; a small local smoke test is not evidence of production memory use or throughput.

The memory test includes full replay, rollback snapshots, checkpoint writing and fresh-process verification with all workers resident. Checkpoint writing borrows paused replay buffers and streams them without additional full replay copies; rollback snapshots remain independent. Reports separate memory peaks by phase. If startup rejects the memory check, production training has not begun. After a code fix, prepare a new timestamped bundle so the retry uses the corrected source archive.

Checkpoint records give actual elapsed training time and the completed stage/generation. A checkpoint taken after a safe boundary is not retrospectively labelled as an earlier, distinct model. Final checkpoint serialization and verification can extend elapsed time beyond the 48-hour work budget; verification has a separate ten-minute guard, within the overall Batch ceiling. Recoveries include both learners, optimizers, replay, random states, fixed data partitions and frozen model identities. They are verified in a fresh process before publication. This is recovery of the auxiliary value-learning experiment, not a new full UCV training checkpoint; the original Wide P320 remains read-only.

## Learning objective and curriculum

Public beliefs contain two full vectors of private-hand **reach factors**. Their product, restricted to compatible hand pairs, defines the joint belief. Input features include the public cards, public betting history, contributions and these factors. Hidden opponent cards never enter a deployed policy query.

1. **River:** collect public roots from the fixed policy with existing advanced search. Solve the complete legal river betting tree with exact terminal payoffs. Signed, linearly averaged CFR-D supplies iteration-mean values for all compatible hands. An independent, higher-budget CFR+ solve checks the resulting strategy and convergence diagnostics. Finite-iteration solutions are approximate; exact terminal payoffs do not imply an exact equilibrium.
2. **Before the river deal:** freeze the selected river evaluator. Enumerate all 48 publicly possible river cards and integrate values using the correct hand-conditioned probabilities and card blockers. Distil this operator into a separate turn-boundary value network. This integration is exact relative to the frozen river evaluator; it does not remove its approximation error. Independently solved river children provide stronger references on held-out boundary roots.
3. **Refresh:** freeze the boundary evaluator for a collection generation, use it in turn search, collect new public positions, and update the river and boundary learners. ReBeL-style collection samples a complete CFR-D iteration strategy for the street and conditions beliefs on that strategy; deployment uses the averaged strategy mixed with the blueprint. Retain initial-distribution anchors and turn-root targets for a later extension to flop search. Publish only completed, internally consistent generations.

Each value network uses four 512-wide hidden layers, a 2,652-value output (two players × 1,326 holdings), Adam at `0.0003`, minibatches of 64 public roots and bounded replay. The initial fitting candidates are 500, 1,000, 2,000 and 4,000 updates, selected by validation error. Loss weights use compatible **opponent** reach; an own hand with zero current reach still receives counterfactual supervision when compatible opponent mass exists. Thousands of hand values from one root are correlated, not thousands of independent positions.

Training, validation and audit partitions are fixed by suit-canonical flop family, with full-board transposition checks. Refreshing data cannot move an existing family into another partition. Exploration changes the collection proposal; it does not contaminate the strategic reach factors used to construct targets. Audit results and match outcomes do not select models or fitting budgets.

Validation checks value error, its distribution across roots, zero-value baseline error, teacher convergence and stronger-reference discrepancies. Every refresh rechecks the new evaluators against the same independently solved boundary-validation references. Boundary anchors are relabelled with the current frozen river evaluator to avoid mixing incompatible target generations. Engineering gates reject inaccurate continuation values before deployment; they are not a proof of safe resolving or playing strength. Final reporting separates approximation of exact-terminal finite-CFR targets from distillation of an already learned evaluator.

This is a value-only ReBeL-inspired extension around UCV-ESCHER. It deliberately does not substitute local equilibrium values for ordinary UCV instantaneous-regret targets. It also does not claim to reproduce ReBeL's entire training procedure or its full-game performance.

## Ten-hour parallel screening evaluation

The final candidate is frozen before evaluation. Both systems use the same Wide P320 blueprint and the same 60-second maximum decision time. The candidate changes turn continuation evaluation; existing earlier-street and river behavior is retained. A turn solve may deploy the last complete alternating-update round only after the minimum update threshold. Incomplete search cannot contribute training labels.

One bounded worker pool balances two comparisons:

- **Head-to-head:** value-assisted search versus existing advanced search, on duplicate deals with seats swapped.
- **Fell Omen 2:** both systems play the same deals in both seats. Report their individual returns and the paired difference.

There is no pilot, minimum hand count or significance-based stopping. The ten-hour clock includes worker startup, playing and bounded shutdown, with time reserved for cleanup and reporting. It is shared across both comparisons, not ten hours for each. The attainable sample size depends on actual decision cost.

Reports contain bb/100, descriptive 95% intervals clustered by deal group, decision latency, search/fallback coverage and censored groups. Only the contiguous completed group prefix is scored for each comparison; other completions are retained. This reduces one scheduling artifact but does **not** eliminate time-censoring bias. The first run is therefore an **exploratory screen**, not a guaranteed statistically significant result.

The journal preserves fixed deal IDs, random streams and model/opponent/configuration hashes. An explicitly requested extension completes pending identities and then adds fresh ones without duplicating completed groups. Continuing because a result looked positive does not turn pooled nominal intervals into a valid fixed-sample confirmation. Use a separate, independently seeded, predeclared confirmation for that claim.

## Prepare and submit

Preparation is local and creates no compute. Submission stages only the pinned P320 playable policy and its provenance, then the archived source and job definition. No old UCV replay or full model state is downloaded. The destination prefix must be new.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-belief-value48-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_belief_value48_batch.py --run-name "$RUN" --output "outputs/$RUN-launch"
python3 tools/launch_belief_value48_batch.py --output "outputs/$RUN-launch" --submit-prepared
```

```bash
gcloud batch jobs list --project=praxis-citron-391817 --location=us-central1 --filter='name:hulhe-belief-value48' --format='table(name,status.state)'
```

The source policy and original search implementation have pinned hashes. A successful Batch task can report a completed diagnostic with rejected validation gates; read `experiment/report.json` and the analytical `cloud_status_snapshot.json` rather than treating Batch success as evidence of improved poker performance. The live cloud object `cloud_status.json` is written last, after required uploads succeed.

## Smoke, recovery and analysis

With a local compatible policy, the smoke exercises real game states, value learning and recovery with reduced budgets. Skipping evaluation avoids needing FO2 assets for this check. It cannot establish playing strength or production capacity.

```bash
python3 -m hulhe_escher.belief_value_experiment --policy /path/to/policy.pkl --output /tmp/hulhe-belief-value-smoke --smoke --skip-evaluation
```

Resume interrupted work from a verified recovery with its archived source/runtime and unchanged specification:

```bash
python3 -m hulhe_escher.belief_value_experiment --policy /path/to/P320.pkl --output /path/to/new-output --assets /path/to/fo2-assets --resume /path/to/verified-recovery
```

The final frozen model, evaluation identity and hash-chained journal are stored separately from the small analytical reports. Evaluation can be extended programmatically with `belief_value_evaluate.run(..., resume=True, max_seconds=36000)` against the same local evaluation directory, immutable artifacts and archived runtime. No new training is required.

Download only the analysis allowlist, with checksums and unchanged-file skipping:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-belief-value48-REPLACE-TIMESTAMP"
python3 tools/download_belief_value_analysis.py --run-name "$RUN" --output "outputs/$RUN-results"
```

This excludes model weights, recoveries, replay, hand journals and logs. The manifest names immutable checksummed report snapshots, so a download remains consistent even while the experiment publishes a newer report. Reports cover preflight resources, stage throughput, target quality, selected models, held-out audit, evaluation and source preservation. Full recoveries, model files and retained turn-root targets remain in cloud storage for continuation.
