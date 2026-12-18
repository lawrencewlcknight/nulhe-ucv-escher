# PUBLIC REUSE: fresh Wide P32

Protocol **`hulhe_public_reuse32_v2`** trains one fresh Wide UCV-ESCHER seed for a **soft target of 32 active learner hours**, exporting policies at **P4, P8, P14, P20, P26 and P32**. The run never initializes from a historical policy or replay. The final acting policy retains the established Wide architecture and uses no online search.

## Learning recipe

The policy and regret networks retain the existing feature encoder, 128-wide feature branches and three 512-wide shared layers. Average-policy replay uses corrected `objective_mass` grouping. A separate range-conditioned all-hand critic is used only during training; it does not enlarge the acting policy.

Each player's collection generation freezes its current strategy, preserving alternating-player CFR updates. Public actions use a fixed uniform proposal with explicit counterfactual/own-reach weighting and chance importance correction. Residual-calibration-based action selection is disabled. There are **256 public trajectories per player per iteration**. These public trajectories are not equivalent to historical private-hand trajectories.

The collector takes one Bernoulli draw with probability **1/8 at the first river decision**. A selected trajectory evaluates the dense all-action river subtree; an unselected trajectory follows the sampled action path. The range critic supplies reusable all-hand baselines, and the sampled-action residual is corrected by its action-proposal probability. The exact and sampled branches each target the same frozen current-strategy values, so their random mixture preserves that mean. There is **no division by the Bernoulli exact-selection probability**. This is not a local equilibrium-policy replacement.

Each decision contributes **64 uniformly sampled compatible private-hand rows** to regret/policy learning, with the same row count across public nodes. These rows are correlated observations of one public position. Fixed street scales **[1, 4, 16, 32]** multiply new regret increments for preflop/flop/turn/river respectively. Previous regret predictions are already in these units and are not multiplied again during recurrence.

Uniform hand thinning preserves the target expectation within each public state. It reduces retained rows rather than inventing additional independent public states. Regret fitting gives equal batch quotas to the streets represented in replay. Fixed positive street scaling preserves exact regret matching when the scaled recurrence is represented exactly, while deliberately changing how approximate shared-network optimization balances streets. Balanced batch quotas also deliberately change that approximate optimization objective. Neither this reweighting nor the entire sampling recipe is a variance-only ablation.

The collector uses fresh public trajectories and compatible all-hand computations with a critic frozen for each collection generation. It borrows public-state computation ideas associated with ReBeL, but **does not reproduce ReBeL's full algorithm**: there is no local equilibrium solve replacing current-strategy CFR targets and no equilibrium-search policy deployed during play.

The training-only range critic uses **width 256, depth 3, capacity 8,192 public roots, batch size 32, 256 fitting steps, learning rate 0.0003 and maximum label age 16 player generations**. Label generation is `2*(outer_iteration-1)+traverser`, so 16 generations cover eight outer iterations. A uniform reservoir retains at most one public root per street per trajectory, preventing a large dense river subtree from dominating retained critic examples. Critic labels contain the compatible all-hand target vectors. Legacy full-state critic buffers are limited to 256 rows and their configured minimum/maximum fit budgets are one; that legacy estimator is unused by PUBLIC REUSE.

The fixed descriptor keeps one river-card sample, one legacy baseline-hand sample and one legacy critic row option; these compatibility options do not replace the range critic. The new estimator is `public_reuse_v2`.

## Resources, stopping and recovery

- Seed **20261115**, with fresh networks, optimizers, replay and random states.
- Project **`praxis-citron-391817`**, region **`us-central1`**, **`c4-standard-16`**, eight collection workers, eight fitting/evaluation threads or workers, and a **200 GB** disk.
- A 2 GiB Ray object store and 4 GiB container shared memory support public-state collection.
- No imposed integration-preflight, memory-preflight, training, recovery-verification, evaluation or Batch task wall-clock abort deadline. No model-quality stop and no automatic paid retry or machine upsizing.
- Active time includes collection, target computation and regret/range-critic fitting. Policy export, recovery serialization, uploads and evaluation add elapsed time.
- The active target is checked after a complete training iteration. Actual overshoot is recorded. If one iteration crosses multiple checkpoint targets, those labels deliberately contain the same completed policy and actual time; the records flag this explicitly.
- Correctness/integration, measured full-capacity memory, finite-value, provenance and fresh-process recovery checks remain genuine failure gates.
- All playable checkpoints remain in cloud storage. Ordered publication uploads and verifies the new full recovery before replacing the preceding cloud recovery. The latest verified full state, archived source and configuration support continuation; playable weights alone cannot resume training.

The source archive and launch plan are fixed before submission. The old Wide P32 policy plus its completed training and launch provenance are SHA256-pinned evaluation inputs. Submission stages only those three historical files into this run using the submitter's identity; the runtime does not need old-project access.

The launcher omits Batch's optional `maxRunDuration`; Google Batch still enforces its service-level **14-day RUNNING limit**. This platform limit cannot be removed by the experiment wrapper. [Google Batch job limits](https://docs.cloud.google.com/batch/quotas#max-job-duration).

## Predeclared evaluation

Two primary tests use separate **97.5% confidence intervals**, giving at most 5% Bonferroni family error:

1. New P32 versus historical **Wide P32**, head-to-head.
2. New P32 minus historical Wide P32 against **Fell Omen 2**, using identical deals for the two policies.

The five adjacent comparisons—P8/P4, P14/P8, P20/P14, P26/P20 and P32/P26—form a separate secondary family with **99% intervals**. All six checkpoint absolute FO2 scores plus historical Wide P32's absolute FO2 score have descriptive 95% intervals. They do not select a policy or add confirmatory hypotheses.

Each observation is the average of a duplicate deal played with seats swapped; the FO2 primary contrast is the paired difference of these averages. A **10,000-group pilot**, excluded from confirmation, chooses **100,000–1,000,000 confirmation groups**, targeting estimated **80% power for 2 bb/100**. The confirmation count is frozen before play. The evaluator completes that sample without significance stopping, runtime sample reduction or a wall-clock cutoff. A capped design reports its larger detectable effect. A genuine evaluation failure leaves training intact and requires an evaluation-only retry.

This single training seed supports uncertainty over evaluation deals, not training seeds. Equal active hours do not imply equal iterations, independent public positions, rows or FLOPs. A result compares the complete PUBLIC REUSE recipe with historical Wide P32; it is not an isolated architecture or variance ablation.

## Local verification and preparation

Implementation validation passed 50 new tests, including exact next-iteration
recovery with two real Ray workers. The complete offline smoke exported all six
policies, verified full recovery at every checkpoint and completed the paired
evaluation workflow. It exercised both sampled and exact-river collection.
An offline prepared Batch bundle also passed its immutable-source validation.
These checks establish execution and estimator contracts, not playing-strength
improvement or measured throughput on the production VM. Full-capacity memory
measurement is performed on the allocated VM before production training.

The offline smoke uses the full Wide policy and full range-critic widths, but only two trajectories per player, smaller replay and reduced fitting. Its six checkpoint labels are execution checks, not genuine elapsed-hour policies. It substitutes a check/call opponent for FO2 and cannot publish cloud artifacts.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
python3 -m pytest -q tests/test_public_reuse_experiment.py tests/test_public_reuse_cloud.py
python3 -m hulhe_escher.public_reuse_preflight --output /tmp/hulhe-public-reuse-preflight
python3 -m hulhe_escher.public_reuse_experiment --output /tmp/hulhe-public-reuse32-smoke --smoke
```

Preparation is local and launches nothing. It locks the source archive, configuration, job, bootstrap script and pinned historical inputs. Submission is a separate explicit action and rejects modified preparation files. The launcher verifies the destination project, APIs, bucket ownership and service account, and uses create-only staging uploads to prevent reuse of an existing run prefix.

```bash
RUN="hulhe-public-reuse32-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_public_reuse32_batch.py --run-name "$RUN" --output "outputs/$RUN-launch"
```

After reviewing the prepared bundle, this explicit command submits paid compute:

```bash
python3 tools/launch_public_reuse32_batch.py --output "outputs/$RUN-launch" --submit-prepared
```

```bash
gcloud batch jobs list --project=praxis-citron-391817 --location=us-central1 --filter='name:hulhe-public-reuse32' --format='table(name,status.state)'
```

For an evaluation-only retry, retain the completed training directory, all six policies/records, historical provenance and FO2 assets, and use a new evaluation directory:

```bash
python3 -m hulhe_escher.public_reuse_evaluate --root /path/to/completed/run --output /path/to/completed/run/evaluation-retry --workers 8
```

## Analysis-only download

`public-reuse-metrics.json` preserves per-iteration collector diagnostics and totals. `data-budget.json` records regret replay retention and fitting reuse. Checkpoint records retain policy grouping and validation diagnostics, actual active time and shared-iteration flags. Squared target magnitude is not conditional target variance; worker collection times summed across workers are not driver active wall time.

Periodic and final analytical publication uses a strict path allowlist, SHA256-addressed frozen report bytes and a manifest uploaded last. Older manifests continue to reference their exact report snapshots even while a new update is being published. Recovery/model publication is handled separately and is not part of the analytical downloader.

Replace the placeholder with the actual run name:

```bash
python3 tools/download_public_reuse_analysis.py --run-name hulhe-public-reuse32-REPLACE-TIMESTAMP --output outputs/public-reuse-analysis
```

The downloader validates the protocol, exact analytical paths, sizes and hashes. It downloads experiment/configuration/provenance, checkpoint JSON records, integration and memory reports, collector/replay diagnostics, resource summaries and evaluation statistical plans/results. It excludes models, replay, full recovery states, source archives, hand journals and logs. Matching local files are skipped on later downloads.
