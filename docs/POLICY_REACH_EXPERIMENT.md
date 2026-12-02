# Temporal average-policy reach experiment

This isolated Google Batch experiment tests whether changing collection
probabilities across training distorts average-policy replay targets. It does
not change production training, fit any regret/critic/calibration networks,
consume historical replay, or modify the source checkpoints. It exports six
playable **diagnostic** policies, not resumable training checkpoints.

The existing objective-mass group sampler remains enabled in every arm. That
sampler fixes how the existing objective is fitted; this experiment tests how
the targets and their masses enter that objective.

## Arms and estimand

| Arm | Traverser proposal | Recorded policy-row weight |
|---|---|---|
| A: adaptive | Saved residual-calibration proposal | Original iteration squared |
| B: corrected | Exactly the same trajectories, rows and reservoir slots as A | Iteration squared × prefix correction |
| C: fixed | Uniform over legal actions | Original iteration squared |

For a policy row belonging to player i, collected while traversing player j,
the correction is the product of `uniform_probability / actual_probability`
over **earlier decisions by j**. It excludes i's actions, the current recorded
action, future actions and chance probabilities. Player i's own reach is
already represented by sampling. Ratios accumulate in log space and are
converted to float64 without clipping. Invalid/overflowing weights abort.

Both the grouped target numerator and group mass receive this correction,
exactly once. We do not normalize within checkpoints or streets. A single
global scalar per arm makes the mean training-group mass one, keeping arbitrary
loss scale from changing the effective optimizer settings.

The target is the iteration-squared, own-reach-weighted average of **five frozen
instantaneous regret strategies**: standard P32 (iteration 1132), P56 (1943),
P80 (2711), P104 (3489) and P128 (4262). Saved average policies verify source
identity and provide the fitting architecture; they are not collection teachers.
This five-snapshot mixture is not the historical average over all iterations.
The experiment cannot retrospectively repair historical replay or establish
convergence of a modified full regret-learning algorithm.

## Stages

1. **Exact gate.** Reproduce the two-stage 50/50 versus 26/74 example. Exhaustively
   enumerate Leduc for three predetermined strategy snapshots, both traversers,
   chance/hidden cards and multiple sampling prefixes, with and without zero
   own-reach states. Corrected expected **unnormalized masses and numerators**
   must match fixed uniform sampling to numerical precision. The uncorrected
   negative control must disagree. Stop on failure. Finite-sample ratios of
   random weighted sums are not claimed to be unbiased.
2. **Frozen Hold'em collection.** Run 50,000 trajectories per traverser per
   snapshot in each stream: 500,000 adaptive trajectories and 500,000 fixed
   trajectories. A/B share one fresh four-million-row reservoir; C has another.
   Shards merge deterministically in task order, independent of worker timing.
   Record unclipped ratio tails, effective sample size, street masses, retained
   rows and actual runtime. Load only checkpoint metadata and exported policies,
   never historical replay. With the required two leave-one-fold-out critics,
   disagreement has one prediction and is exactly zero; the policy-only
   collector uses the production calibration and sampling functions directly.
3. **Independent exact-target queries.** Generate 2,000 fresh uniform-policy
   hands, follow the same action history under all five snapshot strategies,
   and calculate the exact own-reach-weighted target at each decision. Zero
   mixture-reach positions are counted and excluded. Query-law importance
   weights divide mixture own reach by uniform own reach. Report their ESS.
4. **Six matched fits.** Two initialisation/sampling seeds × three arms, with
   identical initial weights within seed. Standard architecture, Adam learning
   rate 0.003, minibatch 2,048 and candidate budgets 2,500/5,000/10,000/20,000.
   All arms use objective-mass sampling. Stable information-set hashing reserves
   5% for validation and a separate 5% for audit, leaving 90% for fitting; the
   same information set has the same partition in every arm. Each fit selects
   the minimum replay-validation weighted KL, breaking ties toward fewer
   updates. Exports are frozen before audit/query diagnostics are inspected.
   No all-replay refit, seed selection or architecture intervention is mixed in.
   Report weighted KL/action L1, streets, replay frequencies and exact-query
   coverage. Direct replay-target versus exact-target diagnostics separate
   collection error from neural fitting error, explicitly reporting infinite
   KL where empirical targets have zeros. Fresh queries can revisit training information sets, so training,
   validation and untouched audit query metrics are explicitly separated.
5. **Fresh paired games.** Compare B against A and compare their performance
   against Fell Omen 2. C is the correctness/variance reference, not an additional
   tournament. Each shared deal group comprises 12 hands: two matched fitting
   seeds, three matchups per seed, seats swapped. Average seed results within
   each deal group before uncertainty calculation. FO2 comparisons share cards
   and action streams, and are differenced within the group.

The excluded 10,000-group pilot selects 100,000–400,000 confirmation groups,
targeting estimated 80% power for 2 bb/100. Both tests receive 97.5% intervals
(Bonferroni familywise alpha 5%). The report flags a binding sample cap and the
estimated detectable effect. The chosen count is never lowered to fit remaining
time. Insufficient time produces an incomplete/failed job with saved fits,
pilot and planning results; it does not produce a confirmatory success.

Intervals condition on these fixed snapshots, one collected dataset and two
fitting seeds. They do not measure uncertainty over independent training runs.
Two tests are predeclared; audit cells and absolute FO2 results are descriptive.

## Compute and safeguards

- Google Batch, one `c4-standard-16`, eight collection/evaluation workers, eight
  fitting threads, 200 GB disk, CPU only, zero automatic job retries.
- Expected approximately **3–4 hours**, potentially **6–8 hours** for a larger
  confirmation sample. These are planning estimates, not measured guarantees.
- Nine-hour coordinator budget inside a ten-hour Batch task limit. Exact,
  collection, fitting and evaluation guards are respectively 20 minutes,
  two hours, two hours and six hours, subject to the remaining coordinator budget.
- Immutable source archive and manifest; source policies pinned by SHA256;
  recovery metadata verified against its manifest and matching policy/config.
  Regret and calibration model hashes are recorded. Source files are read-only.
- Partial reports and completed exports publish periodically; mandatory final
  upload uses the existing retried storage transfer. Fresh replay remains on
  scratch disk and is not uploaded. Batch releases the VM and disk.

Inspect ESS and exact-target errors first. A lower supervised error plus a
positive paired-game result supports a prospective collection correction.
Large correction variance or an inconclusive interval calls for more evidence,
not a claim that the defect is harmless. This experiment does not test the
separate issue of adaptive sampling in cumulative-regret supervision.

## Build or submit

From any terminal:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-policy-reach-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_policy_reach_batch.py \
  --run-name "$RUN" --output "outputs/$RUN-launch" --execute
```

Omit `--execute` to build an offline review bundle only. Submission snapshots
the current local package code; committing/pushing is a separate operation.
The job runs independently of the terminal after submission.

```bash
gcloud batch jobs list --project=clever-overview-399515 --location=europe-west1 \
  --filter='name~hulhe-policy-reach' --format='table(name.basename(),status.state)'
```

## Analytical files only

Replace the run name, then download this explicit allowlist. No checkpoints,
logs, source archives, replay or individual game journals are selected.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-policy-reach-YYYYMMDD-HHMMSS"
DEST="outputs/$RUN-results"
URI="gs://clever-overview-399515-fhp-escher-results/hulhe/$RUN"
for FILE in cloud_status.json provenance.json summary.json report.md \
  exact/report.json collection/collection.json fit/experiment.json \
  evaluation/manifest.json evaluation/plan.json evaluation/report.json; do
  mkdir -p "$DEST/$(dirname "$FILE")"
  gcloud storage cp "$URI/$FILE" "$DEST/$FILE"
done
```

`summary.json` and `report.md` require all stages to complete. On failure,
download `cloud_status.json` and the reports for stages that reached completion.

## Local validation

`python -m pytest tests/test_policy_reach.py -q` includes exhaustive checks,
production inference parity, real OpenSpiel collection with spawned workers,
six tiny fits, playable reloads, paired games, source preservation, statistical
planning and an offline Batch bundle check. The game smoke uses check/call and
is explicitly nonconfirmatory; it does not claim to benchmark Fell Omen 2.
