# Wide P320 range-aware river learning

To recover the failed `hulhe-river-learn-p320-20261210-083250` run from its saved
teacher profiles, use the [recovery experiment](WIDE_P320_RIVER_LEARNING_RESUME.md).
It repairs numerical hand-compatibility handling, validates every regenerated
sample, and reruns fitting and evaluation without repeating teacher generation.

This experiment tests whether richer, full-range river supervision can improve
an existing UCV-ESCHER policy. It freezes Wide P320 from
`hulhe-wide-p248-plus72-20261205-194115` (iteration 9128). It downloads only the
checksum-pinned source manifest and playable policy. It does not resume base
training or download its historical replay.

Preflop, flop and turn use the original policy. On the river, a small auxiliary
network generates action probabilities from public history, board, both inferred
hand ranges, and the queried player's hypothetical hand. Every hand is evaluated
before selecting the actual player's hand. Opponent private cards are never
inputs. Deployment performs range inference and neural inference, not online CFR.
This is a river-local learning extension, not a reproduction of ReBeL or a claim
of safe full-game resolving.

## Locked design

| Component | Specification |
| --- | --- |
| Public-position panel | 2,048 training, 256 validation, 256 untouched audit roots |
| Collection | Frozen P320 self-play; 25% of trajectories use a 10% uniform-action mixture |
| Splitting | Whole suit-canonical flop families; descendants and associated range targets stay together; cross-family transposed full boards excluded before solving |
| Teacher | Two-player CFR+, 4,096 iterations, delayed linear own-reach averaging after iteration 16 |
| Hidden hands/actions | All 1,081 river-board-compatible hands per player, exact blockers, all legal native river actions |
| Network | Context 128, hand representation 64, shared residual 128 layers, GELU and LayerNorm; approximately 497k parameters |
| Control | Same auxiliary network fitted to original P320 policy and conditional-value targets |
| Candidate | Same network fitted to solved river policy and conditional-value targets |
| Replication | Two fixed fitting seeds; matched initial weights across arms; retain both seeds |
| Fitting | Adam 0.0003, gradient clipping 1, policy probability-MSE plus 0.25 pot-scaled value Huber loss |
| Budgets | 5, 10 and 20 epochs; one optimizer update per root per epoch, one supported descendant sampled, all hands weighted by compatible joint marginals |
| Selection | Each arm selects its fitting budget by validation root-balanced policy MSE; audit and game outcomes are not used |
| Deployment | Policy head only; value head is diagnostic and shares the training representation |

The two-seat range factors are inferred from action likelihoods. Exploratory
training roots use the actual generating mixture, not incorrectly unmodified
P320 reaches. Deployment uses exact P320 probabilities for the player's own
pre-river actions and a declared `1e-6` minimum probability, renormalized across
legal actions, for the opponent's P320 likelihood model. At subsequent river
nodes, the player's factor uses its committed learned strategy. Suit
canonicalization transforms public cards, ranges and hypothetical hands together.

Teacher descendants, target values and beliefs are recomputed under the same
exported average strategy. Teacher gap and halfway-to-final changes are reported;
4,096 iterations is a budget, not a convergence guarantee. Failed roots are
reported and halt fitting; roots are never replaced according to whether their
teacher improves on P320. An independent native-payoff/card-blocker gate runs
before generating targets.

## Assessment and confirmation

The audit compares the teacher, imitation controls and candidates on the locked
256-root set. It reports policy/value errors, exact remaining-river values,
response gaps, and improved/regressed counts against blueprint, uniform, strong
and weak fixed opponent ranges. These are local diagnostics. They cannot establish
global exploitability or a full-game safety guarantee.

The primary comparison is **candidate minus original P320 score against Fell Omen
2**, in bb/100. Both fitted seeds and both seat-swapped hands are averaged *within
each independent deal group*, before calculating the standard error. The interval
measures deal-sampling uncertainty for these fixed models, not uncertainty over
future fitting seeds. All arms
share the pre-river deal and action randomness. River action randomness is
integrated exactly. Early folds and declared unsupported-range fallbacks remain
in the sample. Technical failures fail the stage rather than remove difficult
observations. For an exploratory audit prefix with zero own P320 reach, students
fall back to P320 and the recorded generating range is used only for a clearly
labelled diagnostic assessment; no fictitious P320 reach is created. The existing FO2 free-fold-to-check adapter is recorded in provenance.

An excluded 512-group pilot chooses a fixed 10,000–100,000-group confirmation
sample, targeting 80% estimated power for 2 bb/100. The plan uses variance and
measured full-pipeline throughput only, reserving 20% of remaining time. If even
the minimum is unaffordable, the run reports infeasibility. A capped sample reports
its power limitation. There is no significance-based stopping and no guarantee of
a statistically significant result. Incomplete or zero-variance results are not
confirmatory. There is one primary 95% Student interval; direct candidate-versus-
P320 play, the imitation control and candidate-minus-control comparisons are
secondary and descriptive.

## Runtime and Batch launch

Google Batch uses one `c4-standard-16`, a 150 GB disk, eight generation/evaluation
workers (one Torch thread each), and eight Torch threads during fitting. It has no
automatic retry. Planning runtime is **8–16 hours**, subject to actual range
inference throughput. The experiment has a 22-hour guard; the Batch task has a
24-hour emergency ceiling allowing setup and publication. Data, fitting and audit
have 6-, 4- and 2-hour guards respectively, all bounded by the total deadline.

Prepare and inspect a bundle without launching:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-river-learn-p320-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_wide_p320_river_learning.py \
  --run-name "$RUN" --output "outputs/$RUN-launch"
```

To submit a new bundle explicitly, add `--execute` to the launcher command. Use a
new run name/output directory. Launch uploads are create-only, the source archive
is checksum verified, and the output prefix cannot overlap the frozen source.
No additional local process is needed after submission.

A local plumbing smoke run uses a **small test policy** and the check/call fixture
instead of FO2; it retains both fitting seeds but uses four roots and tiny fitting,
teacher and evaluation budgets:

```bash
python3 -m hulhe_escher.river_learning_experiment \
  --policy /absolute/path/to/test-policy.pkl \
  --output outputs/river-learning-smoke --smoke --workers 2
```

Smoke outcomes are never strength evidence. Production refuses any source policy
other than the pinned Wide P320 artifact.

## Artifacts and analysis-only download

The job periodically publishes analytical progress and mandatorily publishes
final results, fitted students and generated target roots. The source P320 model
is not uploaded again. Generated targets remain available for later refitting;
there is no need to download them to analyse this experiment.

The principal files are `experiment/report.json`, `experiment/fits/fits.json`,
`experiment/audit/audit.json`, and `experiment/evaluation/report.json` plus the
pilot and frozen sample plan. Dataset and panel manifests contain generation and
teacher-convergence diagnostics. Raw per-deal JSONL files are analytical data,
but are unnecessary for the first summary.

For a completed run, this explicit allowlist downloads summaries only:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="REPLACE_WITH_JOB_NAME"
DEST="outputs/$RUN-results"
SRC="gs://clever-overview-399515-fhp-escher-results/hulhe/$RUN"
mkdir -p "$DEST"
for FILE in cloud_status.json provenance.json specification.json \
  experiment/report.json experiment/specification.json experiment/game.json \
  experiment/correctness.json experiment/opponent.json \
  experiment/dataset/dataset.json experiment/dataset/panel.json \
  experiment/fits/fits.json experiment/audit/audit.json \
  experiment/evaluation/pilot.json experiment/evaluation/plan.json \
  experiment/evaluation/report.json; do
  mkdir -p "$DEST/$(dirname "$FILE")"
  gcloud storage cp "$SRC/$FILE" "$DEST/$FILE" || break
done
```

This does not download models, generated target pickles, raw deal rows or logs.
For a failed/infeasible run, later-stage files may not exist; start with the cloud
and experiment reports. The final four models are in `experiment/fits/*.pt` and
can be loaded through `RiverLearnedPolicy` with the pinned base policy.
