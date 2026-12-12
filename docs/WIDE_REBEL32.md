# Wide Precision with ReBeL public-belief training

For the verified P14 recovery of the failed `hulhe-wide-rebel32-20261210-083314`
run, see [the P14-to-P32 continuation](WIDE_REBEL_P14_CONTINUATION.md).

This is a fresh **32-hour** experiment based on `hulhe-wide-precision56`. It
keeps that experiment's wide UCV networks, Precision estimator, twelve-million-row
average-policy replay, and corrected objective-mass grouping. Checkpoints are
**P4, P8, P14, P20, P26, P32**.

The active clock includes UCV collection/fitting **and** the added public-belief
search, data generation and fitting. Export, persistence and evaluation are
reported separately. A completed cycle may overshoot a checkpoint. This gives
the hybrid less ordinary UCV experience than 32 hours of the original recipe.

## What is added

After each complete UCV iteration, eight independent public-belief self-play
episodes use frozen snapshots of the UCV regret models and new public models.
Every street is supported. Each search expands the **entire native current-street
betting tree**, including every legal fixed-limit action and the game's own raise
cap. Folding and river showdowns use exact blocker-aware all-hand payoffs.
Street-ending chance nodes use the learned public-belief value network.

Search uses **1,024 alternating single-player signed Linear CFR updates** (512 per
player), with the practical modified CFR-AVG leaf update described in ReBeL's
appendix. Leaves are re-evaluated at changing average public beliefs every update.
No CFR+ clipping, action pruning, private-hand buckets, sampled-hand-only labels,
or early partial-search acceptance is used. Structural/deadline guards fail the
episode instead of quietly producing a cheaper target.

Every complete search produces:

- A root value vector for **both players and all 1,326 private holdings**, masked
  only by public-board compatibility and compatible opponent mass. Hands with
  zero own reach still receive counterfactual supervision.
- Average-strategy targets for **every internal public decision**, paired with
  that average strategy's induced public belief state.
- One linearly sampled complete alternating round's current strategy and average
  belief strategy, used together for the continuation trajectory.

A new randomly chosen exploration player on each street uses 25% uniform action exploration. The
exploration distribution changes visitation, not Bayesian likelihood updates.
Temporary private hands are used only to sample a trajectory; search and neural
targets never condition on an actual hidden opponent hand.

At a reached street-ending chance state, an independently sampled uniform public
board is solved with the same complete budget. Its all-hand value vector is
importance-corrected into a boundary target. For M publicly unseen cards and k
new cards, the correction is `C(M,k)/C(M-4,k)` times the compatible opponent mass
on the new board divided by its parent mass. The numerator uses the original
unnormalized factor, not the normalized child range. Colliding own-hand rows
contribute zero. A separate posterior draw chooses the actual next street.
This is Monte Carlo sampling of **public chance outcomes**, not substitution of
one guessed opponent hand for a full range. Labels are not clipped.

## Connection to UCV and neural training

Search has local regret tables. Search values are **not** added to UCV's
instantaneous-regret replay: that would use an incompatible target definition.
The current frozen UCV regret-matching strategy instead supplies an all-hand
prior to the public policy model. The prior is an explicit network input and a
log-probability residual connection; the residual output starts at zero. Before
taking that logarithm, the reference mixes 99% UCV strategy with 1% uniform legal
actions. This prevents vanishing probability-MSE gradients when UCV assigns an
action zero probability. It is not a floor on the learned output: the residual
can increase or decrease every legal probability. Stored policy examples and
the explicit network input retain the original frozen UCV prior.

Separate value and policy networks each have six 1,536-unit hidden layers with
GeLU activations and LayerNorm, matching the paper's poker hidden architecture.
The value output has 2×1,326 entries; the policy output has 1,326×3 entries. Inputs
include both complete factor ranges, public cards, action history, contributions,
phase, actor and legal actions. The experiment retains actual card identities
and every private-hand output: suit canonicalization and hand-orbit averaging
are disabled. The existing UCV encoder is unchanged.
The three flop cards are encoded as an unordered set; turn and river retain
their distinct slots. Changing the deal order of the same flop cannot change
public-model predictions.

Each cycle performs 32 value and 32 policy updates, minibatching eight public
positions per update. Value loss is Huber; policy loss is probability MSE. Adam
uses learning rate 0.0003 and gradient clipping at 10. FIFO replay retains 2,048
value roots and 8,192 public policy positions. Every sampled root supervises its
complete compatible-hand vector, with compatible opponent mass weights and no
own-reach suppression. These are **additional** networks and replay, not a change
to the established wide UCV architecture or replay capacity.

## Fidelity and explicit adaptations

The implementation follows the [ReBeL paper and appendices](https://arxiv.org/html/2007.13544v2)
and checks the [official released implementation](https://github.com/facebookresearch/rebel).
The released repository contains Liar's Dice, not the original poker system.
This experiment is therefore a documented UCV/ReBeL hybrid, not an exact binary
reproduction of the authors' unreleased poker training run.

The exact-BR warm start uses the simplified warm-start construction cited in
ReBeL Appendix J: regret `15 × (BR action value − best BR action value)`, with the
zero-regret maximizing tie convention. Linear average-policy warm mass is
`1+…+15=120`. It is not a policy-proportional pseudo-regret initializer.

For linear CFR-AVG with card removal, the implementation differences weighted
**unnormalized counterfactual** leaf values. This reduces exactly to the current
opponent reach under a fixed terminal payoff operator, a tested identity.
Separate player clocks and complete-round trajectory sampling avoid mixing
half-step average profiles. ReBeL itself identifies the modified poker CFR-AVG
construction as a practical method without the exact-subgame theorem's guarantee.
No safety or equilibrium guarantee is claimed here.

UCV-prior conditioning and log-reference smoothing, the public-chance importance estimator, public-root replay
capacities, finite neural-update allocation and 1,024-update search budget are
explicit experiment choices. The paper's verified 1,024 setting is for Liar's
Dice; it is not represented here as the published poker search count. Production
value networks start randomly initialized; river terminal supervision bootstraps
earlier streets through repeated online generations. Smoke models use zero value
outputs for deterministic checks. All training starts fresh.

The paper used a 12-million-public-position circular replay and 1,024-position
minibatches, with hundreds of GPUs generating data. Those resource settings are
not reproduced on this CPU VM: the bounded replay and eight-position batches
above are explicit resource adaptations. They retain complete hand supervision
and full searches, but they may limit learning; matching the paper's mechanisms
does not imply matching its final strength. Its learning-rate decay threshold
(800 epochs of 2.56 million public examples) is far beyond this run's budget.

## Exports, evaluations and recovery

Each checkpoint exports `Pxx.ucv.pkl`, the ordinary corrected UCV average policy,
and `Pxx.rebel.pt`, the learned range-conditioned public policy. The latter runs
**without online search** in this experiment's playing-strength evaluation, so
the comparison measures a training-derived deployment change rather than an
extra inference-time search budget. It reconstructs public ranges from its own
deployed strategy, assumes that strategy for opponent likelihoods, and observes
only its own hole cards. This opponent model is not a claim of safe resolving.

The primary test is learned P32 versus the same run's UCV-only P32. Secondary
tests compare adjacent learned checkpoints and each learned checkpoint against
Fell Omen 2. The 11 secondary intervals use Bonferroni alpha 0.05/11. Each test
excludes an independent 1,000-group pilot, then fixes a 10,000–1,000,000-group
confirmation sample, targeting 80% estimated power for 2 bb/100. A group contains
two games with the same deal and swapped seats. The selected sample is never
shrunk to fit time or stopped upon significance. Insufficient throughput or a
wide interval is reported as inconclusive. This does not measure training-seed
uncertainty, and the same-run UCV comparison is not an isolated causal ablation
against an independently trained 32-hour baseline.

Full checkpoints include both branches' models, optimizer moments, replay,
private RNGs, UCV actors, active-time accounting and completed labels. A fresh
process restores all of these and checks exact exported model weights and public
policy predictions before cloud publication. All six policies and joint states
are preserved in cloud storage. Only the latest full state remains on the VM
after its verified successor is uploaded, preventing six large replay copies
from filling the boot disk. Playable exports alone cannot resume training.

## Run

The launcher prepares an immutable source bundle. `--execute` explicitly submits
one independent Google Batch job in `europe-west1`, project
`clever-overview-399515`, on `c4-standard-16` with 200 GB disk, eight UCV workers,
eight search workers (used sequentially after UCV collection), and eight fitting
threads. Search subprocesses each use one Torch thread. Automatic retries are
disabled. Full-replay and full-search preflights gate startup, with a conservative
joint memory-headroom check. Limits: 44 hours for training stages, 20 hours for
evaluation, 72-hour emergency job ceiling. These are guards, not runtime promises.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher
RUN="hulhe-wide-rebel32-$(date -u +%Y%m%d-%H%M%S)"
python3 tools/launch_rebel32_batch.py \
  --run-name "$RUN" --output "outputs/${RUN}-launch" --execute
```

Prepare without submitting by omitting `--execute`. Submit that exact prepared
bundle later with `--output outputs/NAME-launch --submit-prepared`.

Offline integration check (small budgets, all six labels; not a poker result):

```bash
python3 -m hulhe_escher.rebel32_experiment \
  --output /tmp/hulhe-rebel32-smoke --smoke --skip-evaluation
```

The all-hand UCV priors make playing smoke hands more expensive than ordinary
single-hand inference. To check all twelve evaluation panels locally, allow a
separate, longer budget after the smoke checkpoints complete:

```bash
python3 -m hulhe_escher.rebel32_evaluate \
  --root /tmp/hulhe-rebel32-smoke --output /tmp/hulhe-rebel32-smoke-evaluation \
  --workers 1 --seconds 1800 --smoke
```

The short integrated smoke evaluation can report insufficient time on a laptop.
This never reduces its sample or becomes a playing-strength claim. Production
also measures pilot throughput and can report an inconclusive evaluation if the
planned sample does not fit its wall budget.

Analytical-only download after completion (replace RUN with the actual name):

```bash
RUN="hulhe-wide-rebel32-YYYYMMDD-HHMMSS"
DEST="/Users/lawrenceknight/Documents/deep_cfr_v3/hulhe-ucv-escher/outputs/${RUN}-results"
mkdir -p "$DEST"
gcloud storage rsync --recursive \
  --exclude='(^|/)(recovery|fo2-assets)(/|$)|(^|/)(manifest|latest)\.json$|^(?!.*\.json$).*' \
  "gs://clever-overview-399515-fhp-escher-results/hulhe/$RUN" "$DEST"
```

This includes JSON summaries, learning curves and uncertainty reports, while
excluding model files, replay, source archives, logs and individual-hand journals.
