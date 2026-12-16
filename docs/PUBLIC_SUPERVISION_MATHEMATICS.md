# Public all-hand UCV supervision: probability and target conventions

This experiment evaluates the **frozen current UCV strategies**. It does not
replace continuation values with a newly solved local equilibrium. Dense
private-hand supervision and public sampling are inspired by public-state poker
methods, including ReBeL; this is not a claim to reproduce ReBeL's learning
algorithm or its convergence theorem.

## Fixed public sampling

Within one collection generation, both regret policies and all controls are
frozen. Before the dense turn/river boundary, public actions are sampled
uniformly over legal actions for **both** players, independently of private
holdings, strategies, calibration and opponent ranges. Public cards are drawn
uniformly from cards not already on the board, without conditioning on either
player's private hand. Invalid private assignments contribute zero.

The same proposal is used in every generation. In particular, it is not the
legacy adaptive traverser proposal with a changing opponent-strategy proposal.
The probability of including a public information state is therefore fixed
across training generations. Dense descendants are included by a fixed rule;
neither low strategic reach nor an unfavourable estimated value is a reason to
discard a public branch.

## Internal counterfactual value

Let `x` be a public history, `b` its board-card count, `h` our two-card holding,
and `k` an opponent holding compatible with both `h` and the board. Let
`r_-i(x,k)` be the product of the opponent's strategy probabilities along the
public action prefix. It excludes our action reach, chance probabilities and
the current action. Define the raw internal value

```
F_i(x,h) = sum_k r_-i(x,k) E_sigma[u_i | x,h,k].
M(x) = choose(50-b, 2).
```

No current range-sum normalisation is applied to `F`. At an acting-player node,
`F_i` is the own-hand policy-weighted mixture of child action values. At an
opponent node, each child already contains the action-specific opponent reach;
the parent is the **sum** of these child values. Multiplying by opponent policy
again would double-count it.

At our decision, the regret increment written to replay is

```
delta_i(x,h,a) = [F_i(x,h,a) - sum_b sigma_i(b|x,h) F_i(x,h,b)] / M(x).
```

The usual fixed utility normalisation is applied as well. This is a fixed
information-state scaling of the canonical counterfactual regret: the removed
factor is the chance probability of our own hand and public board, not a
strategy-dependent reach mass. Positive state-specific scaling commutes with
regret matching, positive clipping and scalar discounting. This statement does
not remove neural approximation error or establish a finite-network convergence
guarantee.

## Why labels do not use inverse public visitation probability

The existing regret fitter regresses discounted prior predictions plus an
increment, averaging the loss over observed rows. Its population target is a
**conditional-on-visit** expectation, not an unnormalised sum over all sampled
trajectories. Dividing just the increment by the public visitation probability
would be incorrect for this fitter: absent trajectories are not represented by
zero-target rows.

Under the fixed, hand-independent public proposal, public inclusion is constant
over generations. The all-hand increment above is already a correctly scaled
counterfactual target at each included information state. Inclusion probability
affects the relative regression mass of different states, but not the desired
target at a state. If a compatible opponent holding is sampled for an early
target instead of summed, its contribution is `r_-i(k) * advantage`; averaging
uniform compatible holdings gives exactly `delta`.

The old production objective cannot be combined indiscriminately with these
rows. Legacy targets conditioned on a strategy-weighted opponent visitation
distribution normalise by changing reach mass. A fresh run and one consistent
public-sampling convention avoid mixing those definitions.

## Public-card importance correction

Suppose `d` public cards are dealt as an unordered set. The public proposal
samples from `52-b` cards, while legal real chance conditional on both private
hands samples from `48-b`. Therefore the raw child counterfactual sum is
scattered into the parent hand basis, blocked own holdings receive zero, and
the return is multiplied by

```
choose(52-b,d) / choose(48-b,d).
```

Opponent holdings blocked by the new public cards are absent from the child
sum. Enumerating all public outcomes averages these corrected returns under the
public proposal; sampling outcomes gives the corresponding unbiased estimator.
In particular, a sampled river card at the turn has factor `48/44`, not `1`, and
not an independently normalised current-range factor.

This factor is for **raw** values. If every child had instead been divided by
its own `M(child)` before recursion, the factor would differ. Mixing raw and
normalised conventions is invalid.

## Early-street control variates

For each own hand, a compatible opponent holding can be sampled uniformly
**before the current public action** to construct a cheap baseline from the
existing full-history critic. Multiplying that prediction by `M(x) r_-i(k)`
gives a predictable baseline on the raw-value scale. At an opponent node it also
includes that opponent hand's action probability. It need not equal the true
value to preserve unbiasedness.

For public action `A ~ q`, the corrected action vector is

```
Q_hat(a) = B(a) + 1{A=a} [F_child(A) - B(A)] / q(A).
```

Conditioned on the frozen models, ranges and pre-action baseline randomness,
its expectation is the complete action-value vector. At our node it is mixed
with our policy; at an opponent node its components are summed because opponent
action reach is already included. Recursing this identity propagates the dense
continuation value into earlier decisions. The baseline cannot depend on the
sampled current action or the sampled future continuation.

Critic replay must contain legal fully dealt transitions. Public chance can
sample a card that collides with a particular private holding; it is invalid
to put that hypothetical full history into the native transition replay.

## Average-policy targets

Each policy row stores the current strategy and explicit mass

```
iteration_weight * r_i(x,h),
```

where `r_i` contains only our own prior action probabilities. Fixed public
inclusion and fixed chance factors cancel in the grouped time-average at a
given information state. Opponent reach belongs in counterfactual regrets and
must not be substituted for own reach in policy replay. Zero-own-reach policy
rows have zero mass. Zero-opponent-reach regret rows still have a legitimate
zero increment and the usual discounted prior-regret target.

The explicit row mass must survive reservoir replacement, worker merging,
checkpoint restoration and grouped objective-mass sampling. It must not be
reinterpreted as the outer-iteration identifier.

## Independent checks

`tests/test_public_supervision_estimators.py` compares public chance integration
against exhaustive legal private-deal/chance enumeration on a small deck. It
also integrates every action of the control-variate proposal, checks randomly
chosen imperfect baselines, checks the conditional regression optimum, and
includes negative controls for inverse-visitation label weighting, hidden-hand
dependent sampling, changing public inclusion and current-range normalisation.
These are exact finite-game identities, not assertions that a learned neural
policy must improve against a benchmark.

Relevant primary sources are [Public Chance Sampling CFR (Johanson et al.,
2012)](https://johanson.ca/publications/poker/2012-aamas-pcs/2012-aamas-pcs.pdf),
[variance-reduced MCCFR (Schmid et al., 2019)](https://arxiv.org/abs/1809.03057)
and [ReBeL (Brown et al., 2020)](https://arxiv.org/abs/2007.13544). The first
provides the closest sampling precedent; the second motivates predictable
baseline corrections; ReBeL motivates reusable public-position supervision over
all compatible private hands. The deployed policy in this experiment remains
the learned average UCV policy, without online search.
