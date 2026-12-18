"""All-hand counterfactual *evaluation* of an immutable HULHE strategy.

This is public chance sampling, not equilibrium search.  Both the action
profile and the raw, unnormalised root factor reaches are held fixed.  A
returned regret vector is Q(sigma) - V(sigma); it must never be confused with
the values of a locally reoptimised strategy.

Global hand order is ``search_beliefs.HANDS``.  Values are in big blinds and
include the opponent's supplied factor reach and subsequent action reach,
but exclude the acting player's reach.  The caller owns root-inclusion and
private-deal chance weights.  In particular, no hidden normalisation of the
opponent range occurs here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .rebel_public import PublicBeliefState, board_mask, blocker_mass
from .river_resolving_core import RiverCards
from .search_beliefs import HANDS, HAND_INDEX, rebuild_public
from .search_game import SearchGame


NUM_HANDS = len(HANDS)


@dataclass(frozen=True)
class PublicDecisionTarget:
    """One complete information-state slice at a public decision.

    ``factor_reach`` includes the externally supplied root prefix.
    ``realization_reach`` includes only actions below the root (and card
    compatibility masks), even where a root factor is zero.  Neither includes
    public chance probabilities. ``chance_weight`` is the latter's sampled
    importance weight, for an estimator that sums over sampled public nodes.
    A conditional information-state regression under fixed public sampling
    can instead absorb this time-independent factor in its state weighting;
    the caller must specify that objective. ``action_values`` and
    ``advantages`` themselves do not include the prefix chance weight.
    Illegal action columns and board-incompatible hand rows are zero.
    """

    pbs: PublicBeliefState
    policy: np.ndarray
    action_values: np.ndarray
    advantages: np.ndarray
    values: np.ndarray
    factor_reach: np.ndarray
    realization_reach: np.ndarray
    chance_weight: float
    # Both players' action-child counterfactual values. For the nonacting
    # player these already include the acting opponent's action reach.
    all_action_values: np.ndarray | None = None

    @property
    def actor(self):
        return self.pbs.actor

    @property
    def own_reach(self):
        return self.factor_reach[self.actor]

    @property
    def opponent_reach(self):
        return self.factor_reach[1 - self.actor]


@dataclass(frozen=True)
class PublicSupervisionResult:
    root_pbs: PublicBeliefState
    root_values: np.ndarray
    root_factor_reach: np.ndarray
    targets: tuple[PublicDecisionTarget, ...]
    diagnostics: dict


@dataclass
class _Node:
    state: object
    board: tuple
    pbs: PublicBeliefState | None = None
    kind: str = "terminal"
    children: list = field(default_factory=list)
    policy: np.ndarray | None = None
    folded: bool = False


def _readonly(array):
    array.flags.writeable = False
    return array


def _validated_factors(factors, board):
    factors = np.array(factors, dtype=np.float64, copy=True)
    if (factors.shape != (2, NUM_HANDS) or not np.isfinite(factors).all()
            or (factors < 0).any()):
        raise ValueError("Expected finite nonnegative raw factor reaches of shape (2,1326)")
    # A nonzero board-colliding entry is almost always a wrong hand indexing
    # convention. Do not silently repair it and disguise an integration bug.
    if np.any(factors[:, ~board_mask(board)]):
        raise ValueError("Root factor reaches must exclude board-colliding hands")
    return _readonly(factors)


def _validated_policy(result, pbs):
    result = np.array(result, dtype=np.float64, copy=True)
    if (result.shape != (NUM_HANDS, 3) or not np.isfinite(result).all()
            or (result < 0).any()):
        raise ValueError("Frozen policy must return finite nonnegative (1326,3) probabilities")
    illegal = [a for a in range(3) if a not in pbs.legal]
    if np.any(result[:, illegal]):
        raise ValueError("Frozen policy assigns probability to an illegal action")
    valid = pbs.valid_hands
    if not np.allclose(result[valid].sum(1), 1., rtol=1e-7, atol=1e-10):
        raise ValueError("Frozen policy must normalize every compatible hand, including zero-reach hands")
    if np.any(result[~valid]):
        raise ValueError("Frozen policy must mask board-colliding hands")
    return _readonly(result)


class _Evaluator:
    def __init__(self, pbs, policy, factors, *, chance_mode, river_samples, rng,
                 collect_decisions, record_filter, on_decision, policy_batch_size, max_nodes,
                 check, game):
        if pbs.phase not in ("decision", "chance") or len(pbs.board) not in (4, 5):
            raise ValueError("Public supervision starts at a turn/river decision or turn-to-river chance")
        if pbs.phase == "chance" and len(pbs.board) != 4:
            raise ValueError("Only the public river-card chance boundary is supported")
        if chance_mode not in ("sample", "enumerate"):
            raise ValueError("chance_mode must be 'sample' or 'enumerate'")
        if type(river_samples) is not int or river_samples < 1:
            raise ValueError("river_samples must be a positive integer")
        if type(policy_batch_size) is not int or policy_batch_size < 1:
            raise ValueError("policy_batch_size must be a positive integer")
        if type(max_nodes) is not int or max_nodes < 1:
            raise ValueError("max_nodes must be a positive integer")
        self.root_pbs = pbs
        self.factors = _validated_factors(factors, pbs.board)
        self.policy = policy
        self.chance_mode, self.river_samples, self.rng = chance_mode, river_samples, rng
        self.collect_decisions, self.record_filter = collect_decisions, record_filter
        self.on_decision = on_decision
        self.policy_batch_size, self.max_nodes, self.check = policy_batch_size, max_nodes, check
        self.game = SearchGame() if game is None else game
        self.nodes, self.decisions, self.targets = [], [], []
        self.kernels = {}
        self.chance_draws = self.chance_nodes = self.policy_calls = 0
        self.root = self._build(pbs.public_state(self.game), tuple(pbs.board))
        self._policies()

    def _build(self, state, board, *, folded=False):
        self.check()
        if len(self.nodes) >= self.max_nodes:
            raise RuntimeError("Public supervision exceeded max_nodes; no partial labels are returned")
        node = _Node(state, board, folded=folded)
        self.nodes.append(node)
        if state.is_terminal():
            if not folded and len(board) != 5:
                raise ValueError("Showdown before the river is unsupported")
            return node
        # Metadata uses an innocuous full-support range. The snapshot callback
        # must be an information-state strategy, never a range-dependent solver.
        # In particular, zero actual reach never prevents counterfactual queries.
        node.pbs = PublicBeliefState.from_state(state)
        if state.is_chance_node():
            if len(board) != 4:
                raise ValueError("Unexpected public chance event")
            node.kind = "chance"
            self.chance_nodes += 1
            available = np.asarray([c for c in range(52) if c not in board])
            if self.chance_mode == "enumerate":
                cards, weights = available, np.full(len(available), 1. / 44.)
            else:
                # Sampling with replacement makes every draw independently
                # uniform over public-available cards. For each private pair,
                # four additional cards are blocked: (1/44)/(1/48) = 48/44.
                draws = self.rng.choice(available, size=self.river_samples, replace=True)
                cards, counts = np.unique(draws, return_counts=True)
                weights = counts * (48. / (44. * self.river_samples))
                self.chance_draws += self.river_samples
            for card, weight in zip(cards, weights, strict=True):
                new_board = board + (int(card),)
                dummy = tuple(c for c in range(52) if c not in new_board)[:4]
                child = rebuild_public(self.game, node.pbs.public_history + (0.,),
                                       new_board, (dummy[:2], dummy[2:]))
                node.children.append((float(weight), self._build(child, new_board)))
            return node
        node.kind = "decision"
        self.decisions.append(node)
        for action in node.pbs.legal:
            node.children.append((action, self._build(state.child(action), board,
                                                      folded=action == 0)))
        return node

    def _policies(self):
        batched = getattr(self.policy, "many_policies", None)
        for offset in range(0, len(self.decisions), self.policy_batch_size):
            self.check()
            nodes = self.decisions[offset:offset + self.policy_batch_size]
            if batched is not None:
                values = list(batched([node.pbs for node in nodes]))
                self.policy_calls += 1
                if len(values) != len(nodes):
                    raise ValueError("many_policies returned the wrong number of public strategies")
            else:
                values = [self.policy(node.pbs) for node in nodes]
                self.policy_calls += len(nodes)
            for node, value in zip(nodes, values, strict=True):
                node.policy = _validated_policy(value, node.pbs)

    def _terminal(self, node, reaches):
        value = np.zeros((2, NUM_HANDS), dtype=np.float64)
        if node.folded:
            payoff = np.asarray(node.state.returns(), dtype=np.float64) / 100.
            for player in (0, 1):
                value[player] = payoff[player] * blocker_mass(reaches[1-player], node.board)
            return value
        if node.board not in self.kernels:
            cards = RiverCards(node.board)
            indices = np.asarray([HAND_INDEX[tuple(hand)] for hand in cards.hands])
            self.kernels[node.board] = cards, indices
        cards, indices = self.kernels[node.board]
        spent = node.state._spent()
        if spent[0] != spent[1]:
            raise ValueError("Unmatched showdown contributions")
        stake = float(spent[0]) / 100.
        for player in (0, 1):
            value[player, indices] = stake * cards.showdown(reaches[1-player, indices])
        return value

    def _visit(self, node, plans, chance_weight):
        self.check()
        reaches = self.factors * plans
        if node.kind == "terminal":
            return self._terminal(node, reaches)
        if node.kind == "chance":
            result = np.zeros((2, NUM_HANDS), dtype=np.float64)
            for weight, child in node.children:
                next_plans = plans * board_mask(child.board)[None, :]
                result += weight * self._visit(child, next_plans, chance_weight * weight)
            return result
        actor, policy = node.pbs.actor, node.policy
        action_values = np.zeros((NUM_HANDS, 3), dtype=np.float64)
        all_action_values = np.zeros((2, NUM_HANDS, 3), dtype=np.float64)
        result = np.zeros((2, NUM_HANDS), dtype=np.float64)
        for action, child in node.children:
            next_plans = plans.copy()
            next_plans[actor] *= policy[:, action]
            child_value = self._visit(child, next_plans, chance_weight)
            all_action_values[:, :, action] = child_value
            action_values[:, action] = child_value[actor]
            result[actor] += policy[:, action] * child_value[actor]
            # The acting opponent's policy was already applied to its reach.
            result[1-actor] += child_value[1-actor]
        if (self.collect_decisions or self.on_decision is not None) and (
                self.record_filter is None or self.record_filter(node.pbs)):
            advantages = np.zeros_like(action_values)
            legal = list(node.pbs.legal)
            advantages[:, legal] = action_values[:, legal] - result[actor, :, None]
            target = PublicDecisionTarget(
                node.pbs, policy, _readonly(action_values), _readonly(advantages),
                _readonly(result[actor].copy()), _readonly(reaches),
                _readonly(plans.copy()), float(chance_weight), _readonly(all_action_values))
            if not np.isfinite(target.action_values).all() or not np.isfinite(target.advantages).all():
                raise FloatingPointError("Nonfinite public counterfactual supervision")
            if self.on_decision is not None:
                self.on_decision(target)
            if self.collect_decisions:
                self.targets.append(target)
        return result

    def run(self):
        plans = np.broadcast_to(board_mask(self.root_pbs.board), (2, NUM_HANDS)).astype(np.float64).copy()
        values = self._visit(self.root, plans, 1.)
        if not np.isfinite(values).all() or any(not np.isfinite(t.advantages).all() for t in self.targets):
            raise FloatingPointError("Nonfinite public supervision; no partial labels are returned")
        return PublicSupervisionResult(self.root_pbs, _readonly(values), self.factors,
            tuple(self.targets), dict(nodes=len(self.nodes), decisions=len(self.decisions),
                recorded_decisions=len(self.targets), policy_calls=self.policy_calls,
                policy_hand_rows=sum(int(n.pbs.valid_hands.sum()) for n in self.decisions),
                river_boards=len(self.kernels), chance_nodes=self.chance_nodes,
                chance_draws=self.chance_draws, chance_mode=self.chance_mode,
                river_samples=self.river_samples, value_units="big_blinds",
                value_semantics="unnormalised_current_strategy_counterfactual_sum"))


def evaluate_public_subtree(pbs: PublicBeliefState, policy: Callable, factor_reach,
                            *, chance_mode="sample", river_samples=1, rng=None,
                            collect_decisions=True, record_filter=None, on_decision=None,
                            policy_batch_size=16, max_nodes=20000,
                            check=lambda: None, game=None):
    """Evaluate complete native turn/river betting under a frozen policy.

    ``policy(pbs)`` returns all 1,326 native-action probability rows. It must
    depend only on the public history and each own hand; it must not optimise
    against ``pbs.reach``. An optional ``many_policies(pbss)`` method batches
    public positions. All policy queries complete before any value backup.

    At turn chance boundaries, sample river cards uniformly from all 48 cards
    not on the board, with replacement, and apply 48/44 importance correction
    after card removal. ``chance_mode='enumerate'`` sums all 48 at weight 1/44
    and gives exact continuation values. River betting is always fully
    enumerated; no game abstraction, best response, or equilibrium solving is
    performed. Root selection/private-deal probabilities are the caller's
    responsibility. ``factor_reach`` is mandatory to avoid inadvertently
    substituting the PBS's normalised ranges for raw counterfactual reaches.

    ``on_decision(target)`` streams completed decision slices in postorder;
    set ``collect_decisions=False`` to avoid retaining them. The caller must
    discard streamed updates if the evaluation raises: callback side effects
    cannot be rolled back here. Structural/policy validation precedes backup.
    """
    return _Evaluator(pbs, policy, factor_reach, chance_mode=chance_mode,
        river_samples=river_samples, rng=np.random.default_rng() if rng is None else rng,
        collect_decisions=collect_decisions, record_filter=record_filter,
        on_decision=on_decision,
        policy_batch_size=policy_batch_size, max_nodes=max_nodes, check=check,
        game=game).run()
