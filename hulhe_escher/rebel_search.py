"""Full-hand, complete-current-street ReBeL search for native limit Hold'em.

Search has its own signed Linear CFR tables; none are UCV regret increments.
``iterations`` counts alternating single-player updates, not two-player rounds.
The caller supplies frozen value/policy snapshots for the duration of a solve.

The default is the practical CFR-AVG modification from ReBeL Appendix I,
extended to linear weights and poker card removal by differencing UNNORMALIZED
counterfactual leaf values. This empirical modification does not inherit the
exact-subgame CFR-AVG theorem. ``cfr_d`` is available as a reference algorithm.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np

from .range_search import HandKernel
from .search_beliefs import HANDS, SearchBudgetExpired
from .rebel_public import PublicBeliefState, blocker_mass, public_state


H = len(HANDS)


class IncompleteSearch(SearchBudgetExpired):
    """No training labels may be accepted from an unfinished solve."""


@dataclass(frozen=True)
class SearchConfig:
    # 1,024 is this experiment's budget, not a claimed published HUNL setting.
    iterations: int = 1024
    warm_start_iterations: int = 15
    algorithm: str = "cfr_avg"
    max_nodes: int = 4096
    value_batch_size: int = 32

    def __post_init__(self):
        if type(self.iterations) is not int or self.iterations < 2 or self.iterations % 2:
            raise ValueError("Search requires a positive even number of alternating updates")
        if type(self.warm_start_iterations) is not int or self.warm_start_iterations < 0:
            raise ValueError("Invalid warm-start iteration count")
        if self.algorithm not in ("cfr_avg", "cfr_d"):
            raise ValueError("Unknown ReBeL search algorithm")
        if any(type(x) is not int or x < 1 for x in (self.max_nodes, self.value_batch_size)):
            raise ValueError("Invalid search resource bound")


@dataclass(frozen=True)
class PolicyTarget:
    pbs: PublicBeliefState
    policy: np.ndarray  # H x 3; native action columns, zero outside legal set.


@dataclass(frozen=True)
class SolveResult:
    root_pbs: PublicBeliefState
    root_values: np.ndarray
    policy_targets: tuple[PolicyTarget, ...]
    sampled_profile: dict
    sampled_belief_profile: dict
    sampled_iteration: int
    diagnostics: dict

    @property
    def value_target(self):
        return self.root_values


def context(pbs):
    return pbs.actor, tuple(pbs.board), tuple(pbs.public_history)


def linear_cfv_difference(current, previous, total_weight, previous_weight):
    """Recover an increment from weighted *unnormalized* CFV averages.

For a fixed payoff operator K and opponent realization plans r, this returns
K r_t exactly. Differencing conditional EVs before opponent-mass conversion
does not have that property.
"""
    weight = float(total_weight) - float(previous_weight)
    if weight <= 0 or previous_weight < 0:
        raise ValueError("Counterfactual averages need increasing nonnegative weight")
    current = np.asarray(current, dtype=np.float64)
    previous = np.asarray(previous, dtype=np.float64)
    return (float(total_weight) * current - float(previous_weight) * previous) / weight


def regret_matching(regrets, legal, valid):
    """Signed RM, with the exact-BR warm-start zero-regret tie convention.

Brown/Sandholm (2016), Appendix footnote 3, selects the sole nonnegative
action when no positive regrets exist. We split exact nonnegative ties.
If all regrets are negative, ordinary uniform fallback is used.
"""
    result = np.zeros_like(regrets, dtype=np.float64)
    positive = np.maximum(regrets[:, legal], 0.)
    mass = positive.sum(axis=1)
    fallback = regrets[:, legal] >= 0
    fallback_mass = fallback.sum(axis=1)
    empty = fallback_mass == 0
    fallback[empty] = True
    fallback_mass[empty] = len(legal)
    probabilities = fallback / fallback_mass[:, None]
    np.divide(positive, mass[:, None], out=probabilities, where=mass[:, None] > 0)
    result[:, legal] = probabilities
    result[~valid] = 0.
    return result


@dataclass
class _Node:
    state: object
    pbs: PublicBeliefState
    key: tuple
    kind: str
    legal: tuple = ()
    children: dict = field(default_factory=dict)
    folder: int | None = None
    default: np.ndarray | None = None
    regrets: np.ndarray | None = None
    strategy_sum: np.ndarray | None = None
    updates: int = 0


class _Search:
    def __init__(self, pbs, value_evaluator, policy_initializer, config, rng, deadline, game):
        if pbs.phase != "decision":
            raise ValueError("Search roots must be betting decisions")
        self.root_pbs, self.value_evaluator = pbs, value_evaluator
        self.policy_initializer, self.config = policy_initializer, config
        self.rng, self.deadline = rng, deadline
        self.valid = np.asarray(pbs.valid_hands, dtype=bool)
        self.reach = np.array(pbs.reach, dtype=np.float64, copy=True)
        self.board = tuple(pbs.board)
        self.kernel = HandKernel(self.board) if len(self.board) == 5 else None
        self.nodes, self.decisions, self.leaves = [], [], []
        self.belief_completions = self.value_queries = 0
        self.root = self._build(public_state(pbs, game), self.reach, folder=None)
        self.current = {n.key: n.default.copy() for n in self.decisions}
        self.player_updates = [0, 0]
        self.average_weight = np.zeros(2, dtype=np.float64)
        self.value_weight = np.zeros(2, dtype=np.float64)
        self.value_sum = np.zeros((2, H), dtype=np.float64)
        self.previous_leaf_cfv = [{}, {}]
        self.previous_leaf_weight = np.zeros(2, dtype=np.float64)
        self.sampled_profile = self.sampled_belief_profile = None
        self.sampled_iteration = None
        self.completed_updates = 0
        self.sample_weight = 0.
        self.warm = config.warm_start_iterations if policy_initializer is not None else 0
        self._initialize()

    def _check(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise IncompleteSearch("ReBeL search deadline: complete iteration budget not reached")

    def _pbs(self, state, reaches, player=None):
        """Complete only undefined neural beliefs; never change CF reach mass.

When producing player-specific leaf values, preserve the original opponent
factor whenever it has mass. This includes zero-own-reach counterfactuals.
Policy labels at unreachable public nodes use a deterministic root-prior
extension, rather than dropping those public positions.
"""
        factors = np.array(reaches, dtype=np.float64, copy=True)
        completed = False
        for seat in (0, 1):
            if factors[seat].sum() <= 0:
                factors[seat] = self.reach[seat]
                completed = True
        if not np.any((factors[0] > 0) & (blocker_mass(factors[1], self.board) > 0)):
            if player is not None and reaches[1-player].sum() > 0:
                factors[player] = self.valid.astype(float)
                factors[1-player] = reaches[1-player]
            else:
                factors[:] = self.reach
            completed = True
        if completed:
            self.belief_completions += 1
        return PublicBeliefState.from_state(state, factors)

    def _initial_policy(self, pbs):
        if self.policy_initializer is None:
            rows = np.zeros((H, 3), dtype=np.float64)
            rows[:, pbs.legal] = 1. / len(pbs.legal)
        else:
            function = getattr(self.policy_initializer, "policy", self.policy_initializer)
            rows = np.asarray(function(pbs), dtype=np.float64).copy()
            if rows.shape != (H, 3) or not np.isfinite(rows).all() or (rows < 0).any():
                raise ValueError("Policy initializer must return finite nonnegative H x 3 rows")
            illegal = [a for a in range(3) if a not in pbs.legal]
            rows[:, illegal] = 0.
        mass = rows.sum(axis=1)
        if (mass[self.valid] <= 0).any():
            raise ValueError("Policy initializer has an empty compatible-hand row")
        rows /= np.where(mass > 0, mass, 1.)[:, None]
        rows[~self.valid] = 0.
        return rows

    def _build(self, state, reaches, folder):
        self._check()
        if len(self.nodes) >= self.config.max_nodes:
            raise IncompleteSearch("Full native betting tree exceeds max_nodes")
        pbs = self._pbs(state, reaches)
        kind = "terminal" if state.is_terminal() else "leaf" if state.is_chance_node() else "decision"
        node = _Node(state, pbs, context(pbs), kind, folder=folder)
        self.nodes.append(node)
        if kind == "terminal":
            if folder is None and len(self.board) != 5:
                raise ValueError("Non-river showdown at a current-street boundary")
            return node
        if kind == "leaf":
            if tuple(pbs.board) != self.board:
                raise ValueError("Current-street search crossed public chance")
            self.leaves.append(node)
            return node
        if tuple(pbs.board) != self.board:
            raise ValueError("Current-street search crossed a betting round")
        node.legal = tuple(state.legal_actions())
        if node.legal != tuple(pbs.legal):
            raise ValueError("PBS/native legal actions disagree")
        node.default = self._initial_policy(pbs)
        node.regrets = np.zeros((H, 3), dtype=np.float64)
        node.strategy_sum = np.zeros((H, 3), dtype=np.float64)
        self.decisions.append(node)
        for action in node.legal:
            child_reaches = reaches.copy()
            child_reaches[pbs.actor] *= node.default[:, action]
            node.children[action] = self._build(state.child(action), child_reaches,
                                                pbs.actor if action == 0 else None)
        return node

    def _propagate(self, profile):
        reaches, own_plans = {}, {}
        def walk(node, plans):
            self._check()
            own_plans[node.key] = plans
            reaches[node.key] = self.reach * plans
            if node.kind == "decision":
                for action, child in node.children.items():
                    next_plans = plans.copy()
                    next_plans[node.pbs.actor] *= profile[node.key][:, action]
                    walk(child, next_plans)
        walk(self.root, np.tile(self.valid, (2, 1)).astype(float))
        return reaches, own_plans

    def _average(self):
        profile = {}
        for node in self.decisions:
            mass = node.strategy_sum.sum(axis=1)
            profile[node.key] = np.divide(node.strategy_sum, mass[:, None],
                out=node.default.copy(), where=mass[:, None] > 0)
        return profile

    def _add_average(self, player, profile, own_plans, weight):
        for node in self.decisions:
            if node.pbs.actor == player:
                node.strategy_sum += weight * own_plans[node.key][player, :, None] * profile[node.key]
        self.average_weight[player] += weight

    def _leaf_values(self, player, reaches):
        result = {}
        # Accept either the frozen snapshot or its bound ``values`` method.
        # The latter is the public collector API; recover its batch interface
        # to evaluate every leaf in the same immutable neural forward pass.
        batched = getattr(self.value_evaluator, "many_values", None)
        if batched is None and getattr(self.value_evaluator, "__name__", None) == "values":
            batched = getattr(getattr(self.value_evaluator, "__self__", None), "many_values", None)
        for start in range(0, len(self.leaves), self.config.value_batch_size):
            self._check()
            batch = self.leaves[start:start+self.config.value_batch_size]
            pbss = [self._pbs(n.state, reaches[n.key], player) for n in batch]
            if batched is not None:
                predictions = np.asarray(batched(pbss), dtype=np.float64)
            else:
                function = getattr(self.value_evaluator, "values", self.value_evaluator)
                predictions = np.asarray([function(pbs) for pbs in pbss], dtype=np.float64)
            if predictions.shape != (len(batch), 2, H) or not np.isfinite(predictions).all():
                raise ValueError("Value evaluator must return finite (2,1326) per PBS")
            for node, values in zip(batch, predictions):
                result[node.key] = values[player] * blocker_mass(reaches[node.key][1-player], self.board)
            self.value_queries += len(batch)
        return result

    def _terminal(self, node, player, reaches):
        if node.folder is not None:
            spent = node.pbs.contributions
            payoff = (-spent[player] if node.folder == player else spent[1-player]) / 100.
            return payoff * blocker_mass(reaches[1-player], self.board)
        return self.kernel.showdown(reaches[1-player], player=player, spent=node.pbs.contributions)

    def _backup(self, player, profile, reaches, leaves, *, best_response=False):
        deltas, action_values = {}, {}
        def walk(node):
            self._check()
            if node.kind == "terminal":
                return self._terminal(node, player, reaches[node.key])
            if node.kind == "leaf":
                return leaves[node.key]
            q = np.stack([walk(node.children[a]) for a in node.legal], axis=1)
            if node.pbs.actor == player:
                value = q.max(axis=1) if best_response else (q * profile[node.key][:, node.legal]).sum(axis=1)
                delta = np.zeros((H, 3), dtype=np.float64)
                delta[:, node.legal] = q - value[:, None]
                deltas[node.key] = delta
                action_values[node.key] = q
                return value
            # Opponent action reach was already multiplied on the forward pass.
            return q.sum(axis=1)
        return walk(self.root), deltas, action_values

    def _conditional(self, values, player):
        mass = blocker_mass(self.reach[1-player], self.board)
        return np.divide(values, mass, out=np.zeros_like(values), where=mass > 0)

    def _initialize(self):
        reaches, plans = self._propagate(self.current)
        if not self.warm:
            return
        # Appendix J explicitly scales exact-BR substitute regrets by 15.
        # For this alternating Linear-CFR adaptation, the initial policy/value
        # average represents virtual weights 1..15 (mass 120), while each
        # player's next real update has weight 16. Regret scale remains 15;
        # this is a specified weighted warm-start convention, not a claim
        # that these tables equal 15 actual linear-weighted CFR updates.
        warm_weight = self.warm * (self.warm + 1) / 2.
        for player in (0, 1):
            self._add_average(player, self.current, plans, warm_weight)
            leaf_cfv = self._leaf_values(player, reaches)
            # Exact information-set BR: max only over this player's actions,
            # summing opponent outcomes before optimizing each private hand.
            _, regrets, _ = self._backup(player, self.current, reaches, leaf_cfv, best_response=True)
            for node in self.decisions:
                if node.pbs.actor == player:
                    node.regrets[:] = self.warm * regrets[node.key]
            value, _, _ = self._backup(player, self.current, reaches, leaf_cfv)
            self.value_sum[player] = warm_weight * self._conditional(value, player)
            self.value_weight[player] = warm_weight
            self.previous_leaf_cfv[player] = leaf_cfv
            self.previous_leaf_weight[player] = warm_weight
        self.current = {n.key: regret_matching(n.regrets, n.legal, self.valid) for n in self.decisions}

    def step(self):
        """One complete alternating update; results remain private until solve returns."""
        self._check()
        player = self.completed_updates % 2
        weight = float(self.warm + self.player_updates[player] + 1)
        reaches, plans = self._propagate(self.current)
        # The average of each player comprises precisely the realization plans
        # faced by its opponent. Adding the opponent BEFORE this backup makes
        # CFV finite differences isolate the current opponent policy exactly.
        self._add_average(1-player, self.current, plans, weight)
        average = self._average()
        if self.config.algorithm == "cfr_avg":
            average_reaches, _ = self._propagate(average)
            mean_leaf = self._leaf_values(player, average_reaches)
            total = self.average_weight[1-player]
            before = self.previous_leaf_weight[player]
            leaves = {key: linear_cfv_difference(value,
                self.previous_leaf_cfv[player].get(key, np.zeros(H)), total, before)
                for key, value in mean_leaf.items()}
        else:
            mean_leaf = None
            leaves = self._leaf_values(player, reaches)
        value, deltas, _ = self._backup(player, self.current, reaches, leaves)
        expected = {n.key for n in self.decisions if n.pbs.actor == player}
        if set(deltas) != expected or not np.isfinite(value).all() or any(
                not np.isfinite(delta).all() for delta in deltas.values()):
            raise FloatingPointError("Incomplete or nonfinite all-hand CFR update")
        self._check()
        # Sample complete alternating rounds, at the second backup: p0's new
        # strategy and p1's preceding strategy are exactly the two realization
        # plans inserted in the averages during this pair of updates. Sampling
        # arbitrary half-steps would not match the maintained average profile.
        if player == 1:
            self.sample_weight += weight
            if self.rng.random() < weight / self.sample_weight:
                self.sampled_profile = {key: rows.copy() for key, rows in self.current.items()}
                belief = average if self.config.algorithm == "cfr_avg" else self.current
                self.sampled_belief_profile = {key: rows.copy() for key, rows in belief.items()}
                self.sampled_iteration = self.completed_updates + 1
        for node in self.decisions:
            if node.pbs.actor == player:
                node.regrets += weight * deltas[node.key]
                node.updates += 1
                self.current[node.key] = regret_matching(node.regrets, node.legal, self.valid)
        self.value_sum[player] += weight * self._conditional(value, player)
        self.value_weight[player] += weight
        if mean_leaf is not None:
            self.previous_leaf_cfv[player] = mean_leaf
            self.previous_leaf_weight[player] = total
        self.player_updates[player] += 1
        self.completed_updates += 1

    def finish(self):
        if self.completed_updates != self.config.iterations:
            raise IncompleteSearch("Partial ReBeL solve cannot produce training labels")
        self._check()
        average = self._average()
        reaches, _ = self._propagate(average)
        targets = tuple(PolicyTarget(self._pbs(node.state, reaches[node.key]), average[node.key].copy())
                        for node in self.decisions)
        values = self.value_sum / self.value_weight[:, None]
        values[:, ~self.valid] = 0.
        self._check()
        return SolveResult(self.root_pbs, values, targets, self.sampled_profile,
            self.sampled_belief_profile, self.sampled_iteration,
            dict(algorithm=self.config.algorithm, completed_updates=self.completed_updates,
                 player_updates=list(self.player_updates), warm_start_iterations=self.warm,
                 warm_regret_scale=self.warm, warm_average_weight=self.warm*(self.warm+1)/2.,
                 decision_nodes=len(self.decisions), tree_nodes=len(self.nodes), chance_leaves=len(self.leaves),
                 legal_hand_rows=int(self.valid.sum()), global_hand_rows=H,
                 policy_hand_rows=len(self.decisions)*int(self.valid.sum()),
                 counterfactual_hand_updates=sum(n.updates for n in self.decisions)*int(self.valid.sum()),
                 value_queries=self.value_queries, belief_completions=self.belief_completions,
                 sampled_iteration=self.sampled_iteration, value_weight=self.value_weight.tolist(),
                 average_weight=self.average_weight.tolist(), complete=True))


def solve(pbs, value_evaluator, policy_initializer=None, config=None, rng=None,
          deadline=None, *, game=None):
    """Solve the complete current betting round, returning only complete labels.

``value_evaluator(pbs)`` returns conditional own-seat total-return bb values,
shape (2,1326), including chance-boundary PBSs. ``policy_initializer(pbs)``
returns native action probabilities, shape (1326,3). Both must be frozen for
this call. A deadline, structural limit or invalid prediction raises instead
of returning partial budgets, truncated trees, or fallback training labels.
"""
    config = SearchConfig() if config is None else config
    if isinstance(config, dict):
        config = SearchConfig(**config)
    if not isinstance(config, SearchConfig):
        raise TypeError("config must be SearchConfig or its field dictionary")
    if deadline is not None and not np.isfinite(deadline):
        raise ValueError("deadline must be finite or None")
    rng = np.random.default_rng() if rng is None else rng
    search = _Search(pbs, value_evaluator, policy_initializer, config, rng, deadline, game)
    for _ in range(config.iterations):
        search.step()
    return search.finish()
