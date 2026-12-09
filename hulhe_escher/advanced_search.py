"""Port of the active late-street HUNL P368 search; see docs/WIDE_P320_ADVANCED_SEARCH.md.
Frozen upstream source hashes are recorded in data/advanced_search_origin.json.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, replace
import math
import random
import time
import numpy as np
from .search_beliefs import (BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX, PublicBeliefs, normalise, public_context, SearchBudgetExpired)
from .search_game import decision_view, SearchGame

@dataclass(frozen=True)
class AdvancedSearchConfig:
    seed: int = 20261206
    max_decision_seconds: float = 60.
    early_search_enabled: bool = False
    early_iterations: int = 32768
    early_buckets: int = 128
    early_rollouts: int = 3
    early_min_updates: int = 16
    early_prior_updates: int = 64
    early_max_mixture: float = .8
    early_min_opponent_coverage: float = .5
    range_floor: float = 1e-6
    policy_cache_size: int = 100000
    max_nodes_per_iteration: int = 100000
    late_iterations: int = 4096
    late_min_iterations: int = 64
    turn_min_iterations: int = 512
    late_average_delay: int = 16
    late_max_raises: int = 4
    late_max_nodes: int = 32768
    late_prior_iterations: int = 64
    late_max_mixture: float = 1.
    late_min_board_samples: int = 48
    turn_min_updates_per_board: int = 4
    river_certificate_tolerance_bb: float = .01

    def __post_init__(self):
        if self.early_search_enabled is not False:
            raise ValueError('This port preserves the submitted experiment: early search is disabled')
        if self.late_max_raises != 4:
            raise ValueError('Limit search must retain the native four-bet cap')
        for name in ('early_iterations', 'early_buckets', 'early_rollouts',
                     'early_min_updates', 'early_prior_updates', 'policy_cache_size',
                     'max_nodes_per_iteration', 'late_iterations', 'late_min_iterations', 'turn_min_iterations',
                     'late_max_raises', 'late_max_nodes', 'late_prior_iterations',
                     'late_min_board_samples', 'turn_min_updates_per_board'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        if type(self.late_average_delay) is not int or self.late_average_delay < 0:
            raise ValueError('late_average_delay must be a nonnegative integer')
        if self.early_buckets % 8 or self.late_min_board_samples > 48:
            raise ValueError('early_buckets must be divisible by eight; board minimum <=48')
        if not math.isfinite(self.max_decision_seconds) or self.max_decision_seconds <= 0:
            raise ValueError('max_decision_seconds must be positive and finite')
        if not 0 <= self.range_floor < 1:
            raise ValueError('range_floor must be in [0,1)')
        if not math.isfinite(self.river_certificate_tolerance_bb) or self.river_certificate_tolerance_bb < 0:
            raise ValueError('river_certificate_tolerance_bb must be finite and nonnegative')
        for name in ('early_max_mixture', 'late_max_mixture', 'early_min_opponent_coverage'):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in (0,1]')

class CommittedBeliefs(PublicBeliefs):
    """Exact own-action snapshots; no speculative search-policy feedback."""
    def __init__(self, game, oracle, floor):
        super().__init__(game, oracle, floor)
        self.own_contexts = set()

    def remember(self, solver):
        raise RuntimeError('Advanced search must never remember speculative policies')

    def commit_rows(self, view, rows, actual):
        context = public_context(view)
        if context in self.observed_policies:
            raise ValueError('Cannot rewrite an observed action')
        if rows is None:
            super().commit(view, actual)
        else:
            policies = {HANDS[index]: row for index, row in rows.items()}
            if policies[tuple(sorted(view.hole_cards))] != actual:
                raise ValueError('Played policy differs from its committed all-hand model')
            self.committed_policies[context] = self._freeze(policies)
            self.likelihood_cache = {k: v for k, v in self.likelihood_cache.items() if k[0] != context}
        self.own_contexts.add(context)

    def likelihood(self, view, native):
        # An opponent-model floor is explicit robustness to misspecification.
        # Our own strategy is known, so smoothing it would invent probabilities
        # for actions which the returned policy never takes.
        floor = self.floor
        if public_context(view) in self.own_contexts:
            self.floor = 0.
        try:
            return super().likelihood(view, native)
        finally:
            self.floor = floor

class AdvancedSearchPolicy:
    """Frozen Wide P320 wrapper; the live full-state boundary is only DecisionView."""
    def __init__(self, game, blueprint, config=None):
        self.game, self.blueprint = (game if isinstance(game, SearchGame) else SearchGame(game)), blueprint
        self.config = config or AdvancedSearchConfig()
        self.rng = random.Random(self.config.seed)
        self._stats = Counter()
        self.reset_hand()

    def reset_hand(self):
        self.oracle = BlueprintOracle(self.blueprint, self.config.policy_cache_size)
        self.beliefs = CommittedBeliefs(self.game, self.oracle, self.config.range_floor)
        self.hero, self.hand, self.last_history = None, None, ()
        self.last_rows = None

    def diagnostics(self): return dict(self._stats)

    def action_probabilities(self, state, player_id=None):
        view = state.decision_view() if hasattr(type(state), 'decision_view') else decision_view(state)
        if player_id is not None and player_id != view.actor:
            raise ValueError('Only the acting player may search')
        return self.action_probabilities_from_view(view)

    def action_probabilities_from_view(self, view):
        if view.actor != view.player:
            raise ValueError('Search requires the acting player observation')
        if (self.hero is not None and (self.hero != view.actor or
                self.hand != tuple(sorted(view.hole_cards)) or
                view.public_history[:len(self.last_history)] != self.last_history)):
            self.reset_hand()
        self.hero, self.hand = view.actor, tuple(sorted(view.hole_cards))
        started, before = time.monotonic(), self.oracle.rows
        deadline = started + self.config.max_decision_seconds
        self._stats['decisions'] += 1
        self._stats[f'street_{view.street}_decisions'] += 1
        self.beliefs.observe(view)
        fallback = self.oracle.probabilities(view)
        self.oracle.deadline = deadline
        rows, applied = None, False
        try:
            if view.street < 2 and not self.config.early_search_enabled:
                # A frozen blueprint snapshot is sufficient here. Reconstruct
                # the complete historical ranges only when late search needs
                # them, avoiding all-hand inference on blueprint-only streets.
                self._stats['blueprint_street_decisions'] += 1
            else:
                public, reach = self.beliefs.at(view)
                indices = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
                blueprint = dict(zip(indices, self.oracle.many([replace(view, hole_cards=HANDS[i]) for i in indices])))
                rows, applied = self._late(view, public, reach, blueprint, deadline)
        except SearchBudgetExpired:
            self._stats['stop_preprocessing_time_limit'] += 1
        finally:
            self.oracle.deadline = None
        result = fallback if rows is None else rows[HAND_INDEX[tuple(sorted(view.hole_cards))]]
        self.beliefs.commit_rows(view, rows, result)
        self.last_rows, self.last_history = rows, view.public_history
        planned_blueprint = view.street < 2 and not self.config.early_search_enabled
        if not planned_blueprint:
            self._stats['searched_decisions' if applied else 'fallback_decisions'] += 1
        self._stats[f'street_{view.street}_searched'] += int(applied)
        self._stats['policy_l1_change'] += sum(abs(result.get(a, 0.) - fallback[a]) for a in fallback)
        self._stats['decision_seconds'] += time.monotonic() - started
        self._stats['inference_rows'] += self.oracle.rows - before
        return result

    def _late(self, view, public, reach, blueprint, deadline):
        from .range_search import RangeSearch, RangeSearchLimit
        config = self.config
        try:
            solver = RangeSearch(self.game, public, reach, self.oracle,
                             seed=self.rng.getrandbits(64), max_raises=config.late_max_raises,
                             max_nodes=config.late_max_nodes, average_delay=config.late_average_delay,
                             deadline=deadline, future_initialization='uniform')
        except RangeSearchLimit:
            self._stats['late_stop_structural_limit'] += 1
            return blueprint, False
        # Reserve a small part of the existing decision budget for an exact
        # restricted-game maturity check. It does not certify the deployed
        # root mixture or future re-solves as safe in the complete game.
        certificate_reserve = min(1., config.max_decision_seconds * .1) if view.street == 3 else 0.
        stats = solver.advance(config.late_iterations, deadline=deadline - certificate_reserve)
        self._stats['late_completed_iterations'] += stats['iterations']
        self._stats['late_stop_' + stats['stopped_reason']] += 1
        if stats['stopped_reason'] == 'nonfinite_update':
            self._stats['late_rejected_nonfinite'] += 1
            return blueprint, False
        minimum = max(config.late_min_iterations, config.turn_min_iterations) if view.street == 2 else config.late_min_iterations
        if stats['iterations'] < minimum:
            self._stats['late_rejected_iterations'] += 1
            return blueprint, False
        board_counts = list(stats.get('turn_board_counts', {}).values())
        if view.street == 2 and (stats.get('turn_distinct_boards', 0) < config.late_min_board_samples
                or not board_counts or min(board_counts) < config.turn_min_updates_per_board):
            self._stats['late_rejected_board_coverage'] += 1
            return blueprint, False
        if view.street == 3:
            certificate = solver.river_certificate(deadline=deadline)
            if certificate is None:
                self._stats['river_rejected_certificate_timeout'] += 1
                return blueprint, False
            self._stats['river_certificate_count'] += 1
            self._stats['river_search_nash_conv_bb_sum'] += certificate['search_nash_conv_bb']
            self._stats['river_blueprint_nash_conv_bb_sum'] += certificate['blueprint_nash_conv_bb']
            if certificate['search_nash_conv_bb'] > certificate['blueprint_nash_conv_bb'] + config.river_certificate_tolerance_bb:
                self._stats['river_rejected_nash_conv'] += 1
                return blueprint, False
        learned = solver.root_policy()
        actions = solver.actions
        weight = config.late_max_mixture * stats['iterations'] / (stats['iterations'] + config.late_prior_iterations)
        rows = {index: normalise({a: (1 - weight) * p + weight *
                                 (float(learned[index, actions.index(a)]) if a in actions else 0.)
                                 for a, p in prior.items()}) for index, prior in blueprint.items()}
        self._stats['late_mixture_sum'] += weight
        self._stats['late_board_samples'] += stats.get('turn_distinct_boards', 0)
        self._stats['late_all_hand_root_updates'] += stats['iterations'] * len(blueprint)
        return rows, True
