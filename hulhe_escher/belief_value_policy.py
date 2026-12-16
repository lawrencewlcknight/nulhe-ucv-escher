"""Frozen P320 advanced search with value-leaf CFR-D on the turn only."""
from dataclasses import asdict, dataclass, replace
import time

import numpy as np

from .advanced_search import AdvancedSearchConfig, AdvancedSearchPolicy
from .belief_value_core import FrozenValueModel, solve_turn
from .rebel_public import PublicBeliefState, NUM_HANDS
from .search_beliefs import HANDS, SearchBudgetExpired, normalise


@dataclass(frozen=True)
class BeliefValueSearchConfig(AdvancedSearchConfig):
    turn_iterations: int = 1024
    value_batch_size: int = 32

    def __post_init__(self):
        super().__post_init__()
        if type(self.turn_iterations) is not int or self.turn_iterations < 2 or self.turn_iterations % 2:
            raise ValueError('Turn CFR-D requires an even number of alternating updates')
        if type(self.value_batch_size) is not int or self.value_batch_size < 1:
            raise ValueError('Positive value inference batch size required')


class BeliefValueSearchPolicy(AdvancedSearchPolicy):
    """Keep early/river behavior; commit the actual all-hand turn mixture.

The inherited DecisionView boundary reads only the acting player's observation.
Only the final action lookup uses its private holding. With no boundary model,
this wrapper is also the exact advanced-search baseline for public collection.
    """
    def __init__(self, game, blueprint, boundary_model=None, config=None):
        if config is None:
            config = BeliefValueSearchConfig()
        elif isinstance(config, dict):
            config = BeliefValueSearchConfig(**config)
        elif isinstance(config, AdvancedSearchConfig) and not isinstance(config, BeliefValueSearchConfig):
            config = BeliefValueSearchConfig(**asdict(config))
        if not isinstance(config, BeliefValueSearchConfig):
            raise TypeError('Expected a belief-value or advanced-search configuration')
        if boundary_model is not None:
            if not isinstance(boundary_model, FrozenValueModel) or boundary_model.kind != 'turn_boundary':
                raise ValueError('Turn deployment requires a frozen turn-boundary value model')
        self.boundary_model = boundary_model
        self.last_turn_result = None
        super().__init__(game, blueprint, config)

    def _late(self, view, public, reach, blueprint, deadline):
        if view.street != 2 or self.boundary_model is None:
            return super()._late(view, public, reach, blueprint, deadline)
        self.last_turn_result = None
        pbs = PublicBeliefState.from_state(public, reach)
        started = time.monotonic()
        try:
            result = solve_turn(pbs, self.boundary_model,
                iterations=self.config.turn_iterations, seed=self.rng.getrandbits(64), deadline=deadline,
                max_nodes=self.config.late_max_nodes, value_batch_size=self.config.value_batch_size,
                allow_partial=True, min_iterations=min(self.config.turn_min_iterations, self.config.turn_iterations))
            completed = result.diagnostics['completed_updates']
            root = next(target.policy for target in result.policy_targets if target.pbs.public_key == pbs.public_key)
            if (root.shape != (NUM_HANDS, 3) or not np.isfinite(root).all() or (root < 0).any()
                    or not np.allclose(root[pbs.valid_hands].sum(1), 1.)):
                raise FloatingPointError('Invalid all-hand turn search strategy')
            weight = self.config.late_max_mixture * completed / (completed + self.config.late_prior_iterations)
            rows = {index: normalise({action: (1-weight)*probability + weight*float(root[index, action])
                                     for action, probability in prior.items()})
                    for index, prior in blueprint.items()}
        except SearchBudgetExpired:
            self._stats['turn_value_fallback_incomplete'] += 1
            return blueprint, False
        except (ValueError, FloatingPointError, StopIteration):
            self._stats['turn_value_fallback_invalid'] += 1
            return blueprint, False
        finally:
            self._stats['turn_value_search_seconds'] += time.monotonic() - started
        self.last_turn_result = result
        self._stats['turn_value_searches'] += 1
        self._stats['turn_value_completed_updates'] += completed
        self._stats['turn_value_complete_budget'] += int(result.diagnostics['complete'])
        self._stats['turn_value_partial_accepted'] += int(not result.diagnostics['complete'])
        self._stats['turn_value_queries'] += result.diagnostics['value_queries']
        self._stats['late_completed_iterations'] += completed
        self._stats['late_mixture_sum'] += weight
        self._stats['late_all_hand_root_updates'] += completed * len(blueprint)
        return rows, True

    def public_strategy(self, pbs, deadline=None):
        """Return one complete public strategy for collection/reference queries.

Caller commits it by multiplying the acting factor with the observed action
column. No private pair is sampled here. A partial preprocessing failure raises;
it cannot produce a sparse all-hand strategy or substitute guessed holes.
        """
        if pbs.phase != 'decision':
            raise ValueError('A public strategy requires a decision PBS')
        stop = time.monotonic() + self.config.max_decision_seconds
        deadline = stop if deadline is None else min(stop, deadline)
        public = pbs.public_state(self.game)
        view = public.decision_view()
        indices = np.flatnonzero(pbs.valid_hands)
        self.oracle.deadline = deadline
        try:
            blueprint = dict(zip(indices, self.oracle.many([replace(view, hole_cards=HANDS[i]) for i in indices])))
            if view.street < 2:
                rows = blueprint
                self._stats['public_blueprint_queries'] += 1
            else:
                rows, applied = self._late(view, public, pbs.reach, blueprint, deadline)
                self._stats['public_search_queries'] += 1
                self._stats['public_search_applied'] += int(applied)
            table = np.zeros((NUM_HANDS, 3))
            for index, probabilities in rows.items():
                for action, probability in probabilities.items():
                    table[index, action] = probability
            if not np.allclose(table[pbs.valid_hands].sum(1), 1.):
                raise ValueError('Public strategy does not cover every compatible private holding')
            return table
        finally:
            self.oracle.deadline = None
