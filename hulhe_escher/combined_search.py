"""P368 combined policy boundary adapted to Wide P320 and native Limit betting."""
from dataclasses import dataclass, replace
import math
import time

import numpy as np

from .advanced_search import AdvancedSearchConfig, AdvancedSearchPolicy, CommittedBeliefs
from .combined_oracle import CombinedOracle
from .combined_range_search import CombinedRangeSearch
from .range_search import RangeSearchLimit
from .search_beliefs import HANDS, HAND_INDEX, HAND_ARRAY, SearchBudgetExpired, normalise


def finalization_reserve(seconds):
    """Reserve time inside the caller budget for rows and immutable snapshots."""
    return min(.5, max(0., seconds) * .05)


@dataclass(frozen=True)
class CombinedSearchConfig(AdvancedSearchConfig):
    solver_threads: int = 12
    batch_size: int = 48
    max_memory_bytes: int = 16 * 1024**3
    late_iterations: int = 1048576
    late_max_nodes: int = 2**31 - 1
    turn_min_iterations: int = 64

    def __post_init__(self):
        super().__post_init__()
        if self.batch_size != 48 or self.turn_min_iterations < 64:
            raise ValueError("Require full 48-card sweeps and at least 64 turn updates")
        if type(self.solver_threads) is not int or not 1 <= self.solver_threads <= 16:
            raise ValueError("Expected 1 to 16 native threads")


class CombinedSearchPolicy(AdvancedSearchPolicy):
    def __init__(self, game, blueprint, config=None):
        super().__init__(game, blueprint, config or CombinedSearchConfig())

    def reset_hand(self):
        super().reset_hand()
        self.shared_cache = {}
        self.oracle = CombinedOracle(self.blueprint, self.config.policy_cache_size)
        self.beliefs = CommittedBeliefs(self.game, self.oracle, self.config.range_floor)
        self.last_solve_diagnostics = {}

    def _make_range_search(self, street, *args, **kwargs):
        kwargs["batch_size"] = 48 if street == 2 else 1
        return CombinedRangeSearch(*args, **kwargs)

    def _record_range_diagnostics(self, view, diagnostics):
        self.last_solve_diagnostics = diagnostics

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        self.last_solve_diagnostics = {}
        self._decision_started = time.monotonic()
        self._late_finished = None
        try:
            return self._choose(view, decision_deadline=decision_deadline)
        finally:
            if self._late_finished is not None:
                self._stats['parallel_finalization_seconds'] += time.monotonic() - self._late_finished

    def _choose(self, view, *, decision_deadline=None):
        """Choose and commit one policy within a cooperative search budget.

        An optional absolute monotonic deadline includes time already spent by
        an outer inference caller. Blueprint fallback and belief bookkeeping
        still finish when that deadline expires; native calls are not forcibly
        interrupted, so the caller must separately enforce a send deadline.
        """
        if decision_deadline is not None and not math.isfinite(decision_deadline):
            raise ValueError('decision_deadline must be finite')
        if view.actor != view.player:
            raise ValueError('Search requires the acting player observation')
        if (self.hero is not None and (self.hero != view.actor or
                self.hand != tuple(sorted(view.hole_cards)) or
                view.public_history[:len(self.last_history)] != self.last_history)):
            self.reset_hand()
        self.hero, self.hand = view.actor, tuple(sorted(view.hole_cards))
        started, before = time.monotonic(), self.oracle.rows
        deadline = started + self.config.max_decision_seconds
        if decision_deadline is not None:
            deadline = min(deadline, decision_deadline)
        self._stats['decisions'] += 1
        self._stats[f'street_{view.street}_decisions'] += 1
        self.beliefs.observe(view)
        fallback = self.oracle.probabilities(view)
        self.oracle.deadline = deadline
        rows, applied = None, False
        try:
            if view.street < 2:
                # A frozen blueprint snapshot is sufficient here. Reconstruct
                # the complete historical ranges only when late search needs
                # them, avoiding all-hand inference on blueprint-only streets.
                self._stats['blueprint_street_decisions'] += 1
            else:
                # Observation and the mandatory actual-hand fallback are part
                # of the caller's budget, even though they must be allowed to
                # finish so any returned action has a consistent commitment.
                self.oracle.check_budget()
                public, reach = self.beliefs.at(view)
                indices = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
                blueprint = dict(zip(indices, self.oracle.many([replace(view, hole_cards=HANDS[i]) for i in indices])))
                self.oracle.check_budget()
                rows, applied = self._late(view, public, reach, blueprint, deadline)
        except SearchBudgetExpired:
            self._stats['stop_preprocessing_time_limit'] += 1
        finally:
            self.oracle.deadline = None
        if rows is not None and time.monotonic() >= deadline:
            # All-hand row assembly also costs time after the solver's last
            # cooperative check. Do not deploy a strategy completed too late.
            rows, applied = None, False
            self._stats['stop_finalization_time_limit'] += 1
        result = fallback if rows is None else rows[HAND_INDEX[tuple(sorted(view.hole_cards))]]
        self.beliefs.commit_rows(view, rows, result)
        if rows is not None and time.monotonic() >= deadline:
            # Freezing a complete all-hand snapshot can itself consume the
            # remaining reserve. The current action has not been observed, so
            # replace only this commitment with the fallback actually returned.
            rows, applied, result = None, False, fallback
            self.beliefs.commit_rows(view, None, result)
            self._stats['stop_finalization_time_limit'] += 1
        self.last_rows, self.last_history = rows, view.public_history
        planned_blueprint = view.street < 2
        if not planned_blueprint:
            self._stats['searched_decisions' if applied else 'fallback_decisions'] += 1
        self._stats[f'street_{view.street}_searched'] += int(applied)
        self._stats['policy_l1_change'] += sum(abs(result.get(a, 0.) - fallback[a]) for a in fallback)
        self._stats['decision_seconds'] += time.monotonic() - started
        self._stats['inference_rows'] += self.oracle.rows - before
        return result

    def _advance_range_search(self, solver, view, blueprint, deadline):
        return solver.advance(self.config.late_iterations, deadline=deadline)

    def _river_admission_certificate(self, solver, deadline):
        return solver.river_certificate(deadline=deadline)

    def _mixed_root_rows(self, solver, blueprint, iterations):
        learned, actions = solver.root_policy(), solver.actions
        weight = self.config.late_max_mixture * iterations / (iterations + self.config.late_prior_iterations)
        rows = {index: normalise({a: (1 - weight) * p + weight *
                    (float(learned[index, actions.index(a)]) if a in actions else 0.)
                    for a, p in prior.items()}) for index, prior in blueprint.items()}
        return rows, weight

    def _late(self, view, public, reach, blueprint, deadline):
        config = self.config
        if self._decision_started is not None:
            self._stats['parallel_preprocessing_seconds'] += time.monotonic() - self._decision_started
        solver, prepared = None, time.monotonic()
        try:
            # Reserve finalisation before construction too. Expensive setup is
            # part of the same allowance, not a fresh solver-only clock.
            finish_reserve = finalization_reserve(max(0., deadline - prepared))
            solver = self._make_range_search(
                view.street, self.game, public, reach, self.oracle,
                seed=self.rng.getrandbits(64), max_raises=config.late_max_raises,
                max_nodes=config.late_max_nodes, average_delay=config.late_average_delay,
                deadline=deadline - finish_reserve, future_initialization='uniform',
                threads=config.solver_threads, batch_size=config.batch_size,
                max_memory_bytes=config.max_memory_bytes, shared_cache=self.shared_cache)
            self._stats['parallel_construction_seconds'] += time.monotonic() - prepared
            remaining = max(0., deadline - time.monotonic())
            certificate_reserve = min(1., remaining * .1) if view.street == 3 else 0.
            solve_started = time.monotonic()
            stats = self._advance_range_search(solver, view, blueprint,
                deadline=deadline - certificate_reserve - finish_reserve)
            self._stats['parallel_solve_seconds'] += time.monotonic() - solve_started
            self._stats['late_completed_iterations'] += stats['iterations']
            self._stats['late_stop_' + stats['stopped_reason']] += 1
            for key in ('public_samples', 'public_card_evaluations', 'aborted_batches'):
                self._stats['parallel_' + key] += stats.get(key, 0)
            if stats['stopped_reason'] == 'nonfinite_update':
                self._stats['late_rejected_nonfinite'] += 1
                return blueprint, False
            minimum = max(config.late_min_iterations, config.turn_min_iterations) if view.street == 2 else config.late_min_iterations
            if stats['iterations'] < minimum:
                self._stats['late_rejected_iterations'] += 1
                return blueprint, False
            counts = list(stats.get('turn_board_counts', {}).values())
            if view.street == 2 and (stats.get('turn_distinct_boards', 0) < config.late_min_board_samples
                    or not counts or min(counts) < config.turn_min_updates_per_board):
                self._stats['late_rejected_board_coverage'] += 1
                return blueprint, False
            if view.street == 3:
                certificate_started = time.monotonic()
                certificate = self._river_admission_certificate(solver, deadline=deadline - finish_reserve)
                self._stats['parallel_certificate_seconds'] += time.monotonic() - certificate_started
                if certificate is None:
                    self._stats['river_rejected_certificate_timeout'] += 1
                    return blueprint, False
                self._stats['river_certificate_count'] += 1
                self._stats['river_search_nash_conv_bb_sum'] += certificate['search_nash_conv_bb']
                self._stats['river_blueprint_nash_conv_bb_sum'] += certificate['blueprint_nash_conv_bb']
                if certificate['search_nash_conv_bb'] > certificate['blueprint_nash_conv_bb'] + config.river_certificate_tolerance_bb:
                    self._stats['river_rejected_nash_conv'] += 1
                    return blueprint, False
            # Count completed update rounds, never public-card evaluations.
            rows, weight = self._mixed_root_rows(solver, blueprint, stats['iterations'])
            self._stats['late_mixture_sum'] += weight
            self._stats['late_board_samples'] += stats.get('turn_distinct_boards', 0)
            self._stats['late_all_hand_root_updates'] += stats['iterations'] * len(blueprint)
            return rows, True
        except RangeSearchLimit as exc:
            self._stats['late_stop_structural_limit'] += 1
            if 'max_memory_bytes' in str(exc):
                self._stats['parallel_memory_limit_fallbacks'] += 1
            return blueprint, False
        finally:
            if solver is not None:
                try:
                    diagnostics = solver.diagnostics() if hasattr(solver, 'diagnostics') else {}
                    self._record_range_diagnostics(view, diagnostics)
                    for key, value in diagnostics.items():
                        # Configuration is already recorded verbatim. Adding
                        # per-solve means/minima or configured thread counts
                        # across hands would manufacture misleading metrics.
                        if key in ('threads_per_decision', 'batch_size', 'chunk_size', 'average_delay',
                                   'chance_importance', 'root_private_hands',
                                   'turn_board_min_sweeps', 'turn_board_mean_sweeps',
                                   'turn_board_median_sweeps', 'turn_board_max_sweeps'):
                            continue
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            name = 'parallel_backend_' + key
                            if 'peak' in key or 'bytes' in key:
                                self._stats[name] = max(self._stats[name], value)
                            else:
                                self._stats[name] += value
                finally:
                    solver.close()
            self._late_finished = time.monotonic()
