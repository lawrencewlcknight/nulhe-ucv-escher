"""Replay-free auxiliary targets on the existing adaptive collection path.

No hidden-hand resampling, collection RNG consumption, or calibration updates.
The main path's returns and all non-regret replay remain the native algorithm.
"""
import time
import numpy as np
import torch

from .target_precision_runtime import PrecisionRuntime

STAT_KEYS = tuple('precision_'+k for k in (
    'targets', 'turn_targets', 'river_targets', 'cpu_seconds', 'estimate_nodes',
    'exact_nodes', 'guard_nodes', 'chance_nodes', 'exact_subtrees', 'fallback_subtrees'))


class TrainingPrecisionRuntime(PrecisionRuntime):
    def __init__(self, solver):
        self.solver = solver
        self.encoder = solver.feature_encoder
        self.game = solver.game
        self.work = None

    def estimate(self, *args, **kwargs):
        self.work['precision_estimate_nodes'] += 1
        return super().estimate(*args, **kwargs)

    def exact_value(self, *args, **kwargs):
        self.work['precision_exact_nodes'] += 1
        return super().exact_value(*args, **kwargs)

    def subtree_guard(self, state, check):
        exact, nodes = super().subtree_guard(state, check)
        self.work['precision_guard_nodes'] += nodes
        self.work['precision_exact_subtrees' if exact else 'precision_fallback_subtrees'] += 1
        return exact, nodes

    def chance(self, state, rng):
        while state.is_chance_node():
            self.work['precision_chance_nodes'] += 1
            actions, probabilities = zip(*state.chance_outcomes())
            state.apply_action(int(rng.choice(actions, p=probabilities)))
        return state


def replacement_target(solver, state, traverser, original):
    if solver._precision_runtime is None:
        solver._precision_runtime = TrainingPrecisionRuntime(solver)
    runtime = solver._precision_runtime
    street = runtime.street(state)
    if street not in (4, 5):
        return original
    # Every main-path position has a unique history length within its trajectory.
    # Worker seed, episode and iteration already belong to the recovery contract.
    rng = np.random.default_rng(np.random.SeedSequence([
        solver.feature_replay_seed, solver.num_iteration, solver.episode,
        traverser, len(state.history()), 560612]))
    runtime.work = solver._architecture_stats
    fold = solver.q_value_trainer.active_fold
    started = time.process_time()
    try:
        with torch.inference_mode():
            result = runtime.target(state, traverser, fold, rng, 'combined')
        mask = np.asarray(state.legal_actions_mask(), bool)
        if result.shape != mask.shape or not np.isfinite(result).all() or np.any(result[~mask] != 0):
            raise ValueError('Invalid auxiliary regret target')
        runtime.work['precision_targets'] += 1
        runtime.work['precision_turn_targets' if street == 4 else 'precision_river_targets'] += 1
        return result
    finally:
        solver.q_value_trainer.active_fold = fold
        runtime.work['precision_cpu_seconds'] += time.process_time()-started
