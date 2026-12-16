"""Independent native-payoff oracle and full-Wide collection/fitting/recovery gate.

All generated data are disposable engineering data. The scripted public-action
stream guarantees later-street branch coverage; it is not a Monte Carlo
experiment or evidence of playing strength.
"""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from .config import make_solver
from .public_supervision_config import configuration
from .public_supervision_core import evaluate_public_subtree
from .public_supervision_training import PublicCollector
from .rebel_public import PublicBeliefState
from .search_beliefs import HANDS, HAND_INDEX, rebuild_public
from .search_game import SearchGame
from .train import source_fingerprint, write_json
from .training_state import (build_training_state, save_training_state,
    read_training_state, restore_training_state)


def _river_state():
    game = SearchGame()
    state = game.new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_action(card)
    board = iter((12, 17, 22, 27, 32))
    while len(state._cards) < 9:
        state.apply_action(next(board) if state.is_chance_node() else 1)
    return state


def _oracle_policy(pbs):
    ids = np.arange(len(HANDS))
    result = np.stack((1.+ids % 7, 2.+ids % 5, 3.+ids % 3), axis=1)
    result *= 1.+((len(pbs.public_history)+pbs.actor) % 3)*np.arange(3)
    result[:, [a for a in range(3) if a not in pbs.legal]] = 0
    result /= result.sum(1, keepdims=True)
    result[~pbs.valid_hands] = 0
    return result


def native_oracle():
    """Compare complete public labels with independent scalar native game play.

    Each scalar deal uses OpenSpiel terminal returns, ordinary policy-weighted
    action recursion and separate scalar opponent reach products. It does not
    use vector showdown ranks, blocker kernels or evaluator backup functions.
    """
    state = _river_state()
    pbs = PublicBeliefState.from_state(state)
    holes = ((0, 1), (0, 8), (8, 9), (36, 37), (44, 45), (48, 49))
    ids = np.asarray([HAND_INDEX[h] for h in holes])
    reaches = np.zeros((2, len(HANDS)), np.float64)
    reaches[0, ids] = (.8, .2, .4, .1, .2, .3)
    reaches[1, ids] = (.45, .3, .15, 1.2, .6, .3)
    root = np.zeros_like(reaches)
    q = defaultdict(lambda: np.zeros((len(HANDS), 3)))
    regrets = defaultdict(lambda: np.zeros((len(HANDS), 3)))
    policies = {}
    deals = 0
    for first, i in zip(holes, ids, strict=True):
        for second, j in zip(holes, ids, strict=True):
            if set(first) & set(second):
                continue
            deals += 1
            initial = rebuild_public(state.get_game(), pbs.public_history, pbs.board, (first, second))
            def scalar(current, plans):
                if current.is_terminal():
                    return np.asarray(current.returns(), np.float64)/100.
                public = PublicBeliefState.from_state(current)
                key, actor = public.public_history, current.current_player()
                if key not in policies:
                    policies[key] = _oracle_policy(public)
                pi = policies[key]
                own, other = (i, j) if actor == 0 else (j, i)
                values = {}
                for action in current.legal_actions():
                    child_plans = plans.copy()
                    child_plans[actor] *= pi[own, action]
                    values[action] = scalar(current.child(action), child_plans)
                expected = sum(pi[own, action]*value for action, value in values.items())
                weight = reaches[1-actor, other]*plans[1-actor]
                for action, value in values.items():
                    q[key][own, action] += weight*value[actor]
                    regrets[key][own, action] += weight*(value[actor]-expected[actor])
                return expected
            value = scalar(initial, np.ones(2))
            root[0, i] += reaches[1, j]*value[0]
            root[1, j] += reaches[0, i]*value[1]
    actual = evaluate_public_subtree(pbs, _oracle_policy, reaches)
    errors = [float(np.max(np.abs(actual.root_values[:, ids]-root[:, ids])))]
    if {t.pbs.public_history for t in actual.targets} != set(q):
        raise AssertionError('Vector and scalar native decision trees differ')
    for target in actual.targets:
        key = target.pbs.public_history
        errors.extend((float(np.max(np.abs(target.action_values[ids]-q[key][ids]))),
                       float(np.max(np.abs(target.advantages[ids]-regrets[key][ids]))),
                       float(np.max(np.abs((target.policy*target.advantages).sum(1))))))
    zero_reach = reaches.copy(); zero_reach[0] = 0
    zero = evaluate_public_subtree(pbs, _oracle_policy, zero_reach)
    errors.append(float(np.max(np.abs(zero.root_values[1]))))
    if not any(np.max(np.abs(t.advantages)) > 0 for t in zero.targets if t.actor == 0):
        raise AssertionError('Zero own reach incorrectly removed counterfactual targets')
    maximum = max(errors)
    if maximum > 1e-10:
        raise AssertionError(f'Independent native oracle error {maximum}')
    return dict(passed=True, compatible_private_deals=deals,
        decision_slices=len(actual.targets), maximum_absolute_error=maximum,
        zero_own_reach_preserved=True, zero_counterfactual_values_valid=True,
        scope='Complete river betting tree; independent native terminal payoffs and scalar private-deal recursion')


class _CoverageRNG:
    """Script only public actions; preserve normal seeded card/hand randomness."""
    def __init__(self, seed):
        self.generator = np.random.default_rng(seed)
        self.scripted_actions = 0

    def choice(self, values, size=None, replace=True, p=None):
        if (size is None and p is None and isinstance(values, tuple)
                and len(values) <= 3 and 1 in values
                and all(action in (0, 1, 2) for action in values)):
            self.scripted_actions += 1
            return 1
        return self.generator.choice(values, size=size, replace=replace, p=p)


def _model_hash(solver):
    models = [t.model for t in solver.regret_trainers]
    models += [solver.ave_policy_trainer.model]
    models += [m.model for m in solver.q_value_trainer.members]
    models += [m.target_model for m in solver.q_value_trainer.members]
    digest = hashlib.sha256()
    for index, model in enumerate(models):
        for name, tensor in model.state_dict().items():
            digest.update(str(index).encode()); digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _assert_equal(a, b):
    if isinstance(a, torch.Tensor):
        if not torch.equal(a, b):
            raise AssertionError('Restored tensor differs')
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError('Restored mapping keys differ')
        for key in a:
            _assert_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise AssertionError('Restored sequence length differs')
        for left, right in zip(a, b, strict=True):
            _assert_equal(left, right)
    elif a != b:
        raise AssertionError('Restored scalar differs')


def run(output):
    torch.set_num_threads(1)
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    exact = native_oracle()
    write_json(output/'native-oracle.json', exact)
    config, seed = configuration(True), 121632
    # Keep complete later-street TD coverage in this engineering fixture;
    # the ordinary 256-row smoke circle could retain only the final prefix.
    config['baseline_buffer_size'] = 8192
    solver = make_solver(config, seed=seed)
    restored = None
    try:
        solver.num_iteration = 1
        before = _model_hash(solver)
        scripted = 0
        for hero in (0, 1):
            solver.episode += 1
            solver.q_value_trainer.begin_trajectory(solver.episode)
            rng = _CoverageRNG(seed+hero)
            collection_started = time.perf_counter()
            values = PublicCollector(solver, hero, rng).run()
            solver._architecture_stats['public_trajectories'] += 1
            solver._architecture_stats['public_collection_seconds'] += time.perf_counter()-collection_started
            scripted += rng.scripted_actions
            if not np.isfinite(values).all():
                raise AssertionError('Nonfinite upstream continuation values')
        frozen = _model_hash(solver) == before
        stats = {k: v for k, v in solver._architecture_stats.items() if k.startswith('public_')}
        if not frozen or min(stats['public_turn_rows'], stats['public_river_rows'],
                             stats['public_critic_rows'], scripted) <= 0:
            raise AssertionError('Frozen-model or full-street integration coverage failed')
        policy_buffer = solver.ave_policy_trainer.buffer
        n = min(policy_buffer.cur_id, policy_buffer.buffer_size)
        weights = policy_buffer.sample_weight_buf[:n]
        if n == 0 or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise AssertionError('Missing or invalid retained own-reach weights')
        weighted = dict(retained_rows=n, minimum=float(weights.min()), maximum=float(weights.max()),
                        sum=float(weights.sum()), dtype=str(weights.dtype))
        terminal_rows = 0
        for member in solver.q_value_trainer.members:
            replay = member.buffer
            terminal_rows += int(np.count_nonzero(replay.done_buf[:replay.size]))
            for field in ('history_buf', 'next_history_buf', 'next_state_buf', 'reward_buf'):
                if not np.isfinite(getattr(replay, field)[:replay.size]).all():
                    raise AssertionError('Nonfinite critic transition values')
        if terminal_rows == 0:
            raise AssertionError('Critic replay has no terminal supervision')
        for hero in (0, 1):
            solver.train_regret(hero)
        solver.q_value_trainer.train_model(solver.num_iteration)
        solver.train_average_policy()
        if _model_hash(solver) == before:
            raise AssertionError('Disposable integration fit did not update model weights')
        kwargs = dict(seed=seed, repository_commit=source_fingerprint(), config=config)
        payload = build_training_state(solver, **kwargs, checkpoint_id='preflight', captured_checkpoints=[])
        save_training_state(output/'state', payload)
        loaded = read_training_state(output/'state')
        restored = make_solver(config, seed=seed)
        restore_training_state(restored, loaded, **kwargs)
        rebuilt = build_training_state(restored, **kwargs, checkpoint_id='preflight', captured_checkpoints=[])
        for key in ('regret_trainers', 'average_policy_trainer', 'q_ensemble', 'calibration',
                    'gate_controller', 'rng', 'replay_rng', 'actors'):
            _assert_equal(payload[key], rebuilt[key])
        report = dict(passed=True, exact=exact, config=config, full_wide_architecture=True,
            frozen_models_unchanged_during_collection=frozen,
            scripted_early_public_actions=scripted, collector=stats,
            terminal_critic_rows=terminal_rows, finite_critic_transitions=True,
            retained_own_reach=weighted, full_recovery_verified=True,
            grouping=solver.ave_policy_trainer.last_fit_diagnostics['group_sampling'],
            source_fingerprint=kwargs['repository_commit'], seconds=time.monotonic()-started,
            scope='Disposable full-width integration data: scripted early check/call actions '
                  'ensure turn/river coverage, so this is not an unbiased sampling experiment '
                  'or a performance estimate. Production training uses its normal fixed-uniform proposal.')
        write_json(output/'report.json', report)
        return report
    finally:
        for model in (restored, solver):
            if model is not None and hasattr(model, 'close'):
                model.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    run(**vars(parser.parse_args()))
