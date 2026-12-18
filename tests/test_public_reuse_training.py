"""Full-width learner, frozen worker baseline and exact continuation contracts."""
from copy import deepcopy
import os

import numpy as np
import pytest
import torch

from hulhe_escher.config import make_solver
from hulhe_escher.game import HULHE_GAME_NAME
from hulhe_escher.public_reuse_config import configuration
from hulhe_escher.training_state import (build_training_state, restore_training_state,
    save_training_state, read_training_state)
from unbiased_escher.grouped_parallel_solver import (
    StructuredGroupedTraversalWorker)
from unbiased_escher.parallel_solver import ParallelUnbiasedControlVariateEscher


def same(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            same(a, b)
    elif torch.is_tensor(left):
        torch.testing.assert_close(left, right, rtol=0., atol=0., equal_nan=True)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, float) and np.isnan(left):
        assert np.isnan(right)
    else:
        assert left == right


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def checkpoint_equality(expected, actual):
    for key in ('regret_trainers', 'average_policy_trainer', 'q_ensemble',
                'calibration', 'gate_controller', 'rng', 'replay_rng', 'actors',
                'parallel_contract', 'public_range_critic'):
        same(expected[key], actual[key])
    for key in ('num_iteration', 'episode', 'nodes_touched', 'minimum_sample_probability'):
        same(expected['solver'][key], actual['solver'][key])
    for key, value in expected['solver']['architecture_stats'].items():
        if not key.endswith('seconds'):
            same(value, actual['solver']['architecture_stats'][key])


def test_real_wide_iteration_and_full_checkpoint_resume(tmp_path):
    config = configuration(True)
    config['num_traversals'] = 1
    kwargs = dict(seed=53, repository_commit='reuse-integration', config=config)
    source = make_solver(config, seed=53)
    source.iteration()
    assert source.range_critic.version == 1
    assert source.range_critic.replay
    assert source.regret_trainers[0].model.hidden_layers == [512, 512, 512]
    assert source.last_range_critic_fit['seconds'] > 0
    payload = build_training_state(source, **kwargs, checkpoint_id='1', captured_checkpoints=[])
    save_training_state(tmp_path/'state', payload)
    source.iteration()
    expected = deepcopy(build_training_state(source, **kwargs, checkpoint_id='2', captured_checkpoints=[]))
    restored = make_solver(config, seed=53)
    restore_training_state(restored, read_training_state(tmp_path/'state'), **kwargs)
    restored.iteration()
    actual = build_training_state(restored, **kwargs, checkpoint_id='2', captured_checkpoints=[])
    checkpoint_equality(expected, actual)


def test_real_actor_payload_freezes_baseline_and_restores_trajectory():
    config = configuration(True)
    source = make_solver(config, seed=53)
    source.range_critic.version = 9
    snapshot = ParallelUnbiasedControlVariateEscher._inference_snapshot(source)
    snapshot['range_critic'] = source.range_critic.inference_state()
    remove = {'cache_frozen_critic_targets', 'max_num_iterations', 'preserve_evaluation_rng',
              'evaluate_initial_policy', 'early_evaluation_node_thresholds'}
    worker = StructuredGroupedTraversalWorker(HULHE_GAME_NAME,
        {key: value for key, value in config.items() if key not in remove}, 55, 1)
    saved = deepcopy(worker.continuation_state())
    first = worker.collect(1, 0, 1, snapshot, 1, 1)
    assert worker._solver.range_critic.version == 9
    assert worker._solver.range_critic.inference_only
    assert worker._solver.range_critic.replay is None
    assert 1 <= len(first['range_critic_records']) <= 4
    assert first['regret']['infostates'].shape[0] <= 134*64
    worker.restore_continuation_state(saved)
    second = worker.collect(1, 0, 1, snapshot, 1, 2)
    for key in ('regret', 'average_policy', 'range_critic_records', 'nodes_touched'):
        same(first[key], second[key])


@pytest.mark.ray
@pytest.mark.skipif(os.getenv('RUN_RAY_TESTS') != '1', reason='Set RUN_RAY_TESTS=1 for native Ray')
def test_real_two_worker_range_critic_merge_and_checkpoint_resume(tmp_path):
    config = configuration(True)
    kwargs = dict(seed=53, repository_commit='reuse-ray-integration', config=config)
    source = make_solver(config, seed=53, workers=2)
    try:
        source.iteration()
        assert source.range_critic.version == 1
        assert source.episode == 4
        assert source._architecture_stats['public_trajectories'] == 4
        assert source.range_critic.total_added == source._architecture_stats['reuse_critic_roots']
        payload = build_training_state(source, **kwargs, checkpoint_id='1', captured_checkpoints=[])
        save_training_state(tmp_path/'state', payload)
        source.iteration()
        expected = deepcopy(build_training_state(source, **kwargs, checkpoint_id='2', captured_checkpoints=[]))
    finally:
        source.close()
    restored = make_solver(config, seed=53, workers=2)
    try:
        restore_training_state(restored, read_training_state(tmp_path/'state'), **kwargs)
        restored.iteration()
        actual = build_training_state(restored, **kwargs, checkpoint_id='2', captured_checkpoints=[])
        checkpoint_equality(expected, actual)
    finally:
        restored.close()
