"""Public range-critic capacity is resident and included in recovery probes."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hulhe_escher import memory_preflight as memory
from hulhe_escher.public_reuse_config import configuration
from hulhe_escher.public_reuse_critic import RangeActionCritic, make_record
from hulhe_escher.rebel_public import NUM_HANDS, PublicBeliefState
from hulhe_escher.search_game import SearchGame


def collected_record():
    state = SearchGame().new_initial_state()
    for card in (0, 5, 10, 15):
        state.apply_action(card)
    pbs = PublicBeliefState.from_state(state)
    policy = np.zeros((NUM_HANDS, 3))
    policy[:, list(pbs.legal)] = 1 / len(pbs.legal)
    return make_record(pbs, policy, np.ones((2, NUM_HANDS)),
                       np.ones((2, NUM_HANDS, 3)), 24., 0, 'collected-root', False)


def critic(capacity=7):
    return RangeActionCritic(width=8, depth=1, capacity=capacity, batch_size=2, train_steps=1)


def test_fill_uses_independent_full_roots_without_traversal_or_fitting():
    model = critic()
    root = collected_record()
    model.add_records([root])
    rng = model.rng.bit_generator.state
    result = memory._fill_range_critic_replay(model)
    assert result['collected_roots'] == 1
    assert result['filled_roots'] == result['capacity'] == 7
    per_root = sum(root[key].nbytes for key in ('features', 'targets', 'masks'))
    assert result['replay_bytes'] == 7 * per_root
    assert not result['synthetic_roots_fitted']
    assert model.steps == model.version == 0
    assert model.rng.bit_generator.state == rng
    rows = list(model.replay.values())
    assert len({row['root_id'] for row in rows}) == 7
    for key in ('features', 'targets', 'masks'):
        for row in rows:
            np.testing.assert_array_equal(row[key], root[key])
            assert not np.shares_memory(row[key], root[key])
            assert not row[key].flags.writeable
        assert not np.shares_memory(rows[0][key], rows[1][key])


def test_empty_range_replay_is_not_reported_as_a_capacity_probe():
    with pytest.raises(RuntimeError, match='no public range-critic roots'):
        memory._fill_range_critic_replay(critic())


@pytest.mark.parametrize('small', (True, False))
def test_probe_counts_critic_bytes_and_restores_full_capacity(tmp_path, monkeypatch, small):
    import psutil

    torch.set_num_threads(1)
    seen = {}
    config = configuration()
    config['public_range_critic_capacity'] = 11

    def buffer():
        return SimpleNamespace(buffer_size=4, infostate_buf=np.empty((4, 6), np.float32),
            q_value_buf=np.empty((4, 3), np.float32), q_value_mask_buf=np.empty((4, 3), np.float32),
            iteration_buf=np.empty((4, 1), np.float32), sample_weight_buf=np.empty(4, np.float64))

    def make(settings, **kwargs):
        seen['config'] = dict(settings)
        model = critic(settings['public_range_critic_capacity'])
        average = SimpleNamespace(buffer=buffer(), last_fit_diagnostics={'group_sampling': 'objective_mass'})
        solver = SimpleNamespace(ave_policy_trainer=average,
            regret_trainers=[SimpleNamespace(buffer=buffer()), SimpleNamespace(buffer=buffer())],
            q_value_trainer=SimpleNamespace(members=[SimpleNamespace(buffer=buffer())]),
            calibration_trainer=None, range_critic=model,
            feature_encoder=SimpleNamespace(replay_context_columns=lambda: (slice(0, 2), slice(2, 6))))

        def collect():
            model.add_records([collected_record()])
            model.train_model(0)
            seen['real_fit_steps'] = model.steps

        def fit_policy():
            assert len(model.replay) == model.config['capacity']
            assert model.steps == seen['real_fit_steps']

        solver.iteration = collect
        solver.train_average_policy = fit_policy
        solver.close = lambda: seen.update(closed=True)
        seen['solver'] = solver
        return solver

    def build(solver, **kwargs):
        return {'public_range_critic': solver.range_critic.state_dict()}

    def save(path, payload):
        from hulhe_escher.training_state import save_training_state
        save_training_state(path, payload)
        # A no-op restore must not accidentally satisfy the post-load checks.
        seen['solver'].range_critic.replay.clear()

    def restore(solver, payload, **kwargs):
        assert not solver.range_critic.replay
        solver.range_critic.load_state_dict(payload['public_range_critic'])
        assert solver.range_critic.steps == seen['real_fit_steps']

    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(total=64 * 1024**3))
    monkeypatch.setattr(memory, 'make_solver', make)
    monkeypatch.setattr(memory, 'learner_replay_allocation', lambda _: {'total': 123, 'critic': 23})
    monkeypatch.setattr(memory, 'build_training_state', build)
    monkeypatch.setattr(memory, 'save_training_state', save)
    monkeypatch.setattr(memory, 'restore_training_state', restore)
    result = memory.probe(tmp_path / 'memory.json', small=small, config=config, threads=1)
    settings = seen['config']
    assert settings['public_range_critic_width'] == config['public_range_critic_width']
    assert settings['public_range_critic_depth'] == config['public_range_critic_depth']
    if small:
        assert settings['num_traversals'] == 1
        assert settings['public_range_critic_capacity'] == 8
        assert settings['public_range_critic_batch_size'] == 2
        assert settings['public_range_critic_train_steps'] == 1
    else:
        assert settings['public_range_critic_capacity'] == config['public_range_critic_capacity']
        assert settings['public_range_critic_batch_size'] == config['public_range_critic_batch_size']
    roots = result['range_critic_replay']
    assert roots['collected_roots'] == 1
    assert roots['filled_roots'] == roots['restored_roots'] == settings['public_range_critic_capacity']
    assert roots['replay_bytes'] == roots['restored_replay_bytes'] > 0
    assert result['dense_replay_bytes']['range_critic'] == roots['replay_bytes']
    assert result['dense_replay_bytes']['total'] == 123 + roots['replay_bytes']
    assert result['checkpoint_roundtrip'] and result['grouping_and_policy_fit']
    assert result['full_capacity'] == (not small)
    assert seen['closed']
