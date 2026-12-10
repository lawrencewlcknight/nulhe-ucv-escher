"""Real smoke stages, playable exports, and exact joint UCV/ReBeL recovery."""
from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from hulhe_escher import rebel32_training as training
from hulhe_escher.checkpointing import LoadedHULHEPolicy
from hulhe_escher.game import load_hulhe_game
from hulhe_escher.search_game import SearchGame
from hulhe_escher.training_state import build_training_state, read_training_state


def assert_same(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_same(a, b)
    elif torch.is_tensor(left):
        torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, float) and np.isnan(left):
        assert np.isnan(right)
    else:
        assert left == right


@pytest.fixture(scope='module')
def completed(tmp_path_factory):
    root = tmp_path_factory.mktemp('rebel32-joint-training')
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    # A stable source identity isolates this integration test from simultaneous
    # developer edits; contract mismatch rejection is tested independently.
    fingerprint = training.source_fingerprint()
    patch = pytest.MonkeyPatch()
    patch.setattr(training, 'source_fingerprint', lambda: fingerprint)
    try:
        first = training.stage(root, 'P4', workers=1, threads=1, smoke=True)
        first_verified = training.verify(root, 'P4', workers=1, threads=1, smoke=True)
        manifest = json.loads((root/'manifest.json').read_text())
        p4 = read_training_state(root/'recovery/P4')

        # Continue the same P4 state without a new stage boundary and retain
        # every learnable and stochastic state for comparison with P8 recovery.
        solver, learner, rng, _, labels = training.restore_bundle(root, manifest)
        assert labels == ['P4']
        try:
            metrics = training.run_cycle(solver, learner, rng, manifest['design']['rebel'])
            saved_rng = solver._capture_rng_state()
            try:
                solver.train_average_policy()
            finally:
                solver._restore_rng_state(saved_rng)
            expected_base = deepcopy(build_training_state(solver, seed=manifest['design']['seed'],
                repository_commit=manifest['source_fingerprint'], config=manifest['design']['baseline'],
                checkpoint_id='P8', captured_checkpoints=[]))
            expected_public = learner.state_dict()
            expected_collector = deepcopy(rng.bit_generator.state)
        finally:
            if hasattr(solver, 'close'):
                solver.close()

        second = training.stage(root, 'P8', workers=1, threads=1, smoke=True)
        second_verified = training.verify(root, 'P8', workers=1, threads=1, smoke=True)
        p8 = read_training_state(root/'recovery/P8')
        yield dict(root=root, manifest=manifest, p4=p4, p8=p8, first=first, second=second,
                   first_verified=first_verified, second_verified=second_verified,
                   expected_base=expected_base, expected_public=expected_public,
                   expected_collector=expected_collector, expected_metrics=metrics)
    finally:
        patch.undo()
        torch.set_num_threads(previous_threads)


def test_real_p4_and_p8_smoke_stages_write_verified_full_recovery(completed):
    assert completed['first']['iteration'] == 1
    assert completed['second']['iteration'] == 2
    assert completed['second']['active_seconds'] > completed['first']['active_seconds']
    assert completed['p8']['completed_labels'] == ['P4', 'P8']
    assert completed['p8']['public_learner']['value_steps'] == 2
    assert completed['p8']['public_learner']['policy_steps'] == 2
    for result in (completed['first_verified'], completed['second_verified']):
        assert result['verified'] and result['full_joint_state']
        assert result['all_shard_hashes_verified'] and result['all_export_weights_exact']
        assert result['policy_predictions_exact']
        assert result['value_replay_roots'] > 0 and result['policy_replay_roots'] > 0
    for label in ('P4', 'P8'):
        assert (completed['root']/f'{label}.rebel.pt').is_file()
        assert (completed['root']/f'{label}.ucv.pkl').is_file()
        assert (completed['root']/f'recovery/{label}/manifest.json').is_file()


def test_combined_resume_exactly_preserves_all_models_optimizers_replays_and_rng(completed):
    actual = completed['p8']
    expected = completed['expected_base']
    for key in ('regret_trainers', 'average_policy_trainer', 'q_ensemble', 'calibration',
                'gate_controller', 'rng', 'replay_rng', 'actors', 'parallel_contract'):
        assert_same(expected[key], actual['ucv'][key])
    for key in ('num_iteration', 'episode', 'nodes_touched', 'minimum_sample_probability'):
        assert_same(expected['solver'][key], actual['ucv']['solver'][key])
    assert_same(completed['expected_public'], actual['public_learner'])
    assert_same(completed['expected_collector'], actual['collector_rng'])
    assert actual['public_learner']['value_optimizer']['state']
    assert actual['public_learner']['policy_optimizer']['state']
    assert actual['public_learner']['value_replay']['total_added'] > completed['p4']['public_learner']['value_replay']['total_added']
    assert actual['public_learner']['policy_replay']['total_added'] > completed['p4']['public_learner']['policy_replay']['total_added']


def test_both_exports_play_legal_full_game_actions_without_online_search(completed):
    public = training.load_playable(completed['root']/'P8.rebel.pt')
    native = LoadedHULHEPolicy(load_hulhe_game(), completed['root']/'P8.ucv.pkl')
    state = SearchGame().new_initial_state()
    for card in (48, 49, 50, 51):
        state.apply_action(card)
    board = iter((0, 5, 10, 15, 20))
    streets = set()
    while not state.is_terminal():
        if state.is_chance_node():
            state.apply_action(next(board))
            continue
        streets.add(state.decision_view().street)
        for policy in (public, native):
            row = policy.action_probabilities(state._native)
            assert set(row) == set(state.legal_actions())
            assert all(np.isfinite(value) and value >= 0 for value in row.values())
            assert sum(row.values()) == pytest.approx(1)
        assert public.last_diagnostics['online_search'] is False
        assert public.last_diagnostics['full_hand_rows'] == 1326
        state.apply_action(1)
    assert streets == {0, 1, 2, 3}


def test_resume_rejects_changed_contract_and_skipped_checkpoint(completed, monkeypatch):
    with pytest.raises(ValueError, match='checkpoint order'):
        training.stage(completed['root'], 'P20', workers=1, threads=1, smoke=True)
    monkeypatch.setattr(training, 'source_fingerprint', lambda: 'different-source-identity')
    with pytest.raises(ValueError, match='manifest differs'):
        training.stage(completed['root'], 'P14', workers=1, threads=1, smoke=True)
