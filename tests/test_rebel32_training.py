"""Real smoke stages, playable exports, and exact joint UCV/ReBeL recovery."""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile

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


def source_fixture(tmp_path, monkeypatch, *, mutate=None):
    repository = Path(training.__file__).resolve().parents[1]
    sources = {name: (repository/name).read_bytes() for name in
               ('hulhe_escher/rebel32_training.py', 'hulhe_escher/game.py')}
    if mutate:
        mutate(sources)
    archive = tmp_path/'original.tar.gz'
    with tarfile.open(archive, 'w:gz') as bundle:
        for name, data in sources.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    digest = hashlib.sha256()
    for name, data in sorted(sources.items()):
        digest.update(name.encode())
        digest.update(data)
    monkeypatch.setattr(training, 'ORIGINAL_SOURCE_SHA256', training.sha256_file(archive))
    monkeypatch.setattr(training, 'ORIGINAL_SOURCE_FINGERPRINT', digest.hexdigest())
    return archive


def test_original_source_guard_checks_archive_and_learning_files(tmp_path, monkeypatch):
    archive = source_fixture(tmp_path, monkeypatch)
    report = training.audit_original_resume_source(archive)
    assert report['checked_original_files'] == 2
    assert report['learning_functions_unchanged']
    archive.write_bytes(archive.read_bytes()+b'changed')
    with pytest.raises(ValueError, match='pinned original training source archive'):
        training.audit_original_resume_source(archive)


@pytest.mark.parametrize('file', ['hulhe_escher/game.py', 'hulhe_escher/rebel32_training.py'])
def test_original_source_guard_rejects_learning_changes(tmp_path, monkeypatch, file):
    def mutate(sources):
        if file.endswith('game.py'):
            sources[file] += b'\n# A different original game implementation.\n'
        else:
            sources[file] = sources[file].replace(b'solver.iteration()', b'solver.iteration(changed=True)')
    archive = source_fixture(tmp_path, monkeypatch, mutate=mutate)
    with pytest.raises(ValueError, match='training source changed|training algorithm functions changed'):
        training.audit_original_resume_source(archive)


def test_original_source_guard_rejects_incorrect_original_fingerprint(tmp_path, monkeypatch):
    archive = source_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(training, 'ORIGINAL_SOURCE_FINGERPRINT', 'wrong')
    with pytest.raises(ValueError, match='fingerprint differs'):
        training.audit_original_resume_source(archive)


def test_pinned_p14_migration_preserves_full_state_and_future_native_resume(completed, tmp_path, monkeypatch):
    root = tmp_path/'training'
    shutil.copytree(completed['root'], root)
    training.stage(root, 'P14', workers=1, threads=1, smoke=True)
    original_manifest = (root/'manifest.json').read_bytes()
    original = read_training_state(root/'recovery/P14')
    original_recovery = (root/'recovery/P14/manifest.json').read_bytes()
    monkeypatch.setattr(training, 'ORIGINAL_SOURCE_FINGERPRINT', completed['manifest']['source_fingerprint'])
    monkeypatch.setattr(training, 'ORIGINAL_P14_RECOVERY_SHA256', training.sha256_file(root/'recovery/P14/manifest.json'))
    monkeypatch.setattr(training, 'source_fingerprint', lambda: 'reviewed-operational-recovery-patch')
    audited = []
    monkeypatch.setattr(training, 'audit_original_resume_source', lambda archive: audited.append(archive))
    archive = tmp_path/'pinned-source.tar.gz'
    report = training.verify(root, 'P14', workers=1, threads=1, smoke=True, resume_source_archive=archive)
    assert report['verified'] and report['source_migration_checked']
    assert (root/'manifest.json').read_bytes() == original_manifest
    assert (root/'recovery/P14/manifest.json').read_bytes() == original_recovery
    with pytest.raises(ValueError, match='manifest differs'):
        training.stage(root, 'P20', workers=1, threads=1, smoke=True)
    training.stage(root, 'P20', workers=1, threads=1, smoke=True, resume_source_archive=archive)
    assert len(audited) == 2
    restored = read_training_state(root/'recovery/P20')
    assert restored['completed_labels'] == ['P4', 'P8', 'P14', 'P20']
    assert restored['ucv']['solver']['num_iteration'] == original['ucv']['solver']['num_iteration']+1
    assert restored['public_learner']['policy_steps'] == original['public_learner']['policy_steps']+1
    assert restored['public_learner']['policy_replay']['total_added'] > original['public_learner']['policy_replay']['total_added']
    assert restored['contract']['source_fingerprint'] == 'reviewed-operational-recovery-patch'
    migration = json.loads((root/'source-migration.json').read_text())
    assert migration['algorithm_changed'] is False and migration['full_state_restored']
    assert training.verify(root, 'P20', workers=1, threads=1, smoke=True)['verified']
    # Subsequent stages use the current exact contract without any import flag.
    training.stage(root, 'P26', workers=1, threads=1, smoke=True)
    assert training.verify(root, 'P26', workers=1, threads=1, smoke=True)['verified']


@pytest.mark.parametrize('change', ['runtime', 'workers', 'fingerprint', 'pointer', 'recovery'])
def test_p14_migration_rejects_every_other_contract_or_source_mismatch(completed, tmp_path, monkeypatch, change):
    root = tmp_path
    saved = deepcopy(completed['manifest'])
    current = deepcopy(saved)
    current['source_fingerprint'] = 'new-source'
    monkeypatch.setattr(training, 'ORIGINAL_SOURCE_FINGERPRINT', saved['source_fingerprint'])
    state = root/'recovery/P14'
    state.mkdir(parents=True)
    (state/'manifest.json').write_text('pinned recovery')
    checksum = training.sha256_file(state/'manifest.json')
    monkeypatch.setattr(training, 'ORIGINAL_P14_RECOVERY_SHA256', checksum)
    pointer = dict(label='P14', state='recovery/P14', recovery_manifest_sha256=checksum)
    if change == 'runtime':
        saved['runtime']['torch'] = 'different'
    elif change == 'workers':
        saved['workers'] = 99
    elif change == 'fingerprint':
        saved['source_fingerprint'] = 'some-other-source'
    elif change == 'pointer':
        pointer['label'] = 'P20'
    elif change == 'recovery':
        (state/'manifest.json').write_text('corrupted recovery')
    (root/'manifest.json').write_text(json.dumps(saved))
    (root/'latest.json').write_text(json.dumps(pointer))
    monkeypatch.setattr(training, 'audit_original_resume_source', lambda archive: pytest.fail('Source audit must follow contract checks'))
    with pytest.raises(ValueError, match='migration requires|restricted to|checksum differs'):
        training.resume_contract(root, current, tmp_path/'source.tar.gz')


def test_verification_failure_persists_phase_and_traceback(completed, tmp_path, monkeypatch):
    (tmp_path/'manifest.json').write_text(json.dumps(completed['manifest']))
    def fail(*args):
        raise ValueError('Deliberate damaged replay shard')
    monkeypatch.setattr(training, 'restore_bundle', fail)
    with pytest.raises(ValueError, match='damaged replay'):
        training.verify(tmp_path, 'P8', workers=1, threads=1, smoke=True)
    report = json.loads((tmp_path/'verify-P8.json').read_text())
    assert report['verified'] is False
    assert report['phase'] == 'full_state_restore'
    assert report['error_type'] == 'ValueError'
    assert 'Deliberate damaged replay shard' in report['traceback']


@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), float('-inf')])
def test_export_verification_rejects_identical_nonfinite_weights(invalid):
    weights = torch.tensor([0., invalid])
    with pytest.raises(ValueError, match='must be finite'):
        training._assert_exact_finite_weights(weights, weights.clone())


def test_export_verification_does_not_relax_weight_equality():
    with pytest.raises(AssertionError):
        training._assert_exact_finite_weights(torch.tensor([1.]), torch.tensor([1.0000001]))


@pytest.mark.parametrize('invalid', [1e-7, float('nan')])
def test_prediction_failure_records_exact_error_without_weakening_check(completed, tmp_path, monkeypatch, invalid):
    root = tmp_path/'training'
    shutil.copytree(completed['root'], root)
    original_policy = training.RebelLearner.policy
    def changed_policy(self, pbs, prior):
        result = original_policy(self, pbs, prior)
        result[0, 0] += invalid
        return result
    monkeypatch.setattr(training.RebelLearner, 'policy', changed_policy)
    with pytest.raises((AssertionError, ValueError)):
        training.verify(root, 'P8', workers=1, threads=1, smoke=True)
    report = json.loads((root/'verify-P8.json').read_text())
    assert report['verified'] is False
    assert report['phase'] == 'policy_predictions'
    diagnostics = report['prediction_diagnostics']
    if np.isfinite(invalid):
        assert diagnostics['maximum_absolute_error'] == pytest.approx(invalid)
        assert diagnostics['expected_finite'] and diagnostics['actual_finite']
    else:
        assert diagnostics['maximum_absolute_error'] is None
        assert diagnostics['expected_finite'] is False
    assert report['traceback']
