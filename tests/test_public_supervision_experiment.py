"""Protocol, publication, provenance and statistical controls for the 32-hour run."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest
import numpy as np
import torch

from hulhe_escher import public_supervision_experiment as experiment
from hulhe_escher import public_supervision_evaluate as evaluation
from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.public_supervision_config import (configuration, specification,
    CHECKPOINT_HOURS, source_spec, PREFIX, BUCKET)
from hulhe_escher.train import write_json


def test_full_architecture_configuration_and_locked_design():
    from hulhe_escher.config import make_solver, validate_config
    torch.set_num_threads(1)
    config = configuration()
    validate_config(config)
    smoke = configuration(True)
    validate_config(smoke)
    assert CHECKPOINT_HOURS == (4, 8, 14, 20, 26, 32)
    assert config['num_traversals'] == 64 and smoke['num_traversals'] == 1
    assert config['regret_target_estimator'] == 'public_all_hands_v1'
    assert config['public_river_samples'] == config['public_baseline_hands'] == 1
    assert config['public_critic_rows'] == 64
    assert config['use_residual_calibration'] is False
    assert config['sampling_uniform_floor_mass'] == 1.0
    assert config['policy_group_sampling'] == 'objective_mass'
    assert config['ave_policy_buffer_size'] == 12000000
    solver = make_solver(smoke, seed=43)
    try:
        for model in [solver.ave_policy_trainer.model, *[t.model for t in solver.regret_trainers]]:
            assert sum(p.numel() for p in model.parameters()) == 777731
    finally:
        if hasattr(solver, 'close'):
            solver.close()
    design = specification()
    assert design['active_training_hours'] == 32 and design['seed'] == 20261115
    assert design['primary_alpha'] == .025 and design['secondary_alpha'] == .01
    assert design['online_search'] is False
    assert design['automatic_retries'] == 0
    assert len(evaluation.comparisons()) == 6
    assert evaluation.comparisons()[0] == ('P32-vs-Wide-P32', 'P32', 'Wide-P32', .025)
    assert all(row[3] == .01 for row in evaluation.comparisons()[1:])


def test_prefix_and_smoke_publication_protection(tmp_path):
    uri = BUCKET+'/'+PREFIX+'20261216-test'
    assert experiment.validate_output(uri+'/') == uri
    for bad in [BUCKET+'/other', 'gs://old/../'+PREFIX+'test',
                'gs://clever-overview-399515-fhp-escher-results/hulhe/'+PREFIX+'test']:
        with pytest.raises(ValueError):
            experiment.validate_output(bad)
    with pytest.raises(ValueError, match='cannot publish'):
        experiment.run(tmp_path/'smoke', smoke=True, upload_uri=uri)
    with pytest.raises(ValueError, match='requires'):
        experiment.run(tmp_path/'production')
    assert not (tmp_path/'smoke').exists()
    assert not (tmp_path/'production').exists()


def test_failed_preflight_prevents_training(tmp_path, monkeypatch):
    calls = []
    def child(command, *args, **kwargs):
        calls.append(command)
        return {'returncode': 1, 'timed_out': False}
    monkeypatch.setattr(experiment, 'run_child', child)
    monkeypatch.setattr(experiment, 'memory_gate', lambda *a, **k: pytest.fail('No memory probe after failed gate'))
    monkeypatch.setattr(experiment, 'train_stages', lambda *a, **k: pytest.fail('No training after failed gate'))
    root = tmp_path/'failed'
    with pytest.raises(RuntimeError, match='integration gate'):
        experiment.run(root, smoke=True)
    assert len(calls) == 1 and 'hulhe_escher.public_supervision_preflight' in calls[0]
    assert json.loads((root/'failure.json').read_text())['error_type'] == 'RuntimeError'


def test_capacity_probe_supports_weighted_replay_without_calibration(tmp_path, monkeypatch):
    from hulhe_escher import memory_preflight as memory
    def buffer():
        return SimpleNamespace(buffer_size=4, infostate_buf=np.empty((4, 6), np.float32),
            q_value_buf=np.empty((4, 3), np.float32), q_value_mask_buf=np.empty((4, 3), np.float32),
            iteration_buf=np.empty((4, 1), np.float32), sample_weight_buf=np.empty(4, np.float64))
    average = SimpleNamespace(buffer=buffer(), last_fit_diagnostics={'group_sampling': 'objective_mass'})
    solver = SimpleNamespace(ave_policy_trainer=average,
        regret_trainers=[SimpleNamespace(buffer=buffer()), SimpleNamespace(buffer=buffer())],
        q_value_trainer=SimpleNamespace(members=[SimpleNamespace(buffer=buffer())]),
        calibration_trainer=None, iteration=lambda: None,
        feature_encoder=SimpleNamespace(replay_context_columns=lambda: (slice(0, 2), slice(2, 6))),
        train_average_policy=lambda: None)
    def make(config, **kwargs):
        assert config['num_traversals'] == 1
        return solver
    monkeypatch.setattr(memory, 'make_solver', make)
    monkeypatch.setattr(memory, 'learner_replay_allocation', lambda _: 123)
    monkeypatch.setattr(memory, 'build_training_state', lambda *a, **k: {'state': 'synthetic'})
    monkeypatch.setattr(memory, 'save_training_state', lambda *a: None)
    monkeypatch.setattr(memory, 'read_training_state', lambda *a: {'state': 'synthetic'})
    monkeypatch.setattr(memory, 'restore_training_state', lambda *a, **k: None)
    result = memory.probe(tmp_path/'memory.json', small=True, config=configuration(True), threads=1)
    assert result['checkpoint_roundtrip'] and result['grouping_and_policy_fit']
    assert np.array_equal(average.buffer.sample_weight_buf, np.ones(4))


def test_historical_pin_rejects_corruption_before_loading(tmp_path, monkeypatch):
    fake = tmp_path/'fake.pkl'
    fake.write_bytes(b'incorrect')
    monkeypatch.setattr(experiment, 'transfer', lambda *args: shutil.copyfile(fake, args[-1]))
    monkeypatch.setattr(experiment, 'load_checkpoint_payload', lambda *a: pytest.fail('Do not load an unverified policy'))
    root = tmp_path/'run'
    root.mkdir()
    with pytest.raises(ValueError, match='source hash mismatch'):
        experiment.prepare_historical(root, 'gs://new/inputs')


def test_historical_completed_identity_and_smoke_substitute(tmp_path, monkeypatch):
    source = tmp_path/'source'
    source.mkdir()
    (source/'Wide-P32.pkl').write_bytes(b'verified-test-policy')
    config = {'identity': 'test-wide'}
    digest = sha256_file(source/'Wide-P32.pkl')
    plan = dict(config=config, seed=7)
    record = dict(smoke=False, active_seconds=32*3600+1, outer_iteration=953,
                  sha256=digest, metrics={'policy_validation': {'group_sampling': 'objective_mass'}})
    training = dict(status='TRAINING_COMPLETE', smoke=False, fresh_initialization=True,
        final_recovery_verified=True, checkpoints={'P32': record}, config=config, seed=7)
    write_json(source/'Wide-P32-launch.json', plan)
    write_json(source/'Wide-P32-scaling.json', training)
    sources = dict(files={p.name: dict(sha256=sha256_file(p), uri='gs://source/'+p.name)
                          for p in source.iterdir()})
    monkeypatch.setattr(experiment, 'source_spec', lambda: copy.deepcopy(sources))
    monkeypatch.setattr(experiment, 'transfer', lambda *a: shutil.copyfile(source/a[-2].rsplit('/', 1)[-1], a[-1]))
    payload = dict(outer_iteration=953, training_config=config, seed=7,
                   game=experiment.serialisable_game_definition())
    monkeypatch.setattr(experiment, 'load_checkpoint_payload', lambda _: payload)
    root = tmp_path/'valid'; root.mkdir()
    result = experiment.prepare_historical(root, 'gs://new/inputs')
    assert result['smoke'] is False
    payload['outer_iteration'] = 952
    root = tmp_path/'wrong'; root.mkdir()
    with pytest.raises(ValueError, match='identity mismatch'):
        experiment.prepare_historical(root, 'gs://new/inputs')
    root = tmp_path/'smoke'; root.mkdir()
    (root/'P32.pkl').write_bytes(b'smoke-policy')
    result = experiment.prepare_historical(root, smoke=True)
    assert result['smoke'] is True
    assert result['files']['Wide-P32.pkl']['uri'] == 'OFFLINE_SMOKE_SUBSTITUTE'


def test_collector_diagnostics_required_and_preserved(tmp_path):
    training = tmp_path/'training'; training.mkdir()
    row = dict(iteration=1, learner_seconds=3., public_supervision={'public_roots': 2, 'weighted_rows': 100})
    write_json(training/'metrics_000001.json', row)
    result = experiment.supervision_diagnostics(tmp_path)
    assert result['rows'][0]['diagnostics'] == row['public_supervision']
    assert result['totals'] == row['public_supervision']
    del row['public_supervision']
    write_json(training/'metrics_000001.json', row)
    with pytest.raises(ValueError, match='Missing public supervision'):
        experiment.supervision_diagnostics(tmp_path)


def test_orchestration_preserves_training_on_evaluation_failure(tmp_path, monkeypatch):
    stages = []
    def child(command, *args, **kwargs):
        if 'hulhe_escher.public_supervision_preflight' in command:
            stages.append('integration')
            return {'returncode': 0}
        assert 'hulhe_escher.public_supervision_evaluate' in command
        stages.append('evaluation')
        return {'returncode': 1}
    def training(root, config_path, **kwargs):
        stages.append('training')
        assert kwargs['checkpoint_hours'] == CHECKPOINT_HOURS
        assert kwargs['workers'] == kwargs['threads'] == 1
        assert json.loads(config_path.read_text()) == configuration(True)
        (root/'P32.pkl').write_bytes(b'preserved-policy')
        (root/'training').mkdir()
        (root/'training/latest.json').write_text('{"state":"verified-state"}')
        return dict(status='TRAINING_COMPLETE')
    monkeypatch.setattr(experiment, 'run_child', child)
    monkeypatch.setattr(experiment, 'memory_gate', lambda *a, **k: stages.append('memory'))
    monkeypatch.setattr(experiment, 'train_stages', training)
    monkeypatch.setattr(experiment, 'data_diagnostics', lambda *a, **k: None)
    monkeypatch.setattr(experiment, 'supervision_diagnostics', lambda *a, **k: None)
    root = tmp_path/'run'
    with pytest.raises(RuntimeError, match='Training preserved'):
        experiment.run(root, smoke=True)
    assert stages == ['integration', 'memory', 'training', 'evaluation']
    assert (root/'P32.pkl').read_bytes() == b'preserved-policy'
    assert json.loads((root/'training/latest.json').read_text())['state'] == 'verified-state'
    assert (root/'resume.json').exists()
    assert json.loads((root/'evaluation-process.json').read_text())['returncode'] == 1


def test_evaluator_rejects_wrong_training_before_loading(tmp_path):
    write_json(tmp_path/'scaling.json', dict(status='TRAINING_COMPLETE', final_recovery_verified=True,
        labels=[f'P{x}' for x in CHECKPOINT_HOURS], smoke=True, config={}))
    with pytest.raises(ValueError, match='training contract'):
        evaluation.run(tmp_path, smoke=True)
    assert not (tmp_path/'evaluation').exists()


def test_evaluation_uses_paired_fo2_contrast_and_no_policy_selection(tmp_path, monkeypatch):
    checkpoints = {}
    for hour in CHECKPOINT_HOURS:
        label = f'P{hour}'
        path = tmp_path/(label+'.pkl'); path.write_bytes(label.encode())
        record = dict(sha256=sha256_file(path), smoke=True)
        write_json(tmp_path/(label+'.json'), record)
        checkpoints[label] = record
    write_json(tmp_path/'scaling.json', dict(status='TRAINING_COMPLETE', final_recovery_verified=True,
        labels=list(checkpoints), smoke=True, config=configuration(True), checkpoints=checkpoints))
    experiment.prepare_historical(tmp_path, smoke=True)
    def wait(root, label, deadline):
        return root/(label+'.pkl'), checkpoints[label]
    monkeypatch.setattr(evaluation, 'wait_policy', wait)
    calls = []
    def fake_panel(specs, matches, coefficients, output, **kwargs):
        Path(output).mkdir(parents=True)
        calls.append((matches, coefficients, kwargs))
        return dict(status='COMPLETE')
    monkeypatch.setattr(evaluation, 'panel', fake_panel)
    result = evaluation.run(tmp_path, smoke=True, seconds=100)
    assert result['status'] == 'COMPLETE'
    assert len(calls) == 7
    assert calls[0][2]['alpha'] == .025
    assert calls[1][1] == {'P32': 1., 'Wide-P32': -1.}
    assert len(calls[1][0]) == 7 and calls[1][2]['descriptive'] is True
    assert all(call[2]['alpha'] == .01 for call in calls[2:])
    assert result['fo2']['opponent_variant'].startswith('OFFLINE')


def test_bundle_is_offline_locked_and_stages_only_pinned_inputs(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
    import launch_public_supervision32_batch as launch
    bundle = tmp_path/'bundle'
    calls = []
    monkeypatch.setattr(launch.subprocess, 'run', lambda args, **kwargs: calls.append(args))
    plan = launch.build_bundle(bundle, run_name=PREFIX+'test')
    assert calls == []
    assert plan['project'] == 'praxis-citron-391817' and plan['region'] == 'us-central1'
    assert plan['checkpoint_hours'] == list(CHECKPOINT_HOURS)
    assert plan['collection_workers'] == plan['training_threads'] == 8
    assert plan['config'] == configuration()
    job = json.loads((bundle/'job.json').read_text())
    task = job['taskGroups'][0]['taskSpec']
    assert task['maxRetryCount'] == 0 and task['maxRunDuration'] == str(56*3600)+'s'
    assert task['runnables'][0]['container']['options'] == '--shm-size=4g'
    assert plan['ray_object_store_bytes'] == 2*1024**3
    vm = job['allocationPolicy']['instances'][0]['policy']
    assert vm['machineType'] == 'c4-standard-16' and vm['bootDisk']['sizeGb'] == 200
    assert job['allocationPolicy']['location']['allowedLocations'] == ['regions/us-central1']
    with tarfile.open(bundle/'source.tar.gz') as archive:
        names = archive.getnames()
    assert 'hulhe_escher/public_supervision_experiment.py' in names
    assert not any(n.startswith(('outputs/', '.env', '.git/')) or n.endswith('.pkl') for n in names)
    assert launch.validate_prepared(bundle) == plan
    monkeypatch.setattr(launch, 'verify_cloud_destination', lambda *a, **k: None)
    launch.submit(bundle)
    staged = [args for args in calls if args[:3] == ['gcloud', 'storage', 'cp']]
    assert len(staged) == 7 and all('--if-generation-match=0' in args for args in staged)
    assert calls[-1][:4] == ['gcloud', 'batch', 'jobs', 'submit']
    calls.clear()
    (bundle/'job.json').write_text('{}')
    with pytest.raises(ValueError, match='job hash'):
        launch.submit(bundle)
    assert calls == []


def test_bundle_rejects_source_and_config_mutation(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
    import launch_public_supervision32_batch as launch
    root = tmp_path/'bundle'
    launch.build_bundle(root, run_name=PREFIX+'mutation')
    (root/'scaling-config.json').write_text('{}')
    with pytest.raises(ValueError, match='training configuration'):
        launch.validate_prepared(root)
    (root/'scaling-config.json').write_text(json.dumps(configuration()))
    (root/'source.tar.gz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='source archive hash'):
        launch.validate_prepared(root)
    with pytest.raises(ValueError):
        launch.build_bundle(tmp_path/'bad', run_name='hulhe-other-test')
