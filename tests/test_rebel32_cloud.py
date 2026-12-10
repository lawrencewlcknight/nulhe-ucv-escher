"""Offline ReBeL32 protocol locks, cloud packaging and publication boundaries."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile

import pytest

from hulhe_escher import rebel32_experiment as experiment
from hulhe_escher.precision56_config import configuration
from hulhe_escher.rebel32_config import CHECKPOINT_HOURS, JOB_HOURS, specification

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import launch_rebel32_batch as launcher
import launch_scaling_batch
from launch_learning_check import source_archive


def test_baseline_and_schedule_preserve_fresh_wide_precision_contract():
    design = specification()
    assert design['baseline'] == configuration(network='wide')
    assert design['baseline']['ave_policy_buffer_size'] == 12000000
    assert design['baseline']['regret_target_estimator'] == 'precision_combined_v1'
    assert design['baseline']['policy_group_sampling'] == 'objective_mass'
    assert CHECKPOINT_HOURS == (4, 8, 14, 20, 26, 32)
    assert design['checkpoint_hours'] == list(CHECKPOINT_HOURS)
    assert design['active_training_hours'] == 32
    assert design['rebel']['search_iterations'] == 1024
    assert design['rebel']['search_workers'] == 8
    assert design['rebel']['exploration_probability'] == .25
    assert (design['rebel']['width'], design['rebel']['depth']) == (1536, 6)
    assert not design['rebel']['canonicalize'] and not design['rebel']['zero_value_output']
    assert design['automatic_retries'] == 0


def test_prepare_is_offline_and_archive_contains_full_rebel_source(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: pytest.fail('Preparation made an external call'))
    output = tmp_path/'launch'
    plan = launcher.build_bundle(output, run_name='hulhe-wide-rebel32-offline-test')
    assert plan['machine'] == 'c4-standard-16'
    assert plan['collection_workers'] == plan['search_workers'] == plan['training_threads'] == 8
    assert plan['source_sha256'] == hashlib.sha256((output/'source.tar.gz').read_bytes()).hexdigest()
    assert plan['job_sha256'] == hashlib.sha256((output/'job.json').read_bytes()).hexdigest()
    job = json.loads((output/'job.json').read_text())
    task = job['taskGroups'][0]['taskSpec']
    vm = job['allocationPolicy']['instances'][0]['policy']
    assert task['maxRetryCount'] == 0
    assert task['maxRunDuration'] == f'{JOB_HOURS*3600}s' == '259200s'
    assert task['computeResource']['cpuMilli'] == 16000
    assert vm['machineType'] == 'c4-standard-16' and vm['bootDisk']['sizeGb'] == 200
    with tarfile.open(output/'source.tar.gz') as archive:
        names = set(archive.getnames())
    required = {f'hulhe_escher/{name}.py' for name in (
        'rebel_public', 'rebel_search', 'rebel_selfplay', 'rebel_policy', 'rebel_networks',
        'rebel32_config', 'rebel32_training', 'rebel32_experiment', 'rebel32_evaluate')}
    assert required <= names
    assert not any(n.startswith(('outputs/', '.git/', '.codex/')) or '.env' in n
                   or n.endswith(('.pkl', '.pt', '.jsonl', '.log')) for n in names)
    script = (output/'batch.sh').read_text()
    assert 'hulhe_escher.rebel32_experiment' in script and '--smoke' not in script


def test_source_archive_excludes_local_secret_and_generated_artifacts(tmp_path):
    repo = tmp_path/'repo'
    repo.mkdir()
    for name in ('pyproject.toml', 'README.md'):
        (repo/name).write_text('fixture')
    for name in ('hulhe_escher', 'unbiased_escher', 'adaptive_escher', 'vr_deep_cfr'):
        (repo/name).mkdir()
        (repo/name/'module.py').write_text('x = 1\n')
    (repo/'.env').write_text('DUMMY_SECRET=do-not-upload\n')
    (repo/'outputs').mkdir()
    (repo/'outputs/private.json').write_text('{"secret":"do-not-upload"}')
    (repo/'hulhe_escher/private.pkl').write_bytes(b'not-code')
    (repo/'hulhe_escher/linked.py').symlink_to(repo/'.env')
    target = tmp_path/'source.tar.gz'
    source_archive(repo, target)
    with tarfile.open(target) as archive:
        names = archive.getnames()
    assert 'hulhe_escher/module.py' in names
    assert '.env' not in names and 'outputs/private.json' not in names
    assert 'hulhe_escher/private.pkl' not in names and 'hulhe_escher/linked.py' not in names


@pytest.mark.parametrize('changed', ['job', 'config', 'source', 'protocol'])
def test_prepared_bundle_rejects_tampering_before_upload(tmp_path, monkeypatch, changed):
    output = tmp_path/'launch'
    launcher.build_bundle(output, run_name='hulhe-wide-rebel32-tamper-test')
    calls = []
    monkeypatch.setattr(launch_scaling_batch.subprocess, 'run', lambda *a, **k: calls.append(a))
    if changed == 'job':
        path = output/'job.json'
        job = json.loads(path.read_text())
        job['taskGroups'][0]['taskSpec']['maxRetryCount'] = 1
        path.write_text(json.dumps(job))
    elif changed == 'config':
        path = output/'scaling-config.json'
        config = json.loads(path.read_text())
        config['ave_policy_buffer_size'] = 32
        path.write_text(json.dumps(config))
    elif changed == 'source':
        (output/'source.tar.gz').write_bytes(b'changed-source')
    else:
        path = output/'launch.json'
        plan = json.loads(path.read_text())
        plan['rebel']['search_iterations'] = 2
        path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match='mismatch|locked'):
        launcher.submit(output)
    assert not calls


def test_prepared_submission_claims_prefix_before_paid_compute(tmp_path, monkeypatch):
    output = tmp_path/'launch'
    plan = launcher.build_bundle(output, run_name='hulhe-wide-rebel32-submit-test')
    calls = []
    monkeypatch.setattr(launch_scaling_batch.subprocess, 'run', lambda command, **kw: calls.append(command))
    launcher.submit(output)
    assert len(calls) == 5
    assert calls[0][-1] == plan['uri']+'/launch.json'
    assert all(c[:4] == ['gcloud', 'storage', 'cp', '--if-generation-match=0'] for c in calls[:4])
    assert calls[-1][:5] == ['gcloud', 'batch', 'jobs', 'submit', plan['job_name']]


def test_checkpoint_payloads_precede_completion_markers_and_latest_pointer(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(experiment, 'transfer', lambda *args: calls.append(args))
    experiment.publish_checkpoint(tmp_path, 'gs://test/new-run', 'P32')
    assert calls[0][0] == 'rsync'
    assert calls[0][calls[0].index('--exclude')+1] == r'^manifest\.json$'
    assert calls[0][-1] == 'gs://test/new-run/training/recovery/P32'
    assert calls[1][-1].endswith('/recovery/P32/manifest.json')
    destinations = [c[-1] for c in calls]
    assert destinations.index('gs://test/new-run/training/P32.ucv.pkl') < len(calls)-2
    assert destinations.index('gs://test/new-run/training/P32.rebel.pt') < len(calls)-2
    assert destinations[-2:] == ['gs://test/new-run/training/P32.json',
                                 'gs://test/new-run/training/latest.json']


@pytest.mark.parametrize('failure', [0, 1, 2, 4])
def test_failed_checkpoint_upload_cannot_advance_latest_pointer(tmp_path, monkeypatch, failure):
    calls = []
    def transfer(*args):
        calls.append(args)
        if len(calls)-1 == failure:
            raise RuntimeError('upload failed')
    monkeypatch.setattr(experiment, 'transfer', transfer)
    with pytest.raises(RuntimeError, match='upload failed'):
        experiment.publish_checkpoint(tmp_path, 'gs://test/new-run', 'P32')
    assert not any(str(c[-1]).endswith('/latest.json') for c in calls)


def test_analysis_sync_excludes_models_recovery_logs_and_journals(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(experiment, 'transfer', lambda *args: calls.append(args))
    experiment.sync_analysis(tmp_path, 'gs://test/new-run')
    pattern = calls[0][calls[0].index('--exclude')+1]
    for name in ('protocol.json', 'resume.json', 'joint-memory-gate.json',
                 'training/verify-P32.json', 'evaluation/report.json',
                 'evaluation/P32-vs-UCV-P32/report.json', 'evaluation/P32-vs-FO2/plan.json'):
        assert not re.search(pattern, name), name
    for name in ('experiment.json', 'source.tar.gz', 'training/P32.ucv.pkl', 'training/P32.rebel.pt',
                 'training/P32.json', 'training/manifest.json', 'training/latest.json',
                 'training/recovery/P32/manifest.json', 'training/recovery/P32/state.pkl',
                 'fo2-assets/build.json', 'evaluation.log', 'evaluation/confirmation.jsonl'):
        assert re.search(pattern, name), name


def test_final_experiment_marker_is_published_after_all_analysis(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(experiment, 'transfer', lambda *args: calls.append(args))
    experiment.publish_analysis(tmp_path, 'gs://test/new-run/')
    assert calls[0][0] == 'rsync'
    assert re.search(calls[0][calls[0].index('--exclude')+1], 'experiment.json')
    assert calls[-1] == ('cp', tmp_path/'experiment.json', 'gs://test/new-run/experiment.json')


def test_failed_analysis_sync_never_publishes_completion_marker(tmp_path, monkeypatch):
    calls = []
    def transfer(*args):
        calls.append(args)
        raise RuntimeError('analysis upload failed')
    monkeypatch.setattr(experiment, 'transfer', transfer)
    with pytest.raises(RuntimeError, match='analysis upload failed'):
        experiment.publish_analysis(tmp_path, 'gs://test/new-run')
    assert len(calls) == 1 and calls[0][0] == 'rsync'


def test_local_recovery_retention_keeps_current_and_playable_exports(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, 'transfer', lambda *args: pytest.fail('Retention touched cloud data'))
    training = tmp_path/'training'
    for label in ('P4', 'P8'):
        state = training/'recovery'/label
        state.mkdir(parents=True)
        (state/'state.pkl').write_bytes(b'recovery')
        (state/'manifest.json').write_text('{}')
        for suffix in ('ucv.pkl', 'rebel.pt', 'json'):
            (training/f'{label}.{suffix}').write_bytes(b'playable-or-marker')
    removed = experiment.prune_uploaded_local_recovery(tmp_path, ['P4', 'P8'], 'P8')
    assert removed == ['P4']
    assert not (training/'recovery/P4').exists()
    assert (training/'recovery/P8/state.pkl').read_bytes() == b'recovery'
    assert all((training/f'{label}.{suffix}').read_bytes() == b'playable-or-marker'
               for label in ('P4', 'P8') for suffix in ('ucv.pkl', 'rebel.pt', 'json'))


def test_local_recovery_retention_refuses_symlink(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, 'transfer', lambda *args: pytest.fail('Retention touched cloud data'))
    outside = tmp_path/'preserved'
    outside.mkdir()
    (outside/'payload').write_bytes(b'preserve')
    recovery = tmp_path/'training/recovery'
    recovery.mkdir(parents=True)
    (recovery/'P4').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='Unexpected recovery path'):
        experiment.prune_uploaded_local_recovery(tmp_path, ['P4'], 'P8')
    assert (outside/'payload').read_bytes() == b'preserve'
    assert (recovery/'P4').is_symlink()
