"""Pinned river-learning recovery staging and immutable new-project Batch packaging."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import launch_river_learning_resume as launcher


@pytest.fixture
def source_pins(tmp_path, monkeypatch):
    names = list(launcher._metadata_sources()) + [f'dataset/root-{i:05d}.pkl' for i in range(2560)]
    files = {name: dict(uri=launcher._expected_source_uri(name),
                       sha256=hashlib.sha256(name.encode()).hexdigest(),
                       bytes=len(name), generation=str(index + 100))
             for index, name in enumerate(names)}
    files['source/P320.pkl']['sha256'] = launcher.POLICY_SHA256
    files['source/manifest.json']['sha256'] = launcher.MANIFEST_SHA256
    sources = dict(schema_version=1, source_uri=launcher.SOURCE_URI,
                   source_run=launcher.SOURCE_RUN, files=files,
                   file_count=len(files), total_bytes=sum(r['bytes'] for r in files.values()))
    path = tmp_path / 'sources.json'
    path.write_text(json.dumps(sources))
    monkeypatch.setattr(launcher, 'SOURCES', path)

    def archive(repository, destination):
        data = path.read_bytes()
        with tarfile.open(destination, 'w:gz') as handle:
            member = tarfile.TarInfo(launcher.SOURCE_MEMBER)
            member.size = len(data)
            handle.addfile(member, io.BytesIO(data))

    monkeypatch.setattr(launcher, 'source_archive', archive)
    return sources


def prepare(tmp_path, **changes):
    options = dict(run_name=launcher.PREFIX + 'test')
    options.update(changes)
    path = tmp_path / 'launch'
    return path, launcher.build_bundle(path, **options)


def test_offline_bundle_restores_original_training_and_evaluation_protocol(source_pins, tmp_path, monkeypatch):
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **k: pytest.fail('Preparation must be offline'))
    path, plan = prepare(tmp_path)
    assert plan['project'] == 'praxis-citron-391817' and plan['region'] == 'us-central1'
    assert plan['protocol'] == 'hulhe_wide_p320_river_learning_resume_v1'
    assert plan['source_checkpoint'] == 'wide_P320' and plan['source_run'] == launcher.SOURCE_RUN
    assert plan['original_specification'] == launcher.original_specification()
    assert not any(plan[k] for k in ['collection', 'teacher_solves', 'online_search',
                                     'base_retrained', 'prior_partial_fits_reused'])
    assert plan['frozen_teacher_roots'] == 2560
    assert plan['fitting_seeds'] == [104729, 130363] and plan['fitting_epochs'] == [5, 10, 20]
    assert plan['workers'] == plan['training_threads'] == 8
    assert (plan['experiment_ceiling_hours'], plan['max_task_hours']) == (22, 24)
    assert plan['staged_source_bytes'] == sum(record['bytes'] for record in source_pins['files'].values())
    job = json.loads((path / 'job.json').read_text())
    assert job['allocationPolicy']['location']['allowedLocations'] == ['regions/us-central1']
    assert job['allocationPolicy']['serviceAccount']['email'] == launcher.SERVICE_ACCOUNT
    vm = job['allocationPolicy']['instances'][0]['policy']
    assert vm['machineType'] == 'c4-standard-16' and vm['provisioningModel'] == 'STANDARD'
    assert vm['bootDisk']['sizeGb'] == 150 and vm['bootDisk']['type'] == 'hyperdisk-balanced'
    task = job['taskGroups'][0]['taskSpec']
    assert task['maxRetryCount'] == 0 and task['maxRunDuration'] == '86400s'
    script = (path / 'batch.sh').read_text()
    assert 'hulhe_escher.river_learning_resume' in script
    assert '--input-uri ' + plan['uri'] + '/inputs' in script
    assert launcher.validate_prepared(path) == plan


@pytest.mark.parametrize('changes,match', [
    ({'project': 'clever-overview-399515'}, 'new project'),
    ({'bucket': 'gs://clever-overview-399515-fhp-escher-results/new-folder'}, 'original source bucket'),
    ({'bucket': 'gs://new-source-bucket/a/../bad'}, 'Invalid output'),
    ({'service_account': 'old@clever-overview-399515.iam.gserviceaccount.com'}, 'service account'),
    ({'run_name': 'hulhe-wide-unrelated-test'}, 'beginning'),
    ({'region': 'us-central1-a'}, 'region'),
])
def test_reject_unsafe_destination_before_writing(source_pins, tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        prepare(tmp_path, **changes)
    assert not (tmp_path / 'launch').exists()


@pytest.mark.parametrize('field,value,match', [
    ('sha256', 'bad', 'checksum'),
    ('generation', None, 'generation'),
    ('bytes', -1, 'byte count'),
    ('uri', 'gs://unrelated-bucket/file', 'exact relative path'),
])
def test_source_pin_must_include_generation_digest_size_and_exact_location(source_pins, field, value, match):
    record = next(iter(source_pins['files'].values()))
    record[field] = value
    with pytest.raises(ValueError, match=match):
        launcher.validate_sources(source_pins)


@pytest.mark.parametrize('name', ['../escape', '/absolute', 'training//empty', 'training/latest.json'])
def test_source_paths_cannot_escape_or_follow_latest(source_pins, name):
    source_pins['files'] = {name: next(iter(source_pins['files'].values()))}
    with pytest.raises(ValueError, match='relative path'):
        launcher.validate_sources(source_pins)


@pytest.mark.parametrize('name', ['launch.json', 'source.tar.gz', 'job.json', 'batch.sh'])
def test_prepared_tampering_fails_before_google(source_pins, tmp_path, monkeypatch, name):
    path, _ = prepare(tmp_path)
    (path / name).write_bytes(b'changed')
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **k: pytest.fail('Invalid bundle contacted Google'))
    with pytest.raises(ValueError):
        launcher.submit(path)


def test_rehashed_protocol_change_is_still_rejected(source_pins, tmp_path):
    path, _ = prepare(tmp_path)
    plan = json.loads((path / 'launch.json').read_text())
    plan['fitting_epochs'] = [100]
    (path / 'launch.json').write_text(json.dumps(plan))
    (path / 'launch.sha256').write_text(launcher._sha(path / 'launch.json'))
    with pytest.raises(ValueError, match='fixed recovery protocol'):
        launcher.validate_prepared(path)


def test_submission_stages_only_generation_pinned_closure_before_compute(source_pins, tmp_path, monkeypatch):
    path, plan = prepare(tmp_path)
    calls, checks = [], []
    monkeypatch.setattr(launcher, 'verify_cloud_destination', lambda plan, **kw: checks.append(kw))
    monkeypatch.setattr(launcher.subprocess, 'run', lambda args, **kw: calls.append(args))
    launcher.submit(path)
    assert 'teacher roots' in checks[0]['artifact_description']
    assert calls[0][-1] == plan['uri'] + '/launch.json'
    copies = calls[1:-3]
    assert len(copies) == 26  # 20 batches of 128 roots plus six metadata files
    assert all(c[:4] == ['gcloud', 'storage', 'cp', '--if-generation-match=0'] for c in calls[:-1])
    expected = {record['uri'] + '#' + record['generation'] for record in source_pins['files'].values()}
    assert {uri for call in copies for uri in call[4:-1]} == expected
    root_copies = [call for call in copies if call[-1].endswith('/inputs/dataset/')]
    assert len(root_copies) == 20 and all(len(call[4:-1]) == 128 for call in root_copies)
    assert all('--recursive' not in call for call in calls)
    assert calls[-1][:5] == ['gcloud', 'batch', 'jobs', 'submit', plan['job_name']]
    assert calls[-1][calls[-1].index('--project') + 1] == launcher.PROJECT
    assert calls[-1][calls[-1].index('--location') + 1] == 'us-central1'


def test_failed_preflight_does_not_stage_or_launch(source_pins, tmp_path, monkeypatch):
    path, _ = prepare(tmp_path)
    def reject(*args, **kwargs):
        raise ValueError('destination rejected')
    monkeypatch.setattr(launcher, 'verify_cloud_destination', reject)
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **k: pytest.fail('Rejected destination contacted Google'))
    with pytest.raises(ValueError, match='destination rejected'):
        launcher.submit(path)


def test_failed_source_copy_cannot_start_paid_compute(source_pins, tmp_path, monkeypatch):
    path, _ = prepare(tmp_path)
    calls = []
    monkeypatch.setattr(launcher, 'verify_cloud_destination', lambda *a, **kw: None)
    def command(args, **kwargs):
        calls.append(args)
        if '/inputs/' in args[-1]:
            raise subprocess.CalledProcessError(1, args)
    monkeypatch.setattr(launcher.subprocess, 'run', command)
    with pytest.raises(subprocess.CalledProcessError):
        launcher.submit(path)
    assert not any(call[1:4] == ['batch', 'jobs', 'submit'] for call in calls)


def test_prepared_cli_does_not_accept_settings_override(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, 'submit', lambda *a: pytest.fail('Invalid CLI submitted'))
    with pytest.raises(SystemExit):
        launcher.main(['--output', str(tmp_path), '--submit-prepared', '--region', 'europe-west1'])
    with pytest.raises(SystemExit):
        launcher.main(['--output', str(tmp_path)])


def test_default_cli_is_offline_and_uses_new_project(source_pins, tmp_path, monkeypatch):
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **k: pytest.fail('Default CLI contacted Google'))
    path = tmp_path / 'prepared'
    launcher.main(['--output', str(path), '--run-name', launcher.PREFIX + 'test'])
    plan = launcher.validate_prepared(path)
    assert plan['project'] == launcher.PROJECT and plan['region'] == launcher.REGION


def test_real_source_archive_includes_pins_and_not_training_artifacts(tmp_path):
    path, plan = prepare(tmp_path)
    with tarfile.open(path / 'source.tar.gz') as archive:
        names = archive.getnames()
    assert launcher.SOURCE_MEMBER in names
    assert 'hulhe_escher/river_learning_resume.py' in names
    assert not any(n.startswith('outputs/') or n.endswith(('.pkl', '.pt', '.log')) or '.env' in n for n in names)
    subprocess.run(['bash', '-n', str(path / 'batch.sh')], check=True)
    assert launcher.validate_prepared(path) == plan


@pytest.mark.parametrize('field,value,match', [
    ('file_count', 20, 'file count'),
    ('total_bytes', 0, 'total bytes'),
    ('source_run', 'another-experiment', 'original failed'),
])
def test_source_closure_totals_and_identity_must_match(source_pins, field, value, match):
    source_pins[field] = value
    with pytest.raises(ValueError, match=match):
        launcher.validate_sources(source_pins)


def test_missing_teacher_root_is_rejected_before_submission(source_pins):
    source_pins['files'].pop('dataset/root-00042.pkl')
    with pytest.raises(ValueError, match='all 2560'):
        launcher.validate_sources(source_pins)


def test_pinned_frozen_source_must_match_original_policy(source_pins):
    source_pins['files']['source/P320.pkl']['sha256'] = 'a' * 64
    with pytest.raises(ValueError, match='checksums must match'):
        launcher.validate_sources(source_pins)


def test_second_offline_prepare_cannot_overwrite_bundle(source_pins, tmp_path):
    prepare(tmp_path)
    with pytest.raises(FileExistsError):
        prepare(tmp_path)
