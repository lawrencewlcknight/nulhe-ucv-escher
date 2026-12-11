"""Offline Batch packaging and new-project submission boundaries."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import launch_p14_rebel_comparison as launcher


PROJECT = 'new-poker-project'
ACCOUNT = 'poker-runner@new-poker-project.iam.gserviceaccount.com'
ENABLED_APIS = [dict(config=dict(name=name)) for name in ('batch.googleapis.com', 'compute.googleapis.com')]


@pytest.fixture
def source_pins(tmp_path, monkeypatch):
    files = {name: dict(uri='gs://old-input-bucket/source/' + name,
                       sha256=hashlib.sha256(name.encode()).hexdigest())
             for name in ('Wide-P14.pkl', 'Rebel-P14.pkl', 'Wide-P14.json', 'Rebel-P14.json', 'verify-P14.json')}
    sources = dict(files=files)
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
    options = dict(run_name='hulhe-p14-rebel-test', project=PROJECT,
                   bucket='gs://new-poker-results/hulhe', service_account=ACCOUNT)
    options.update(changes)
    path = tmp_path / 'launch'
    return path, launcher.build_bundle(path, **options)


def test_offline_bundle_region_and_cost_ceiling(source_pins, tmp_path, monkeypatch):
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **k: pytest.fail('Preparation must be offline'))
    path, plan = prepare(tmp_path)
    assert plan['region'] == 'us-central1'
    assert plan['workers'] == 8
    assert (plan['pilot_groups'], plan['confirmation_groups'], plan['confirmation_hands']) == (256, 5000, 10000)
    assert (plan['evaluation_seconds'], plan['process_guard_seconds'], plan['max_task_seconds']) == (12600, 12720, 14400)
    assert all(not plan[name] for name in ('online_search', 'collection', 'retraining', 'replay_download', 'fo2'))
    job = json.loads((path / 'job.json').read_text())
    assert job['allocationPolicy']['location']['allowedLocations'] == ['regions/us-central1']
    assert job['allocationPolicy']['serviceAccount']['email'] == ACCOUNT
    vm = job['allocationPolicy']['instances'][0]['policy']
    assert vm['machineType'] == 'c4-standard-16' and vm['provisioningModel'] == 'STANDARD'
    assert vm['bootDisk']['sizeGb'] == 100 and vm['bootDisk']['type'] == 'hyperdisk-balanced'
    task = job['taskGroups'][0]['taskSpec']
    assert task['maxRetryCount'] == 0 and task['maxRunDuration'] == '14400s'
    assert job['logsPolicy']['destination'] == 'CLOUD_LOGGING'
    assert '--source-base-uri ' + plan['uri'] + '/inputs' in (path / 'batch.sh').read_text()
    assert launcher.validate_prepared(path) == plan


@pytest.mark.parametrize('changes,match', [
    ({'project': launcher.OLD_PROJECT}, 'new project'),
    ({'bucket': 'gs://clever-overview-399515-fhp-escher-results/hulhe'}, 'old source bucket'),
    ({'service_account': 'fhp-escher-runner@clever-overview-399515.iam.gserviceaccount.com'}, 'service account'),
    ({'bucket': 'gs://new-poker-results/a/../bad'}, 'Invalid output'),
    ({'bucket': 'gs://old-input-bucket/source'}, 'overlaps'),
    ({'region': 'us-central1-a'}, 'region'),
])
def test_reject_old_project_or_unsafe_destination(source_pins, tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        prepare(tmp_path, **changes)
    assert not (tmp_path / 'launch').exists()


@pytest.mark.parametrize('name', ['launch.json', 'source.tar.gz', 'job.json', 'batch.sh'])
def test_prepared_tampering_fails_before_google(source_pins, tmp_path, monkeypatch, name):
    path, _ = prepare(tmp_path)
    (path / name).write_bytes(b'changed')
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **k: pytest.fail('Invalid bundle contacted Google'))
    with pytest.raises(ValueError):
        launcher.submit(path)


def test_resigned_protocol_tampering_is_rejected(source_pins, tmp_path):
    path, _ = prepare(tmp_path)
    plan = json.loads((path / 'launch.json').read_text())
    plan['confirmation_groups'] = 100
    (path / 'launch.json').write_text(json.dumps(plan))
    (path / 'launch.sha256').write_text(launcher._sha(path / 'launch.json'))
    with pytest.raises(ValueError, match='fixed protocol'):
        launcher.validate_prepared(path)


def responses(*, owner='987654321', location='US-CENTRAL1', disabled=False):
    return [dict(projectId=PROJECT, projectNumber='987654321', lifecycleState='ACTIVE'),
            ENABLED_APIS,
            dict(projectNumber=owner, location=location),
            dict(projectId=PROJECT, email=ACCOUNT, disabled=disabled)]


def test_submission_verifies_destination_then_stages_pins_before_compute(source_pins, tmp_path, monkeypatch):
    path, plan = prepare(tmp_path)
    calls = []
    replies = iter(responses())

    def command(args, **kwargs):
        calls.append(args)
        if args[-1] == '--format=json':
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps(next(replies)))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(launcher.subprocess, 'run', command)
    launcher.submit(path)
    assert calls[0][:3] == ['gcloud', 'projects', 'describe']
    assert calls[1][:4] == ['gcloud', 'services', 'list', '--enabled']
    assert calls[2][:4] == ['gcloud', 'storage', 'buckets', 'describe']
    assert '--raw' in calls[2]
    assert calls[3][:4] == ['gcloud', 'iam', 'service-accounts', 'describe']
    copies = calls[4:-1]
    assert len(copies) == 3 + len(source_pins['files'])
    assert all(c[:4] == ['gcloud', 'storage', 'cp', '--if-generation-match=0'] for c in copies)
    assert copies[0][-1] == plan['uri'] + '/launch.json'
    for call, (name, record) in zip(copies[1:], source_pins['files'].items()):
        assert call[-2:] == [record['uri'], plan['uri'] + '/inputs/' + name]
    assert calls[-1][:5] == ['gcloud', 'batch', 'jobs', 'submit', plan['job_name']]
    assert calls[-1][calls[-1].index('--project') + 1] == PROJECT
    assert calls[-1][calls[-1].index('--location') + 1] == 'us-central1'


@pytest.mark.parametrize('changes,match', [
    ({'owner': '12345'}, 'does not belong'),
    ({'disabled': True}, 'disabled'),
])
def test_wrong_cloud_destination_never_writes_or_submits(source_pins, tmp_path, monkeypatch, changes, match):
    path, _ = prepare(tmp_path)
    replies = iter(responses(**changes))
    calls = []

    def command(args, **kwargs):
        calls.append(args)
        assert args[-1] == '--format=json'
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(next(replies)))

    monkeypatch.setattr(launcher.subprocess, 'run', command)
    with pytest.raises(ValueError, match=match):
        launcher.submit(path)
    assert len(calls) <= 4


def test_stage_failure_cannot_start_compute(source_pins, tmp_path, monkeypatch):
    path, _ = prepare(tmp_path)
    replies = iter(responses())
    calls = []

    def command(args, **kwargs):
        calls.append(args)
        if args[-1] == '--format=json':
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps(next(replies)))
        if args[-1].endswith('/inputs/Wide-P14.pkl'):
            raise subprocess.CalledProcessError(1, args)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(launcher.subprocess, 'run', command)
    with pytest.raises(subprocess.CalledProcessError):
        launcher.submit(path)
    assert not any(c[1:4] == ['batch', 'jobs', 'submit'] for c in calls)


def test_cli_requires_explicit_project_and_rejects_prepared_overrides(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, 'submit', lambda *a: pytest.fail('Invalid CLI submitted'))
    with pytest.raises(SystemExit):
        launcher.main(['--output', str(tmp_path / 'out'), '--run-name', 'hulhe-p14-rebel-test'])
    with pytest.raises(SystemExit):
        launcher.main(['--output', str(tmp_path / 'out'), '--submit-prepared', '--region', 'us-east1'])


def test_real_bundle_archives_only_source_and_supports_evaluation_protocol(tmp_path):
    path, plan = prepare(tmp_path)
    with tarfile.open(path / 'source.tar.gz') as archive:
        names = archive.getnames()
    assert launcher.SOURCE_MEMBER in names
    assert 'hulhe_escher/p14_rebel_comparison.py' in names
    assert 'hulhe_escher/p14_rebel_comparison_cloud.py' in names
    assert not any(n.startswith('outputs/') or n.endswith(('.pkl', '.pt', '.log')) or '.env' in n for n in names)
    subprocess.run(['bash', '-n', str(path / 'batch.sh')], check=True)
    assert launcher.validate_prepared(path) == plan


def test_default_compute_account_requires_destination_project_number(source_pins, tmp_path, monkeypatch):
    account = '123456789-compute@developer.gserviceaccount.com'
    path, _ = prepare(tmp_path, service_account=account)
    calls = []

    def command(args, **kwargs):
        calls.append(args)
        assert args[:3] == ['gcloud', 'projects', 'describe']
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(responses()[0]))

    monkeypatch.setattr(launcher.subprocess, 'run', command)
    with pytest.raises(ValueError, match='project number does not match'):
        launcher.submit(path)
    assert len(calls) == 1


def test_new_project_default_compute_account_and_european_bucket_are_supported(source_pins, tmp_path, monkeypatch, capsys):
    project = 'praxis-citron-391817'
    number = '494844078624'
    account = number + '-compute@developer.gserviceaccount.com'
    path, plan = prepare(tmp_path, project=project, service_account=account,
                         bucket='gs://praxis-citron-391817-fhp-escher-results/hulhe')
    replies = iter([
        dict(projectId=project, projectNumber=number, lifecycleState='ACTIVE'),
        ENABLED_APIS,
        dict(projectNumber=number, location='EUROPE-WEST1'),
        dict(projectId=project, email=account, disabled=False),
    ])
    calls = []

    def command(args, **kwargs):
        calls.append(args)
        if args[-1] == '--format=json':
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps(next(replies)))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(launcher.subprocess, 'run', command)
    launcher.submit(path)
    assert calls[-1][calls[-1].index('--project') + 1] == project
    assert calls[-1][calls[-1].index('--location') + 1] == 'us-central1'
    job = json.loads((path / 'job.json').read_text())
    assert job['allocationPolicy']['serviceAccount']['email'] == account
    assert job['allocationPolicy']['location']['allowedLocations'] == ['regions/us-central1']
    notice = capsys.readouterr().out
    assert 'storage remains in europe-west1' in notice
    assert 'Batch compute runs in us-central1' in notice
    assert 'No new bucket is created' in notice
    assert not any('create' in command or 'add-iam-policy-binding' in command for command in calls)


@pytest.mark.parametrize('enabled,missing', [
    ([], ('batch.googleapis.com', 'compute.googleapis.com')),
    ([dict(config=dict(name='batch.googleapis.com'))], ('compute.googleapis.com',)),
    ([dict(config=dict(name='compute.googleapis.com'))], ('batch.googleapis.com',)),
])
def test_missing_required_apis_fail_before_any_upload(source_pins, tmp_path, monkeypatch, enabled, missing):
    path, _ = prepare(tmp_path)
    replies = iter([responses()[0], enabled])
    calls = []

    def command(args, **kwargs):
        calls.append(args)
        assert args[-1] == '--format=json'
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(next(replies)))

    monkeypatch.setattr(launcher.subprocess, 'run', command)
    with pytest.raises(ValueError, match='APIs are not enabled') as error:
        launcher.submit(path)
    assert all(api in str(error.value) for api in missing)
    assert len(calls) == 2
    assert calls[-1][:4] == ['gcloud', 'services', 'list', '--enabled']
    assert not any(c[1:3] == ['storage', 'cp'] for c in calls)
