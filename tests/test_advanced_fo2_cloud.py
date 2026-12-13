"""Offline checks of staged-source isolation and ordered analytical publication."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from hulhe_escher import advanced_fo2_cloud as cloud
from hulhe_escher.advanced_fo2_protocol import (DEFAULT_BUCKET, POLICY_SHA256,
    MANIFEST_SHA256, SOURCE_URI, TASK_SECONDS, specification)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import launch_wide_p320_advanced_fo2 as launcher

URI = DEFAULT_BUCKET + '/' + launcher.PREFIX + 'test'


@pytest.fixture
def fake_sources(monkeypatch):
    """Small source bytes exercise real hashing, without downloading a model."""
    policy = b'pinned test policy, never unpickled'
    policy_hash = hashlib.sha256(policy).hexdigest()
    manifest = json.dumps(dict(status='TRAINING_COMPLETE', checkpoints=dict(P320=dict(
        sha256=policy_hash, outer_iteration=9128, smoke=False)))).encode()
    manifest_hash = hashlib.sha256(manifest).hexdigest()
    sources = dict(source_uri=SOURCE_URI, files={
        'P320.pkl': dict(uri=SOURCE_URI+'/P320.pkl', sha256=policy_hash),
        'continuation.json': dict(uri=SOURCE_URI+'/continuation.json', sha256=manifest_hash),
    })
    monkeypatch.setattr(cloud, 'POLICY_SHA256', policy_hash)
    monkeypatch.setattr(cloud, 'MANIFEST_SHA256', manifest_hash)
    monkeypatch.setattr(cloud, 'source_spec', lambda: sources)
    return {'P320.pkl': policy, 'continuation.json': manifest}


def test_source_reads_only_staged_new_project_objects_and_hashes_bytes(tmp_path, monkeypatch, fake_sources):
    calls = []
    def storage(*args):
        calls.append(args)
        Path(args[-1]).write_bytes(fake_sources[Path(args[1]).name])
    monkeypatch.setattr(cloud, 'storage', storage)
    policy = cloud.prepare_source(tmp_path/'inputs', URI+'/inputs')
    assert policy.read_bytes() == fake_sources['P320.pkl']
    assert [call[1] for call in calls] == [URI+'/inputs/continuation.json', URI+'/inputs/P320.pkl']
    assert all(SOURCE_URI not in str(call) for call in calls)
    (policy.parent/'continuation.json').write_text('{}')
    with pytest.raises(ValueError, match='checksum mismatch'):
        cloud.verify_inputs(policy.parent)


@pytest.mark.parametrize('bad_name', ['continuation.json', 'P320.pkl'])
def test_source_checksum_mismatch_stops_before_evaluation(tmp_path, monkeypatch, fake_sources, bad_name):
    calls = []
    def storage(*args):
        name = Path(args[1]).name
        calls.append(name)
        Path(args[-1]).write_bytes(b'corrupt' if name == bad_name else fake_sources[name])
    monkeypatch.setattr(cloud, 'storage', storage)
    with pytest.raises(ValueError, match='checksum mismatch'):
        cloud.prepare_source(tmp_path/'inputs', URI+'/inputs')
    assert calls == (['continuation.json'] if bad_name == 'continuation.json'
                     else ['continuation.json', 'P320.pkl'])


@pytest.mark.parametrize('uri,input_uri', [
    (SOURCE_URI+'/new', SOURCE_URI+'/new/inputs'),
    (URI, SOURCE_URI),
    ('gs://new-bucket/a/../run', 'gs://new-bucket/a/../run/inputs'),
    ('gs://new-bucket/a//run', 'gs://new-bucket/a//run/inputs'),
    ('gs://new-bucket/run;true', 'gs://new-bucket/run;true/inputs'),
])
def test_cloud_rejects_source_bucket_and_unstaged_locations(uri, input_uri):
    with pytest.raises(ValueError):
        cloud.validate_locations(uri, input_uri)


@pytest.fixture
def fake_runtime(tmp_path, monkeypatch, fake_sources):
    uploads, launched = [], []
    build = dict(fingerprint='frozen-build', upstream_commit='frozen-commit')
    def storage(*args):
        source, destination = args[-2:]
        if isinstance(source, str) and source.startswith('gs://'):
            assert source.startswith(URI+'/inputs/')
            Path(destination).write_bytes(fake_sources[Path(source).name])
        else:
            path = Path(source)
            uploads.append((path.relative_to(tmp_path/'work/results').as_posix(),
                            path.read_bytes(), destination))
    def run(command, log, timeout):
        launched.append((command, timeout))
        if command[2] == 'hulhe_escher.fo2_setup':
            Path(log).write_text('FO2 setup completed')
            return dict(returncode=0, timed_out=False)
        output = Path(command[command.index('--output')+1])
        output.mkdir()
        for name in cloud.ANALYSIS_FILES:
            if name.startswith('evaluation/'):
                (output/Path(name).name).write_text('{}')
        (output/'report.json').write_text(json.dumps(dict(status='COMPLETE',
            completed_groups=10000, completed_hands=40000, results={
            'search_bb': {'bb_per_100': 3}, 'baseline_bb': {'bb_per_100': 1},
            'delta_bb': {'bb_per_100': 2}})))
        for name in cloud.FINAL_FILES:
            if name.startswith('evaluation/'):
                (output/Path(name).name).write_text('{}\n')
        Path(log).write_text('evaluation completed')
        return dict(returncode=0, timed_out=False)
    monkeypatch.setattr(cloud, 'storage', storage)
    monkeypatch.setattr(cloud, 'verify_build', lambda assets: dict(build))
    monkeypatch.setattr(cloud, 'run_child', run)
    return uploads, launched


def test_runtime_keeps_protocol_and_publishes_complete_last(tmp_path, fake_runtime):
    uploads, launched = fake_runtime
    status = cloud.run_cloud(tmp_path/'work', URI, URI+'/inputs')
    assert status['status'] == 'COMPLETE'
    assert status['source_preserved'] and status['opponent_preserved']
    assert launched[0][0][2] == 'hulhe_escher.fo2_setup' and launched[0][1] == 1800
    command, timeout = launched[1]
    design = specification()
    assert command[2] == 'hulhe_escher.advanced_fo2_evaluate'
    assert command[command.index('--workers')+1] == str(design['workers'])
    assert command[command.index('--max-seconds')+1] == str(design['evaluation']['max_seconds'])
    assert timeout == design['evaluation']['max_seconds']+120
    assert timeout == 12*3600+120
    assert not any(flag in command for flag in ('--pilot-groups', '--minimum', '--maximum', '--effect-bb100', '--seed'))
    assert uploads[-1][0] == 'cloud_status.json'
    assert json.loads(uploads[-1][1])['status'] == 'COMPLETE'
    assert all(json.loads(data).get('status') != 'COMPLETE' for name, data, _ in uploads[:-1]
               if name == 'cloud_status.json')
    assert {name for name, _, _ in uploads} <= set(cloud.ANALYSIS_FILES + cloud.FINAL_FILES + ('cloud_status.json',))
    assert not any('inputs/' in name or name.endswith(('.pkl', '.pt')) for name, _, _ in uploads)
    assert not any('pilot' in name for name, _, _ in uploads)
    assert status['pilot'] is False
    assert status['planned_groups'] == status['completed_groups'] == 10000


def test_final_upload_failure_cannot_publish_complete(tmp_path, monkeypatch, fake_runtime):
    uploads, _ = fake_runtime
    original = cloud.storage
    def storage(*args):
        if str(args[-1]).endswith('/evaluation/confirmatory.jsonl'):
            raise RuntimeError('upload unavailable')
        return original(*args)
    monkeypatch.setattr(cloud, 'storage', storage)
    with pytest.raises(RuntimeError, match='upload unavailable'):
        cloud.run_cloud(tmp_path/'work', URI, URI+'/inputs')
    assert not any(json.loads(data).get('status') == 'COMPLETE'
                   for name, data, _ in uploads if name == 'cloud_status.json')
    assert json.loads((tmp_path/'work/results/cloud_status.json').read_text())['status'] == 'UPLOADING_RESULTS'


def test_runtime_checks_source_again_after_child(tmp_path, monkeypatch, fake_runtime):
    uploads, _ = fake_runtime
    original = cloud.run_child
    def run(command, log, timeout):
        result = original(command, log, timeout)
        if command[2] == 'hulhe_escher.advanced_fo2_evaluate':
            Path(command[command.index('--checkpoint')+1]).write_bytes(b'changed')
        return result
    monkeypatch.setattr(cloud, 'run_child', run)
    with pytest.raises(ValueError, match='checksum mismatch'):
        cloud.run_cloud(tmp_path/'work', URI, URI+'/inputs')
    assert json.loads(uploads[-1][1])['status'] == 'FAILED'


def test_runtime_checks_fo2_build_again_after_child(tmp_path, monkeypatch, fake_runtime):
    calls = []
    def verify(assets):
        calls.append(assets)
        return dict(fingerprint='old' if len(calls) == 1 else 'changed')
    monkeypatch.setattr(cloud, 'verify_build', verify)
    with pytest.raises(RuntimeError, match='build changed'):
        cloud.run_cloud(tmp_path/'work', URI, URI+'/inputs')
    assert len(calls) == 2
    assert json.loads(fake_runtime[0][-1][1])['status'] == 'FAILED'


@pytest.mark.parametrize('child_status,code', [('INCOMPLETE_TIME_LIMIT', 1), ('INCOMPLETE', 0)])
def test_incomplete_evaluation_publishes_diagnostics_and_fails(tmp_path, monkeypatch, fake_runtime, child_status, code):
    original = cloud.run_child
    def run(command, log, timeout):
        result = original(command, log, timeout)
        if command[2] == 'hulhe_escher.fo2_setup':
            return result
        output = Path(command[command.index('--output')+1])
        (output/'report.json').write_text(json.dumps(dict(status=child_status)))
        return dict(result, returncode=code)
    monkeypatch.setattr(cloud, 'run_child', run)
    with pytest.raises(RuntimeError, match=child_status):
        cloud.run_cloud(tmp_path/'work', URI, URI+'/inputs')
    uploads = fake_runtime[0]
    assert any(name == 'failed_child.json' for name, _, _ in uploads)
    assert any(name == 'evaluation.log' for name, _, _ in uploads)
    assert json.loads(uploads[-1][1])['status'] == 'FAILED'


def test_fo2_setup_timeout_preserves_diagnostics_and_never_evaluates(tmp_path, monkeypatch, fake_runtime):
    calls = []
    def run(command, log, timeout):
        calls.append((command, timeout))
        Path(log).write_text('setup stalled')
        return dict(returncode=-15, timed_out=True)
    monkeypatch.setattr(cloud, 'run_child', run)
    with pytest.raises(RuntimeError, match='30-minute guard'):
        cloud.run_cloud(tmp_path/'work', URI, URI+'/inputs')
    assert len(calls) == 1 and calls[0][1] == 1800
    uploads = fake_runtime[0]
    assert any(name == 'fo2_setup.log' for name, _, _ in uploads)
    failed = next(json.loads(data) for name, data, _ in uploads if name == 'failed_child.json')
    assert failed['stage'] == 'PREPARING_FO2' and failed['log_tail'] == 'setup stalled'
    assert json.loads(uploads[-1][1])['status'] == 'FAILED'


@pytest.mark.parametrize('completed_groups', [9999, 10001, None])
def test_report_must_match_fixed_sample_before_cloud_complete(tmp_path, monkeypatch, fake_runtime, completed_groups):
    original = cloud.run_child
    def run(command, log, timeout):
        result = original(command, log, timeout)
        if command[2] == 'hulhe_escher.advanced_fo2_evaluate':
            path = Path(command[command.index('--output')+1])/'report.json'
            report = json.loads(path.read_text())
            report['completed_groups'] = completed_groups
            path.write_text(json.dumps(report))
        return result
    monkeypatch.setattr(cloud, 'run_child', run)
    with pytest.raises(RuntimeError, match='INVALID_CONFIRMATION_SIZE'):
        cloud.run_cloud(tmp_path/'work', URI, URI+'/inputs')
    uploads = fake_runtime[0]
    status = json.loads(uploads[-1][1])
    assert status['status'] == 'FAILED' and status['planned_groups'] == 10000
    assert status['completed_groups'] == completed_groups
    diagnostic = next(json.loads(data) for name, data, _ in uploads if name == 'failed_child.json')
    assert diagnostic['evaluation_status'] == 'INVALID_CONFIRMATION_SIZE'


def test_result_allowlist_ignores_unexpected_files_and_inputs(tmp_path, monkeypatch):
    output = tmp_path/'results'
    (output/'evaluation').mkdir(parents=True)
    for name in ('cloud_status.json', 'provenance.json', 'surprise.json', 'P320.pkl',
                 'evaluation/model.pt', 'evaluation/pilot.json', 'evaluation/pilot.jsonl'):
        (output/name).write_text('{}')
    uploads = []
    monkeypatch.setattr(cloud, 'storage', lambda *args: uploads.append(args))
    cloud.publish_results(output, URI, final=True)
    assert [Path(call[-2]).name for call in uploads] == ['provenance.json', 'cloud_status.json']


def test_offline_launch_bundle_pins_design_and_resources(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **k: pytest.fail('Preparation contacted Google'))
    output = tmp_path/'bundle'
    plan = launcher.build_bundle(output, run_name=launcher.PREFIX+'test')
    assert launcher.validate_prepared(output) == plan
    assert plan['project'] == 'praxis-citron-391817' and plan['region'] == 'us-central1'
    assert plan['specification'] == specification()
    assert plan['protocol'] == 'hulhe_wide_p320_advanced_fo2_v2_12h'
    assert plan['evaluation_seconds'] == 12*3600
    assert plan['max_task_seconds'] == 14*3600
    assert plan['workers'] == 32
    assert plan['specification']['evaluation'].get('pilot_groups', 0) == 0
    assert plan['specification']['evaluation']['groups'] == plan['confirmation_groups'] == 10000
    assert plan['planned_hands'] == 40000 and plan['hands_per_arm'] == 20000
    assert plan['pilot'] is False
    assert not {'minimum', 'maximum', 'power', 'effect_bb100'} & set(plan['specification']['evaluation'])
    assert set(plan['sources']['files']) == {'P320.pkl', 'continuation.json'}
    assert plan['sources']['files']['P320.pkl']['sha256'] == POLICY_SHA256
    assert plan['sources']['files']['continuation.json']['sha256'] == MANIFEST_SHA256
    job = json.loads((output/'job.json').read_text())
    task = job['taskGroups'][0]['taskSpec']
    assert task['maxRunDuration'] == str(TASK_SECONDS)+'s' == '50400s'
    assert task['maxRetryCount'] == 0
    assert task['computeResource']['cpuMilli'] == 32000
    vm = job['allocationPolicy']['instances'][0]['policy']
    assert vm['machineType'] == 'c4-standard-32' and vm['provisioningModel'] == 'STANDARD'
    assert vm['bootDisk']['sizeGb'] == 100
    assert job['allocationPolicy']['location']['allowedLocations'] == ['regions/us-central1']
    script = (output/'batch.sh').read_text()
    assert 'hulhe_escher.advanced_fo2_cloud' in script
    assert '--input-uri '+plan['uri']+'/inputs' in script
    with tarfile.open(output/'source.tar.gz') as archive:
        names = archive.getnames()
    assert launcher.PROTOCOL_MEMBER in names
    assert not any(name.startswith('outputs/') or name.endswith(('.pkl', '.pt', '.log')) for name in names)


@pytest.mark.parametrize('change', [
    {'project': 'clever-overview-399515'},
    {'bucket': SOURCE_URI.rsplit('/', 1)[0]},
    {'region': 'us-central1-a'},
    {'run_name': 'unrelated-run'},
    {'service_account': 'old@clever-overview-399515.iam.gserviceaccount.com'},
])
def test_invalid_launch_location_rejected_before_files(tmp_path, change):
    options = dict(run_name=launcher.PREFIX+'test')
    options.update(change)
    with pytest.raises(ValueError):
        launcher.build_bundle(tmp_path/'bundle', **options)
    assert not (tmp_path/'bundle').exists()


def test_submit_stages_only_two_inputs_before_paid_compute(tmp_path, monkeypatch):
    output = tmp_path/'bundle'
    plan = launcher.build_bundle(output, run_name=launcher.PREFIX+'test')
    calls = []
    monkeypatch.setattr(launcher, 'verify_cloud_destination', lambda *a, **k: None)
    monkeypatch.setattr(launcher.subprocess, 'run', lambda args, **kw: calls.append(args))
    launcher.submit(output)
    assert len(calls) == 6
    assert calls[0][-1] == plan['uri']+'/launch.json'
    assert {call[-2] for call in calls[1:3]} == {SOURCE_URI+'/P320.pkl', SOURCE_URI+'/continuation.json'}
    assert {call[-1] for call in calls[1:3]} == {plan['uri']+'/inputs/P320.pkl', plan['uri']+'/inputs/continuation.json'}
    assert all('--if-generation-match=0' in call for call in calls[:-1])
    assert all('--recursive' not in call for call in calls)
    assert calls[-1][:5] == ['gcloud', 'batch', 'jobs', 'submit', plan['job_name']]


def test_failed_staging_never_submits_paid_compute(tmp_path, monkeypatch):
    output = tmp_path/'bundle'
    launcher.build_bundle(output, run_name=launcher.PREFIX+'test')
    calls = []
    monkeypatch.setattr(launcher, 'verify_cloud_destination', lambda *a, **k: None)
    def run(args, **kwargs):
        calls.append(args)
        if '/inputs/' in args[-1]:
            raise subprocess.CalledProcessError(1, args)
    monkeypatch.setattr(launcher.subprocess, 'run', run)
    with pytest.raises(subprocess.CalledProcessError):
        launcher.submit(output)
    assert not any(call[1:4] == ['batch', 'jobs', 'submit'] for call in calls)


@pytest.mark.parametrize('name', ['launch.json', 'source.tar.gz', 'job.json', 'batch.sh'])
def test_tampered_prepared_bundle_fails_before_cloud(tmp_path, monkeypatch, name):
    output = tmp_path/'bundle'
    launcher.build_bundle(output, run_name=launcher.PREFIX+'test')
    (output/name).write_bytes(b'tampered')
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **k: pytest.fail('Tampered bundle contacted Google'))
    with pytest.raises(ValueError):
        launcher.submit(output)


def test_rehashed_statistical_change_is_rejected(tmp_path):
    output = tmp_path/'bundle'
    launcher.build_bundle(output, run_name=launcher.PREFIX+'test')
    plan = json.loads((output/'launch.json').read_text())
    plan['specification']['evaluation']['alpha'] = .05
    (output/'launch.json').write_text(json.dumps(plan))
    (output/'launch.sha256').write_text(launcher._sha(output/'launch.json'))
    with pytest.raises(ValueError, match='fixed Advanced FO2 protocol'):
        launcher.validate_prepared(output)


def test_prepared_cli_rejects_settings_override(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, 'submit', lambda *a: pytest.fail('Invalid command submitted'))
    with pytest.raises(SystemExit):
        launcher.main(['--output', str(tmp_path), '--submit-prepared', '--region', 'europe-west1'])
