"""No paid launch, no mutable scientific plan, and bounded cloud resources."""
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import pytest

from hulhe_escher import belief_value_cloud as cloud
from hulhe_escher.belief_value_protocol import (specification, validate_specification,
    PREFIX, DEFAULT_BUCKET, POLICY_SHA256, EVALUATION_SECONDS)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
spec = importlib.util.spec_from_file_location('belief_launcher', ROOT/'tools/launch_belief_value48_batch.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
download_spec = importlib.util.spec_from_file_location('belief_downloader', ROOT/'tools/download_belief_value_analysis.py')
downloader = importlib.util.module_from_spec(download_spec)
download_spec.loader.exec_module(downloader)


def test_cloud_failure_surfaces_preflight_reason_without_claiming_recovery(tmp_path, monkeypatch):
    from hulhe_escher.train import write_json
    root = tmp_path/'cloud'
    reason = 'Memory preflight exceeded 50 GiB: measured 58.2 GiB'
    monkeypatch.setattr(cloud, 'prepare_source', lambda *a: tmp_path/'P320.pkl')
    monkeypatch.setattr(cloud, 'verify_inputs', lambda *a: None)
    monkeypatch.setattr(cloud, 'verify_build', lambda *a: {'verified': True})
    monkeypatch.setattr(cloud, 'storage', lambda *a: None)
    monkeypatch.setattr(cloud, 'publish', lambda *a, **kw: None)
    def child(command, log, **kwargs):
        failed = 'hulhe_escher.belief_value_experiment' in command
        if failed:
            (root/'results/experiment').mkdir()
            write_json(root/'results/experiment/report.json', dict(status='FAILED', reason=reason))
        return dict(returncode=int(failed), timed_out=False)
    monkeypatch.setattr(cloud, 'run_child', child)
    uri = DEFAULT_BUCKET+'/'+PREFIX+'failure-test'
    with pytest.raises(RuntimeError, match='Memory preflight exceeded'):
        cloud.run_cloud(str(root), uri, uri+'/inputs')
    status = json.loads((root/'results/cloud_status.json').read_text())
    assert status['status'] == 'FAILED'
    assert status['experiment_status'] == 'FAILED'
    assert status['experiment_failure']['reason'] == reason
    assert 'verified recovery is preserved' not in status['reason']
    failure = json.loads((root/'results/failed_child.json').read_text())
    assert failure['experiment_report']['reason'] == reason


def small_archive(repo, destination):
    with tarfile.open(destination, 'w:gz') as archive:
        for member in (launcher.PROTOCOL_MEMBER, 'hulhe_escher/advanced_search_protocol.py'):
            archive.add(repo/member, arcname=member)


def test_preparation_is_offline_64g_and_ten_hour_parallel_screen(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, 'source_archive', small_archive)
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **k: pytest.fail('No cloud calls during preparation'))
    directory = tmp_path/'bundle'
    plan = launcher.build_bundle(directory, run_name=PREFIX+'20261217-test')
    assert launcher.validate_prepared(directory) == plan
    job = json.loads((directory/'job.json').read_text())
    machine = job['allocationPolicy']['instances'][0]['policy']
    assert machine['machineType'] == 'c4-highcpu-32'
    assert machine['provisioningModel'] == 'STANDARD'
    task = job['taskGroups'][0]['taskSpec']
    assert task['computeResource'] == {'cpuMilli': 32000, 'memoryMib': 60000}
    assert task['maxRetryCount'] == 0
    assert plan['evaluation_max_hours'] == 10
    assert plan['specification']['evaluation']['max_seconds'] == EVALUATION_SECONDS == 36000
    assert plan['evaluation_parallel'] and not plan['evaluation_confirmatory']
    assert plan['sources']['files']['P320.pkl']['sha256'] == POLICY_SHA256
    assert set(plan['sources']['files']) == {'P320.pkl', 'continuation.json'}
    assert plan['project'] == 'praxis-citron-391817' and plan['region'] == 'us-central1'


def test_p8_resume_has_no_task_abort_timer_and_stages_pinned_recovery(tmp_path, monkeypatch):
    from hulhe_escher.belief_value_protocol import resume_specification, RESUME_STATE_SHA256
    monkeypatch.setattr(launcher, 'source_archive', small_archive)
    directory = tmp_path/'resume'
    plan = launcher.build_bundle(directory, run_name=PREFIX+'resume-test', resume_p8=True)
    assert launcher.validate_prepared(directory) == plan
    job = json.loads((directory/'job.json').read_text())
    task = job['taskGroups'][0]['taskSpec']
    assert 'maxRunDuration' not in task
    assert '--resume-p8' in (directory/'batch.sh').read_text()
    assert plan['recovery_source']['files']['state.pkl']['sha256'] == RESUME_STATE_SHA256
    assert plan['max_task_seconds'] is None and plan['training_target_is_soft']
    assert plan['evaluation_max_hours'] == 10
    assert plan['evaluation_groups_per_comparison'] == 256
    assert validate_specification(resume_specification()) == plan['specification']
    calls = []
    monkeypatch.setattr(launcher, 'verify_cloud_destination', lambda *a, **k: None)
    monkeypatch.setattr(launcher.subprocess, 'run', lambda command, **kw: calls.append(command))
    launcher.submit(directory)
    for name in ('manifest.json', 'state.pkl'):
        assert any(command[-1] == plan['uri']+'/inputs/recovery/P8/'+name for command in calls)
    assert calls[-1][:4] == ['gcloud', 'batch', 'jobs', 'submit']


def test_diagnostic_refinement_preserves_old_protocols_and_quality_thresholds():
    from hulhe_escher.belief_value_protocol import (resume_specification,
        refinement_specification, REFINEMENT_PROTOCOL)
    original = specification()
    completed = resume_specification()
    design = refinement_specification()
    assert validate_specification(design) == design
    assert design['protocol'] == REFINEMENT_PROTOCOL
    assert design['data'] == completed['data']
    assert design['model_gate'] == completed['model_gate']
    assert design['training'] == completed['training']
    assert design['evaluation'] == completed['evaluation']
    assert design['quality_refinement'] == dict(teacher_budgets=[16384, 65536],
        extra_fit_steps=[8000, 16000], finite_threshold_misses='report_and_continue',
        preserve_valid_targets=True)
    assert 'quality_refinement' not in completed and 'quality_refinement' not in original
    design['data']['teacher_nash_conv_tolerance_bb'] = 1.
    with pytest.raises(ValueError, match='locked protocol'):
        validate_specification(design)
    assert specification() == original and resume_specification() == completed
    smoke = refinement_specification(True)
    assert smoke['quality_refinement']['teacher_budgets'] == [8, 16]
    assert smoke['quality_refinement']['extra_fit_steps'] == [4, 8]
    assert validate_specification(smoke, allow_smoke=True) == smoke


def test_diagnostic_bundle_pins_latest_targets_and_retains_no_abort_timers(tmp_path, monkeypatch):
    from hulhe_escher.belief_value_protocol import (
        REFINEMENT_STATE_SHA256, REFINEMENT_MANIFEST_SHA256, REFINEMENT_SOURCE_FINGERPRINT)
    monkeypatch.setattr(launcher, 'source_archive', small_archive)
    directory = tmp_path/'refinement'
    plan = launcher.build_bundle(directory, run_name=PREFIX+'refinement-test', resume_diagnostic=True)
    assert launcher.validate_prepared(directory) == plan
    assert plan['resume_diagnostic'] is True and not plan.get('resume_p8')
    source = plan['recovery_source']
    assert source['checkpoint'] == 'DIAGNOSTIC'
    assert source['source_fingerprint'] == REFINEMENT_SOURCE_FINGERPRINT
    assert source['files']['state.pkl']['sha256'] == REFINEMENT_STATE_SHA256
    assert source['files']['state.pkl']['bytes'] == 253595633
    assert source['files']['manifest.json']['sha256'] == REFINEMENT_MANIFEST_SHA256
    assert source['files']['manifest.json']['bytes'] == 790
    assert '--resume-diagnostic' in (directory/'batch.sh').read_text()
    task = json.loads((directory/'job.json').read_text())['taskGroups'][0]['taskSpec']
    assert 'maxRunDuration' not in task
    assert plan['training_target_is_soft'] and plan['max_task_seconds'] is None
    assert plan['evaluation_groups_per_comparison'] == 256
    assert plan['evaluation_max_hours'] == 10
    calls = []
    monkeypatch.setattr(launcher, 'verify_cloud_destination', lambda *a, **k: None)
    monkeypatch.setattr(launcher.subprocess, 'run', lambda command, **kw: calls.append(command))
    launcher.submit(directory)
    for name in ('manifest.json', 'state.pkl'):
        command = next(command for command in calls if command[-1] ==
            plan['uri']+'/inputs/recovery/DIAGNOSTIC/'+name)
        assert command[-2] == source['files'][name]['uri']
        assert '--if-generation-match=0' in command
    assert calls[-1][:4] == ['gcloud', 'batch', 'jobs', 'submit']


def test_diagnostic_resume_refuses_source_destination_and_conflicting_recoveries(tmp_path):
    from hulhe_escher.belief_value_protocol import REFINEMENT_RUN
    with pytest.raises(ValueError, match='overwrite its source'):
        launcher.build_bundle(tmp_path/'source', run_name=REFINEMENT_RUN, resume_diagnostic=True)
    with pytest.raises(ValueError, match='exactly one'):
        launcher.build_bundle(tmp_path/'mixed', run_name=PREFIX+'test',
            resume_p8=True, resume_diagnostic=True)


def test_diagnostic_cloud_passes_explicit_refinement_migration_without_timers(tmp_path, monkeypatch):
    from hulhe_escher.train import write_json
    from hulhe_escher.belief_value_protocol import REFINEMENT_MIGRATION
    root = tmp_path/'cloud'
    monkeypatch.setattr(cloud, 'prepare_source', lambda *a: tmp_path/'P320.pkl')
    recovery_calls = []
    def recovery(*args, **kwargs):
        recovery_calls.append((args, kwargs))
        return tmp_path/'DIAGNOSTIC'
    monkeypatch.setattr(cloud, 'prepare_recovery', recovery)
    monkeypatch.setattr(cloud, 'verify_inputs', lambda *a: None)
    monkeypatch.setattr(cloud, 'verify_build', lambda *a: {'verified': True})
    monkeypatch.setattr(cloud, 'storage', lambda *a: None)
    monkeypatch.setattr(cloud, 'publish', lambda *a, **kw: None)
    calls = []
    def child(command, log, **kwargs):
        calls.append((command, kwargs))
        if 'hulhe_escher.belief_value_experiment' in command:
            (root/'results/experiment').mkdir()
            write_json(root/'results/experiment/report.json', dict(status='SCREEN_BUDGET_COMPLETE'))
        return dict(returncode=0, timed_out=False)
    monkeypatch.setattr(cloud, 'run_child', child)
    uri = DEFAULT_BUCKET+'/'+PREFIX+'refinement-test'
    status = cloud.run_cloud(str(root), uri, uri+'/inputs', resume_diagnostic=True)
    assert recovery_calls[0][1] == {'diagnostic': True}
    assert all(kwargs['timeout'] is None for _, kwargs in calls)
    command = calls[-1][0]
    assert '--completion-driven' in command and '--refine-quality' in command
    assert command[command.index('--resume-migration')+1] == REFINEMENT_MIGRATION
    assert command[command.index('--resume')+1] == str(tmp_path/'DIAGNOSTIC')
    assert status['status'] == 'COMPLETE' and status['evaluation_max_hours'] == 10
    assert status['recovery_source']['checkpoint'] == 'DIAGNOSTIC'


def test_diagnostic_analysis_manifest_uses_same_safe_download_allowlist():
    from hulhe_escher.belief_value_protocol import REFINEMENT_PROTOCOL
    rows = [dict(path='experiment/report.json', bytes=2, sha256='0'*64)]
    assert downloader.validate_manifest(dict(protocol=REFINEMENT_PROTOCOL, files=rows)) == rows


@pytest.mark.parametrize('mutation', [None, 'state', 'identity'])
def test_diagnostic_recovery_is_verified_before_use(tmp_path, monkeypatch, mutation):
    state = b'opaque pinned recovery bytes; never deserialize in the cloud wrapper'
    state_sha = hashlib.sha256(state).hexdigest()
    manifest = dict(verified=True, label='DIAGNOSTIC', sha256=state_sha,
        source_fingerprint='original-fingerprint')
    if mutation == 'identity':
        manifest['source_fingerprint'] = 'wrong-fingerprint'
    raw = json.dumps(manifest).encode()
    source = dict(checkpoint='DIAGNOSTIC', source_fingerprint='original-fingerprint', files={
        'manifest.json': dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)),
        'state.pkl': dict(sha256=state_sha, bytes=len(state))})
    monkeypatch.setattr(cloud, 'refinement_source_spec', lambda: source)
    calls = []
    def copy(command, uri, destination):
        calls.append(uri)
        Path(destination).write_bytes(raw if uri.endswith('manifest.json') else
            state + (b'corruption' if mutation == 'state' else b''))
    monkeypatch.setattr(cloud, 'storage', copy)
    if mutation:
        with pytest.raises(ValueError, match='checksum/size mismatch|recovery identity'):
            cloud.prepare_recovery(tmp_path/'DIAGNOSTIC', 'gs://bucket/run/inputs', diagnostic=True)
    else:
        result = cloud.prepare_recovery(tmp_path/'DIAGNOSTIC', 'gs://bucket/run/inputs', diagnostic=True)
        assert (result/'state.pkl').read_bytes() == state
    assert calls == ['gs://bucket/run/inputs/recovery/DIAGNOSTIC/'+name
                     for name in ('manifest.json', 'state.pkl')]


def test_resume_cloud_passes_no_training_timer_and_explicit_migration(tmp_path, monkeypatch):
    from hulhe_escher.train import write_json
    root = tmp_path/'cloud'
    monkeypatch.setattr(cloud, 'prepare_source', lambda *a: tmp_path/'P320.pkl')
    monkeypatch.setattr(cloud, 'prepare_recovery', lambda *a: tmp_path/'P8')
    monkeypatch.setattr(cloud, 'verify_inputs', lambda *a: None)
    monkeypatch.setattr(cloud, 'verify_build', lambda *a: {'verified': True})
    monkeypatch.setattr(cloud, 'storage', lambda *a: None)
    monkeypatch.setattr(cloud, 'publish', lambda *a, **kw: None)
    calls = []
    def child(command, log, **kwargs):
        calls.append((command, kwargs))
        if 'hulhe_escher.belief_value_experiment' in command:
            (root/'results/experiment').mkdir()
            write_json(root/'results/experiment/report.json', dict(status='SCREEN_BUDGET_COMPLETE'))
        return dict(returncode=0, timed_out=False)
    monkeypatch.setattr(cloud, 'run_child', child)
    uri = DEFAULT_BUCKET+'/'+PREFIX+'resume-test'
    status = cloud.run_cloud(str(root), uri, uri+'/inputs', resume_p8=True)
    assert all(kwargs['timeout'] is None for _, kwargs in calls)
    command = calls[-1][0]
    assert '--completion-driven' in command and '--resume-migration' in command
    assert command[command.index('--resume')+1] == str(tmp_path/'P8')
    assert status['status'] == 'COMPLETE' and status['evaluation_max_hours'] == 10


def test_recovery_verification_rejects_changed_bytes_before_deserialization(tmp_path, monkeypatch):
    def copy(*args):
        Path(args[-1]).write_bytes(b'changed')
    monkeypatch.setattr(cloud, 'storage', copy)
    with pytest.raises(ValueError, match='checksum/size mismatch'):
        cloud.prepare_recovery(tmp_path/'P8', 'gs://bucket/run/inputs')


def test_prepared_machine_or_budget_cannot_be_silently_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, 'source_archive', small_archive)
    directory = tmp_path/'bundle'
    launcher.build_bundle(directory, run_name=PREFIX+'test')
    job = json.loads((directory/'job.json').read_text())
    job['allocationPolicy']['instances'][0]['policy']['machineType'] = 'c4-standard-32'
    (directory/'job.json').write_text(json.dumps(job))
    with pytest.raises(ValueError, match='job hash'):
        launcher.validate_prepared(directory)
    design = specification()
    design['evaluation']['max_seconds'] += 1
    with pytest.raises(ValueError, match='locked protocol'):
        validate_specification(design)
    with pytest.raises(ValueError, match='Smoke'):
        validate_specification(specification(True))


def test_prefix_claim_and_staging_precede_submission(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, 'source_archive', small_archive)
    directory = tmp_path/'bundle'
    plan = launcher.build_bundle(directory, run_name=PREFIX+'test')
    calls = []
    monkeypatch.setattr(launcher, 'verify_cloud_destination', lambda *a, **k: calls.append('verify'))
    monkeypatch.setattr(launcher.subprocess, 'run', lambda command, **kw: calls.append(command))
    launcher.submit(directory)
    assert calls[0] == 'verify'
    assert '--if-generation-match=0' in calls[1]
    assert calls[1][-1] == plan['uri']+'/launch.json'
    assert calls[-1][:4] == ['gcloud', 'batch', 'jobs', 'submit']
    assert any(c[-1] == plan['uri']+'/inputs/P320.pkl' for c in calls[1:-1])


def test_analysis_allowlist_excludes_recovery_logs_and_deals(tmp_path):
    for name in ('cloud_status.json', 'experiment/report.json',
                 'experiment/evaluation/report.json', 'experiment/evaluation/groups.jsonl',
                 'experiment/recovery/H4/state.pkl', 'experiment/models/boundary.pt',
                 'experiment.log'):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}')
    assert cloud.analytical_files(tmp_path) == ['cloud_status.json',
        'experiment/evaluation/report.json', 'experiment/report.json']


def test_recovery_upload_precedes_manifest_and_pointer(tmp_path, monkeypatch):
    names = ('cloud_status.json', 'experiment/recovery/H4/state.pkl',
             'experiment/recovery/H4/manifest.json', 'experiment/recovery/latest.json')
    for name in names:
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}')
    state = tmp_path/names[1]
    checksum = cloud.sha256_file(state)
    (tmp_path/names[2]).write_text(json.dumps(dict(verified=True,
        bytes=state.stat().st_size, sha256=checksum)))
    (tmp_path/names[3]).write_text(json.dumps(dict(path='H4', verified=True, sha256=checksum)))
    calls = []
    monkeypatch.setattr(cloud, 'storage', lambda *a: calls.append(str(a[-1])))
    cloud.publish(tmp_path, DEFAULT_BUCKET+'/'+PREFIX+'test', {}, final=True)
    positions = [next(i for i, uri in enumerate(calls) if uri.endswith('/'+name)) for name in names[1:]]
    assert positions == sorted(positions)
    assert (tmp_path/'analysis_manifest.json').is_file()


def test_publication_rejects_symlink(tmp_path, monkeypatch):
    (tmp_path/'cloud_status.json').write_text('{}')
    (tmp_path/'experiment/models').mkdir(parents=True)
    (tmp_path/'outside').write_text('secret')
    (tmp_path/'experiment/models/values.pt').symlink_to(tmp_path/'outside')
    monkeypatch.setattr(cloud, 'storage', lambda *a: None)
    with pytest.raises(ValueError, match='symlink'):
        cloud.publish(tmp_path, DEFAULT_BUCKET+'/'+PREFIX+'test', {})


def test_publication_rejects_unverified_recovery(tmp_path, monkeypatch):
    (tmp_path/'cloud_status.json').write_text('{}')
    checkpoint = tmp_path/'experiment/recovery/H4'
    checkpoint.mkdir(parents=True)
    (checkpoint/'state.pkl').write_bytes(b'incomplete')
    (checkpoint/'manifest.json').write_text(json.dumps(dict(verified=False)))
    monkeypatch.setattr(cloud, 'storage', lambda *a: pytest.fail('Cannot upload unverified state'))
    with pytest.raises(ValueError, match='verification/checksum'):
        cloud.publish(tmp_path, DEFAULT_BUCKET+'/'+PREFIX+'test', {})


@pytest.mark.parametrize('name', ['../report.json', '/report.json', 'experiment/models/config.json',
    'experiment/evaluation/hands.jsonl', 'experiment/recovery/H4/manifest.json', 'experiment.log'])
def test_analysis_download_rejects_nonanalytical_paths(name):
    with pytest.raises(ValueError, match='Unsafe/non-analytical'):
        downloader.validate_manifest(dict(protocol=specification()['protocol'],
            files=[dict(path=name, bytes=2, sha256='0'*64)]))


def test_analysis_download_checks_hash_and_skips_unchanged(tmp_path, monkeypatch):
    body = b'{"status":"COMPLETE"}'
    entry = dict(path='experiment/report.json', bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
    manifest = dict(protocol=specification()['protocol'], files=[entry])
    calls = []

    def copy(command, **kwargs):
        calls.append(command)
        Path(command[-1]).write_bytes(json.dumps(manifest).encode()
            if command[-2].endswith('/analysis_manifest.json') else body)

    monkeypatch.setattr(downloader.subprocess, 'run', copy)
    assert downloader.download(PREFIX+'test', tmp_path) == 1
    assert (tmp_path/'experiment/report.json').read_bytes() == body
    assert downloader.download(PREFIX+'test', tmp_path) == 0
    assert len(calls) == 3
    manifest['files'][0]['sha256'] = '0'*64
    with pytest.raises(ValueError, match='checksum mismatch'):
        downloader.download(PREFIX+'test', tmp_path)


def test_analysis_download_uses_validated_immutable_object(tmp_path, monkeypatch):
    body = b'{"generation":1}'
    checksum = hashlib.sha256(body).hexdigest()
    entry = dict(path='experiment/report.json', bytes=len(body), sha256=checksum,
        object='analysis_snapshots/'+checksum+'/experiment/report.json')
    manifest = dict(protocol=specification()['protocol'], files=[entry])
    sources = []
    def copy(command, **kwargs):
        sources.append(command[-2])
        Path(command[-1]).write_bytes(json.dumps(manifest).encode()
            if command[-2].endswith('/analysis_manifest.json') else body)
    monkeypatch.setattr(downloader.subprocess, 'run', copy)
    assert downloader.download(PREFIX+'test', tmp_path) == 1
    assert sources[-1].endswith('/'+entry['object'])
    assert (tmp_path/entry['path']).read_bytes() == body
    entry['object'] = 'inputs/P320.pkl'
    with pytest.raises(ValueError, match='Invalid immutable'):
        downloader.validate_manifest(manifest)


def _recovery(root, label, content):
    directory = root/'experiment/recovery'/label
    directory.mkdir(parents=True)
    (directory/'state.pkl').write_bytes(content)
    checksum = hashlib.sha256(content).hexdigest()
    (directory/'manifest.json').write_text(json.dumps(dict(verified=True,
        bytes=len(content), sha256=checksum)))
    return dict(path='recovery/'+label, verified=True, sha256=checksum)


def test_publication_freezes_recovery_pointer_before_concurrent_checkpoint(tmp_path, monkeypatch):
    (tmp_path/'cloud_status.json').write_text('{"status":"RUNNING"}')
    first = _recovery(tmp_path, 'P4', b'first verified recovery')
    pointer = tmp_path/'experiment/latest.json'
    pointer.write_text(json.dumps(first))
    remote, order = {}, []
    raced = False
    def transfer(_command, source, uri):
        nonlocal raced
        name = uri.split('/run/', 1)[1]
        remote[name] = Path(source).read_bytes()
        order.append(name)
        if name == 'experiment/recovery/P4/state.pkl' and not raced:
            raced = True
            newer = _recovery(tmp_path, 'P8', b'newer verified recovery')
            pointer.write_text(json.dumps(newer))
    monkeypatch.setattr(cloud, 'storage', transfer)
    uploaded = {}
    cloud.publish(tmp_path, 'gs://bucket/run', uploaded)
    assert json.loads(remote['experiment/latest.json']) == first
    assert 'experiment/recovery/P8/state.pkl' not in remote
    assert order.index('experiment/recovery/P4/state.pkl') < order.index('experiment/latest.json')
    cloud.publish(tmp_path, 'gs://bucket/run', uploaded)
    assert json.loads(remote['experiment/latest.json'])['path'] == 'recovery/P8'
    assert remote['experiment/recovery/P8/state.pkl'] == b'newer verified recovery'


def test_analysis_manifest_pins_frozen_bytes_and_old_snapshots_survive_next_pass(tmp_path, monkeypatch):
    (tmp_path/'cloud_status.json').write_text('{"status":"RUNNING"}')
    report = tmp_path/'experiment/report.json'
    report.parent.mkdir()
    report.write_text('{"generation":1}')
    first = report.read_bytes()
    remote, raced = {}, False
    def transfer(_command, source, uri):
        nonlocal raced
        name = uri.split('/run/', 1)[1]
        remote[name] = Path(source).read_bytes()
        if name.endswith('/experiment/report.json') and not raced:
            raced = True
            report.write_text('{"generation":2}')
    monkeypatch.setattr(cloud, 'storage', transfer)
    uploaded = {}
    cloud.publish(tmp_path, 'gs://bucket/run', uploaded)
    first_manifest = json.loads(remote['analysis_manifest.json'])
    row = next(row for row in first_manifest['files'] if row['path'] == 'experiment/report.json')
    assert row['object'] == 'analysis_snapshots/'+row['sha256']+'/'+row['path']
    assert remote[row['object']] == first
    assert hashlib.sha256(remote[row['object']]).hexdigest() == row['sha256']
    cloud.publish(tmp_path, 'gs://bucket/run', uploaded)
    latest_manifest = json.loads(remote['analysis_manifest.json'])
    latest = next(row for row in latest_manifest['files'] if row['path'] == 'experiment/report.json')
    assert remote[latest['object']] == report.read_bytes() != first
    assert remote[row['object']] == first  # A reader holding the old manifest still succeeds.


def test_cloud_retains_only_explicit_turn_targets_and_verified_recovery_pickles(tmp_path, monkeypatch):
    (tmp_path/'cloud_status.json').write_text('{}')
    for name in ('turn_targets/00000001-0.pkl', 'targets/river.pkl', 'replay.pkl'):
        path = tmp_path/'experiment'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'target')
    names = []
    monkeypatch.setattr(cloud, 'storage', lambda command, path, uri: names.append(uri))
    cloud.publish(tmp_path, 'gs://bucket/run', {}, final=True)
    assert 'gs://bucket/run/experiment/turn_targets/' in names
    assert not any(name.endswith('/targets/river.pkl') or name.endswith('/replay.pkl') for name in names)
    assert all('turn_targets' not in name for name in cloud.analytical_files(tmp_path))


def test_disposable_preflight_model_does_not_publish_as_experiment_model(tmp_path, monkeypatch):
    (tmp_path/'cloud_status.json').write_text('{}')
    for name in ('models/river-g00001.pt', 'preflight/river.pt'):
        path = tmp_path/'experiment'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'weights')
    names = []
    monkeypatch.setattr(cloud, 'storage', lambda *args: names.append(args[-1]))
    cloud.publish(tmp_path, 'gs://bucket/run', {})
    assert 'gs://bucket/run/experiment/models/river-g00001.pt' in names
    assert 'gs://bucket/run/experiment/preflight/river.pt' not in names


def test_verified_unchanged_recovery_is_not_rehashed_each_periodic_pass(tmp_path, monkeypatch):
    (tmp_path/'cloud_status.json').write_text('{}')
    _recovery(tmp_path, 'P4', b'large immutable recovery')
    real_hash = cloud.sha256_file
    hashes = []
    def counted(path):
        hashes.append(str(path))
        return real_hash(path)
    monkeypatch.setattr(cloud, 'sha256_file', counted)
    monkeypatch.setattr(cloud, 'storage', lambda *args: None)
    uploaded = {}
    cloud.publish(tmp_path, 'gs://bucket/run', uploaded)
    cloud.publish(tmp_path, 'gs://bucket/run', uploaded)
    assert len(hashes) == 1
    state = tmp_path/'experiment/recovery/P4/state.pkl'
    state.write_bytes(b'mutated recovery')
    with pytest.raises(ValueError, match='verification/checksum'):
        cloud.publish(tmp_path, 'gs://bucket/run', uploaded)


def test_final_status_snapshot_is_checksummed_and_live_success_marker_is_last(tmp_path, monkeypatch):
    (tmp_path/'cloud_status.json').write_text('{"status":"COMPLETE","elapsed_seconds":42}')
    remote, order = {}, []
    def transfer(_command, path, uri):
        name = uri.split('/run/', 1)[1]
        remote[name] = Path(path).read_bytes()
        order.append(name)
    monkeypatch.setattr(cloud, 'storage', transfer)
    cloud.publish(tmp_path, 'gs://bucket/run', {}, final=True)
    assert order[-1] == 'cloud_status.json'
    manifest = json.loads(remote['analysis_manifest.json'])
    row = next(row for row in manifest['files'] if row['path'] == 'cloud_status_snapshot.json')
    snapshot = json.loads(remote[row['object']])
    assert snapshot['status'] == 'COMPLETE' and snapshot['snapshot_unix'] > 0
    assert row['sha256'] == hashlib.sha256(remote[row['object']]).hexdigest()
    assert not any(row['path'] == 'cloud_status.json' for row in manifest['files'])


def test_failed_final_publication_does_not_publish_complete_marker(tmp_path, monkeypatch):
    (tmp_path/'cloud_status.json').write_text('{"status":"COMPLETE"}')
    names = []
    def transfer(_command, path, uri):
        name = uri.split('/run/', 1)[1]
        names.append(name)
        if name == 'analysis_manifest.json':
            raise RuntimeError('upload failed')
    monkeypatch.setattr(cloud, 'storage', transfer)
    with pytest.raises(RuntimeError, match='upload failed'):
        cloud.publish(tmp_path, 'gs://bucket/run', {}, final=True)
    assert 'cloud_status.json' not in names


def test_turn_target_uploads_are_bounded_batches_and_skip_unchanged(tmp_path, monkeypatch):
    (tmp_path/'cloud_status.json').write_text('{}')
    directory = tmp_path/'experiment/turn_targets'
    directory.mkdir(parents=True)
    for index in range(130):
        (directory/f'{index:09d}-0.pkl').write_bytes(b'public target')
    batches = []
    def transfer(*args):
        if args[-1].endswith('/turn_targets/'):
            batches.append(args[1:-1])
    monkeypatch.setattr(cloud, 'storage', transfer)
    uploaded = {}
    cloud.publish(tmp_path, 'gs://bucket/run', uploaded)
    cloud.publish(tmp_path, 'gs://bucket/run', uploaded)
    assert [len(batch) for batch in batches] == [64, 64, 2]
    assert len({str(path) for batch in batches for path in batch}) == 130


def _dated_recovery(root, label, elapsed):
    pointer = _recovery(root, label, ('verified recovery '+label).encode())
    manifest = root/'experiment/recovery'/label/'manifest.json'
    metadata = json.loads(manifest.read_text())
    metadata['actual_active_seconds'] = elapsed
    manifest.write_text(json.dumps(metadata))
    return pointer


def test_local_retention_prunes_only_after_all_uploads_and_preserves_remote_inputs_and_pointer(
        tmp_path, monkeypatch):
    (tmp_path/'cloud_status.json').write_text('{"status":"RUNNING"}')
    pointers = {label: _dated_recovery(tmp_path, label, elapsed)
                for label, elapsed in [('P4', 4), ('P8', 8), ('P12', 12), ('P16', 16)]}
    pointer = tmp_path/'experiment/latest.json'
    # Even an older captured pointer is protected in addition to the two
    # newest verified recoveries; retaining two is a minimum, not a maximum.
    pointer.write_text(json.dumps(pointers['P8']))
    inputs = tmp_path/'inputs/recovery/P8/state.pkl'
    inputs.parent.mkdir(parents=True)
    inputs.write_bytes(b'pinned recovery input')
    incomplete = tmp_path/'experiment/recovery/IN_PROGRESS'
    incomplete.mkdir()
    (incomplete/'state.pkl').write_bytes(b'not yet published')
    remote, transfers, removals = {}, [], []
    def transfer(command, source, uri):
        assert command == 'cp'  # Remote recovery deletion is never permitted.
        assert (tmp_path/'experiment/recovery/P4/state.pkl').is_file()
        remote[uri] = Path(source).read_bytes()
        transfers.append(uri)
    original_remove = cloud.shutil.rmtree
    def remove(directory, *args, **kwargs):
        directory = Path(directory)
        if directory.parent == tmp_path/'experiment/recovery':
            assert transfers[-1] == 'gs://bucket/run/cloud_status.json'
            for label in pointers:
                for filename in ('state.pkl', 'manifest.json'):
                    assert f'gs://bucket/run/experiment/recovery/{label}/{filename}' in remote
            assert 'gs://bucket/run/experiment/latest.json' in remote
            removals.append(directory.name)
        return original_remove(directory, *args, **kwargs)
    monkeypatch.setattr(cloud, 'storage', transfer)
    monkeypatch.setattr(cloud.shutil, 'rmtree', remove)
    cloud.publish(tmp_path, 'gs://bucket/run', {}, retain_local_recoveries=2)
    assert removals == ['P4']
    assert {path.name for path in (tmp_path/'experiment/recovery').iterdir()} == {
        'P8', 'P12', 'P16', 'IN_PROGRESS'}
    assert inputs.read_bytes() == b'pinned recovery input'
    assert json.loads(pointer.read_text()) == pointers['P8']
    assert remote['gs://bucket/run/experiment/recovery/P4/state.pkl'] == b'verified recovery P4'


@pytest.mark.parametrize('failed_object', [
    'experiment/recovery/P4/state.pkl', 'experiment/recovery/P8/manifest.json',
    'experiment/latest.json', 'analysis_manifest.json', 'cloud_status.json'])
def test_failed_publication_never_prunes_local_recoveries(tmp_path, monkeypatch, failed_object):
    (tmp_path/'cloud_status.json').write_text('{"status":"RUNNING"}')
    for label, elapsed in [('P4', 4), ('P8', 8), ('P12', 12)]:
        latest = _dated_recovery(tmp_path, label, elapsed)
    (tmp_path/'experiment/latest.json').write_text(json.dumps(latest))
    calls = []
    def transfer(command, source, uri):
        assert command == 'cp'
        name = uri.removeprefix('gs://bucket/run/')
        calls.append(name)
        if name == failed_object:
            raise RuntimeError('simulated remote transfer failure')
    monkeypatch.setattr(cloud, 'storage', transfer)
    with pytest.raises(RuntimeError, match='remote transfer failure'):
        cloud.publish(tmp_path, 'gs://bucket/run', {}, retain_local_recoveries=2)
    assert failed_object in calls
    for label in ('P4', 'P8', 'P12'):
        assert (tmp_path/'experiment/recovery'/label/'state.pkl').is_file()
        assert (tmp_path/'experiment/recovery'/label/'manifest.json').is_file()


def test_retention_preserves_new_checkpoint_created_during_upload_and_keeps_two_old_ones(
        tmp_path, monkeypatch):
    (tmp_path/'cloud_status.json').write_text('{"status":"RUNNING"}')
    for label, elapsed in [('P4', 4), ('P8', 8), ('P12', 12), ('P16', 16)]:
        latest = _dated_recovery(tmp_path, label, elapsed)
    pointer = tmp_path/'experiment/latest.json'
    pointer.write_text(json.dumps(latest))
    remote, raced = {}, False
    def transfer(command, source, uri):
        nonlocal raced
        assert command == 'cp'
        remote[uri] = Path(source).read_bytes()
        if not raced:
            raced = True
            pointer.write_text(json.dumps(_dated_recovery(tmp_path, 'P20', 20)))
    monkeypatch.setattr(cloud, 'storage', transfer)
    uploaded = {}
    cloud.publish(tmp_path, 'gs://bucket/run', uploaded, retain_local_recoveries=2)
    directory = tmp_path/'experiment/recovery'
    assert {path.name for path in directory.iterdir()} == {'P12', 'P16', 'P20'}
    assert json.loads(pointer.read_text())['path'] == 'recovery/P20'
    assert json.loads(remote['gs://bucket/run/experiment/latest.json'])['path'] == 'recovery/P16'
    assert 'gs://bucket/run/experiment/recovery/P20/state.pkl' not in remote
    cloud.publish(tmp_path, 'gs://bucket/run', uploaded, retain_local_recoveries=2)
    assert {path.name for path in directory.iterdir()} == {'P16', 'P20'}
    assert json.loads(remote['gs://bucket/run/experiment/latest.json'])['path'] == 'recovery/P20'
    # Prior remote snapshots remain available after both local pruning passes.
    assert all(f'gs://bucket/run/experiment/recovery/{label}/state.pkl' in remote
               for label in ('P4', 'P8', 'P12', 'P16', 'P20'))


@pytest.mark.parametrize('retained', [0, 1])
def test_retention_refuses_fewer_than_two_verified_local_recoveries(tmp_path, monkeypatch, retained):
    (tmp_path/'cloud_status.json').write_text('{}')
    for label, elapsed in [('P4', 4), ('P8', 8), ('P12', 12)]:
        _dated_recovery(tmp_path, label, elapsed)
    monkeypatch.setattr(cloud, 'storage', lambda *args: None)
    with pytest.raises(ValueError, match='at least two'):
        cloud.publish(tmp_path, 'gs://bucket/run', {}, retain_local_recoveries=retained)
    assert len(list((tmp_path/'experiment/recovery').iterdir())) == 3
