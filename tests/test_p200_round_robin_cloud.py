"""Evaluation-only cloud boundaries, publication ordering and Batch packaging."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

import pytest

from hulhe_escher import p200_round_robin_cloud as cloud
from hulhe_escher.checkpointing import sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import launch_p200_round_robin as launcher


@pytest.fixture
def pins(tmp_path, monkeypatch):
    inputs = tmp_path/'pinned'
    inputs.mkdir()
    files = {}
    for name, suffix in [(label+'-P200.'+ext,label+'/P200.'+ext) for label in ('Wide','Standard','Deep','Hybrid','Sequential') for ext in ('json','pkl')]:
        path = inputs/name
        path.write_bytes(name.encode())
        files[name] = dict(uri='gs://test/source/'+suffix, sha256=sha256_file(path))
    source = tmp_path/'sources.json'
    source.write_text(json.dumps(dict(files=files)))
    monkeypatch.setattr(cloud, 'SOURCES', source)
    monkeypatch.setattr(launcher, 'SOURCES', source)
    return inputs, dict(files=files)


@pytest.mark.parametrize('mode', ['complete', 'incomplete', 'nonzero', 'timeout', 'missing'])
def test_cloud_only_pinned_inputs_and_status_last(pins, tmp_path, monkeypatch, mode):
    inputs, sources = pins
    calls, verified = [], []
    by_uri = {r['uri']: inputs/name for name, r in sources['files'].items()}
    workspace = tmp_path/'cloud'

    def storage(*args):
        if args[0] == 'cp' and str(args[1]).startswith('gs://'):
            assert args[1] in by_uri
            shutil.copyfile(by_uri[args[1]], args[2])
            calls.append(('download', args))
        elif args[0] == 'rsync':
            assert Path(args[-2]) == workspace/'results'
            assert not any(p.suffix == '.pkl' for p in Path(args[-2]).rglob('*'))
            status = json.loads((Path(args[-2])/'cloud_status.json').read_text())
            calls.append(('results', status['status']))
        else:
            assert args[-1] == 'gs://test/new-run/cloud_status.json'
            calls.append(('status', json.loads(Path(args[1]).read_text())['status']))

    def verify(path):
        assert {p.name for p in path.iterdir()} == set(sources['files'])
        assert all(sha256_file(path/name) == record['sha256'] for name, record in sources['files'].items())
        verified.append(path)

    def child(command, log, **kw):
        assert command[command.index('--workers')+1] == '16'
        assert command[command.index('--max-seconds')+1] == '43200'
        assert command[command.index('--inputs')+1] == str(workspace/'inputs')
        assert kw['timeout'] == 43500
        output = Path(command[command.index('--output')+1])
        output.mkdir()
        if mode != 'missing':
            report = dict(status='INCOMPLETE_TIME_LIMIT' if mode == 'incomplete' else 'COMPLETE', plan=dict(power_limited=False))
            (output/'report.json').write_text(json.dumps(report))
        return dict(returncode=int(mode == 'nonzero'), timed_out=mode == 'timeout')

    monkeypatch.setattr(cloud, 'storage', storage)
    monkeypatch.setattr(cloud, 'verify_inputs', verify)
    monkeypatch.setattr(cloud, 'run_child', child)
    if mode == 'complete':
        result = cloud.run_cloud(workspace, 'gs://test/new-run/')
        assert result['status'] == 'COMPLETE'
    else:
        error = TimeoutError if mode == 'timeout' else RuntimeError
        with pytest.raises(error):
            cloud.run_cloud(workspace, 'gs://test/new-run')
    assert len([c for c in calls if c[0] == 'download']) == len(sources['files'])
    assert len(verified) == (2 if mode == 'complete' else 1)
    assert calls[-2:] == [('results', 'UPLOADING'),
                         ('status', 'COMPLETE' if mode == 'complete' else 'FAILED')]


def test_bad_input_hash_fails_before_verification_or_child(pins, tmp_path, monkeypatch):
    calls = []

    def storage(*args):
        calls.append(args)
        if args[0] == 'cp' and str(args[1]).startswith('gs://'):
            Path(args[2]).write_bytes(b'corrupt')

    monkeypatch.setattr(cloud, 'storage', storage)
    monkeypatch.setattr(cloud, 'verify_inputs', lambda p: pytest.fail('checksum must precede deserialization'))
    monkeypatch.setattr(cloud, 'run_child', lambda *a, **k: pytest.fail('invalid inputs cannot run'))
    with pytest.raises(ValueError, match='checksum'):
        cloud.run_cloud(tmp_path/'cloud', 'gs://test/new-run')
    assert calls[-1][-1] == 'gs://test/new-run/cloud_status.json'
    status = json.loads((tmp_path/'cloud/results/cloud_status.json').read_text())
    assert status['status'] == 'FAILED'


def test_result_upload_failure_never_publishes_complete(pins, tmp_path, monkeypatch):
    inputs, sources = pins
    by_uri = {r['uri']: inputs/name for name, r in sources['files'].items()}
    calls = []

    def storage(*args):
        calls.append(args)
        if args[0] == 'rsync':
            assert json.loads((Path(args[-2])/'cloud_status.json').read_text())['status'] == 'UPLOADING'
            raise RuntimeError('upload failed')
        if str(args[1]).startswith('gs://'):
            shutil.copyfile(by_uri[args[1]], args[2])

    def child(command, *args, **kw):
        output = Path(command[command.index('--output')+1])
        output.mkdir()
        (output/'report.json').write_text('{"status":"COMPLETE","plan":{"power_limited":false}}')
        return dict(returncode=0, timed_out=False)

    monkeypatch.setattr(cloud, 'storage', storage)
    monkeypatch.setattr(cloud, 'run_child', child)
    monkeypatch.setattr(cloud, 'verify_inputs', lambda p: None)
    with pytest.raises(RuntimeError, match='upload failed'):
        cloud.run_cloud(tmp_path/'cloud', 'gs://test/new-run')
    assert calls[-1][0] == 'rsync'


def test_source_overlap_and_invalid_output(pins):
    _, sources = pins
    for uri in ('gs://test/source', 'gs://test/source/', 'gs://test/source/Wide',
                'gs://test/source/Wide/child', 'gs://test'):
        with pytest.raises(ValueError, match='overlaps'):
            cloud.validate_output(uri)
        with pytest.raises(ValueError, match='overlaps'):
            launcher.validate_output(uri, sources)
    for uri in ('/tmp/out', 'gs://test/unsafe;command', 'https://test/out',
                'gs://test/source/../new', 'gs://test/source//new'):
        with pytest.raises(ValueError, match='Invalid'):
            cloud.validate_output(uri)
        with pytest.raises(ValueError, match='Invalid'):
            launcher.validate_output(uri, sources)
    assert cloud.validate_output('gs://test/source-sibling/') == 'gs://test/source-sibling'
    assert cloud.validate_output('gs://test/source/child') == 'gs://test/source/child'


def test_offline_bundle_and_archive(tmp_path):
    output = tmp_path/'launch'
    plan = launcher.build_bundle(output, run_name='hulhe-p200-round-robin-test')
    assert len(plan['primary']) == 10 and plan['alpha_per_test'] == .005
    assert plan['confidence'] == .995 and plan['familywise_alpha'] == .05
    assert (plan['pilot_seed'], plan['confirmation_seed'], plan['smoke_seed']) == (12091001, 12091002, 12091901)
    assert plan['hands_per_group'] == 20
    assert (plan['pilot_groups'], plan['minimum_groups'], plan['maximum_groups']) == (10000, 500000, 2000000)
    assert (plan['evaluation_seconds'], plan['process_guard_seconds'], plan['max_task_seconds']) == (43200, 43500, 50400)
    assert plan['workers'] == 16 and plan['max_task_hours'] == 14
    assert not any(plan[k] for k in ('collection', 'retraining', 'replay_download', 'fo2'))
    assert hashlib.sha256((output/'source.tar.gz').read_bytes()).hexdigest() == plan['source_sha256']
    job = json.loads((output/'job.json').read_text())
    assert job['taskGroups'][0]['taskSpec']['maxRunDuration'] == '50400s'
    assert job['taskGroups'][0]['taskSpec']['maxRetryCount'] == 0
    vm = job['allocationPolicy']['instances'][0]['policy']
    assert vm['machineType'] == 'c4-standard-16' and vm['bootDisk']['sizeGb'] == 100
    subprocess.run(['bash', '-n', str(output/'batch.sh')], check=True)
    with tarfile.open(output/'source.tar.gz') as archive:
        names = archive.getnames()
    assert 'hulhe_escher/data/p200_round_robin_sources.json' in names
    assert 'hulhe_escher/p200_round_robin.py' in names
    assert 'hulhe_escher/p200_round_robin_cloud.py' in names
    assert not any('.env' in n or n.startswith('outputs/') or n.endswith('.pkl') for n in names)
    with pytest.raises(ValueError, match='overlaps'):
        launcher.build_bundle(tmp_path/'bad', run_name='hulhe-sequential-p128-plus72-20261205-202213')


def test_prepared_submit_hash_and_create_only_uploads(tmp_path, monkeypatch):
    output = tmp_path/'launch'
    plan = launcher.build_bundle(output, run_name='hulhe-p200-round-robin-test')
    calls = []
    monkeypatch.setattr(launcher.subprocess, 'run', lambda command, **kw: calls.append(command))
    launcher.submit(output)
    assert len(calls) == 4
    assert all(c[:4] == ['gcloud', 'storage', 'cp', '--if-generation-match=0'] for c in calls[:3])
    assert calls[0][-1] == plan['uri']+'/launch.json'
    assert calls[-1][:5] == ['gcloud', 'batch', 'jobs', 'submit', plan['job_name']]
    calls.clear()
    (output/'source.tar.gz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        launcher.submit(output)
    assert not calls


def test_documented_download_excludes_inputs_and_journals():
    document = (launcher.REPO/'docs/P200_ROUND_ROBIN.md').read_text()
    pattern = re.search(r"--exclude='([^']+)'", document).group(1)
    for name in ('launch.json', 'sources.json', 'cloud_status.json', 'evaluation/report.json',
                 'evaluation/plan.json', 'evaluation/manifest.json', 'evaluation/comparison_report.md',
                 'evaluation/pilot_summary.json', 'evaluation/winrate_matrix.json', 'evaluation/progress.json'):
        assert not re.search(pattern, name)
    for name in ('source.tar.gz', 'inputs/P200.json', 'inputs/P200.pkl', 'evaluation/confirmation.jsonl',
                 'evaluation/pilot.jsonl', 'evaluation.log', 'state_123/manifest.json', 'training/report.json'):
        assert re.search(pattern, name)


def test_prepared_job_tampering_is_rejected(tmp_path, monkeypatch):
    output = tmp_path/'launch'
    launcher.build_bundle(output, run_name='hulhe-p200-round-robin-test')
    (output/'job.json').write_text('{}')
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **kw: pytest.fail('No upload or submit'))
    with pytest.raises(ValueError, match='job hash'): launcher.submit(output)


def test_launch_and_evaluation_design_agree(tmp_path):
    from hulhe_escher import p200_round_robin as evaluation
    plan = launcher.build_bundle(tmp_path/'launch', run_name='hulhe-p200-round-robin-test')
    assert plan['primary'] == [a+' vs '+b for _,a,b,_ in evaluation.MATCHUPS]
    assert plan['workers'] == evaluation.WORKERS
    assert (plan['evaluation_seconds'], plan['max_task_seconds']) == (evaluation.EVALUATION_SECONDS, evaluation.TASK_SECONDS)
    assert (plan['alpha_per_test'],plan['power'],plan['target_effect_bb100']) == (evaluation.ALPHA,evaluation.POWER,evaluation.EFFECT_BB100)
    assert (plan['pilot_groups'],plan['minimum_groups'],plan['maximum_groups']) == (evaluation.PILOT_GROUPS,evaluation.MINIMUM_GROUPS,evaluation.MAXIMUM_GROUPS)
