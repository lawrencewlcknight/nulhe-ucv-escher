"""Precision recovery identity, unchanged training, workload accounting and Batch routing."""
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tarfile

import pytest

from hulhe_escher import continuation_cloud as cloud, continuation_evaluate as evaluation
from hulhe_escher import precision_continuation as precision
from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.continuation import run_continuation
from hulhe_escher.experiment import publish_policy
from hulhe_escher.precision56_config import configuration
from hulhe_escher.precision_training import STAT_KEYS

REPO = Path(__file__).resolve().parents[1]
LABELS = [f'P{56+6*i}' for i in range(13)]


def launcher():
    sys.path.insert(0, str(REPO/'tools'))
    import launch_precision_p56_continuation_batch
    return launch_precision_p56_continuation_batch


def stats():
    return dict.fromkeys(STAT_KEYS, 1) | dict(precision_targets=2)


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    source, trainer = tmp_path/'source', tmp_path/'trainer'
    state = source/'training/state_001505'
    state.mkdir(parents=True)
    trainer.mkdir()
    fingerprint = precision.fingerprint(trainer)
    contract = dict(config=configuration(), source_fingerprint=fingerprint, smoke=False,
        seed=20261115, workers=8, threads=8, policy_every=0, checkpoint_every=0,
        recovery_seconds=21600, policy_seconds=1000000000)
    payload = dict(training_config=configuration(), seed=20261115, outer_iteration=1505,
                   training_elapsed_seconds=201649.76751548957)
    (source/'P56.pkl').write_bytes(pickle.dumps(payload))
    (source/'training_source.tar.gz').write_bytes(b'archived precision trainer')
    (state/'manifest.json').write_text('{}')
    (source/'training/manifest.json').write_text(json.dumps(contract))
    (source/'training/latest.json').write_text(json.dumps(dict(iteration=1505, state=state.name)))
    marker = dict(label='P56', outer_iteration=1505, recovery=state.name, smoke=False,
        active_seconds=payload['training_elapsed_seconds'], sha256=sha256_file(source/'P56.pkl'),
        metrics=dict(nodes=499218351, target_precision=stats(), policy_validation=dict(
            group_sampling='objective_mass', policy_sampling_seed=[20261115, 1505])))
    (source/'P56.json').write_text(json.dumps(marker))
    spec = dict(precision.source_spec(), policy_sha256=marker['sha256'], source_fingerprint=fingerprint,
        source_archive_sha256=sha256_file(source/'training_source.tar.gz'),
        state_manifest_sha256=sha256_file(state/'manifest.json'),
        training_manifest_sha256=sha256_file(source/'training/manifest.json'))
    monkeypatch.setattr(precision, 'source_spec', lambda baseline_hours=56: spec)
    monkeypatch.setattr(precision, 'load_checkpoint_payload', lambda p: pickle.loads(p.read_bytes()))
    return source, trainer, spec


@pytest.mark.parametrize('change', [None, 'archive', 'contract', 'time', 'sampler', 'iteration',
                                  'state', 'estimator', 'metrics', 'nodes', 'trainer'])
def test_pinned_identity(pinned, change):
    source, trainer, spec = pinned
    assert precision.verify_precision_source(source, trainer)['status'] == 'VERIFIED'
    if change is None:
        return
    if change == 'archive':
        (source/'training_source.tar.gz').write_bytes(b'changed')
    elif change in ('contract', 'estimator'):
        path = source/'training/manifest.json'
        contract = json.loads(path.read_text())
        contract['config']['regret_target_estimator'] = 'current'
        path.write_text(json.dumps(contract))
        if change == 'estimator':  # Also exercise the config check after digest validation.
            spec['training_manifest_sha256'] = sha256_file(path)
    elif change == 'state':
        (source/'training/state_001505/manifest.json').write_text('{"changed":true}')
    elif change == 'trainer':
        (trainer/'hulhe_escher').mkdir()
        (trainer/'hulhe_escher/changed.py').write_text('changed = True\n')
    else:
        path = source/'P56.json'
        marker = json.loads(path.read_text())
        if change == 'time': marker['active_seconds'] += 1
        elif change == 'sampler': marker['metrics']['policy_validation']['group_sampling'] = 'uniform'
        elif change == 'metrics': marker['metrics']['target_precision']['precision_targets'] += 1
        elif change == 'nodes': marker['metrics']['nodes'] += 1
        else: marker['outer_iteration'] += 1
        path.write_text(json.dumps(marker))
    with pytest.raises(ValueError):
        precision.verify_precision_source(source, trainer)


@pytest.mark.parametrize('bad', [None, {}, {'precision_targets': float('nan')},
                               {'precision_targets': -1}, {'precision_river_targets': 0}])
def test_precision_diagnostics_fail_closed(bad):
    metrics = {} if bad is None else dict(target_precision=stats() | bad)
    if bad == {}:
        metrics['target_precision'].pop('precision_exact_nodes')
    with pytest.raises(ValueError, match='precision target'):
        precision.verify_precision_metrics(metrics)


def test_cloud_routes_original_precision_trainer(pinned, tmp_path, monkeypatch):
    source, trainer, spec = pinned
    def download(*args, **kwargs):
        assert args[-1] == 56 and kwargs['expected_iteration'] == 1505
        for key in ('archive', 'state_manifest', 'training_manifest'):
            assert kwargs['expected_'+key+'_sha256'] == spec[('source_' if key == 'archive' else '')+key+'_sha256']
        return source, trainer
    monkeypatch.setattr(cloud, 'download_source', download)
    monkeypatch.setattr(cloud, 'storage', lambda *a: None)
    monkeypatch.setattr(cloud, 'run_transfer', lambda *a, **kw: None)
    monkeypatch.setattr(cloud, 'prepare', lambda p: dict(fingerprint='fo2'))
    def train(src, archived, output, **kw):
        assert (src, archived) == (source, trainer)
        assert kw['baseline_hours'] == 56 and kw['stage_count'] == 12
        assert kw['verify_each_stage'] and kw['require_objective_mass'] and kw['require_precision_targets']
        assert kw['wall_seconds'] == 324000
        output.mkdir(parents=True)
        return dict(training_source_fingerprint=spec['source_fingerprint'])
    diagnostics = []
    monkeypatch.setattr(precision, 'continuation_diagnostics', lambda p: diagnostics.append(p))
    def evaluate(*args, **kw):
        assert diagnostics == [args[0]]
        assert kw['extra_seed_offset'] == 18000000 and kw['max_seconds'] == 64800
        assert kw['primary_minimum'] == 100000 and kw['primary_effect_bb100'] == 2.
        return dict(status='COMPLETE')
    monkeypatch.setattr(cloud, 'run_continuation', train)
    monkeypatch.setattr(cloud, 'run_suite', evaluate)
    (tmp_path/'cloud').mkdir()
    cloud.run_cloud(tmp_path/'cloud', spec['source_uri'], 'gs://test/new', spec['policy_sha256'],
        baseline_hours=56, stage_count=12, precision_source=True, require_corrected_sampler=True,
        training_wall_seconds=324000, evaluation_wall_seconds=64800)
    p = json.loads((tmp_path/'cloud/run/provenance.json').read_text())
    assert p['precision_source'] and p['additional_active_hours'] == 72


@pytest.mark.parametrize('change', ['stages', 'sampler', 'digest', 'source', 'ancestor',
                                  'baseline', 'wide', 'sequential', 'standard', 'migration'])
def test_invalid_cloud_request_before_transfer(tmp_path, monkeypatch, change):
    spec = precision.source_spec()
    uri, out, digest = spec['source_uri'], 'gs://test/new', spec['policy_sha256']
    kw = dict(baseline_hours=56, stage_count=12, precision_source=True, require_corrected_sampler=True)
    if change == 'stages': kw['stage_count'] = 4
    elif change == 'sampler': kw['require_corrected_sampler'] = False
    elif change == 'digest': digest = 'bad'
    elif change == 'source': uri = 'gs://test/other'
    elif change == 'ancestor': out = spec['source_uri']+'/nested'
    elif change == 'baseline': kw['baseline_hours'] = 128
    elif change == 'wide': kw['scaled_variant'] = 'wide'
    elif change == 'sequential': kw['sequential_source'] = True
    elif change == 'standard': kw['standard_source'] = True
    else: kw['corrected_sampler'] = True
    monkeypatch.setattr(cloud, 'download_source', lambda *a, **k: pytest.fail('No transfer'))
    with pytest.raises(ValueError):
        cloud.run_cloud(tmp_path, uri, out, digest, **kw)


@pytest.mark.parametrize('kind', ['state', 'training'])
def test_reject_wrong_manifest_before_replay(pinned, tmp_path, monkeypatch, kind):
    source, trainer, spec = pinned
    def transfer(*args):
        assert args[0] == 'cp', 'No replay before checking both manifests'
        shutil.copyfile(source/args[1].removeprefix(spec['source_uri']+'/'), args[-1])
    monkeypatch.setattr(cloud, 'storage', transfer)
    with pytest.raises(ValueError, match='manifest mismatch'):
        cloud.download_source(spec['source_uri'], tmp_path/'download', spec['policy_sha256'], 56,
            expected_archive_sha256=spec['source_archive_sha256'], expected_iteration=1505,
            expected_state_manifest_sha256='wrong' if kind == 'state' else spec['state_manifest_sha256'],
            expected_training_manifest_sha256='wrong' if kind == 'training' else spec['training_manifest_sha256'])


def test_batch_plan_and_submission_contract(tmp_path, monkeypatch):
    m = launcher()
    calls = []
    root = tmp_path/'bundle'
    plan = m.build_bundle(root, run_name='hulhe-precision-p56-plus72-test')
    assert plan['baseline'] == precision.source_spec() and plan['labels'] == LABELS
    assert plan['additional_active_hours'] == 72 and plan['regret_target_estimator'] == 'precision_combined_v1'
    assert plan['policy_replay_capacity'] == 4000000 and not plan['config_changed']
    job = json.loads((root/'job.json').read_text())
    task = job['taskGroups'][0]['taskSpec']
    assert task['maxRunDuration'] == '396000s' and task['maxRetryCount'] == 0
    policy = job['allocationPolicy']['instances'][0]['policy']
    assert policy['machineType'] == 'c4-standard-16' and policy['bootDisk']['sizeGb'] == 200
    script = (root/'batch.sh').read_text()
    for flag in ('--precision-source', '--require-corrected-sampler', '--baseline-hours 56',
                 '--stage-count 12', '--training-wall-seconds 324000', '--evaluation-wall-seconds 64800'):
        assert flag in script
    subprocess.run(['bash', '-n', str(root/'batch.sh')], check=True)
    with tarfile.open(root/'source.tar.gz') as handle:
        names = handle.getnames()
        assert 'hulhe_escher/data/precision_p56_continuation_source.json' in names
        assert not any(n.startswith(('outputs/', '.env', '.git/')) for n in names)
    monkeypatch.setattr(m.subprocess, 'run', lambda *a, **k: calls.append(a[0]))
    m.submit(root)
    assert len(calls) == 4 and all('--if-generation-match=0' in c for c in calls[:3])
    assert calls[-1][:4] == ['gcloud', 'batch', 'jobs', 'submit']
    calls.clear()
    plan['baseline']['iteration'] += 1
    (root/'launch.json').write_text(json.dumps(plan))
    with pytest.raises(ValueError, match='differs'):
        m.submit(root)
    assert not calls
    with pytest.raises(ValueError, match='job name'):
        m.build_bundle(tmp_path/'bad', run_name='hulhe-precision56-20261206-124404')


def test_evaluation_design(tmp_path, monkeypatch):
    root = tmp_path/'run'
    root.mkdir()
    (root/'continuation.json').write_text(json.dumps(dict(status='TRAINING_COMPLETE',
        final_recovery_verified=True, smoke=False, baseline_hours=56, stage_count=12,
        checkpoints={p: dict(sha256=p) for p in LABELS})))
    monkeypatch.setattr(evaluation, 'wait_policy', lambda r, l, d: (r/f'{l}.pkl', dict(sha256=l)))
    matches, fo2 = [], []
    def match(a, b, output, **kw):
        matches.append((Path(a).stem, Path(b).stem, kw))
        return dict(status='COMPLETE', result=None)
    def opponent(*args, **kw):
        fo2.append(kw)
        return dict(status='COMPLETE')
    monkeypatch.setattr(evaluation, 'run_evaluation', match)
    monkeypatch.setattr(evaluation, 'run_fo2', opponent)
    result = evaluation.run_suite(root, tmp_path/'eval', max_seconds=64800, extra_seed_offset=18000000)
    assert result['status'] == 'COMPLETE' and result['primary'] == 'P128-vs-P56'
    assert result['secondary_family_size'] == 24
    assert [(a, b) for a, b, _ in matches] == [('P128', 'P56'), *zip(LABELS[1:], LABELS[:-1])]
    assert [kw['alpha'] for _, _, kw in matches] == [.05]+[.05/24]*12
    assert len({kw['seed'] for _, _, kw in matches}) == 13
    assert all(kw['seed'] > 18000000 for _, _, kw in matches)
    assert list(fo2[0]['labels']) == LABELS and fo2[0]['seed'] > 18000000


def test_real_twelve_stage_precision_continuation(tmp_path, monkeypatch):
    """Full-size networks, reduced data/fits, real recovery and playable exports."""
    trainer = tmp_path/'trainer'
    archive = os.environ.get('HULHE_PRECISION_ARCHIVE')
    if not archive:
        archive = tmp_path/'source.tar.gz'
        launcher().source_archive(REPO, archive)
    cloud.extract_source(archive, trainer)
    baseline = tmp_path/'baseline'
    baseline.mkdir()
    config = tmp_path/'config.json'
    config.write_text(json.dumps(configuration(True)))
    env = {**os.environ, 'PYTHONPATH': str(trainer), 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    cmd = [sys.executable, '-m', 'hulhe_escher.train', '--config', str(config), '--iterations', '1',
        '--workers', '1', '--threads', '1', '--seed', '20261115', '--policy-every', '0',
        '--policy-seconds', '1000000000', '--output', str(baseline/'training')]
    result = subprocess.run(cmd, cwd=trainer, env=env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr[-4000:]
    publish_policy(baseline/'training', baseline, 'P56')
    hashes = {p: sha256_file(p) for p in baseline.rglob('*') if p.is_file()}
    uploaded = []
    def upload(root, uri, label):
        assert json.loads((root/f'reload-{label}.json').read_text())['status'] == 'VERIFIED'
        uploaded.append(label)
    monkeypatch.setattr('hulhe_escher.continuation.upload_checkpoint', upload)
    output = tmp_path/'continued'
    report = run_continuation(baseline, trainer, output, baseline_hours=56, stage_count=12,
        stage_seconds=10, wall_seconds=480, allow_smoke=True, verify_each_stage=True,
        require_objective_mass=True, require_precision_targets=True, upload_uri='gs://test/new')
    assert report['status'] == 'TRAINING_COMPLETE' and report['final_recovery_verified']
    assert uploaded == LABELS and list(report['checkpoints']) == LABELS
    assert all(sha256_file(p) == value for p, value in hashes.items())
    assert (output/'P56.pkl').read_bytes() == (baseline/'P56.pkl').read_bytes()
    assert len(list((output/'training').glob('state_*'))) == 1
    for i, label in enumerate(LABELS[1:], 1):
        record = report['checkpoints'][label]
        assert record['target_active_seconds'] == report['checkpoints']['P56']['active_seconds']+10*i
        assert record['metrics']['policy_validation']['group_sampling'] == 'objective_mass'
        precision.verify_precision_metrics(record['metrics'])
    diagnostic = precision.continuation_diagnostics(output)
    first, last = report['checkpoints']['P56'], report['checkpoints']['P128']
    assert diagnostic['iterations'] == last['outer_iteration']-first['outer_iteration']
    assert diagnostic['main_path_nodes'] == last['metrics']['nodes']-first['metrics']['nodes']
    assert diagnostic['totals']['precision_targets'] > 0
    assert json.loads((output/'data-budget.json').read_text())['iterations'] == diagnostic['iterations']
    # Explicit offline metadata; reduced-budget fits are not production evidence.
    report['smoke'] = True
    (output/'continuation.json').write_text(json.dumps(report))
    for label in LABELS:
        path = output/f'{label}.json'
        marker = json.loads(path.read_text())
        marker['smoke'] = True
        path.write_text(json.dumps(marker))
    result = evaluation.run_suite(output, tmp_path/'evaluation', workers=1,
        max_seconds=1200, smoke=True, opponent='check_call', extra_seed_offset=18000000)
    assert result['status'] == 'COMPLETE' and result['primary'] == 'P128-vs-P56'
    assert len(result['head_to_head']) == 13 and len(result['fo2']['estimates']) == 13
