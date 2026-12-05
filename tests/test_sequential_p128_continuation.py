"""Pinned Sequential P128 recovery, twelve-stage Batch launch and fresh evaluation."""
import json
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
import tarfile

import pytest

from test_sequential_continuation import REPO, pinned
from hulhe_escher import continuation_cloud as cloud, continuation_evaluate as evaluation
from hulhe_escher import sequential_continuation as sequential
from hulhe_escher.checkpointing import sha256_file

LABELS = [f'P{128+6*i}' for i in range(13)]


def launcher():
    sys.path.insert(0, str(REPO/'tools'))
    import launch_sequential_p128_continuation_batch
    return launch_sequential_p128_continuation_batch


@pytest.fixture
def p128(pinned):
    source, trainer, spec = pinned
    (source/'source.tar.gz').rename(source/'training_source.tar.gz')
    (source/'training/state_000170').rename(source/'training/state_002510')
    payload = pickle.loads((source/'P8.pkl').read_bytes())
    payload.update(outer_iteration=2510, training_elapsed_seconds=461324.5505035361)
    (source/'P128.pkl').write_bytes(pickle.dumps(payload))
    marker = json.loads((source/'P8.json').read_text())
    marker.update(label='P128', outer_iteration=2510, recovery='state_002510',
        active_seconds=payload['training_elapsed_seconds'], sha256=sha256_file(source/'P128.pkl'))
    marker['metrics']['policy_validation']['policy_sampling_seed'] = [20261115, 2510]
    (source/'P128.json').write_text(json.dumps(marker))
    (source/'training/latest.json').write_text(json.dumps(dict(iteration=2510, state='state_002510')))
    spec.update(iteration=2510, active_seconds=marker['active_seconds'],
        policy_sha256=marker['sha256'], evaluation_seed_offset=17000000)
    return source, trainer, spec


def test_batch_plan_pins_complete_p128_and_preserves_recipe(tmp_path):
    root = tmp_path/'plan'
    plan = launcher().build_bundle(root, run_name='hulhe-sequential-p128-plus72-test')
    spec = sequential.source_spec(128)
    assert plan['baseline'] == spec
    assert spec['source_uri'].endswith('/hulhe-sequential-p56-plus72-20261202-074033')
    assert spec['iteration'] == 2510 and spec['active_seconds'] == 461324.5505035361
    assert spec['policy_sha256'] == 'b1186d4ac759ce0fa9b9cc7429ed853821cddf58d9e5554a556bc45ea7e174ed'
    assert spec['state_manifest_sha256'] == '94007a2d04498d1e3487c9f410c610abe8ddccd7707de2133014b0419c284588'
    assert spec['source_fingerprint'] == sequential.source_spec(56)['source_fingerprint']
    assert spec['source_archive_sha256'] == sequential.source_spec(56)['source_archive_sha256']
    assert plan['labels'] == LABELS and plan['additional_active_hours'] == 72
    assert plan['stage_count'] == 12 and plan['stage_hours'] == 6
    assert plan['evaluation_seed_offset'] == 17000000
    assert plan['per_network_parameters'] == 1496067 and plan['protection_coefficient'] == .3
    assert plan['policy_replay_capacity'] == 4000000 and plan['policy_group_sampling'] == 'objective_mass'
    assert plan['verify_each_stage'] and not plan['source_modified'] and not plan['config_changed']
    assert (plan['collection_workers'], plan['training_threads'], plan['evaluation_workers']) == (8, 8, 8)
    assert (plan['training_wall_hours'], plan['evaluation_wall_hours'], plan['max_job_hours']) == (90, 18, 110)
    assert plan['primary'] == 'Sequential-P200 versus its own P128; alpha .05'
    assert '.05/24' in plan['secondary'] and plan['effect_bb100'] == 2.
    assert (plan['pilot_pairs'], plan['minimum_pairs'], plan['maximum_pairs']) == (10000, 100000, 1000000)
    job = json.loads((root/'job.json').read_text())
    task = job['taskGroups'][0]['taskSpec']
    assert task['maxRunDuration'] == '396000s' and task['maxRetryCount'] == 0
    vm = job['allocationPolicy']['instances'][0]['policy']
    assert vm['machineType'] == 'c4-standard-16' and vm['bootDisk']['sizeGb'] == 200
    assert job['labels']['experiment'] == 'hulhe-sequential-p128-plus72'
    script = (root/'batch.sh').read_text()
    for flag in ('--baseline-hours 128', '--stage-count 12', '--sequential-source',
                 '--require-corrected-sampler', '--training-wall-seconds 324000',
                 '--evaluation-wall-seconds 64800'):
        assert flag in script
    subprocess.run(['bash', '-n', str(root/'batch.sh')], check=True)
    assert sha256_file(root/'source.tar.gz') == plan['source_sha256']
    with tarfile.open(root/'source.tar.gz') as archive:
        names = archive.getnames()
        assert json.load(archive.extractfile('hulhe_escher/data/sequential_p128_continuation_source.json')) == spec
        assert not any(n.startswith('outputs/') or n.endswith('.pkl') or '.env' in n for n in names)


@pytest.mark.parametrize('hours', [8, 32, 56, 128])
def test_all_sequential_sources_are_protected(tmp_path, monkeypatch, hours):
    old = sequential.source_spec(hours)['source_uri']
    with pytest.raises(ValueError, match='independent'):
        launcher().build_bundle(tmp_path/'bad', run_name=old.split('/')[-1])
    spec = sequential.source_spec(128)
    monkeypatch.setattr(cloud, 'download_source', lambda *a, **k: pytest.fail('No downloads'))
    for output in (old, old+'/child'):
        with pytest.raises(ValueError):
            cloud.run_cloud(tmp_path, spec['source_uri'], output, spec['policy_sha256'],
                baseline_hours=128, stage_count=12, sequential_source=True, require_corrected_sampler=True)


@pytest.mark.parametrize('change', [None, 'archive', 'time', 'sampler', 'protection', 'iteration', 'config'])
def test_verified_source_and_drift(p128, change):
    source, trainer, spec = p128
    receipt = sequential.verify_sequential_source(source, trainer, 128)
    assert receipt['baseline_iteration'] == 2510 and receipt['status'] == 'VERIFIED'
    if change is None:
        return
    if change == 'archive':
        (source/'training_source.tar.gz').write_bytes(b'coordinator is not trainer')
    elif change == 'config':
        path = source/'training/manifest.json'; data = json.loads(path.read_text())
        data['config']['ave_policy_buffer_size'] += 1
        path.write_text(json.dumps(data))
    else:
        path = source/'P128.json'; data = json.loads(path.read_text())
        if change == 'time': data['active_seconds'] += 1
        elif change == 'iteration': data['outer_iteration'] += 1
        elif change == 'sampler': data['metrics']['policy_validation']['group_sampling'] = 'uniform'
        else: data['metrics']['policy_validation']['protected_training']['coefficient'] = .1
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        sequential.verify_sequential_source(source, trainer, 128)


def test_cloud_routes_original_trainer_and_evaluation(p128, tmp_path, monkeypatch):
    source, trainer, spec = p128
    def download(*args, **kwargs):
        assert args[-1] == 128
        assert kwargs == dict(expected_archive_sha256=spec['source_archive_sha256'],
            expected_iteration=2510, expected_state_manifest_sha256=spec['state_manifest_sha256'])
        return source, trainer
    transfers = []
    monkeypatch.setattr(cloud, 'download_source', download)
    monkeypatch.setattr(cloud, 'storage', lambda *a: transfers.append(a))
    monkeypatch.setattr(cloud, 'run_transfer', lambda *a, **k: None)
    monkeypatch.setattr(cloud, 'prepare', lambda p: dict(fingerprint='fo2'))
    def train(src, archived, output, **kwargs):
        assert (src, archived) == (source, trainer)
        assert kwargs['baseline_hours'] == 128 and kwargs['stage_count'] == 12
        assert kwargs['wall_seconds'] == 324000
        assert kwargs['verify_each_stage'] and kwargs['require_protected_sequential']
        assert kwargs['require_objective_mass']
        output.mkdir(parents=True)
        return dict(training_source_fingerprint=spec['source_fingerprint'])
    def evaluate(*args, **kwargs):
        assert kwargs['extra_seed_offset'] == 17000000 and kwargs['max_seconds'] == 64800
        assert kwargs['primary_minimum'] == 100000 and kwargs['primary_effect_bb100'] == 2.
        return dict(status='COMPLETE')
    monkeypatch.setattr(cloud, 'run_continuation', train)
    monkeypatch.setattr(cloud, 'run_suite', evaluate)
    root = tmp_path/'cloud'; root.mkdir()
    cloud.run_cloud(root, spec['source_uri'], 'gs://test/new', spec['policy_sha256'],
        baseline_hours=128, stage_count=12, sequential_source=True, require_corrected_sampler=True,
        training_wall_seconds=324000, evaluation_wall_seconds=64800)
    assert any(a[-2:] == (source/'training_source.tar.gz', 'gs://test/new/training_source.tar.gz') for a in transfers)
    provenance = json.loads((root/'run/provenance.json').read_text())
    assert provenance['baseline'] == 'P128' and provenance['additional_active_hours'] == 72


@pytest.mark.parametrize('change', ['digest', 'stages', 'sampler', 'source'])
def test_bad_request_rejected_before_download(tmp_path, monkeypatch, change):
    spec = sequential.source_spec(128)
    uri, digest = spec['source_uri'], spec['policy_sha256']
    kwargs = dict(baseline_hours=128, stage_count=12, sequential_source=True, require_corrected_sampler=True)
    if change == 'digest': digest = 'bad'
    elif change == 'stages': kwargs['stage_count'] = 4
    elif change == 'sampler': kwargs['require_corrected_sampler'] = False
    else: uri = 'gs://test/wrong'
    monkeypatch.setattr(cloud, 'download_source', lambda *a, **k: pytest.fail('No downloads'))
    with pytest.raises(ValueError):
        cloud.run_cloud(tmp_path, uri, 'gs://test/new', digest, **kwargs)


@pytest.mark.parametrize('hours', [80, 200, 128.0, True])
def test_unsupported_baselines_fail_before_packaging(tmp_path, hours):
    with pytest.raises(ValueError, match='pinned'):
        sequential.source_spec(hours)
    import launch_sequential_continuation_batch as shared
    with pytest.raises(ValueError, match='pinned'):
        shared.build_bundle(tmp_path/'bad', run_name='hulhe-sequential-bad-test', baseline_hours=hours)
    assert not (tmp_path/'bad').exists()


def test_manifest_pin_rejects_before_replay_transfer(p128, tmp_path, monkeypatch):
    source, trainer, spec = p128
    def transfer(*args):
        assert args[0] == 'cp', 'No replay rsync before metadata validation'
        shutil.copyfile(source/args[1].removeprefix(spec['source_uri']+'/'), args[-1])
    monkeypatch.setattr(cloud, 'storage', transfer)
    with pytest.raises(ValueError, match='manifest mismatch'):
        cloud.download_source(spec['source_uri'], tmp_path/'download', spec['policy_sha256'], 128,
            expected_archive_sha256=spec['source_archive_sha256'], expected_iteration=2510,
            expected_state_manifest_sha256='bad')


def test_fresh_evaluation_and_secondary_family(tmp_path, monkeypatch):
    root = tmp_path/'run'; root.mkdir()
    (root/'continuation.json').write_text(json.dumps(dict(status='TRAINING_COMPLETE',
        final_recovery_verified=True, smoke=False, baseline_hours=128, stage_count=12,
        checkpoints={p: dict(sha256=p) for p in LABELS})))
    monkeypatch.setattr(evaluation, 'wait_policy', lambda r, l, d: (r/f'{l}.pkl', dict(sha256=l)))
    matches, opponents = [], []
    def match(a, b, out, **kwargs):
        matches.append((Path(a).stem, Path(b).stem, kwargs)); return dict(status='COMPLETE', result=None)
    def fo2(*args, **kwargs):
        opponents.append(kwargs); return dict(status='COMPLETE')
    monkeypatch.setattr(evaluation, 'run_evaluation', match)
    monkeypatch.setattr(evaluation, 'run_fo2', fo2)
    report = evaluation.run_suite(root, tmp_path/'eval', extra_seed_offset=17000000, max_seconds=64800)
    assert report['primary'] == 'P200-vs-P128' and report['secondary_family_size'] == 24
    assert [(a, b) for a, b, _ in matches] == [('P200', 'P128'), *zip(LABELS[1:], LABELS[:-1])]
    assert [kw['alpha'] for _, _, kw in matches] == [.05]+[.05/24]*12
    assert [kw['seed'] for _, _, kw in matches] == [17148301+10*i for i in range(13)]
    assert opponents[0]['seed'] == 17149501 and list(opponents[0]['labels']) == LABELS
    design = json.loads((tmp_path/'eval/design.json').read_text())
    assert design['pilot_excluded'] and design['primary_minimum_pairs'] == 100000
    assert design['primary_effect_bb100'] == 2. and design['maximum_pairs'] == 1000000


@pytest.mark.parametrize('change', ['baseline', 'duration', 'stages', 'labels'])
def test_prepared_submit_rejects_wrong_experiment(tmp_path, monkeypatch, change):
    module = launcher(); root = tmp_path/'plan'
    plan = module.build_bundle(root, run_name='hulhe-sequential-p128-plus72-test')
    calls = []
    monkeypatch.setattr(module, '_submit', lambda p: calls.append(p))
    module.submit(root)
    assert calls == [root]
    if change == 'baseline': plan['baseline'] = sequential.source_spec(56)
    elif change == 'duration': plan['additional_active_hours'] = 24
    elif change == 'stages': plan['stage_count'] = 4
    else: plan['labels'] = ['P128', 'P200']
    (root/'launch.json').write_text(json.dumps(plan))
    with pytest.raises(ValueError, match='Prepare a new Sequential P128'):
        module.submit(root)
    assert calls == [root]


def test_analytical_download_excludes_model_and_training_files():
    document = (REPO/'docs/SEQUENTIAL_P128_CONTINUATION.md').read_text()
    pattern = re.search(r"--exclude='([^']+)'", document).group(1)
    for name in ('launch.json', 'continuation.json', 'sampler-verification.json', 'P200.json',
                 'reload-P200.json', 'evaluation/continuation_report.md', 'evaluation/report.json',
                 'evaluation/fo2/plan.json', 'evaluation/P200-vs-P128/report.json'):
        assert not re.search(pattern, name)
    for name in ('P200.pkl', 'source.tar.gz', 'training/state_002510/manifest.json',
                 'training/manifest.json', 'evaluation/fo2/confirmation.jsonl', 'training.log'):
        assert re.search(pattern, name)
