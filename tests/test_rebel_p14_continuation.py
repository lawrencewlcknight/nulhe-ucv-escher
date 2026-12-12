"""Pinned full-state import, ordered checkpoint publication and failure retention."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hulhe_escher import rebel_p14_continuation as continuation
from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.train import write_json


@pytest.fixture
def pinned(tmp_path):
    root = tmp_path/'source'
    training = root/'training'
    state = training/'recovery/P14'
    (state/'arrays').mkdir(parents=True)
    (state/'metadata.pt').write_bytes(b'fake metadata; never deserialize')
    (state/'arrays/array_0000.npy').write_bytes(b'fake replay; never deserialize')
    manifest = dict(complete=True, metadata_path='metadata.pt',
        metadata_sha256=sha256_file(state/'metadata.pt'), metadata_size_bytes=(state/'metadata.pt').stat().st_size,
        array_shards=[dict(path='arrays/array_0000.npy', sha256=sha256_file(state/'arrays/array_0000.npy'),
            size_bytes=(state/'arrays/array_0000.npy').stat().st_size)])
    write_json(state/'manifest.json', manifest)
    source = dict(schema_version=1, label='P14', source_uri='gs://old-results/original-run',
        source_fingerprint='a'*64, source_record=dict(active_seconds=50604.952344151985))
    contract = dict(source_fingerprint=source['source_fingerprint'], design=continuation.specification(),
                    workers=8, threads=8)
    write_json(training/'manifest.json', contract)
    for label in continuation.HISTORICAL:
        (training/f'{label}.ucv.pkl').write_bytes(b'fake ucv '+label.encode())
        (training/f'{label}.rebel.pt').write_bytes(b'fake public '+label.encode())
        record = dict(label=label, smoke=False, iteration=184,
            active_seconds=source['source_record']['active_seconds'],
            ucv_sha256=sha256_file(training/f'{label}.ucv.pkl'),
            rebel_sha256=sha256_file(training/f'{label}.rebel.pt'),
            recovery_manifest_sha256=sha256_file(state/'manifest.json'))
        write_json(training/f'{label}.json', record)
        write_json(training/f'verify-{label}.json', dict(verified=True, label=label,
            active_seconds=record['active_seconds'], full_joint_state=True, all_shard_hashes_verified=True,
            all_export_weights_exact=True, policy_predictions_exact=True))
    (root/'training_source.tar.gz').write_bytes(b'fake source; never extract')
    source['files'] = {path.relative_to(root).as_posix(): dict(
        bytes=path.stat().st_size, sha256=sha256_file(path), generation='1',
        uri=source['source_uri']+'/'+path.relative_to(root).as_posix())
        for path in root.rglob('*') if path.is_file()}
    return root, source


def repin(root, source, name):
    source['files'][name].update(sha256=sha256_file(root/name), bytes=(root/name).stat().st_size)


def test_production_source_and_unchanged_schedule():
    source = continuation.read_source()
    assert source['file_count'] == len(source['files']) == 51
    assert sum(row['bytes'] for row in source['files'].values()) == source['total_bytes']
    assert source['source_record']['iteration'] == 184
    assert source['source_record']['active_seconds'] == 50604.952344151985
    assert source['contract']['design'] == continuation.specification()
    assert 'training/latest.json' not in source['files']
    assert not any('P20' in name for name in source['files'])
    assert continuation.CHECKPOINTS == ('P20', 'P26', 'P32')
    assert continuation.TRAINING_SECONDS+continuation.EVALUATION_SECONDS < continuation.TASK_SECONDS == 48*3600


def test_full_pinned_closure_verified_before_loading(pinned):
    inputs, source = pinned
    assert continuation.verify_source(inputs, source)['label'] == 'P14'
    (inputs/'training/recovery/P14/metadata.pt').write_bytes(b'corruption')
    with pytest.raises(ValueError, match='checksum or size'):
        continuation.verify_source(inputs, source)


@pytest.mark.parametrize('mode', ['missing', 'extra', 'wrong_pin', 'unverified'])
def test_source_manifest_closure_and_verification_proof_reject_tampering(pinned, mode):
    inputs, source = pinned
    name = 'training/recovery/P14/arrays/array_0000.npy'
    if mode == 'missing':
        del source['files'][name]
    elif mode == 'extra':
        extra = 'training/recovery/P20/fake.npy'
        (inputs/extra).parent.mkdir(parents=True)
        (inputs/extra).write_bytes(b'fake')
        source['files'][extra] = dict(bytes=4, sha256=sha256_file(inputs/extra))
    elif mode == 'wrong_pin':
        path = inputs/'training/recovery/P14/manifest.json'
        manifest = json.loads(path.read_text())
        manifest['array_shards'][0]['sha256'] = 'b'*64
        write_json(path, manifest)
        repin(inputs, source, path.relative_to(inputs).as_posix())
    else:
        path = inputs/'training/verify-P14.json'
        proof = json.loads(path.read_text())
        proof['verified'] = False
        write_json(path, proof)
        repin(inputs, source, path.relative_to(inputs).as_posix())
    with pytest.raises(ValueError):
        continuation.verify_source(inputs, source)


def test_install_rebuilds_p14_pointer_and_preserves_all_source_bytes(pinned, tmp_path):
    inputs, source = pinned
    # A stray source latest pointer must not be copied, even if it names P20.
    write_json(inputs/'training/latest.json', dict(label='P20', state='recovery/P20'))
    before = {name: sha256_file(inputs/name) for name in source['files']}
    work = tmp_path/'work'
    work.mkdir()
    training = continuation.install_training_copy(work, inputs, source)
    pointer = json.loads((training/'latest.json').read_text())
    assert pointer['label'] == 'P14' and pointer['state'] == 'recovery/P14'
    assert pointer['recovery_manifest_sha256'] == source['files']['training/recovery/P14/manifest.json']['sha256']
    assert json.loads((inputs/'training/latest.json').read_text())['label'] == 'P20'
    assert before == {name: sha256_file(inputs/name) for name in source['files']}
    assert sha256_file(training/'recovery/P14/metadata.pt') == before['training/recovery/P14/metadata.pt']


@pytest.mark.parametrize('path', ['../outside', '/absolute', 'training//bad', 'training/../bad', 123])
def test_unsafe_source_paths_rejected(path):
    with pytest.raises(ValueError, match='Unsafe'):
        continuation.safe_relative(path)


def test_download_uses_only_new_staging_prefix_and_checks_hashes(pinned, tmp_path, monkeypatch):
    original, source = pinned
    calls = []
    def transfer(operation, remote, target):
        calls.append((operation, remote))
        relative = remote.removeprefix('gs://new-results/run/inputs/')
        target.write_bytes((original/relative).read_bytes())
    monkeypatch.setattr(continuation, 'transfer', transfer)
    target = tmp_path/'download'
    continuation.download_inputs(target, 'gs://new-results/run/inputs', source)
    assert len(calls) == len(source['files'])
    assert all(op == 'cp' and uri.startswith('gs://new-results/run/inputs/') for op, uri in calls)
    assert continuation.verify_source(target, source)['label'] == 'P14'


def test_checkpoint_manifest_and_pointer_publish_after_payloads(pinned, monkeypatch):
    root, _ = pinned
    calls = []
    monkeypatch.setattr(continuation, 'transfer', lambda *args: calls.append(args))
    continuation.publish_checkpoint(root, 'gs://new-results/run', 'P14')
    destinations = [str(c[-1]) for c in calls]
    manifest_index = destinations.index('gs://new-results/run/training/recovery/P14/manifest.json')
    assert any(destination.endswith('/arrays/') for destination in destinations[:manifest_index])
    assert any(destination.endswith('/recovery/P14/') for destination in destinations[:manifest_index])
    assert destinations[-2:] == ['gs://new-results/run/training/P14.json',
                                  'gs://new-results/run/training/latest.json']


@pytest.mark.parametrize('failure', [0, 2, 4])
def test_failed_checkpoint_publication_never_advances_pointer(pinned, monkeypatch, failure):
    root, _ = pinned
    calls = []
    def transfer(*args):
        calls.append(args)
        if len(calls)-1 == failure:
            raise RuntimeError('transfer failure')
    monkeypatch.setattr(continuation, 'transfer', transfer)
    with pytest.raises(RuntimeError, match='transfer failure'):
        continuation.publish_checkpoint(root, 'gs://new-results/run', 'P14')
    assert not any(str(c[-1]).endswith('/latest.json') for c in calls)


def test_analytical_upload_retains_diagnostics_but_no_unverified_state(tmp_path, monkeypatch):
    for name in ('experiment.json', 'protocol.json', 'training/P20.json', 'training/manifest.json',
                 'training/latest.json', 'training/verify-P20.json', 'training/recovery/P20/manifest.json',
                 'inputs/training/P14.json', 'evaluation/report.json', 'evaluation/confirmation.jsonl',
                 'verify-P20.log', 'verify-P20-failure.json', 'training/P20.rebel.pt'):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}')
    files = {path.relative_to(tmp_path).as_posix() for path in continuation.analysis_files(tmp_path, final=True)}
    assert files == {'protocol.json', 'training/verify-P20.json', 'evaluation/report.json',
                     'evaluation/confirmation.jsonl', 'verify-P20.log', 'verify-P20-failure.json'}
    assert 'verify-P20.log' not in {p.name for p in continuation.analysis_files(tmp_path)}
    calls = []
    monkeypatch.setattr(continuation, 'transfer', lambda *args: calls.append(args))
    continuation.publish_analysis(tmp_path, 'gs://new-results/run', final=True)
    assert str(calls[-1][-1]).endswith('/experiment.json')


def test_failed_child_error_survives_wrapper_and_reaches_logging(tmp_path, monkeypatch, capsys):
    def child(command, log, timeout):
        log.write_text('Traceback\nAssertionError: exact restored parameter mismatch\n')
        return dict(returncode=1, timed_out=False)
    monkeypatch.setattr(continuation, 'run_child', child)
    with pytest.raises(RuntimeError, match='saved failure report'):
        continuation.checked_child(['fake'], tmp_path, 'verify-P20', timeout=10)
    failure = json.loads((tmp_path/'verify-P20-failure.json').read_text())
    assert 'exact restored parameter mismatch' in failure['log_tail']
    assert 'exact restored parameter mismatch' in capsys.readouterr().err


def test_pruning_keeps_current_and_does_not_touch_source(tmp_path):
    for base in ('training/recovery', 'inputs/training/recovery'):
        for label in ('P14', 'P20'):
            (tmp_path/base/label).mkdir(parents=True)
            (tmp_path/base/label/'payload').write_bytes(b'keep source')
    continuation.prune_local_recovery(tmp_path, 'P20')
    assert not (tmp_path/'training/recovery/P14').exists()
    assert (tmp_path/'training/recovery/P20/payload').exists()
    assert (tmp_path/'inputs/training/recovery/P14/payload').read_bytes() == b'keep source'


def test_complete_orchestration_order_and_failure_retention(pinned, tmp_path, monkeypatch):
    inputs, source = pinned
    monkeypatch.setattr(continuation, 'read_source', lambda: source)
    monkeypatch.setattr(continuation, 'download_inputs', lambda dest, uri, pins: __import__('shutil').copytree(inputs, dest))
    monkeypatch.setattr(continuation.shutil, 'disk_usage', lambda _: SimpleNamespace(free=10**12))
    monkeypatch.setattr(continuation, 'publish_checkpoint', lambda *a: pytest.fail('Failed source verification advanced training'))
    calls = []
    def child(command, root, name, timeout):
        calls.append((command, name))
        raise RuntimeError('deliberate source-restore failure')
    monkeypatch.setattr(continuation, 'checked_child', child)
    uploads = []
    monkeypatch.setattr(continuation, 'transfer', lambda *args: uploads.append(args))
    monkeypatch.setattr(continuation, 'publish_analysis', lambda *args, **kwargs: None)
    work = tmp_path/'work'
    with pytest.raises(RuntimeError, match='source-restore failure'):
        continuation.run(work, upload_uri='gs://new-results/run', source_uri='gs://new-results/run/inputs')
    assert len(calls) == 1 and calls[0][1] == 'verify-source-P14'
    assert '--verify' in calls[0][0] and '--resume-source-archive' in calls[0][0]
    result = json.loads((work/'experiment.json').read_text())
    assert result['status'] == 'FAILED' and not result['training_complete']
    assert 'source-restore failure' in result['traceback']
    assert str(uploads[-1][-1]).endswith('/experiment.json')


def test_success_resumes_only_remaining_stages_and_keeps_original_evaluation(pinned, tmp_path, monkeypatch):
    import psutil
    import shutil
    inputs, source = pinned
    monkeypatch.setattr(continuation, 'read_source', lambda: source)
    monkeypatch.setattr(continuation, 'download_inputs', lambda dest, uri, pins: shutil.copytree(inputs, dest))
    monkeypatch.setattr(continuation.shutil, 'disk_usage', lambda _: SimpleNamespace(free=10**12))
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(total=64*1024**3))
    order = []
    def child(command, root, name, timeout):
        order.append(name)
        assert timeout > 0
        if name.startswith('train-'):
            label = name.removeprefix('train-')
            assert ('--resume-source-archive' in command) == (label == 'P20')
            training = root/'training'
            shutil.copytree(inputs/'training/recovery/P14', training/'recovery'/label)
            record = json.loads((inputs/'training/P14.json').read_text())
            record.update(label=label, active_seconds=int(label[1:])*3600.)
            write_json(training/f'{label}.json', record)
            write_json(training/f'verify-{label}.json', dict(verified=True, label=label))
            write_json(training/'latest.json', dict(label=label, state='recovery/'+label))
        elif name == 'evaluation':
            assert command[command.index('-m')+1] == 'hulhe_escher.rebel32_evaluate'
            assert '--smoke' not in command
            (root/'evaluation').mkdir()
            write_json(root/'evaluation/report.json', dict(status='COMPLETE'))
        return dict(returncode=0, timed_out=False, monitoring_available=True,
                    peak_host_unavailable_bytes=20*1024**3)
    monkeypatch.setattr(continuation, 'checked_child', child)
    monkeypatch.setattr(continuation, 'transfer', lambda *args: None)
    published = []
    def publish(root, uri, label):
        order.append('publish-'+label)
        assert (root/'training/recovery'/label/'manifest.json').is_file()
        published.append(label)
    monkeypatch.setattr(continuation, 'publish_checkpoint', publish)
    monkeypatch.setattr(continuation, 'publish_analysis', lambda *args, **kwargs: None)
    work = tmp_path/'work'
    result = continuation.run(work, upload_uri='gs://new-results/run', source_uri='gs://new-results/run/inputs')
    assert result['status'] == 'COMPLETE' and result['training_complete'] and result['source_preserved']
    assert published == ['P20', 'P26', 'P32']
    assert order == ['verify-source-P14', 'train-P20', 'verify-P20', 'publish-P20',
        'train-P26', 'verify-P26', 'publish-P26', 'train-P32', 'verify-P32', 'publish-P32',
        'fo2-setup', 'evaluation']
    assert set(result['checkpoints']) == {'P4', 'P8', 'P14', 'P20', 'P26', 'P32'}
    assert sorted(p.name for p in (work/'training/recovery').iterdir()) == ['P32']
    assert (work/'inputs/training/recovery/P14/metadata.pt').exists()
