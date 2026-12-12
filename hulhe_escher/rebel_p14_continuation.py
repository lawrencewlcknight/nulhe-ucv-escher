"""Resume the verified joint Wide ReBeL P14 state to its original P32 target."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import threading
import time
import traceback

from .checkpointing import sha256_file
from .experiment_runtime import run_child
from .rebel32_config import specification
from .train import source_fingerprint, write_json
from .storage_transfer import run_transfer

SOURCE = Path(__file__).parent/'data/rebel_p14_continuation_source.json'
CHECKPOINTS = ('P20', 'P26', 'P32')
HISTORICAL = ('P4', 'P8', 'P14')
WORKERS = THREADS = 8
TRAINING_SECONDS = 24*3600
EVALUATION_SECONDS = 20*3600
TASK_SECONDS = 48*3600


def transfer(*args):
    return run_transfer(['gcloud', 'storage', *map(str, args)], timeout=1800)


def safe_relative(name):
    if not isinstance(name, str):
        raise ValueError('Unsafe relative source path')
    path = PurePosixPath(name)
    if (not name or path.is_absolute()
            or path.as_posix() != name or any(p in ('.', '..') for p in path.parts)
            or not re.fullmatch(r'[a-zA-Z0-9_./-]+', name)):
        raise ValueError('Unsafe relative source path')
    return path


def read_source():
    source = json.loads(SOURCE.read_text())
    for name, record in source['files'].items():
        safe_relative(name)
        if (not re.fullmatch(r'[0-9a-f]{64}', record['sha256'])
                or int(record['bytes']) <= 0
                or record['uri'] != source['source_uri'].rstrip('/')+'/'+name):
            raise ValueError('Invalid pinned source record')
    if source['label'] != 'P14' or 'training/latest.json' in source['files']:
        raise ValueError('Only the explicit verified P14 state can be imported')
    return source


def validate_destination(upload_uri, source_uri, source):
    upload_uri, source_uri = upload_uri.rstrip('/'), source_uri.rstrip('/')
    for uri in (upload_uri, source_uri):
        if (not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+/[a-zA-Z0-9_./-]+', uri)
                or any(p in ('', '.', '..') for p in uri[5:].split('/'))):
            raise ValueError('Expected a bucket and safe nonempty run prefix')
    if source_uri != upload_uri+'/inputs':
        raise ValueError('Use only the pinned inputs staged inside this new run')
    if upload_uri.split('/')[2] == source['source_uri'].split('/')[2]:
        raise ValueError('Destination must use the new project, not the historical bucket')
    return upload_uri, source_uri


def check_file(path, record):
    if (path.is_symlink() or not path.is_file() or path.stat().st_size != record['bytes']
            or sha256_file(path) != record['sha256']):
        raise ValueError(f'Pinned source checksum or size mismatch: {path.name}')


def state_records(manifest):
    if manifest.get('complete') is not True:
        raise ValueError('Full recovery manifest is incomplete')
    records = {manifest['metadata_path']: dict(sha256=manifest['metadata_sha256'],
                                             bytes=manifest['metadata_size_bytes'])}
    for row in manifest['array_shards']:
        if row['path'] in records:
            raise ValueError('Duplicate recovery shard')
        records[row['path']] = dict(sha256=row['sha256'], bytes=row['size_bytes'])
    for name in records:
        safe_relative(name)
    return records


def verify_source(inputs, source):
    """Inspect only JSON until all full-state and policy bytes are hash checked."""
    for name, record in source['files'].items():
        check_file(inputs/name, record)
    record = json.loads((inputs/'training/P14.json').read_text())
    proof = json.loads((inputs/'training/verify-P14.json').read_text())
    contract = json.loads((inputs/'training/manifest.json').read_text())
    prefix = 'training/recovery/P14/'
    manifest = json.loads((inputs/prefix/'manifest.json').read_text())
    records = state_records(manifest)
    expected = {prefix+name for name in records} | {prefix+'manifest.json'}
    actual = {name for name in source['files'] if name.startswith('training/recovery/')}
    if actual != expected:
        raise ValueError('Pinned files do not cover exactly the P14 recovery closure')
    for name, entry in records.items():
        if any(source['files'][prefix+name][key] != entry[key] for key in ('sha256', 'bytes')):
            raise ValueError('Recovery shard pin differs from the complete manifest')
    if (record['label'] != 'P14' or record['smoke'] or record['iteration'] != 184
            or record['active_seconds'] != source['source_record']['active_seconds']
            or record['recovery_manifest_sha256'] != source['files'][prefix+'manifest.json']['sha256']
            or contract['source_fingerprint'] != source['source_fingerprint']
            or contract['design'] != specification()
            or contract['workers'] != WORKERS or contract['threads'] != THREADS
            or proof['label'] != 'P14' or proof['active_seconds'] != record['active_seconds']
            or any(proof.get(k) is not True for k in ('verified', 'full_joint_state',
                'all_shard_hashes_verified', 'all_export_weights_exact', 'policy_predictions_exact'))):
        raise ValueError('Verified production P14 provenance mismatch')
    for label in HISTORICAL:
        marker = json.loads((inputs/f'training/{label}.json').read_text())
        if marker['label'] != label or marker['smoke']:
            raise ValueError('Historical export label or smoke provenance mismatch')
        for suffix, key in (('ucv.pkl', 'ucv_sha256'), ('rebel.pt', 'rebel_sha256')):
            if marker[key] != source['files'][f'training/{label}.{suffix}']['sha256']:
                raise ValueError('Historical playable hash differs from its marker')
    return record


def download_inputs(inputs, source_uri, source):
    inputs.mkdir(parents=True, exist_ok=False)
    def fetch(item):
        name, record = item
        target = inputs/name
        target.parent.mkdir(parents=True, exist_ok=True)
        transfer('cp', source_uri+'/'+name, target)
        check_file(target, record)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, source['files'].items()))


def install_training_copy(root, inputs, source):
    training = root/'training'
    training.mkdir(exist_ok=False)
    for name in source['files']:
        if name.startswith('training/'):
            destination = root/name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(inputs/name, destination)
    record = json.loads((training/'P14.json').read_text())
    # The historical latest pointer identifies failed P20 and must never be used.
    write_json(training/'latest.json', dict(state='recovery/P14', label='P14',
        active_seconds=record['active_seconds'],
        recovery_manifest_sha256=record['recovery_manifest_sha256']))
    return training


def analysis_files(root, *, final=False):
    """Exclude recovery/source before descending; logs retained only for diagnosis."""
    suffixes = {'.json', '.md'} | ({'.log', '.jsonl'} if final else set())
    for directory, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in ('inputs', 'recovery', 'fo2-assets')
                         and not d.startswith('.') and not (Path(directory)/d).is_symlink())
        for name in sorted(names):
            path = Path(directory)/name
            relative = path.relative_to(root)
            if (path.is_symlink() or path.suffix not in suffixes or name == 'experiment.json'
                    or (relative.parts[0] == 'training' and
                        (name in ('manifest.json', 'latest.json') or re.fullmatch(r'P\d+\.json', name)))):
                continue
            yield path


def publish_analysis(root, uri, *, final=False):
    groups = defaultdict(list)
    for path in analysis_files(root, final=final):
        groups[path.parent.relative_to(root)].append(path)
    for parent, files in groups.items():
        suffix = '' if str(parent) == '.' else '/'+parent.as_posix()
        transfer('cp', *files, uri+suffix+'/')
    transfer('cp', root/'experiment.json', uri+'/experiment.json')


def publish_checkpoint(root, uri, label):
    training = root/'training'
    state = training/'recovery'/label
    manifest = json.loads((state/'manifest.json').read_text())
    record = json.loads((training/f'{label}.json').read_text())
    proof = json.loads((training/f'verify-{label}.json').read_text())
    if (proof.get('verified') is not True or proof.get('label') != label
            or record['recovery_manifest_sha256'] != sha256_file(state/'manifest.json')):
        raise ValueError('Cannot publish unverified recovery')
    destination = uri+'/training'
    groups = defaultdict(list)
    for name in state_records(manifest):
        path = state/name
        groups[path.parent.relative_to(state)].append(path)
    for parent, files in groups.items():
        suffix = '' if str(parent) == '.' else '/'+parent.as_posix()
        transfer('cp', *files, destination+'/recovery/'+label+suffix+'/')
    transfer('cp', state/'manifest.json', destination+'/recovery/'+label+'/manifest.json')
    for name in (f'{label}.ucv.pkl', f'{label}.rebel.pt', f'verify-{label}.json', 'manifest.json'):
        transfer('cp', training/name, destination+'/'+name)
    transfer('cp', training/f'{label}.json', destination+f'/{label}.json')
    transfer('cp', training/'latest.json', destination+'/latest.json')


def prune_local_recovery(root, keep):
    recovery = root/'training/recovery'
    for label in ('P14', *CHECKPOINTS):
        path = recovery/label
        if label != keep and path.exists():
            if path.is_symlink() or path.resolve().parent != recovery.resolve():
                raise ValueError('Unexpected local recovery path')
            shutil.rmtree(path)


def log_tail(path):
    if not path.is_file():
        return ''
    with path.open('rb') as handle:
        handle.seek(max(0, path.stat().st_size-24000))
        return handle.read().decode('utf-8', errors='replace')


def checked_child(command, root, name, *, timeout):
    log = root/(name+'.log')
    outcome = run_child(command, log, timeout=max(.001, timeout))
    if outcome['returncode'] or outcome['timed_out']:
        tail = log_tail(log)
        write_json(root/(name+'-failure.json'), dict(stage=name, process=outcome, log_tail=tail))
        print(f'{name} failed. Child log tail:\n{tail}', file=sys.stderr, flush=True)
        raise RuntimeError(f'{name} failed; see its saved failure report and log')
    return outcome


def run(root, *, upload_uri, source_uri):
    source = read_source()
    upload_uri, source_uri = validate_destination(upload_uri, source_uri, source)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    inputs = root/'inputs'
    report = dict(status='PREPARING', smoke=False, training_complete=False, checkpoints={},
        resumed_from='P14', source_experiment=source['source_uri'], destination_active_hours=32,
        new_checkpoint_labels=list(CHECKPOINTS), source_fingerprint=source_fingerprint(), stages={},
        original_failure='P20 recovery verification failed; original child traceback unavailable')
    write_json(root/'experiment.json', report)
    write_json(root/'source.json', source)
    write_json(root/'protocol.json', dict(original=specification(), resume_from='P14',
        target_hours=32, checkpoint_hours=[20, 26, 32], workers=WORKERS, threads=THREADS,
        training_wall_seconds=TRAINING_SECONDS, evaluation_wall_seconds=EVALUATION_SECONDS,
        task_wall_seconds=TASK_SECONDS, original_evaluation_preserved=True, algorithm_unchanged=True))
    stop, lock = threading.Event(), threading.Lock()
    def publish():
        while not stop.wait(600):
            try:
                with lock:
                    publish_analysis(root, upload_uri)
            except Exception as exc:
                print(f'Periodic analytical upload failed: {exc}', flush=True)
    publisher = threading.Thread(target=publish, daemon=True)
    publisher.start()
    try:
        transfer('cp', '--if-generation-match=0', '/workspace/source.tar.gz', upload_uri+'/training_source.tar.gz')
        download_inputs(inputs, source_uri, source)
        record = verify_source(inputs, source)
        state_bytes = sum(v['bytes'] for n, v in source['files'].items() if '/recovery/' in n)
        free = shutil.disk_usage(root).free
        required = 3*state_bytes+8*1024**3
        write_json(root/'disk-gate.json', dict(passed=free >= required, free_bytes=free,
            required_bytes=required, note='Working copy plus two save generations and 8 GiB reserve'))
        if free < required:
            raise RuntimeError('Insufficient free disk for safe full-state continuation')
        training = install_training_copy(root, inputs, source)
        base = [sys.executable, '-m', 'hulhe_escher.rebel32_training', '--root', str(training),
                '--workers', str(WORKERS), '--threads', str(THREADS)]
        migration = ['--resume-source-archive', str(inputs/'training_source.tar.gz')]
        report['status'] = 'VERIFYING_P14'
        write_json(root/'experiment.json', report)
        outcome = checked_child([*base, '--label', 'P14', '--verify', *migration],
                                root, 'verify-source-P14', timeout=3600)
        report['stages']['verify-source-P14'] = outcome
        import psutil
        total = psutil.virtual_memory().total
        headroom = total-outcome['peak_host_unavailable_bytes']
        reserve = max(8*1024**3, .12*total)
        gate = dict(passed=bool(outcome['monitoring_available'] and headroom >= reserve),
            observed_headroom_bytes=headroom, required_headroom_bytes=reserve,
            note='Real full P14 restoration measurement; original algorithm and replay capacities unchanged')
        write_json(root/'resume-memory-gate.json', gate)
        if not gate['passed']:
            raise RuntimeError('Full P14 restore leaves insufficient measured memory headroom')
        for label in HISTORICAL:
            report['checkpoints'][label] = json.loads((training/f'{label}.json').read_text())
        report.update(status='TRAINING', source_verified=True, source_active_seconds=record['active_seconds'])
        write_json(root/'experiment.json', report)
        deadline = time.monotonic()+TRAINING_SECONDS
        for index, label in enumerate(CHECKPOINTS):
            if time.monotonic() >= deadline:
                raise TimeoutError('Continuation training wall guard reached')
            command = [*base, '--label', label, *(migration if index == 0 else [])]
            report['stages']['train-'+label] = checked_child(command, root, 'train-'+label,
                                                           timeout=deadline-time.monotonic())
            if time.monotonic() >= deadline:
                raise TimeoutError('No training allowance remains for recovery verification')
            report['stages']['verify-'+label] = checked_child([*base, '--label', label, '--verify'],
                root, 'verify-'+label, timeout=min(1800, deadline-time.monotonic()))
            publish_checkpoint(root, upload_uri, label)
            report['checkpoints'][label] = json.loads((training/f'{label}.json').read_text())
            report['latest_verified_checkpoint'] = label
            prune_local_recovery(root, label)
            write_json(root/'experiment.json', report)
        report.update(status='TRAINING_COMPLETE', training_complete=True, recovery_verified=True)
        write_json(root/'experiment.json', report)
        write_json(root/'resume.json', dict(source_archive='training_source.tar.gz',
            full_state='training/recovery/P32', pointer='training/latest.json',
            command_module='hulhe_escher.rebel32_training', original_source=source['source_uri'],
            warning='Resume the complete joint state, never only a playable policy.'))
        checked_child([sys.executable, '-m', 'hulhe_escher.fo2_setup', '--assets', str(root/'fo2-assets')],
                      root, 'fo2-setup', timeout=1800)
        report['status'] = 'EVALUATING'
        write_json(root/'experiment.json', report)
        evaluated = checked_child([sys.executable, '-m', 'hulhe_escher.rebel32_evaluate',
            '--root', str(root), '--workers', str(WORKERS), '--seconds', str(EVALUATION_SECONDS-60)],
            root, 'evaluation', timeout=EVALUATION_SECONDS)
        report['stages']['evaluation'] = evaluated
        evaluation = json.loads((root/'evaluation/report.json').read_text())
        if evaluation['status'] != 'COMPLETE':
            raise RuntimeError('Training complete; original evaluation did not finish its planned sample')
        verify_source(inputs, source)
        report.update(status='COMPLETE', source_preserved=True)
    except BaseException as exc:
        report.update(status='TRAINING_COMPLETE_EVALUATION_INCOMPLETE' if report['training_complete'] else 'FAILED',
            error_type=type(exc).__name__, reason=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        stop.set()
        publisher.join(timeout=1)
        with lock:
            write_json(root/'experiment.json', dict(report, status='UPLOADING'))
            publish_analysis(root, upload_uri, final=True)
            write_json(root/'experiment.json', report)
            transfer('cp', root/'experiment.json', upload_uri+'/experiment.json')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--upload-uri', required=True)
    parser.add_argument('--source-uri', required=True)
    args = parser.parse_args(argv)
    run(args.output, upload_uri=args.upload_uri, source_uri=args.source_uri)


if __name__ == '__main__':
    main()
