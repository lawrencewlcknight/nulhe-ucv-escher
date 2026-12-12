"""Batch recovery of saved Wide P320 river teachers, without new self-play."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import traceback

from .checkpointing import sha256_file
from .experiment_runtime import run_child
from .rebel_p14_continuation import safe_relative, check_file, log_tail
from .river_learning_protocol import specification, POLICY_SHA256, MANIFEST_SHA256, SOURCE_URI, EXPERIMENT_SECONDS
from .storage_transfer import run_transfer
from .train import write_json

PROTOCOL = 'hulhe_wide_p320_river_learning_resume_v1'
SOURCE = Path(__file__).parent/'data/river_learning_resume_source.json'
FAILED_RUN = 'hulhe-river-learn-p320-20261210-083250'
FAILED_URI = 'gs://clever-overview-399515-fhp-escher-results/hulhe/'+FAILED_RUN


def read_source():
    source = json.loads(SOURCE.read_text())
    expected = {
        'dataset/dataset.json': FAILED_URI+'/experiment/dataset/dataset.json',
        'dataset/panel.json': FAILED_URI+'/experiment/dataset/panel.json',
        'specification.json': FAILED_URI+'/experiment/specification.json',
        'failed-report.json': FAILED_URI+'/experiment/report.json',
        'source/P320.pkl': SOURCE_URI+'/P320.pkl',
        'source/manifest.json': SOURCE_URI+'/continuation.json',
        **{f'dataset/root-{i:05d}.pkl': FAILED_URI+f'/experiment/dataset/root-{i:05d}.pkl' for i in range(2560)},
    }
    if (source.get('schema_version') != 1 or source.get('source_uri') != FAILED_URI
            or source.get('source_run') != FAILED_RUN or set(source['files']) != set(expected)
            or source.get('file_count') != len(expected)
            or source.get('total_bytes') != sum(r['bytes'] for r in source['files'].values())):
        raise ValueError('Invalid original river-learning artifact closure')
    for name, record in source['files'].items():
        safe_relative(name)
        if (record['uri'] != expected[name] or not re.fullmatch(r'[0-9a-f]{64}', record['sha256'])
                or record['bytes'] <= 0 or not re.fullmatch(r'[0-9]+', str(record['generation']))):
            raise ValueError('Invalid immutable source pin')
    if (source['files']['source/P320.pkl']['sha256'] != POLICY_SHA256
            or source['files']['source/manifest.json']['sha256'] != MANIFEST_SHA256):
        raise ValueError('Unexpected frozen P320 identity')
    return source


def validate_destination(uri, input_uri):
    uri, input_uri = uri.rstrip('/'), input_uri.rstrip('/')
    if (not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+/[a-zA-Z0-9_./-]+', uri)
            or any(part in ('', '.', '..') for part in uri[5:].split('/'))
            or input_uri != uri+'/inputs' or uri.split('/')[2] == FAILED_URI.split('/')[2]):
        raise ValueError('Use a separate new-project run with inputs staged beneath it')
    return uri, input_uri


def transfer(*args):
    return run_transfer(['gcloud', 'storage', *map(str, args)], timeout=1800)


def _batches(rows, size=128):
    for start in range(0, len(rows), size):
        yield rows[start:start+size]


def download_inputs(destination, uri, source):
    destination.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    for name in source['files']:
        safe_relative(name)
        groups[Path(name).parent].append(name)
    tasks = []
    for parent, names in groups.items():
        (destination/parent).mkdir(parents=True, exist_ok=True)
        tasks.extend((parent, chunk) for chunk in _batches(sorted(names)))
    def fetch(task):
        parent, names = task
        transfer('cp', *[uri+'/'+name for name in names], str(destination/parent)+'/')
        for name in names:
            check_file(destination/name, source['files'][name])
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, tasks))


def verify_inputs(inputs, source):
    """Check all bytes before any pickle is loaded; enforce the original design."""
    for name, record in source['files'].items():
        check_file(inputs/name, record)
    design = json.loads((inputs/'specification.json').read_text())
    if design != specification():
        raise ValueError('Saved experiment differs from the declared production design')
    dataset = json.loads((inputs/'dataset/dataset.json').read_text())
    if (dataset.get('status') != 'COMPLETE' or dataset.get('smoke') is not False
            or dataset.get('source_preserved') is not True or dataset.get('completed_roots') != 2560
            or dataset.get('source_sha256') != POLICY_SHA256):
        raise ValueError('Original complete production teacher panel required')
    rows = dataset['roots']
    if len(rows) != 2560 or len({r['id'] for r in rows}) != 2560:
        raise ValueError('Incomplete or duplicated original root set')
    paths = {f'dataset/root-{i:05d}.pkl' for i in range(2560)}
    if {'dataset/'+r['path'] for r in rows} != paths:
        raise ValueError('Pinned roots differ from the original dataset closure')
    for row in rows:
        if (row['sha256'] != source['files']['dataset/'+row['path']]['sha256']
                or row['diagnostics']['status'] != 'COMPLETE'):
            raise ValueError('Original target digest or completion mismatch')
    original = json.loads((inputs/'source/manifest.json').read_text())
    checkpoint = original['checkpoints']['P320']
    if (original['status'] != 'TRAINING_COMPLETE' or checkpoint['sha256'] != POLICY_SHA256
            or checkpoint['outer_iteration'] != 9128 or checkpoint['smoke']):
        raise ValueError('Unexpected frozen Wide P320 source')
    failed = json.loads((inputs/'failed-report.json').read_text())
    if (failed['status'] != 'FAILED' or failed['reason'] != 'UnsupportedRange: No compatible hand-pair mass'
            or failed['source_policy_sha256'] != POLICY_SHA256):
        raise ValueError('Unexpected source experiment failure identity')
    return dataset


def publish_results(output, uri, *, final=False):
    """Only our result directory is eligible; never republish the staged source."""
    groups = defaultdict(list)
    suffixes = {'.json'} | ({'.pkl', '.pt', '.log', '.jsonl'} if final else set())
    for directory, dirs, names in os.walk(output):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.') and not (Path(directory)/d).is_symlink())
        for name in sorted(names):
            path = Path(directory)/name
            if path.is_symlink() or path.suffix not in suffixes or path == output/'cloud_status.json':
                continue
            groups[path.parent.relative_to(output)].append(path)
    for parent, paths in groups.items():
        suffix = '' if str(parent) == '.' else '/'+parent.as_posix()
        for chunk in _batches(paths):
            transfer('cp', *chunk, uri+suffix+'/')
    # Completion is published only after every required result is uploaded.
    transfer('cp', output/'cloud_status.json', uri+'/cloud_status.json')


def checked_child(command, output, name, timeout):
    log = output/(name+'.log')
    result = run_child(command, log, timeout=timeout)
    if result['returncode'] or result['timed_out']:
        tail = log_tail(log)
        write_json(output/(name+'-failure.json'), dict(process=result, log_tail=tail))
        print(tail, file=sys.stderr, flush=True)
        raise RuntimeError(f'{name} failed; see its retained traceback and failure report')
    return result


def run(workspace, *, output_uri, input_uri):
    source = read_source()
    output_uri, input_uri = validate_destination(output_uri, input_uri)
    workspace = Path(workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    inputs, output = workspace/'inputs', workspace/'results'
    output.mkdir()
    started = time.monotonic()
    status = dict(protocol=PROTOCOL, status='PREPARING', source_run=FAILED_RUN,
                  output_uri=output_uri, stages={}, base_retrained=False,
                  new_self_play=False, teacher_resolved=False, fits_restarted=True)
    write_json(output/'source-pins.json', source)
    write_json(output/'specification.json', specification())
    def stage(name):
        status.update(status=name, elapsed_seconds=time.monotonic()-started)
        write_json(output/'cloud_status.json', status)
    stage('PREPARING')
    stop, lock = threading.Event(), threading.Lock()
    def periodic():
        while not stop.wait(300):
            try:
                with lock:
                    publish_results(output, output_uri)
            except Exception as exc:
                print(f'Periodic result publication failed: {exc}', flush=True)
    publisher = threading.Thread(target=periodic, daemon=True)
    publisher.start()
    final_status = 'FAILED'
    try:
        download_inputs(inputs, input_uri, source)
        verify_inputs(inputs, source)
        stage('PREPARING_FO2')
        assets = workspace/'fo2-assets'
        status['stages']['fo2'] = checked_child([sys.executable, '-m', 'hulhe_escher.fo2_setup',
            '--assets', str(assets)], output, 'fo2_setup', 1800)
        stage('REPAIRING_FITTING_AND_EVALUATING')
        remaining = EXPERIMENT_SECONDS-(time.monotonic()-started)
        if remaining <= 0:
            raise TimeoutError('Recovery preparation exhausted the experiment budget')
        status['stages']['experiment'] = checked_child([sys.executable, '-m',
            'hulhe_escher.river_learning_experiment', '--policy', str(inputs/'source/P320.pkl'),
            '--output', str(output/'experiment'), '--assets', str(assets),
            '--resume-dataset', str(inputs/'dataset'), '--max-seconds', str(remaining)],
            output, 'experiment', remaining+120)
        report = json.loads((output/'experiment/report.json').read_text())
        if report['status'] != 'COMPLETE' or not report['reused_teacher_dataset']:
            raise RuntimeError('Recovered experiment did not complete its original confirmation plan')
        status.update(primary=report['evaluation']['results']['fo2']['delta_bb'],
                      power_limited=report['evaluation']['plan']['power_limited'])
        verify_inputs(inputs, source)
        status['source_preserved'] = True
        final_status = 'COMPLETE'
    except BaseException as exc:
        status.update(reason=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc(),
                      failed_stage=status['status'])
        raise
    finally:
        stop.set()
        publisher.join(timeout=1)
        with lock:
            status['final_status'] = final_status
            stage('UPLOADING_RESULTS')
            publish_results(output, output_uri, final=True)
            stage(final_status)
            transfer('cp', output/'cloud_status.json', output_uri+'/cloud_status.json')
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--output-uri', required=True)
    parser.add_argument('--input-uri', required=True)
    run(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()
