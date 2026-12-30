"""Evaluate the pinned Wide P320 advanced search against FO2 from staged inputs."""
import argparse
import json
from pathlib import Path
import re
import sys
import threading
import time
import traceback

from .advanced_fo2_protocol import (SOURCE_URI, POLICY_SHA256, ORIGINAL_EVALUATION,
    MANIFEST_SHA256, specification, source_spec, replication_sources)
from .advanced_fo2_replication import load_sample, verify_opponent, write_combined
from .checkpointing import sha256_file
from .experiment_runtime import run_child
from .fo2_setup import verify_build
from .storage_transfer import run_transfer
from .train import write_json


ANALYSIS_FILES = (
    'specification.json', 'search_config.json', 'provenance.json',
    'evaluation/design.json', 'evaluation/plan.json',
    'evaluation/confirmatory.json', 'evaluation/report.json',
    'evaluation/comparison_report.md', 'evaluation/progress.json',
    'evaluation/combined.json', 'evaluation/combined_report.md',
    'fo2_setup.resources.json', 'evaluation.resources.json', 'failed_child.json',
)
FINAL_FILES = ('fo2_setup.log', 'evaluation.log',
               'evaluation/confirmatory.jsonl', 'evaluation/progress.jsonl')


def storage(*args):
    return run_transfer(['gcloud', 'storage', *map(str, args)], timeout=1800)


def validate_locations(output_uri, input_uri):
    output_uri, input_uri = output_uri.rstrip('/'), input_uri.rstrip('/')
    if (not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+/[a-zA-Z0-9_./-]+', output_uri)
            or any(part in ('', '.', '..') for part in output_uri[5:].split('/'))):
        raise ValueError('Use a canonical bucket and nonempty experiment prefix')
    if input_uri != output_uri + '/inputs':
        raise ValueError('Use only the inputs staged beneath the new run prefix')
    if output_uri.split('/')[2] == SOURCE_URI.split('/')[2]:
        raise ValueError('Use the new-project destination, not the historical source bucket')
    return output_uri, input_uri


def validate_sources(sources):
    expected = {
        'P320.pkl': (SOURCE_URI + '/P320.pkl', POLICY_SHA256),
        'continuation.json': (SOURCE_URI + '/continuation.json', MANIFEST_SHA256),
    }
    if sources.get('source_uri') != SOURCE_URI or set(sources.get('files', {})) != set(expected):
        raise ValueError('Only the pinned Wide P320 policy and continuation manifest are inputs')
    for name, (uri, digest) in expected.items():
        record = sources['files'][name]
        if record.get('uri') != uri or record.get('sha256') != digest:
            raise ValueError('Input URI and checksum must match the archived Wide P320 source')
    return sources


def verify_inputs(destination):
    """Check both byte digests before any consumer may unpickle the policy."""
    destination = Path(destination)
    sources = validate_sources(source_spec())
    for name, record in sources['files'].items():
        path = destination/name
        if path.is_symlink() or sha256_file(path) != record['sha256']:
            raise ValueError(f'Pinned source checksum mismatch: {name}')
    manifest = json.loads((destination/'continuation.json').read_text())
    checkpoint = manifest.get('checkpoints', {}).get('P320', {})
    if (manifest.get('status') != 'TRAINING_COMPLETE'
            or checkpoint.get('sha256') != POLICY_SHA256
            or checkpoint.get('outer_iteration') != specification()['iteration']
            or checkpoint.get('smoke') is not False):
        raise ValueError('Unexpected frozen Wide P320 source identity')
    return destination/'P320.pkl'


def prepare_source(destination, input_uri):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    sources = validate_sources(source_spec())
    # The runtime identity never reads the old project. The local submitter has
    # already copied these two immutable-hash inputs into this new run.
    for name in ('continuation.json', 'P320.pkl'):
        storage('cp', input_uri + '/' + name, destination/name)
        if sha256_file(destination/name) != sources['files'][name]['sha256']:
            raise ValueError(f'Pinned source checksum mismatch: {name}')
    return verify_inputs(destination)


def publish_results(output, output_uri, *, final=False):
    """Publish named analytical artifacts only; never walk or republish inputs."""
    output = Path(output)
    for name in ANALYSIS_FILES + (FINAL_FILES if final else ()):
        path = output/name
        if any(parent.is_symlink() for parent in (path, *path.parents)
               if parent == output or output in parent.parents):
            raise ValueError(f'Refusing symlink in result allowlist: {name}')
        if path.is_file():
            storage('cp', path, output_uri + '/' + name)
    storage('cp', output/'cloud_status.json', output_uri + '/cloud_status.json')


def _log_tail(path, limit=16000):
    path = Path(path)
    if not path.is_file():
        return ''
    with path.open('rb') as handle:
        handle.seek(max(0, path.stat().st_size-limit))
        return handle.read().decode('utf-8', errors='replace')


def run_cloud(workspace, output_uri, input_uri, *, replication=False):
    output_uri, input_uri = validate_locations(output_uri, input_uri)
    root = Path(workspace).resolve()
    root.mkdir(parents=True, exist_ok=False)
    output = root/'results'
    output.mkdir()
    design = specification(replication=replication)
    started = time.monotonic()
    status = dict(protocol=design['protocol'], seed=design['evaluation']['seed'],
                  status='PREPARING', output_uri=output_uri,
                  input_uri=input_uri, training=False, replay_downloaded=False,
                  pilot=False, planned_groups=design['evaluation']['groups'])
    stop, lock = threading.Event(), threading.Lock()

    def stage(name):
        status.update(status=name, elapsed_seconds=time.monotonic()-started)
        write_json(output/'cloud_status.json', status)

    def periodic():
        while not stop.wait(120):
            try:
                with lock:
                    publish_results(output, output_uri)
            except Exception as exc:
                print(f'Periodic upload failed: {exc}; final upload remains mandatory.', flush=True)

    stage('PREPARING')
    write_json(output/'specification.json', design)
    write_json(output/'search_config.json', design['search'])
    publisher = threading.Thread(target=periodic, daemon=True)
    publisher.start()
    final_status = 'FAILED'
    try:
        policy = prepare_source(root/'inputs', input_uri)
        if replication:
            stage('VERIFYING_ORIGINAL')
            for name in ORIGINAL_EVALUATION:
                storage('cp', input_uri+'/'+name, root/'inputs'/name)
            original = load_sample(root/'inputs', replication=False)
        stage('PREPARING_FO2')
        assets = root/'fo2-assets'
        setup_log = output/'fo2_setup.log'
        setup = run_child([sys.executable, '-m', 'hulhe_escher.fo2_setup',
                           '--assets', str(assets)], setup_log, timeout=1800)
        status['fo2_setup_process'] = setup
        write_json(output/'fo2_setup.resources.json', setup)
        if setup['returncode'] or setup['timed_out']:
            tail = _log_tail(setup_log)
            write_json(output/'failed_child.json', dict(stage='PREPARING_FO2',
                process=setup, log_tail=tail))
            print('FO2 setup failed. Final log tail:\n'+tail, file=sys.stderr, flush=True)
            raise RuntimeError('Fell Omen 2 setup failed or exceeded its 30-minute guard')
        build = verify_build(assets)
        if replication:
            verify_opponent(original.opponent_build, build)
        write_json(output/'provenance.json', dict(protocol=design['protocol'],
            source_uri=SOURCE_URI, staged_input_uri=input_uri,
            sources=replication_sources() if replication else source_spec(),
            policy_sha256=POLICY_SHA256, manifest_sha256=MANIFEST_SHA256,
            source_read_only=True, training=False, replay_downloaded=False,
            full_training_state_downloaded=False, fo2_build=build))
        stage('EVALUATING')
        log = output/'evaluation.log'
        budget = design['evaluation']['max_seconds']
        command = [sys.executable, '-m', 'hulhe_escher.advanced_fo2_evaluate',
            '--checkpoint', str(policy), '--assets', str(assets),
            '--output', str(output/'evaluation'), '--config', str(output/'search_config.json'),
            '--workers', str(design['workers']),
            '--source-metadata', str(output/'provenance.json'), '--max-seconds', str(budget)]
        if replication:
            command.append('--replication')
        process = run_child(command, log, timeout=budget+120)
        status['evaluation_process'] = process
        write_json(output/'evaluation.resources.json', process)
        verify_inputs(root/'inputs')
        if verify_build(assets) != build:
            raise RuntimeError('Pinned Fell Omen 2 build changed during evaluation')
        status.update(source_preserved=True, opponent_preserved=True)
        report_path = output/'evaluation/report.json'
        report = json.loads(report_path.read_text()) if report_path.is_file() else {}
        status['evaluation_status'] = report.get('status', 'MISSING_REPORT')
        status['completed_groups'] = report.get('completed_groups')
        if (status['evaluation_status'] == 'COMPLETE'
                and status['completed_groups'] != status['planned_groups']):
            status['evaluation_status'] = 'INVALID_CONFIRMATION_SIZE'
        if process['returncode'] or process['timed_out'] or status['evaluation_status'] != 'COMPLETE':
            tail = _log_tail(log)
            write_json(output/'failed_child.json', dict(stage='EVALUATING', process=process,
                evaluation_status=status['evaluation_status'],
                planned_groups=status['planned_groups'], completed_groups=status['completed_groups'],
                log_tail=tail))
            print('Evaluation incomplete or failed. Final log tail:\n'+tail, file=sys.stderr, flush=True)
            raise RuntimeError(f"Advanced FO2 evaluation did not complete: {status['evaluation_status']}")
        status['results'] = report['results']
        if replication:
            stage('COMBINING_RESULTS')
            combined = write_combined(original, output/'evaluation', output_uri)
            status['pooled'] = combined['pooled']
        final_status = 'COMPLETE'
    except BaseException as exc:
        status.update(reason=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        raise
    finally:
        stop.set()
        publisher.join(timeout=1)
        with lock:
            # COMPLETE is never visible until every final result has uploaded.
            stage('UPLOADING_RESULTS')
            publish_results(output, output_uri, final=True)
            status['final_status'] = final_status
            stage(final_status)
            storage('cp', output/'cloud_status.json', output_uri+'/cloud_status.json')
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--output-uri', required=True)
    parser.add_argument('--input-uri', required=True)
    parser.add_argument('--replication', action='store_true')
    run_cloud(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()
