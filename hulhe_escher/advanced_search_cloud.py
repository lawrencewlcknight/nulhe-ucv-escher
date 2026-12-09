"""Batch worker: download one pinned policy and evaluate, without training."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

from .advanced_search_protocol import (SOURCE_URI, POLICY_SHA256, MANIFEST_SHA256,
    PROTOCOL, specification, validate_output_uri)
from .checkpointing import sha256_file
from .experiment_runtime import run_child
from .p104_cloud import storage
from .train import write_json


def prepare_source(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    manifest, policy = destination/'continuation.json', destination/'P320.pkl'
    storage('cp', SOURCE_URI+'/continuation.json', manifest)
    if sha256_file(manifest) != MANIFEST_SHA256:
        raise ValueError('Source continuation manifest checksum mismatch')
    data = json.loads(manifest.read_text())
    checkpoint = data['checkpoints']['P320']
    if (data['status'] != 'TRAINING_COMPLETE' or checkpoint['sha256'] != POLICY_SHA256
            or checkpoint['outer_iteration'] != 9128 or checkpoint['smoke']):
        raise ValueError('Unexpected Wide P320 source identity')
    storage('cp', SOURCE_URI+'/P320.pkl', policy)
    # Verify before unpickling a model artifact.
    if sha256_file(policy) != POLICY_SHA256:
        raise ValueError('Wide P320 policy checksum mismatch')
    return policy


def run_cloud(workspace, output_uri):
    output_uri = output_uri.rstrip('/')
    validate_output_uri(output_uri)
    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=False)
    output = root/'results'; output.mkdir()
    started = time.monotonic()
    status = dict(protocol=PROTOCOL, status='STARTING', output_uri=output_uri)
    stop, lock = threading.Event(), threading.Lock()

    def stage(name):
        status.update(status=name, elapsed_seconds=time.monotonic()-started)
        write_json(output/'cloud_status.json', status)

    def sync(final=False):
        with lock:
            exclude = r'(^cloud_status\.json$|\.tmp$)' + ('' if final else r'|\.log$|\.jsonl$')
            storage('rsync', '--recursive', '--exclude', exclude, output, output_uri)
            storage('cp', output/'cloud_status.json', output_uri+'/cloud_status.json')

    def publish():
        while not stop.wait(120):
            try:
                sync()
            except Exception as exc:
                print(f'Periodic upload failed: {exc}; final upload remains mandatory.', flush=True)

    stage('STARTING')
    publisher = threading.Thread(target=publish, daemon=True); publisher.start()
    try:
        policy = prepare_source(root/'source')
        design = specification()
        write_json(output/'specification.json', design)
        write_json(output/'search_config.json', design['search'])
        write_json(output/'provenance.json', dict(source_uri=SOURCE_URI,
            policy_sha256=POLICY_SHA256, manifest_sha256=MANIFEST_SHA256,
            source_read_only=True, replay_downloaded=False, full_training_state_downloaded=False,
            upstream=json.loads((Path(__file__).parent/'data/advanced_search_origin.json').read_text())))
        stage('EVALUATING')
        options = design['evaluation']
        command = [sys.executable, '-m', 'hulhe_escher.advanced_search_evaluate',
            '--checkpoint', str(policy), '--output', str(output/'evaluation'),
            '--config', str(output/'search_config.json'), '--workers', str(design['workers']),
            '--source-metadata', str(output/'provenance.json')]
        for name in ('seed', 'pilot_groups', 'minimum', 'maximum', 'max_seconds', 'effect_bb100'):
            command += ['--'+name.replace('_', '-'), str(options[name])]
        result = run_child(command, output/'evaluation.log', timeout=options['max_seconds']+120)
        if sha256_file(policy) != POLICY_SHA256:
            raise RuntimeError('Frozen source policy changed during evaluation')
        status['source_preserved'] = True
        if result['returncode'] != 0 or result['timed_out']:
            raise RuntimeError('Evaluation incomplete or failed; partial analytical reports preserved')
        report = json.loads((output/'evaluation/report.json').read_text())
        if report['status'] != 'COMPLETE':
            raise RuntimeError('Evaluation did not complete the frozen confirmation plan')
        status.update(result=report['result'], power_limited=report['power_limited'])
        stage('COMPLETE')
    except BaseException as exc:
        status['reason'] = f'{type(exc).__name__}: {exc}'
        stage('FAILED')
        raise
    finally:
        stop.set(); publisher.join(timeout=1)
        sync(final=True)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--output-uri', required=True)
    run_cloud(**vars(parser.parse_args(argv)))


if __name__ == '__main__': main()
