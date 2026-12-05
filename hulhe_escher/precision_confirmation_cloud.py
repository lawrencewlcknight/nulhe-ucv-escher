"""One independent Batch confirmation; pinned metadata only, no strength launch."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

from .experiment_runtime import run_child
from .p104_cloud import storage
from .residual_moment_cloud import prepare_inputs
from .precision_confirmation_protocol import PROTOCOL, validate_output_uri
from .train import write_json


def run_cloud(workspace, output_uri):
    output_uri = output_uri.rstrip('/')
    validate_output_uri(output_uri)
    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=False)
    output = root/'results'; output.mkdir()
    started = time.monotonic()
    # Reserve time for status/artifact publication inside the six-hour task cap.
    deadline = started+5.75*3600
    status = dict(protocol=PROTOCOL, status='STARTING', output_uri=output_uri)
    stop, lock = threading.Event(), threading.Lock()

    def stage(name):
        status.update(status=name, elapsed_seconds=time.monotonic()-started)
        write_json(output/'cloud_status.json', status)

    def sync(final=False):
        with lock:
            exclude = r'(^cloud_status\.json$|\.tmp$|\.log$)'+('' if final else r'|\.npz$')
            storage('rsync', '--recursive', '--exclude', exclude, output, output_uri)
            storage('cp', output/'cloud_status.json', output_uri+'/cloud_status.json')

    def publish():
        while not stop.wait(120):
            try:
                sync()
            except Exception as exc:
                print(f'Periodic publication failed; final upload will retry: {exc}', flush=True)

    stage('STARTING')
    publisher = threading.Thread(target=publish, daemon=True)
    publisher.start()
    try:
        stage('PREPARING')
        state, policy, provenance = prepare_inputs(root)
        write_json(output/'provenance.json', provenance)
        remaining = min(5.5*3600, deadline-time.monotonic()-120)
        if remaining < 120:
            raise TimeoutError('No confirmation budget remains after source preparation')
        stage('CONFIRMATION')
        child = run_child([sys.executable, '-m', 'hulhe_escher.precision_confirmation',
            '--state', str(state), '--policy', str(policy), '--output', str(output/'audit'),
            '--workers', '8', '--max-seconds', str(remaining-30)], output/'audit.log', timeout=remaining)
        if child['timed_out'] or child['returncode'] != 0:
            raise RuntimeError('Confirmation incomplete or timed out; partial analytical results preserved')
        receipt = json.loads((output/'audit/summary.json').read_text())
        if receipt['status'] != 'COMPLETE' or not receipt['source_preserved']:
            raise RuntimeError('Confirmation receipt or source integrity failed')
        status['eligible_for_strength_followup'] = receipt['eligible_for_strength_followup']
        stage('COMPLETE')
    except BaseException as exc:
        status['reason'] = f'{type(exc).__name__}: {exc}'
        stage('FAILED')
        raise
    finally:
        stop.set(); publisher.join(timeout=1)
        sync(final=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--output-uri', required=True)
    run_cloud(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
