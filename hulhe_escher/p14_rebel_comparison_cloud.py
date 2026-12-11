"""Evaluation-only Batch worker for the two verified P14 playable policies."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import threading
import traceback

from .checkpointing import sha256_file
from .experiment_runtime import run_child
from .p14_rebel_comparison import SOURCES, WORKERS, EVALUATION_SECONDS, verify_inputs
from .storage_transfer import run_transfer
from .train import write_json


def storage(*args):
    return run_transfer(['gcloud', 'storage', *map(str, args)], timeout=180)


def validate_locations(output_uri, source_base_uri):
    output_uri, source_base_uri = output_uri.rstrip('/'), source_base_uri.rstrip('/')
    for uri in (output_uri, source_base_uri):
        if (not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+/[a-zA-Z0-9_./-]+', uri)
                or any(part in ('', '.', '..') for part in uri[5:].split('/'))):
            raise ValueError('Expected a bucket and a nonempty, safe experiment prefix')
    if source_base_uri != output_uri + '/inputs':
        raise ValueError('Use the immutable inputs staged inside this new run prefix')
    sources = json.loads(SOURCES.read_text())
    if output_uri.split('/')[2] in {r['uri'].split('/')[2] for r in sources['files'].values()}:
        raise ValueError('New-project output must not use the historical source bucket')
    return output_uri, source_base_uri


def publish_results(output, output_uri, *, final=False):
    """Explicit file allowlist; models and inputs can never enter analysis uploads.

    Logs and pair journals are retained in cloud storage at completion for failure
    diagnosis and reproducibility. The documented analysis download omits them.
    """
    extensions = {'.json', '.md'} | ({'.log', '.jsonl'} if final else set())
    groups = defaultdict(list)
    for path in sorted(output.rglob('*')):
        if (path.is_file() and not path.is_symlink() and path.suffix in extensions
                and path.name != 'cloud_status.json'):
            groups[path.parent.relative_to(output)].append(path)
    for parent, files in groups.items():
        suffix = '' if str(parent) == '.' else '/' + parent.as_posix()
        storage('cp', *files, output_uri + suffix + '/')
    storage('cp', output/'cloud_status.json', output_uri + '/cloud_status.json')


def _log_tail(path, limit=16000):
    if not path.is_file():
        return ''
    with path.open('rb') as handle:
        handle.seek(max(0, path.stat().st_size - limit))
        return handle.read().decode('utf-8', errors='replace')


def run_cloud(workspace, output_uri, source_base_uri):
    output_uri, source_base_uri = validate_locations(output_uri, source_base_uri)
    root = Path(workspace).resolve()
    root.mkdir(parents=True, exist_ok=False)
    inputs, output = root/'inputs', root/'results'
    inputs.mkdir()
    output.mkdir()
    status = dict(status='PREPARING', online_search=False, collection=False,
                  retraining=False, replay_download=False, fo2=False)
    write_json(output/'cloud_status.json', status)
    stop, lock = threading.Event(), threading.Lock()

    def periodic_publish():
        while not stop.wait(120):
            try:
                with lock:
                    publish_results(output, output_uri)
            except Exception as exc:
                print(f'Periodic upload failed: {exc}; final upload remains mandatory.', flush=True)

    publisher = threading.Thread(target=periodic_publish, daemon=True)
    publisher.start()
    try:
        sources = json.loads(SOURCES.read_text())
        write_json(output/'sources.json', sources)
        for name, record in sources['files'].items():
            if Path(name).name != name or name in ('.', '..'):
                raise ValueError('Pinned input filename must be a basename')
            storage('cp', source_base_uri + '/' + name, inputs/name)
            if sha256_file(inputs/name) != record['sha256']:
                raise ValueError(f'Input checksum mismatch: {name}')
        verify_inputs(inputs)
        status['status'] = 'EVALUATING'
        with lock:
            write_json(output/'cloud_status.json', status)
        log = output/'evaluation.log'
        process = run_child([sys.executable, '-m', 'hulhe_escher.p14_rebel_comparison',
            '--inputs', str(inputs), '--output', str(output/'evaluation'),
            '--workers', str(WORKERS), '--max-seconds', str(EVALUATION_SECONDS)],
            log, timeout=EVALUATION_SECONDS+120)
        status['evaluation_process'] = process
        report_path = output/'evaluation/report.json'
        report = json.loads(report_path.read_text()) if report_path.is_file() else {}
        status['evaluation_status'] = report.get('status', 'MISSING_REPORT')
        if process['returncode'] or process['timed_out'] or report.get('status') != 'COMPLETE':
            # The previous training job lost its child traceback. Persist and
            # forward this one before any outer exception or VM cleanup.
            tail = _log_tail(log)
            write_json(output/'failed_child.json', dict(process=process,
                evaluation_status=status['evaluation_status'], log_tail=tail))
            print('Evaluation child failed or was incomplete. Final log tail:\n'+tail,
                  file=sys.stderr, flush=True)
            raise RuntimeError(f"P14 evaluation did not complete: {status['evaluation_status']}")
        verify_inputs(inputs)
        status.update(status='COMPLETE', source_preserved=True)
    except BaseException as exc:
        status.update(status='FAILED', reason=f'{type(exc).__name__}: {exc}',
                      traceback=traceback.format_exc())
        raise
    finally:
        stop.set()
        publisher.join(timeout=1)
        with lock:
            write_json(output/'cloud_status.json', dict(status, status='UPLOADING'))
            publish_results(output, output_uri, final=True)
            write_json(output/'cloud_status.json', status)
            storage('cp', output/'cloud_status.json', output_uri+'/cloud_status.json')
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--output-uri', required=True)
    parser.add_argument('--source-base-uri', required=True)
    run_cloud(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
