"""Staged-input cloud runner and explicit analysis/recovery publication."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import hashlib
import tempfile
import threading
import time
import traceback

from .advanced_fo2_cloud import (prepare_source, validate_locations, verify_inputs,
    storage, _log_tail)
from .belief_value_protocol import (specification, PROTOCOL, source_spec,
    resume_specification, resume_source_spec, RESUME_MIGRATION,
    refinement_specification, refinement_source_spec, REFINEMENT_MIGRATION)
from .checkpointing import sha256_file
from .experiment_runtime import run_child
from .fo2_setup import verify_build
from .train import write_json


def analytical_files(root):
    """A strict allowlist: model/replay files and hand journals are not analysis."""
    root = Path(root)
    names = ['specification.json', 'provenance.json', 'cloud_status.json',
             'cloud_status_snapshot.json',
             'fo2_setup.resources.json', 'experiment.resources.json', 'failed_child.json']
    base = root/'experiment'
    for pattern in ('report.json', 'specification.json', 'final_audit.json',
                    'training.json', 'selected.json', 'resume.json', 'migration.json',
                    'preflight/*.json', 'generations/*.json', 'checkpoints/*.json',
                    'evaluation/*.json', 'evaluation/*.md'):
        names.extend(str(p.relative_to(root)) for p in base.glob(pattern))
    return sorted(set(n for n in names if (root/n).is_file()))


def _checked(root, path):
    root, path = Path(root).resolve(), Path(path)
    if not path.is_relative_to(root):
        raise ValueError('Publication escaped the experiment directory')
    if any(p.is_symlink() for p in (path, *path.parents) if p == root or root in p.parents):
        raise ValueError('Refusing to publish symlink: '+str(path))
    return path


def publish(root, uri, uploaded, *, final=False, retain_local_recoveries=None):
    """Commit exact analytical snapshots and complete verified recoveries.

    Recovery pointers and report bytes are captured before transfers start.
    Analysis manifests reference immutable content-addressed objects, so a
    downloader holding an older manifest remains valid during the next pass.
    """
    root = Path(root).resolve()

    def stamp(path):
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino

    def copy_file(path):
        path = _checked(root, path)
        name = str(path.relative_to(root))
        before = stamp(path)
        if uploaded.get(name) != before:
            storage('cp', path, uri+'/'+name)
            if stamp(path) != before:
                raise ValueError('Binary artifact changed during publication: '+name)
            uploaded[name] = before
        return before

    # Capture pointers before enumerating recoveries. A new checkpoint may
    # complete concurrently, but this publication never advertises that newer
    # pointer until its exact referenced state and manifest have been uploaded.
    pointers, manifests = [], {}
    for name in ('experiment/recovery/latest.json', 'experiment/latest.json'):
        path = root/name
        if not path.is_file():
            continue
        _checked(root, path)
        data = path.read_bytes()
        pointer = json.loads(data)
        relative = Path(pointer.get('path', ''))
        if (not pointer.get('verified') or not str(relative) or relative == Path('.')
                or relative.is_absolute() or '..' in relative.parts):
            raise ValueError('Invalid verified recovery pointer: '+name)
        target = _checked(root, path.parent/relative)
        if not target.is_relative_to(root/'experiment/recovery'):
            raise ValueError('Recovery pointer does not name a recovery: '+name)
        manifest = _checked(root, target/'manifest.json')
        manifests[manifest] = manifest.read_bytes()
        pointers.append((name, data, target, pointer.get('sha256')))
    for manifest in sorted((root/'experiment/recovery').glob('*/manifest.json')):
        _checked(root, manifest)
        manifests.setdefault(manifest, manifest.read_bytes())

    # The live status remains the final success marker. Its independently
    # named snapshot can be checksummed and included in analysis downloads.
    live_status = _checked(root, root/'cloud_status.json').read_bytes()
    snapshot = json.loads(live_status)
    snapshot['snapshot_unix'] = time.time()
    write_json(root/'cloud_status_snapshot.json', snapshot)
    analytical = {}
    for name in analytical_files(root):
        if name != 'cloud_status.json':
            analytical[name] = _checked(root, root/name).read_bytes()

    with tempfile.TemporaryDirectory(prefix='belief-publication-') as temporary:
        temporary = Path(temporary)

        def copy_bytes(name, data, *, force=False):
            digest = hashlib.sha256(data).hexdigest()
            cache_key = ('bytes', name)
            if force or uploaded.get(cache_key) != digest:
                staged = temporary/name
                staged.parent.mkdir(parents=True, exist_ok=True)
                staged.write_bytes(data)
                storage('cp', staged, uri+'/'+name)
                uploaded[cache_key] = digest
            return digest

        published_recoveries = {}
        for manifest, data in sorted(manifests.items()):
            state = _checked(root, manifest.parent/'state.pkl')
            if not state.is_file():
                raise ValueError('Verified recovery has no state: '+str(manifest))
            metadata = json.loads(data)
            state_name = str(state.relative_to(root))
            state_stamp = stamp(state)
            checksum = metadata.get('sha256')
            verification_key = ('verified_recovery', state_name)
            verified = (state_stamp, checksum)
            if (metadata.get('verified') is not True
                    or metadata.get('bytes') != state_stamp[0]
                    or (uploaded.get(verification_key) != verified and sha256_file(state) != checksum)):
                raise ValueError('Recovery verification/checksum mismatch: '+str(manifest))
            if stamp(state) != state_stamp:
                raise ValueError('Recovery changed during verification: '+state_name)
            copy_file(state)
            uploaded[verification_key] = verified
            copy_bytes(str(manifest.relative_to(root)), data)
            published_recoveries[manifest.parent] = checksum

        for pattern in ('models/*.pt', 'models/*.npz'):
            for path in sorted((root/'experiment').glob(pattern)):
                copy_file(path)
        # Future-flop targets are the only additional pickle artifacts. Batch
        # flat immutable files to avoid one gcloud startup per collected root.
        pending_targets = []
        for path in sorted((root/'experiment/turn_targets').glob('*.pkl')):
            _checked(root, path)
            before = stamp(path)
            name = str(path.relative_to(root))
            if uploaded.get(name) != before:
                pending_targets.append((path, name, before))
        for start in range(0, len(pending_targets), 64):
            batch = pending_targets[start:start+64]
            storage('cp', *(path for path, _, _ in batch), uri+'/experiment/turn_targets/')
            for path, name, before in batch:
                if stamp(path) != before:
                    raise ValueError('Turn target changed during publication: '+name)
                uploaded[name] = before

        entries = []
        for name, data in sorted(analytical.items()):
            digest = hashlib.sha256(data).hexdigest()
            object_name = 'analysis_snapshots/'+digest+'/'+name
            copy_bytes(object_name, data)
            copy_bytes(name, data)  # Convenient current-report compatibility.
            entries.append(dict(path=name, object=object_name, bytes=len(data), sha256=digest))
        for name, data, target, checksum in pointers:
            if published_recoveries.get(target) != checksum:
                raise ValueError('Recovery pointer target was not published: '+name)
            copy_bytes(name, data)
        if final:
            for pattern in ('experiment/evaluation/*.jsonl', '*.log'):
                for path in root.glob(pattern):
                    copy_file(path)
        manifest = dict(protocol=snapshot.get('protocol', PROTOCOL), files=entries,
            excludes='models, recovery states, replay, hand journals, logs',
            snapshot_objects='Immutable SHA256-addressed bytes; path is the local analytical filename')
        data = (json.dumps(manifest, indent=2)+'\n').encode()
        (root/'analysis_manifest.json').write_bytes(data)
        copy_bytes('analysis_manifest.json', data, force=True)
        # No COMPLETE remote status can appear until every required upload,
        # including the checksummed analytical manifest, has succeeded.
        copy_bytes('cloud_status.json', live_status, force=True)
        # A long run can create dozens of multi-GiB hourly snapshots. Keep
        # remote recoveries permanently, but release old local copies only
        # after every referenced state/manifest/pointer was uploaded. Never
        # touch a new checkpoint that appeared during this publication pass.
        if retain_local_recoveries is not None:
            if retain_local_recoveries < 2:
                raise ValueError('Retain at least two local verified recoveries')
            ordered = sorted(manifests, key=lambda path: (
                json.loads(manifests[path]).get('actual_active_seconds', 0), str(path)))
            protected = {path.parent for path in ordered[-retain_local_recoveries:]}
            protected.update(target for _, _, target, _ in pointers)
            for manifest in ordered:
                directory = manifest.parent
                if directory not in protected and directory in published_recoveries:
                    _checked(root, directory)
                    shutil.rmtree(directory)


def prepare_recovery(destination, input_uri, *, diagnostic=False):
    """Verify the original recovery bytes before any consumer unpickles them."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    source = refinement_source_spec() if diagnostic else resume_source_spec()
    label = source['checkpoint']
    for name, record in source['files'].items():
        path = destination/name
        storage('cp', input_uri+'/recovery/'+label+'/'+name, path)
        if (path.is_symlink() or path.stat().st_size != record['bytes']
                or sha256_file(path) != record['sha256']):
            raise ValueError('Pinned '+label+' recovery checksum/size mismatch: '+name)
    manifest = json.loads((destination/'manifest.json').read_text())
    if (manifest.get('verified') is not True or manifest.get('label') != label
            or manifest.get('source_fingerprint') != source['source_fingerprint']
            or manifest.get('sha256') != source['files']['state.pkl']['sha256']):
        raise ValueError('Unexpected pinned '+label+' recovery identity')
    return destination


def run_cloud(workspace, output_uri, input_uri, *, resume_p8=False, resume_diagnostic=False):
    if resume_p8 and resume_diagnostic:
        raise ValueError('Choose exactly one pinned recovery')
    resuming = resume_p8 or resume_diagnostic
    recovery_source = (refinement_source_spec() if resume_diagnostic
                       else resume_source_spec() if resume_p8 else None)
    output_uri, input_uri = validate_locations(output_uri, input_uri)
    if recovery_source and output_uri == recovery_source['source_uri']:
        raise ValueError('Recovery destination cannot overwrite its source')
    root = Path(workspace).resolve()
    root.mkdir(parents=True, exist_ok=False)
    output = root/'results'
    output.mkdir()
    design = (refinement_specification() if resume_diagnostic else
              resume_specification() if resume_p8 else specification())
    started = time.monotonic()
    status = dict(protocol=design['protocol'], status='PREPARING', output_uri=output_uri,
        machine=design['machine'], memory_gib=64, memory_limit_gib=50,
        training_hours=48, evaluation_max_hours=10, evaluation_parallel=True,
        base_policy_read_only=True, source_sha256=design['policy_sha256'])
    if resuming:
        status.update(recovery_source=recovery_source, training_target_is_soft=True,
            evaluation_groups_per_comparison=design['evaluation']['groups_per_comparison'])
    write_json(output/'specification.json', design)
    stop, lock = threading.Event(), threading.Lock()
    uploaded = {}

    def stage(name):
        status.update(status=name, elapsed_seconds=time.monotonic()-started)
        write_json(output/'cloud_status.json', status)

    def periodic():
        while not stop.wait(600):
            try:
                with lock:
                    publish(output, output_uri, uploaded,
                        retain_local_recoveries=2 if resuming else None)
            except Exception as exc:
                print(f'Periodic upload failed: {exc}; final publication is mandatory.', flush=True)

    stage('PREPARING')
    publisher = threading.Thread(target=periodic, daemon=True)
    publisher.start()
    final_status = 'FAILED'
    try:
        policy = prepare_source(root/'inputs', input_uri)
        if resume_diagnostic:
            recovery = prepare_recovery(root/'inputs/recovery/DIAGNOSTIC', input_uri,
                diagnostic=True)
        else:
            recovery = prepare_recovery(root/'inputs/recovery/P8', input_uri) if resume_p8 else None
        stage('PREPARING_FO2')
        assets = root/'fo2-assets'
        setup = run_child([sys.executable, '-m', 'hulhe_escher.fo2_setup',
            '--assets', str(assets)], output/'fo2_setup.log', timeout=None if resuming else 1800)
        if setup['returncode'] or setup['timed_out']:
            raise RuntimeError('Fell Omen 2 setup failed before training')
        build = verify_build(assets)
        write_json(output/'provenance.json', dict(protocol=design['protocol'],
            sources=source_spec(), input_uri=input_uri, source_read_only=True,
            full_ucv_training_state_downloaded=False, fo2_build=build,
            auxiliary_recovery_source=recovery_source))
        stage('TRAINING_AND_SCREENING')
        command = [sys.executable, '-m', 'hulhe_escher.belief_value_experiment',
            '--policy', str(policy), '--output', str(output/'experiment'),
            '--assets', str(assets)]
        if resuming:
            command.extend(['--resume', str(recovery), '--completion-driven',
                '--resume-migration', REFINEMENT_MIGRATION if resume_diagnostic else RESUME_MIGRATION])
        if resume_diagnostic:
            command.append('--refine-quality')
        process = run_child(command, output/'experiment.log', timeout=None if resuming else
            design['training_seconds']+design['evaluation']['max_seconds']+3600)
        status['experiment_process'] = process
        verify_inputs(root/'inputs')
        if verify_build(assets) != build:
            raise ValueError('Fell Omen 2 build changed during the experiment')
        status.update(source_preserved=True, opponent_preserved=True)
        report = output/'experiment/report.json'
        result = json.loads(report.read_text()) if report.is_file() else {}
        status['experiment_status'] = result.get('status')
        if process['returncode'] or process['timed_out'] or not report.is_file():
            write_json(output/'failed_child.json', dict(process=process,
                experiment_report=result,
                log_tail=_log_tail(output/'experiment.log')))
            reason = result.get('reason') or ('task deadline exceeded' if process['timed_out']
                else f"exit code {process['returncode']}; see failed_child.json")
            status['experiment_failure'] = result
            raise RuntimeError('Value-learning experiment failed: '+reason)
        if result.get('status') not in ('COMPLETE', 'SCREEN_COMPLETE', 'SCREEN_BUDGET_COMPLETE',
                                       'VALIDATION_REJECTED', 'DIAGNOSTIC_COMPLETE'):
            raise RuntimeError('Experiment did not produce a complete training/screen report')
        status['evaluation_interpretation'] = ('Exploratory screen: declared deal count or ten hours, then aggregate'
            if resuming else 'Exploratory ten-hour screen; extension remains exploratory')
        final_status = 'COMPLETE'
    except BaseException as exc:
        status.update(reason=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        raise
    finally:
        stop.set()
        publisher.join(timeout=1)
        with lock:
            stage('UPLOADING_RESULTS')
            storage('cp', output/'cloud_status.json', output_uri+'/cloud_status.json')
            status['final_status'] = final_status
            stage(final_status)
            publish(output, output_uri, uploaded, final=True,
                retain_local_recoveries=2 if resuming else None)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--output-uri', required=True)
    parser.add_argument('--input-uri', required=True)
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument('--resume-p8', action='store_true')
    recovery.add_argument('--resume-diagnostic', action='store_true')
    run_cloud(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()
