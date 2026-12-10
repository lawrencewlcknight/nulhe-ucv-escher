"""Google Batch orchestration for the fresh 32-hour ReBeL/UCV experiment."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import threading
import time

from .experiment_runtime import run_child
from .rebel32_config import specification, CHECKPOINT_HOURS, TRAINING_WALL_HOURS, EVALUATION_WALL_HOURS
from .scaling_experiment import memory_gate, transfer
from .train import write_json, source_fingerprint


def sync_analysis(root, uri):
    # JSON reports only. Recovery manifests/pointers are published in order by
    # publish_checkpoint; never use a broad recursive download for analysis.
    transfer('rsync', '--recursive', '--exclude',
             r'(^|/)(recovery|fo2-assets)(/|$)|(^|/)(manifest|latest)\.json$|'
             r'^experiment\.json$|^training/P[0-9]+\.json$|^(?!.*\.json$).*', root, uri)


def publish_analysis(root, uri):
    sync_analysis(root, uri)
    # The summary is the completion marker and is always uploaded last.
    transfer('cp', root/'experiment.json', uri.rstrip('/')+'/experiment.json')


def publish_checkpoint(root, uri, label):
    training = root/'training'
    destination = uri.rstrip('/')+'/training'
    state = training/'recovery'/label
    # Payloads first; checksummed completion manifest, then public pointers last.
    transfer('rsync', '--recursive', '--exclude', r'^manifest\.json$', state, destination+'/recovery/'+label)
    transfer('cp', state/'manifest.json', destination+'/recovery/'+label+'/manifest.json')
    for name in (f'{label}.ucv.pkl', f'{label}.rebel.pt', f'verify-{label}.json', 'manifest.json'):
        transfer('cp', training/name, destination+'/'+name)
    transfer('cp', training/f'{label}.json', destination+f'/{label}.json')
    transfer('cp', training/'latest.json', destination+'/latest.json')


def prune_uploaded_local_recovery(root, completed, current):
    """Release only this run's older local copies after verified cloud publish.

    Wide replay can exceed 30 GB per state. Keeping all six on the 200 GB boot
    disk is unsafe. Cloud copies and every playable export are retained.
    """
    recovery = (root/'training'/'recovery').resolve()
    removed = []
    for label in completed:
        if label != current:
            path = recovery/label
            if label not in [f'P{hour}' for hour in CHECKPOINT_HOURS] or path.is_symlink():
                raise ValueError('Unexpected recovery path; refusing local retention cleanup')
            if path.is_dir():
                shutil.rmtree(path)
                removed.append(label)
    return removed


def run(root, *, upload_uri=None, workers=8, threads=8, smoke=False, evaluate=True):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    if smoke:
        workers = threads = 1
        if upload_uri:
            raise ValueError('Local smoke cannot publish production artifacts')
    design = specification(smoke=smoke)
    write_json(root/'protocol.json', design)
    write_json(root/'ucv-config.json', design['baseline'])
    report = dict(status='PREFLIGHT', smoke=smoke, training_complete=False, checkpoints={},
                  source_fingerprint=source_fingerprint())
    write_json(root/'experiment.json', report)
    stop = threading.Event()
    def publish():
        while not stop.wait(600):
            try:
                publish_analysis(root, upload_uri)
            except Exception:
                pass  # Final mandatory publication surfaces persistent errors.
    publisher = threading.Thread(target=publish, daemon=True) if upload_uri else None
    if publisher:
        publisher.start()
    try:
        if upload_uri:
            transfer('cp', '--if-generation-match=0', '/workspace/source.tar.gz',
                     upload_uri.rstrip('/')+'/training_source.tar.gz')
        memory_gate(root, root/'ucv-config.json', workers=workers, threads=threads, small=smoke)
        command = [sys.executable, '-m', 'hulhe_escher.rebel32_preflight', '--output',
                   str(root/'public-preflight.json'), '--threads', str(threads)]
        if smoke:
            command.append('--smoke')
        outcome = run_child(command, root/'public-preflight.log', timeout=7200)
        if outcome['returncode'] or outcome['timed_out']:
            raise RuntimeError('Full-search/public-replay preflight failed before paid training')
        capacity = json.loads((root/'memory-gate.json').read_text())
        public = json.loads((root/'public-preflight.json').read_text())
        # Sum separate peaks conservatively (including duplicated interpreter/
        # base-model memory), plus a second full public replay serialization copy.
        remaining = capacity['observed_headroom_bytes'] - outcome['peak_process_tree_rss_bytes'] - public['public_replay_bytes']
        joint_gate = dict(passed=bool(smoke or (outcome['monitoring_available'] and remaining >= 4*1024**3)),
                          conservative_remaining_bytes=remaining, required_remaining_bytes=4*1024**3,
                          methodology='Sum independently measured base-full-replay and public-system peaks; extra replay copy')
        write_json(root/'joint-memory-gate.json', joint_gate)
        if not joint_gate['passed']:
            raise RuntimeError('Joint memory headroom insufficient; no automatic VM upsizing')
        report['status'] = 'TRAINING'
        write_json(root/'experiment.json', report)
        deadline = time.monotonic()+TRAINING_WALL_HOURS*3600
        for hour in CHECKPOINT_HOURS:
            label = f'P{hour}'
            command = [sys.executable, '-m', 'hulhe_escher.rebel32_training', '--root', str(root/'training'),
                       '--label', label, '--workers', str(workers), '--threads', str(threads)]
            if smoke:
                command.append('--smoke')
            if time.monotonic() >= deadline:
                raise TimeoutError('Training wall guard reached before all checkpoints')
            trained = run_child(command, root/f'train-{label}.log', timeout=deadline-time.monotonic())
            if trained['returncode'] or trained['timed_out']:
                raise RuntimeError(f'{label} joint training failed; last complete cloud checkpoint is retained')
            verified = run_child([*command, '--verify'], root/f'verify-{label}.log', timeout=1800)
            if verified['returncode'] or verified['timed_out']:
                raise RuntimeError(f'{label} complete joint recovery verification failed')
            report['checkpoints'][label] = json.loads((root/'training'/f'{label}.json').read_text())
            if upload_uri:
                publish_checkpoint(root, upload_uri, label)
                report['local_recovery_removed'] = prune_uploaded_local_recovery(
                    root, report['checkpoints'], label)
            write_json(root/'experiment.json', report)
        report.update(status='TRAINING_COMPLETE', training_complete=True, recovery_verified=True)
        write_json(root/'experiment.json', report)
        write_json(root/'resume.json', dict(source_archive='training_source.tar.gz',
            full_state='training/recovery/P32', pointer='training/latest.json',
            command_module='hulhe_escher.rebel32_training',
            warning='Restore both UCV and public-belief branches. Playable exports cannot resume training.',
            required='Exact archived source, runtime, manifest and worker contract; continuation schedule needs an explicit new experiment.'))
        if evaluate:
            if not smoke:
                assets = run_child([sys.executable, '-m', 'hulhe_escher.fo2_setup', '--assets', str(root/'fo2-assets')],
                                   root/'fo2-setup.log', timeout=1800)
                if assets['returncode'] or assets['timed_out']:
                    raise RuntimeError('FO2 setup failed; trained checkpoints are preserved')
            command = [sys.executable, '-m', 'hulhe_escher.rebel32_evaluate', '--root', str(root),
                       '--workers', str(workers), '--seconds', str(600 if smoke else EVALUATION_WALL_HOURS*3600-60)]
            if smoke:
                command.append('--smoke')
            evaluated = run_child(command, root/'evaluation.log', timeout=660 if smoke else EVALUATION_WALL_HOURS*3600)
            if evaluated['returncode'] or evaluated['timed_out']:
                report['status'] = 'TRAINING_COMPLETE_EVALUATION_INCOMPLETE'
                raise RuntimeError('Training is complete; evaluation incomplete. Inspect analytical reports before evaluation-only rerun.')
            report['status'] = 'COMPLETE'
    except Exception as exc:
        if not report['training_complete']:
            report['status'] = 'FAILED'
        report.update(error_type=type(exc).__name__, reason=str(exc))
        raise
    finally:
        write_json(root/'experiment.json', report)
        stop.set()
        if publisher:
            publisher.join()
            publish_analysis(root, upload_uri)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--upload-uri')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--skip-evaluation', action='store_true', help='Local smoke only')
    args = p.parse_args()
    if (not args.smoke and (not args.upload_uri or args.skip_evaluation)
            or min(args.workers, args.threads) < 1):
        p.error('Production requires cloud output and evaluation; positive worker counts required')
    run(args.output, upload_uri=args.upload_uri, workers=args.workers, threads=args.threads,
        smoke=args.smoke, evaluate=not args.skip_evaluation)


if __name__ == '__main__':
    main()
