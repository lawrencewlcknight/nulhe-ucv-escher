"""Fresh 48-hour wide-network data-budget runs, with six-hour verified recoveries."""
import argparse
import json
from pathlib import Path
import re
import sys
import threading

from .experiment_runtime import run_child
from .scaling_experiment import memory_gate, sync_analysis, train_stages, transfer
from .train import source_fingerprint, write_json
from .wide_data_config import (ARMS, CHECKPOINT_HOURS, COMPARISON_CAVEAT, SEED,
    TRAINING_WALL_HOURS, EVALUATION_WALL_HOURS, EVALUATION_SEED_OFFSETS,
    specification, wide_data_config)


def data_diagnostics(root, config):
    """Record observed novelty/reuse and work, not just configured batch sizes."""
    totals = [dict(rows=0, seen=0, dropped=0, example_presentations=0,
                   updates=0, fitting_seconds=0., rows_by_street=[0]*4) for _ in range(2)]
    iterations = 0
    for path in sorted((root/'training').glob('metrics_*.json')):
        metrics = json.loads(path.read_text())
        iterations += 1
        for player, fit in enumerate(metrics['regret_fits']):
            total = totals[player]
            rows, updates = fit['rows'], fit['updates']
            total['rows'] += rows
            total['seen'] += fit['replay']['seen']
            total['dropped'] += fit['replay']['not_retained']
            total['updates'] += updates
            total['fitting_seconds'] += fit['seconds']
            total['example_presentations'] += updates * min(config['advantage_batch_size'], rows)
            counts = fit['replay']['retained_by_player_street'][player]
            total['rows_by_street'] = [a+b for a, b in zip(total['rows_by_street'], counts)]
    for total in totals:
        total['mean_rows_per_iteration'] = total['rows']/iterations if iterations else None
        total['dataset_equivalents'] = (total['example_presentations']/total['rows']
                                       if total['rows'] else None)
    result = dict(iterations=iterations, players=totals,
        all_collected_regret_rows_retained=all(t['dropped'] == 0 for t in totals),
        note='Rows are observations, not unique information states or independent trajectories.')
    write_json(root/'data-budget.json', result)
    return result


def evaluate(root, *, arm, workers, smoke, assets):
    command = [sys.executable, '-m', 'hulhe_escher.continuation_evaluate',
        '--experiment', str(root), '--output', str(root/'evaluation'),
        '--training-report', 'scaling.json', '--checkpoint-hours', *map(str, CHECKPOINT_HOURS),
        '--workers', str(workers), '--assets', str(assets),
        '--extra-seed-offset', str(EVALUATION_SEED_OFFSETS[arm]),
        '--max-seconds', str(600 if smoke else EVALUATION_WALL_HOURS*3600)]
    if smoke:
        command += ['--smoke', '--opponent', 'check_call']
    outcome = run_child(command, root/'evaluation.log',
                        timeout=660 if smoke else EVALUATION_WALL_HOURS*3600+60)
    path = root/'evaluation/report.json'
    report = json.loads(path.read_text()) if path.exists() else dict(status='MISSING_REPORT')
    write_json(root/'evaluation-process.json', outcome)
    if outcome['returncode'] != 0 or outcome.get('timed_out') or report['status'] != 'COMPLETE':
        raise RuntimeError('Training preserved; evaluation incomplete. Do not restart training.')
    return report


def run(root, *, arm, upload_uri=None, smoke=False):
    config = wide_data_config(arm, small=smoke)
    if smoke and upload_uri:
        raise ValueError('Offline smoke cannot publish cloud artifacts')
    if upload_uri:
        upload_uri = upload_uri.rstrip('/')
        if not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+(?:/[a-zA-Z0-9_./-]+)+', upload_uri):
            raise ValueError('Invalid cloud output prefix')
    elif not smoke:
        raise ValueError('Production requires a cloud output prefix')
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    workers = threads = 1 if smoke else 8
    config_path = root/'scaling-config.json'
    write_json(config_path, config)
    plan = specification(arm)
    plan.update(smoke=smoke, config=config, workers=workers, threads=threads)
    write_json(root/'experiment.json', plan)
    stop = threading.Event()

    def publish():
        while not stop.wait(600):
            try:
                sync_analysis(root, upload_uri)
            except Exception as exc:
                print(f'Periodic publication failed: {exc}; final sync remains mandatory.', flush=True)

    publisher = threading.Thread(target=publish, daemon=True) if upload_uri else None
    if publisher:
        publisher.start()
    try:
        if upload_uri:
            transfer('cp', '--if-generation-match=0', '/workspace/source.tar.gz',
                     upload_uri+'/training_source.tar.gz')
        assets = root/'fo2-assets'
        # Fail before paid training if the pinned benchmark cannot be prepared.
        if not smoke:
            outcome = run_child([sys.executable, '-m', 'hulhe_escher.fo2_setup',
                '--assets', str(assets)], root/'fo2-setup.log', timeout=900)
            if outcome['returncode'] != 0 or outcome.get('timed_out'):
                raise RuntimeError('Fell Omen 2 setup failed before training')
        memory_gate(root, config_path, workers=workers, threads=threads, small=smoke)
        report = train_stages(root, config_path, workers=workers, threads=threads, seed=SEED,
            wall_seconds=1200 if smoke else TRAINING_WALL_HOURS*3600,
            smoke=smoke, upload_uri=upload_uri, checkpoint_hours=CHECKPOINT_HOURS,
            comparison_caveat=COMPARISON_CAVEAT)
        report['arm'] = arm
        write_json(root/'scaling.json', report)
        data_diagnostics(root, config)
        write_json(root/'resume.json', dict(training_source_archive='training_source.tar.gz',
            training_manifest='training/manifest.json', latest_pointer='training/latest.json',
            config='scaling-config.json', source_fingerprint=source_fingerprint(),
            instructions='Resume only the full state with its archived source, runtime, config and worker contract. Playable weights alone are insufficient.'))
        evaluate(root, arm=arm, workers=workers, smoke=smoke, assets=assets)
    except Exception as exc:
        write_json(root/'failure.json', dict(error_type=type(exc).__name__, reason=str(exc)))
        raise
    finally:
        stop.set()
        if publisher:
            publisher.join()
            sync_analysis(root, upload_uri)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--upload-uri')
    parser.add_argument('--smoke', action='store_true')
    args = vars(parser.parse_args())
    run(args.pop('output'), **args)


if __name__ == '__main__':
    main()
