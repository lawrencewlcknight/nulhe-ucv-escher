"""Fresh PUBLIC REUSE with verified recovery and completion-driven evaluation."""
import argparse
import json
import math
from pathlib import Path
import re
import shutil
import sys
import threading

from .checkpointing import load_checkpoint_payload, sha256_file
from .experiment_runtime import run_child
from .game import serialisable_game_definition
from .public_reuse_config import (CHECKPOINT_HOURS, SEED, PREFIX,
    configuration, specification, source_spec)
from .scaling_experiment import memory_gate, train_stages, transfer
from .train import source_fingerprint, write_json
from .wide_data_experiment import data_diagnostics
from .public_reuse_analysis import sync_analysis


def validate_output(uri):
    uri = str(uri).rstrip('/')
    if (not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+(?:/[a-zA-Z0-9_./-]+)+', uri)
            or any(part in ('', '.', '..') for part in uri[5:].split('/'))
            or not re.fullmatch(re.escape(PREFIX)+r'[a-z0-9-]+', uri.rsplit('/', 1)[-1])):
        raise ValueError('Use a new independent '+PREFIX+' cloud prefix')
    if uri[5:].split('/')[0] == 'clever-overview-399515-fhp-escher-results':
        raise ValueError('Use the new project destination bucket')
    return uri


def prepare_historical(root, input_uri=None, smoke=False):
    """Check both content hashes and the historical completed-run identity."""
    root = Path(root)
    destination = root/'historical'
    destination.mkdir(exist_ok=False)
    sources = source_spec()
    if smoke:
        source = root/'P32.pkl'
        shutil.copyfile(source, destination/'Wide-P32.pkl')
        sources = dict(files={'Wide-P32.pkl': dict(uri='OFFLINE_SMOKE_SUBSTITUTE',
                    sha256=sha256_file(source))}, smoke=True)
    else:
        if not input_uri:
            raise ValueError('Historical inputs must have been staged into this new-project run')
        for name, record in sources['files'].items():
            path = destination/name
            transfer('cp', input_uri.rstrip('/')+'/'+name, path)
            if sha256_file(path) != record['sha256']:
                raise ValueError('Historical source hash mismatch: '+name)
        payload = load_checkpoint_payload(destination/'Wide-P32.pkl')
        plan = json.loads((destination/'Wide-P32-launch.json').read_text())
        training = json.loads((destination/'Wide-P32-scaling.json').read_text())
        record = training['checkpoints']['P32']
        if (training['status'] != 'TRAINING_COMPLETE' or training['smoke']
                or not training['fresh_initialization'] or not training['final_recovery_verified']
                or record['smoke'] or record.get('experimental_smoke', False)
                or record['active_seconds'] < 32*3600 or record['outer_iteration'] != 953
                or payload['outer_iteration'] != 953
                or record['sha256'] != sources['files']['Wide-P32.pkl']['sha256']
                or payload['training_config'] != plan['config']
                or training['config'] != plan['config']
                or payload['seed'] != plan['seed'] or training['seed'] != plan['seed']
                or payload['game'] != serialisable_game_definition()
                or record['metrics']['policy_validation']['group_sampling'] != 'objective_mass'):
            raise ValueError('Historical Wide P32 production identity mismatch')
        sources['smoke'] = False
    write_json(destination/'sources.json', sources)
    return sources


def reuse_diagnostics(root):
    """Preserve each iteration's collector diagnostics without assuming row independence."""
    rows, totals = [], {}
    for path in sorted((Path(root)/'training').glob('metrics_*.json')):
        metrics = json.loads(path.read_text())
        diagnostic = metrics.get('public_reuse')
        if not diagnostic:
            raise ValueError('Missing PUBLIC REUSE diagnostics: '+path.name)
        for key, value in diagnostic.items():
            if isinstance(value, (int, float)):
                if not math.isfinite(value):
                    raise ValueError('Nonfinite PUBLIC REUSE diagnostic: '+key)
                totals[key] = totals.get(key, 0)+value
        fit = metrics.get('range_critic_fit', {})
        if fit.get('seconds') is not None and (not math.isfinite(fit['seconds']) or fit['seconds'] < 0):
            raise ValueError('Invalid range critic fitting time: '+path.name)
        rows.append(dict(iteration=metrics['iteration'], learner_seconds=metrics['learner_seconds'],
                         diagnostics=diagnostic, range_critic_fit=fit))
    if not rows:
        raise ValueError('No completed public-reuse training iterations')
    streets = {}
    for street in ('preflop', 'flop', 'turn', 'river'):
        count = totals.get('public_regret_count_'+street, 0)
        if count:
            streets[street] = dict(generated_rows=count,
                mean_squared_unscaled_regret_vector_norm=totals['public_regret_squared_sum_'+street]/count,
                mean_normalized_opponent_reach_mass=totals['public_opponent_mass_sum_'+street]/count)
    result = dict(iterations=len(rows), rows=rows, totals=totals,
        regret_target_summaries_by_street=streets,
        regret_street_scales=configuration()['regret_street_scales'],
        range_critic_fitting_seconds=(sum(row['range_critic_fit']['seconds'] for row in rows)
            if all(row['range_critic_fit'].get('seconds') is not None for row in rows) else None),
        note='Correlated all-hand labels are not independent public positions. '
             'Squared unscaled target norms are not conditional target variances. Worker collection '
             'seconds sum elapsed times across workers and must not be added to active driver '
             'wall time. Report public-root work, replay retention and wall time separately.')
    write_json(Path(root)/'public-reuse-metrics.json', result)
    return result


def run(root, *, upload_uri=None, smoke=False):
    if smoke and upload_uri:
        raise ValueError('Offline smoke cannot publish')
    if not smoke and not upload_uri:
        raise ValueError('Production requires a new-project cloud output prefix')
    if upload_uri:
        upload_uri = validate_output(upload_uri)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    workers = threads = 1 if smoke else 8
    config = configuration(smoke)
    config_path = root/'scaling-config.json'
    write_json(config_path, config)
    write_json(root/'experiment.json', dict(specification(), smoke=smoke,
        actual_config=config, workers=workers, threads=threads))
    stop = threading.Event()
    uploaded = {}

    def publish():
        while not stop.wait(600):
            try:
                sync_analysis(root, upload_uri, uploaded)
            except Exception as exc:
                print(f'Periodic analytical publication failed: {exc}; final sync is mandatory.', flush=True)

    publisher = threading.Thread(target=publish, daemon=True) if upload_uri else None
    if publisher:
        publisher.start()
    try:
        if upload_uri:
            transfer('cp', '--if-generation-match=0', '/workspace/source.tar.gz',
                     upload_uri+'/training_source.tar.gz')
            transfer('cp', upload_uri+'/launch.json', root/'launch.json')
            prepare_historical(root, upload_uri+'/inputs')
        if not smoke:
            outcome = run_child([sys.executable, '-m', 'hulhe_escher.fo2_setup',
                '--assets', str(root/'fo2-assets')], root/'fo2-setup.log', timeout=None)
            if outcome['returncode'] or outcome.get('timed_out'):
                raise RuntimeError('Fell Omen 2 setup failed before training')
        gate = run_child([sys.executable, '-m', 'hulhe_escher.public_reuse_preflight',
            '--output', str(root/'integration')], root/'integration.log', timeout=None)
        if gate['returncode'] or gate.get('timed_out'):
            raise RuntimeError('PUBLIC REUSE integration gate failed before training')
        memory_gate(root, config_path, workers=workers, threads=threads, small=smoke, timeout=None)
        report = train_stages(root, config_path, workers=workers, threads=threads, seed=SEED,
            wall_seconds=None,
            smoke=smoke, upload_uri=upload_uri, checkpoint_hours=CHECKPOINT_HOURS,
            comparison_caveat=specification()['comparison_caveat'])
        data_diagnostics(root, config)
        reuse_diagnostics(root)
        write_json(root/'resume.json', dict(training_source_archive='training_source.tar.gz',
            training_manifest='training/manifest.json', latest_pointer='training/latest.json',
            config='scaling-config.json', source_fingerprint=source_fingerprint(),
            instructions='Restore the latest verified full recovery with its archived source, '
                'runtime, config and worker count. Playable weights cannot resume training. '
                'Only the latest full replay state is retained in cloud; all playable checkpoints remain.'))
        if smoke:
            prepare_historical(root, smoke=True)
        command = [sys.executable, '-m', 'hulhe_escher.public_reuse_evaluate',
            '--root', str(root), '--workers', str(workers)]
        if smoke:
            command.append('--smoke')
        outcome = run_child(command, root/'evaluation.log', timeout=None)
        write_json(root/'evaluation-process.json', outcome)
        if outcome['returncode'] or outcome.get('timed_out'):
            raise RuntimeError('Training preserved; evaluation incomplete. Rerun evaluation only.')
        return report
    except Exception as exc:
        write_json(root/'failure.json', dict(error_type=type(exc).__name__, reason=str(exc)))
        raise
    finally:
        stop.set()
        if publisher:
            publisher.join()
            sync_analysis(root, upload_uri, uploaded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--upload-uri')
    parser.add_argument('--smoke', action='store_true')
    args = vars(parser.parse_args())
    run(args.pop('output'), **args)


if __name__ == '__main__':
    main()
