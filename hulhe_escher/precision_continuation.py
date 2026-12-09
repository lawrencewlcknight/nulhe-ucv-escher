"""Pinned Precision P56 recovery and diagnostics for its unchanged continuation."""
import json
import math
from pathlib import Path

from .checkpointing import load_checkpoint_payload, sha256_file
from .continuation import checked_pointer
from .corrected_continuation import fingerprint
from .precision56_config import configuration
from .precision_training import STAT_KEYS
from .train import write_json


def source_spec(baseline_hours=56):
    if type(baseline_hours) is not int or baseline_hours != 56:
        raise ValueError('Precision continuation requires the pinned P56 source')
    return json.loads((Path(__file__).with_name('data') /
                      'precision_p56_continuation_source.json').read_text())


def verify_precision_metrics(metrics, *, require_targets=True):
    stats = metrics.get('target_precision', {})
    if (set(stats) != set(STAT_KEYS)
            or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
                   for v in stats.values())
            or stats['precision_targets'] != stats['precision_turn_targets'] + stats['precision_river_targets']
            or (require_targets and min(stats['precision_turn_targets'], stats['precision_river_targets']) <= 0)):
        raise ValueError('Missing or invalid precision target diagnostics')
    return stats


def verify_precision_source(source, trainer, baseline_hours=56):
    source, trainer = Path(source), Path(trainer)
    spec = source_spec(baseline_hours)
    for name, key in [('training_source.tar.gz', 'source_archive_sha256'),
                      ('training/manifest.json', 'training_manifest_sha256'),
                      ('P56.pkl', 'policy_sha256')]:
        if sha256_file(source/name) != spec[key]:
            raise ValueError(f'Precision P56 source checksum mismatch: {name}')
    contract = json.loads((source/'training/manifest.json').read_text())
    marker = json.loads((source/'P56.json').read_text())
    pointer = checked_pointer(source/'training')
    if (fingerprint(trainer) != spec['source_fingerprint']
            or contract['source_fingerprint'] != spec['source_fingerprint']):
        raise ValueError('Precision archived trainer differs from the pinned source')
    if (contract['config'] != configuration() or contract['smoke']
            or contract['workers'] != 8 or contract['threads'] != 8
            or contract['seed'] != 20261115 or contract['policy_every'] != 0
            or contract['checkpoint_every'] != 0 or contract['recovery_seconds'] != 21600
            or contract['policy_seconds'] != 1000000000):
        raise ValueError('Precision continuation requires the original production contract')
    if (pointer['iteration'] != spec['iteration'] or marker['outer_iteration'] != spec['iteration']
            or marker['recovery'] != pointer['state'] or marker['label'] != 'P56'
            or marker.get('smoke') or marker.get('experimental_smoke')
            or marker['active_seconds'] != spec['active_seconds']
            or marker['sha256'] != spec['policy_sha256']
            or marker['metrics']['nodes'] != spec['main_path_nodes']
            or sha256_file(source/'training'/pointer['state']/'manifest.json') != spec['state_manifest_sha256']):
        raise ValueError('Precision P56 recovery or playable identity mismatch')
    fit = marker['metrics']['policy_validation']
    if (fit['group_sampling'] != 'objective_mass'
            or fit['policy_sampling_seed'] != [20261115, spec['iteration']]):
        raise ValueError('Precision P56 lacks corrected policy sampling provenance')
    verify_precision_metrics(marker['metrics'])
    payload = load_checkpoint_payload(source/'P56.pkl')
    if (payload['training_config'] != contract['config'] or payload['seed'] != contract['seed']
            or payload['outer_iteration'] != spec['iteration']
            or payload['training_elapsed_seconds'] != spec['active_seconds']):
        raise ValueError('Precision P56 policy differs from its recovery contract')
    return dict(status='VERIFIED', variant='precision', policy_group_sampling='objective_mass',
        regret_target_estimator='precision_combined_v1',
        training_source_fingerprint=spec['source_fingerprint'], source_modified=False,
        config_changed=False, baseline_iteration=spec['iteration'], pins=spec)


def continuation_diagnostics(root):
    """Count only new iterations; do not mix P56 cumulative nodes into new work."""
    root = Path(root)
    report = json.loads((root/'continuation.json').read_text())
    start, end = (report['checkpoints'][label] for label in (report['labels'][0], report['labels'][-1]))
    rows = [json.loads(p.read_text()) for p in sorted((root/'training').glob('metrics_*.json'))]
    expected = list(range(start['outer_iteration']+1, end['outer_iteration']+1))
    if not rows or [r['iteration'] for r in rows] != expected:
        raise ValueError('Precision continuation metrics do not cover exactly the new iterations')
    totals = dict.fromkeys(STAT_KEYS, 0)
    for row in rows:
        for key, value in verify_precision_metrics(row, require_targets=False).items():
            totals[key] += value
    visits = sum(totals['precision_'+k] for k in ('estimate_nodes', 'exact_nodes', 'guard_nodes', 'chance_nodes'))
    main_nodes = end['metrics']['nodes']-start['metrics']['nodes']
    result = dict(scope='Additional training only; excludes the starting Precision P56 run',
        first_iteration=expected[0], last_iteration=expected[-1], iterations=len(rows), totals=totals,
        starting_main_path_nodes=start['metrics']['nodes'], ending_main_path_nodes=end['metrics']['nodes'],
        main_path_nodes=main_nodes, auxiliary_state_visits=visits,
        all_counted_state_visits=main_nodes+visits,
        active_seconds=end['active_seconds']-start['active_seconds'],
        note='Auxiliary visits include repeated evaluation, topology and chance work, not unique states. '
             'Auxiliary CPU sums worker process time; active seconds are driver wall time. Do not add these times.')
    write_json(root/'precision-metrics.json', result)
    from .wide_data_experiment import data_diagnostics
    contract = json.loads((root/'training/manifest.json').read_text())
    data_diagnostics(root, contract['config'])
    return result
