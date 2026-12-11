"""Fixed-sample Wide P14 versus verified ReBeL P14, without online search."""
import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.stats import norm
import torch

from .checkpointing import load_checkpoint_payload, sha256_file
from .evaluation_stats import estimate
from .game import serialisable_game_definition
from .learning_evaluate import collect, initialise
from .rebel32_training import POLICY_TYPE
from .rebel_networks import SCHEMA
from .train import write_json

SOURCES = Path(__file__).parent/'data/p14_rebel_sources.json'
LABELS = ('Rebel-P14', 'Wide-P14')
MATCHUPS = [('score', *LABELS, 0)]
DEAL_SEED = 12120141
SMOKE_SEED = 12120941
PILOT_GROUPS = 256
CONFIRMATION_GROUPS = 5000
WORKERS = 8
EVALUATION_SECONDS = 12600
TASK_SECONDS = 14400
ALPHA = .05
POWER = .8
EXPECTED_FILES = {'Wide-P14.pkl', 'Wide-P14.json', 'Rebel-P14.rebel.pt',
                  'Rebel-P14.json', 'verify-Rebel-P14.json'}


def verify_inputs(inputs):
    """Verify every pinned hash before loading trusted pickle/torch payloads.

    The source run failed at P20. Its independently verified P14 remains a
    valid input; no latest-pointer or whole-run completion marker is used.
    """
    root = Path(inputs)
    sources = json.loads(SOURCES.read_text())
    if set(sources['files']) != EXPECTED_FILES or set(sources['policies']) != set(LABELS):
        raise ValueError('Exactly the two pinned P14 policies and three proof files are required')
    for name, record in sources['files'].items():
        if sha256_file(root/name) != record['sha256']:
            raise ValueError(f'Input checksum mismatch: {name}')
    wide = json.loads((root/'Wide-P14.json').read_text())
    rebel = json.loads((root/'Rebel-P14.json').read_text())
    verified = json.loads((root/'verify-Rebel-P14.json').read_text())
    wide_pin, rebel_pin = (sources['policies'][label] for label in ('Wide-P14', 'Rebel-P14'))
    for label, marker, pin, iteration_key in (
            ('Wide-P14', wide, wide_pin, 'outer_iteration'),
            ('Rebel-P14', rebel, rebel_pin, 'iteration')):
        if (marker['label'] != 'P14' or marker['smoke']
                or marker.get('experimental_smoke', False)
                or marker[iteration_key] != pin['iteration']
                or marker['active_seconds'] != pin['active_seconds']
                or marker['active_seconds'] < 14*3600
                or marker['target_active_seconds'] != 14*3600):
            raise ValueError(f'{label} production P14 provenance mismatch')
    if (wide['sha256'] != sources['files']['Wide-P14.pkl']['sha256']
            or rebel['rebel_sha256'] != sources['files']['Rebel-P14.rebel.pt']['sha256']
            or wide['metrics']['policy_validation']['group_sampling'] != 'objective_mass'
            or rebel['policy_validation']['group_sampling'] != 'objective_mass'
            or rebel['ucv_active_seconds'] != rebel_pin['ucv_active_seconds']):
        raise ValueError('P14 policy identity or corrected grouping provenance mismatch')
    if (verified['label'] != 'P14' or verified['active_seconds'] != rebel['active_seconds']
            or any(verified.get(name) is not True for name in (
                'verified', 'full_joint_state', 'all_shard_hashes_verified',
                'all_export_weights_exact', 'policy_predictions_exact'))):
        raise ValueError('ReBeL P14 lacks its successful complete-checkpoint verification')
    wide_payload = load_checkpoint_payload(root/'Wide-P14.pkl')
    rebel_payload = torch.load(root/'Rebel-P14.rebel.pt', map_location='cpu', weights_only=False)
    if (wide_payload['outer_iteration'] != wide_pin['iteration']
            or wide_payload['training_elapsed_seconds'] != wide_pin['active_seconds']
            or wide_payload['policy_model'] != wide_pin['model']
            or wide_payload['game'] != serialisable_game_definition()
            or rebel_payload.get('type') != POLICY_TYPE
            or rebel_payload.get('game') != wide_payload['game']):
        raise ValueError('P14 checkpoint identity, architecture or game mismatch')
    metadata = rebel_payload['metadata']
    for name in ('label', 'smoke', 'iteration', 'active_seconds', 'ucv_active_seconds',
                 'target_active_seconds', 'value_updates', 'public_policy_updates'):
        if metadata[name] != rebel[name]:
            raise ValueError(f'ReBeL playable metadata mismatch: {name}')
    models = rebel_payload['models']
    if (models.get('schema') != SCHEMA+'_frozen'
            or any(models.get(key) != value for key, value in rebel_pin['public_model'].items())
            or rebel_payload['prior']['encoder'] != wide_payload['feature_encoder']
            or len(rebel_payload['prior']['metadata']) != 2
            or any(m != rebel_pin['prior_model'] for m in rebel_payload['prior']['metadata'])):
        raise ValueError('ReBeL public network or UCV prior architecture mismatch')
    specs = {'Wide-P14': dict(kind='checkpoint', checkpoint=str((root/'Wide-P14.pkl').resolve())),
             'Rebel-P14': dict(kind='rebel_public', checkpoint=str((root/'Rebel-P14.rebel.pt').resolve()))}
    return specs, sources


class ScoreRows:
    """Retain complete seat-swapped groups and reject duplicate/malformed rows."""
    def __init__(self, capacity, progress=None):
        self.values = np.empty(capacity, dtype=np.float64)
        self.count, self.progress = 0, progress

    def __len__(self):
        return self.count

    def append(self, row):
        if row['pair_id'] != self.count or self.count >= len(self.values):
            raise ValueError('Duplicate, missing, out-of-order or excess deal group')
        legs = np.asarray(row['score']['legs_bb'], dtype=np.float64)
        mean = row['score']['mean_bb']
        if (legs.shape != (2,) or not np.isfinite(legs).all() or not math.isfinite(mean)
                or not math.isclose(mean, float(legs.mean()), abs_tol=1e-12, rel_tol=0)):
            raise ValueError('Each score requires two finite seat-swapped hands')
        self.values[self.count] = mean
        self.count += 1
        if self.progress and (self.count % 8 == 0 or self.count == len(self.values)):
            self.progress(self.count)

    def scores(self):
        return self.values[:self.count]


def fixed_plan(pilot, rate, remaining, *, count=CONFIRMATION_GROUPS):
    """The pilot estimates cost/power; it never selects a smaller sample."""
    values = np.asarray(pilot, dtype=np.float64)
    if (values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all()
            or not math.isfinite(rate) or rate <= 0
            or not math.isfinite(remaining) or remaining < 0 or count < 2):
        raise ValueError('Invalid pilot values, throughput or time allowance')
    variance = float(values.var(ddof=1))
    factor = float(norm.ppf(1-ALPHA/2) + norm.ppf(POWER))
    expected = count/rate
    return dict(selected=count, confirmation_hands=2*count, pilot_excluded=True,
        pilot_variance_bb2=variance, estimated_power=POWER, alpha=ALPHA,
        estimated_detectable_effect_bb100=(100*factor*math.sqrt(variance/count) if variance else None),
        variance_unresolved=variance == 0, pilot_groups_per_second=rate,
        expected_confirmation_seconds=expected, remaining_seconds=remaining,
        full_selected_sample_fits=expected/.8 <= remaining,
        sample_not_reduced_for_runtime=True, no_significance_stopping=True,
        rule='Fixed confirmation count. Pilot estimates precision and time; no outcome-based selection.')


def render(root, report):
    lines = ['# Wide P14 versus ReBeL P14', '', f"Status: {report['status']}", '',
        'Positive bb/100 favours ReBeL. Each observation averages two seat-swapped hands.',
        'One fixed-sample comparison with a two-sided 95% confidence interval.',
        'The separate pilot is excluded. Incomplete samples are descriptive only.', '',
        f"Confirmation: {report['completed_groups']:,} duplicate deals / {report['completed_hands']:,} hands."]
    result = report.get('result')
    if result:
        low, high = result['interval']
        lines += ['', f"ReBeL minus Wide: {result['bb_per_100']:+.3f} bb/100; "
            f"95% interval [{low:+.3f}, {high:+.3f}]. Conclusion: {result['conclusion']}."]
    lines += ['', 'ReBeL uses its learned public policy and frozen UCV prior; no online search.',
        'Both policies are P14 by total active training time. ReBeL devoted about 8.30 hours',
        'to UCV training, with remaining time largely spent generating search supervision.',
        'ReBeL also uses the Wide Precision training recipe; the original Wide P14 does not.',
        'This is a comparison of two fixed saved policies and their complete training recipes,',
        'not equal self-play experience or an estimate across independent training seeds.',
        'No retraining, replay loading or Fell Omen 2 evaluation is performed.']
    if report['smoke']:
        lines += ['', '**Software smoke test only; not playing-strength evidence.**']
    if report.get('reason'):
        lines += ['', 'Failure: '+report['reason']]
    (root/'comparison_report.md').write_text('\n'.join(lines)+'\n')


def run(inputs, output, *, workers=WORKERS, max_seconds=EVALUATION_SECONDS, smoke=False):
    if workers < 1 or int(workers) != workers or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('Positive integral workers and finite positive runtime required')
    pilot_count, main_count = (4, 8) if smoke else (PILOT_GROUPS, CONFIRMATION_GROUPS)
    seed = SMOKE_SEED if smoke else DEAL_SEED
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started+max_seconds
    report = dict(status='STARTING', smoke=smoke, online_search=False, result=None,
        completed_groups=0, completed_hands=0, pilot_groups_completed=0, source_preserved=False)
    write_json(root/'report.json', report)
    main = None

    def progress(phase, count):
        write_json(root/'progress.json', dict(phase=phase, completed_groups=count,
            completed_hands=2*count, elapsed_seconds=time.monotonic()-started))

    try:
        specs, sources = verify_inputs(inputs)
        write_json(root/'manifest.json', dict(sources=sources, policies=specs, matchups=MATCHUPS,
            game=serialisable_game_definition(), checkpoint_hours=14, online_search=False,
            pilot_seed=seed, confirmation_seed=seed+1, pilot_groups=pilot_count,
            confirmation_groups=main_count, workers=workers, torch_threads_per_worker=1,
            max_seconds=max_seconds, alpha=ALPHA, planning_power=POWER,
            observation='Mean bb of two seat-swapped hands on one deal; positive favours ReBeL',
            pilot_excluded=True, fixed_sample=True, no_significance_stopping=True,
            retraining=False, replay_loading=False, fo2_evaluation=False, smoke=smoke))
        progress('initialising', 0)
        with mp.get_context('spawn').Pool(workers, initializer=initialise, initargs=(specs,)) as pool:
            tick = time.monotonic()
            pilot = ScoreRows(pilot_count, lambda n: progress('pilot', n))
            collect(pool, count=pilot_count, seed=seed, matchups=MATCHUPS,
                path=root/'pilot.jsonl', deadline=deadline, workers=workers, rows=pilot)
            report['pilot_groups_completed'] = len(pilot)
            write_json(root/'pilot_summary.json', dict(completed_groups=len(pilot), excluded=True,
                elapsed_seconds=time.monotonic()-tick,
                result=estimate(pilot.scores(), complete=False) if len(pilot) >= 2 else None))
            if len(pilot) != pilot_count:
                report['status'] = 'INCOMPLETE_PILOT'
            else:
                plan = fixed_plan(pilot.scores(), pilot_count/max(1e-9, time.monotonic()-tick),
                                  max(0., deadline-time.monotonic()), count=main_count)
                report['plan'] = plan
                write_json(root/'plan.json', plan)
                if not plan['full_selected_sample_fits']:
                    report['status'] = 'INSUFFICIENT_TIME_FOR_FIXED_SAMPLE'
                else:
                    report['status'] = 'CONFIRMATION'
                    write_json(root/'report.json', report)
                    main = ScoreRows(main_count, lambda n: progress('confirmatory', n))
                    collect(pool, count=main_count, seed=seed+1, matchups=MATCHUPS,
                        path=root/'confirmatory.jsonl', deadline=deadline, workers=workers, rows=main)
                    report['status'] = 'COMPLETE' if len(main) == main_count else 'INCOMPLETE_TIME_LIMIT'
        verify_inputs(inputs)
        report['source_preserved'] = True
    except Exception as exc:
        report.update(status='EVALUATION_ERROR', error_type=type(exc).__name__, reason=str(exc),
                      traceback=traceback.format_exc())
        write_json(root/'error.json', {name: report[name] for name in ('error_type', 'reason', 'traceback')})
    finally:
        if main is not None:
            report.update(completed_groups=len(main), completed_hands=2*len(main))
            if len(main) >= 2:
                report['result'] = estimate(main.scores(), alpha=ALPHA,
                    complete=report['status'] == 'COMPLETE' and not smoke and report['source_preserved'])
                if smoke:
                    report['result'].update(confirmatory=False, conclusion='smoke_only')
        report['elapsed_seconds'] = time.monotonic()-started
        progress(report['status'].lower(), report['completed_groups'])
        write_json(root/'report.json', report)
        render(root, report)
    return report


run_evaluation = run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=WORKERS)
    parser.add_argument('--max-seconds', type=float, default=EVALUATION_SECONDS)
    parser.add_argument('--smoke', action='store_true')
    report = run(**vars(parser.parse_args(argv)))
    print(json.dumps(report, indent=2))
    if report['status'] != 'COMPLETE':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
