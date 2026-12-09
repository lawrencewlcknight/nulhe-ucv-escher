"""All ten P200 comparisons on fresh duplicate deals; no training or search."""
import argparse
from itertools import combinations
import json
import math
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
from scipy.stats import norm

from .checkpointing import load_checkpoint_payload, sha256_file
from .evaluation_stats import estimate, sample_plan
from .game import serialisable_game_definition
from .learning_evaluate import collect, initialise, validate_design
from .train import write_json

SOURCES = Path(__file__).parent/'data/p200_round_robin_sources.json'
LABELS = tuple(name+'-P200' for name in ('Wide', 'Standard', 'Deep', 'Hybrid', 'Sequential'))
MATCHUPS = [(a.split('-')[0]+'-vs-'+b.split('-')[0], a, b, 100*i)
            for i, (a, b) in enumerate(combinations(LABELS, 2), 1)]
DEAL_SEED = 12091001
SMOKE_SEED = 12091901
FAMILY_ALPHA = .05
ALPHA = FAMILY_ALPHA / len(MATCHUPS)
POWER = .9
EFFECT_BB100 = 1.
PILOT_GROUPS = 10000
MINIMUM_GROUPS = 500000
MAXIMUM_GROUPS = 2000000
WORKERS = 16
EVALUATION_SECONDS = 12*3600
TASK_SECONDS = 14*3600
MODEL_TYPES = dict(zip(LABELS, (
    'structured_hulhe_mlp_v2', 'structured_hulhe_mlp_v2',
    'structured_hulhe_deep_residual_v1', 'structured_hulhe_hybrid_residual_v1',
    'structured_hulhe_protected_sequential_v1')))


def verify_inputs(inputs):
    """Hash all ten pinned inputs before loading any trusted pickle."""
    root = Path(inputs)
    sources = json.loads(SOURCES.read_text())
    expected_files = {label+suffix for label in LABELS for suffix in ('.pkl', '.json')}
    if set(sources['files']) != expected_files or set(sources['policies']) != set(LABELS):
        raise ValueError('Exactly five pinned P200 policies and their markers are required')
    labels = LABELS
    for name, record in sources['files'].items():
        if sha256_file(root/name) != record['sha256']:
            raise ValueError(f'Input checksum mismatch: {name}')
    payloads = {}
    for label in labels:
        marker = json.loads((root/(label+'.json')).read_text())
        pin = sources['policies'][label]
        if (marker['label'] != 'P200' or marker['smoke']
                or marker.get('experimental_smoke', False)
                or marker['outer_iteration'] != pin['iteration']
                or marker['active_seconds'] != pin['active_seconds']
                or marker['active_seconds'] < 200*3600
                or marker['sha256'] != sources['files'][label+'.pkl']['sha256']
                or marker['metrics']['policy_validation']['group_sampling'] != 'objective_mass'):
            raise ValueError(f'{label} corrected production P200 provenance mismatch')
        payload = load_checkpoint_payload(root/(label+'.pkl'))
        if (payload['outer_iteration'] != pin['iteration']
                or payload['training_elapsed_seconds'] != pin['active_seconds']
                or payload['game'] != serialisable_game_definition()):
            raise ValueError(f'{label} checkpoint identity/game mismatch')
        if (payload.get('policy_model', {}).get('type') != MODEL_TYPES[label]
                or payload['policy_model'] != pin['model']):
            raise ValueError(f'{label} architecture mismatch')
        if label == 'Sequential-P200':
            fit = marker['metrics']['policy_validation']
            protection = fit.get('protected_training', {})
            if (protection.get('protocol') != 'protected_selective_v1'
                    or protection.get('coefficient') != .3
                    or fit.get('policy_sampling_seed') != [payload['seed'], payload['outer_iteration']]):
                raise ValueError('Sequential P200 protected/corrected provenance mismatch')
        payloads[label] = payload
    for label, payload in payloads.items():
        for field in ('game', 'feature_encoder', 'input_size', 'num_actions'):
            if payload[field] != payloads[labels[0]][field]:
                raise ValueError(f'Policies are not matched on {field}')
    return {label: dict(kind='checkpoint', checkpoint=str((root/(label+'.pkl')).resolve()))
            for label in labels}, sources


class ScoreRows:
    """Compact score matrix; the collector journals full rows directly to disk.

    Two million ten-matchup observations occupy 160 MB rather than retaining
    millions of nested Python dictionaries. Ordered pair IDs reject duplicate
    or missing observations, including after partial/error collection.
    """
    def __init__(self, capacity, progress=None):
        self.values = np.empty((capacity, len(MATCHUPS)), dtype=np.float64)
        self.count, self.progress = 0, progress

    def __len__(self): return self.count

    def append(self, row):
        if row['pair_id'] != self.count or self.count >= len(self.values):
            raise ValueError('Duplicate, out-of-order, missing or excess deal group')
        scores = np.asarray([row[name]['mean_bb'] for name, *_ in MATCHUPS])
        legs = np.asarray([row[name]['legs_bb'] for name, *_ in MATCHUPS])
        if (legs.shape != (len(MATCHUPS), 2) or not np.isfinite(legs).all()
                or not np.allclose(scores, legs.mean(axis=1), atol=1e-12, rtol=0)):
            raise ValueError('Each observation must contain two finite seat-swapped legs')
        self.values[self.count] = scores
        self.count += 1
        if self.progress and self.count % 5000 == 0:
            self.progress(self.count)

    def column(self, name):
        index = [m[0] for m in MATCHUPS].index(name)
        return self.values[:self.count, index]


def observations(rows, matchup):
    if isinstance(rows, ScoreRows):
        return rows.column(matchup)
    return np.asarray([row[matchup]['mean_bb'] for row in rows], dtype=np.float64)


def common_plan(pilot, rate, remaining, *, minimum=MINIMUM_GROUPS, maximum=MAXIMUM_GROUPS):
    """One fixed sample for all ten tests; only excluded-pilot variances size it."""
    if not math.isfinite(rate) or rate <= 0 or not math.isfinite(remaining) or remaining < 0:
        raise ValueError('Invalid pilot throughput or remaining time')
    plans = {name: sample_plan(observations(pilot, name), minimum=minimum, maximum=maximum,
        effect_bb100=EFFECT_BB100, alpha=ALPHA, power=POWER) for name, *_ in MATCHUPS}
    selected = max(p['selected'] for p in plans.values())
    factor = float(norm.ppf(1-ALPHA/2)+norm.ppf(POWER))
    for plan in plans.values():
        variance = plan['pilot_variance_bb2']
        plan.update(selected=selected, capped=plan['required'] > selected,
            variance_unresolved=variance == 0,
            estimated_detectable_effect_bb100=(100*factor*math.sqrt(variance/selected) if variance else None))
        if variance:
            ncp = (EFFECT_BB100/100)*math.sqrt(selected/variance)
            z = float(norm.ppf(1-ALPHA/2))
            plan['estimated_power_at_target'] = float(norm.sf(z-ncp)+norm.cdf(-z-ncp))
        else:
            plan.update(required=None, estimated_power_at_target=None)
        plan['power_limited'] = plan['capped'] or plan['variance_unresolved']
    expected = selected/rate
    return dict(selected=selected, by_matchup=plans, pilot_groups_per_second=rate,
        expected_confirmation_seconds=expected, full_selected_sample_fits=expected/.8 <= remaining,
        pilot_excluded=True, sample_not_reduced_for_runtime=True,
        power_limited=any(p['power_limited'] for p in plans.values()),
        alpha_per_test=ALPHA, familywise_alpha=FAMILY_ALPHA,
        hands_per_matchup=2*selected, total_confirmation_hands=20*selected,
        rule='Maximum of ten pilot requirements, within the predeclared bounds; no significance stopping.',
        caveat='90% estimated power per matchup, not a guarantee that all ten differences are detected.')


def render(root, report):
    matrix = {label: {other: (0. if label == other else None) for other in LABELS} for label in LABELS}
    lines = ['# P200 five-network round robin', '', f"Status: {report['status']}", '',
        'Positive bb/100 favours the first policy. All ten pairs are evaluated.',
        '99.5% intervals per pair provide at least 95% simultaneous family coverage (Bonferroni).',
        'Pilot deals are excluded; the two seat-swapped hands are one observation.', '',
        '| Matchup | bb/100 | 99.5% interval | Conclusion |', '|---|---:|---|---|']
    for name, a, b, _ in MATCHUPS:
        if name not in report['results']: continue
        r = report['results'][name]
        matrix[a][b], matrix[b][a] = r['bb_per_100'], -r['bb_per_100']
        lines.append(f"| {name} | {r['bb_per_100']:+.3f} | [{r['interval'][0]:+.3f}, {r['interval'][1]:+.3f}] | {r['conclusion']} |")
    lines += ['', f"Confirmation groups: {report['completed_groups']:,}; hands: {report['completed_hands']:,}.",
        'Each group has twenty hands: all ten pairings with seats swapped.',
        'Target: 90% estimated power for 1 bb/100 per matchup. Significance is not guaranteed.',
        'Incomplete samples are descriptive only; smoke runs are software checks.',
        'All policies use corrected objective-mass sampling. P200 matches active training time,',
        'not iteration count, nodes visited or training recipes. These are comparisons of saved',
        'policies, not architecture-only ablations or estimates across independent training seeds.',
        'A matchup may be inconclusive; pairwise wins need not imply a transitive ranking.',
        'No training, policy refitting, replay download, search or additional opponent evaluation.']
    if report.get('plan'):
        limited = [name for name,p in report['plan']['by_matchup'].items() if p.get('power_limited')]
        lines += ['', 'Power-limited or unresolved pilot variance: '+(', '.join(limited) or 'none')+'.']
    if report['smoke']: lines += ['', '**SMOKE ONLY: not playing-strength evidence.**']
    (root/'comparison_report.md').write_text('\n'.join(lines)+'\n')
    write_json(root/'winrate_matrix.json', dict(unit='bb/100', direction='row minus column',
        labels=LABELS, matrix=matrix, confidence_intervals='See report.json for simultaneous pairwise intervals',
        descriptive=report['smoke'] or report['status'] != 'COMPLETE'))


def run_evaluation(inputs, output, *, workers=WORKERS, max_seconds=EVALUATION_SECONDS, smoke=False):
    pilot_count, minimum, maximum = (4, 8, 8) if smoke else (PILOT_GROUPS, MINIMUM_GROUPS, MAXIMUM_GROUPS)
    seed = SMOKE_SEED if smoke else DEAL_SEED
    validate_design(seed, workers, pilot_count, minimum, maximum, max_seconds, EFFECT_BB100)
    specs, sources = verify_inputs(inputs)
    root = Path(output); root.mkdir(parents=True, exist_ok=False)
    write_json(root/'manifest.json', dict(sources=sources, policies=specs, matchups=MATCHUPS,
        checkpoint_hours=200, pilot_seed=seed, confirmation_seed=seed+1, workers=workers,
        pilot_groups=pilot_count, minimum_groups=minimum, maximum_groups=maximum,
        max_seconds=max_seconds, alpha_per_test=ALPHA, familywise_alpha=FAMILY_ALPHA, power=POWER,
        target_effect_bb100=EFFECT_BB100, unit='Twenty-hand shared deal group; seat mean per matchup.',
        confidence_scope='Ten fixed-policy comparisons; familywise 95%, per-pair 99.5%',
        collection=False, retraining=False, search=False, smoke=smoke))
    report = dict(status='STARTING', smoke=smoke, checkpoint_hours=200,
        results={}, completed_groups=0, completed_hands=0, source_preserved=False)
    write_json(root/'report.json', report)
    started = time.monotonic(); deadline = started+max_seconds
    main = None
    def progress(phase, count):
        write_json(root/'progress.json', dict(phase=phase, completed_groups=count,
            completed_hands=20*count, elapsed_seconds=time.monotonic()-started))
    try:
        with mp.get_context('spawn').Pool(workers, initializer=initialise, initargs=(specs,)) as pool:
            tick = time.monotonic()
            pilot = ScoreRows(pilot_count, lambda n: progress('pilot', n))
            collect(pool, count=pilot_count, seed=seed, matchups=MATCHUPS,
                path=root/'pilot.jsonl', deadline=deadline, workers=workers, rows=pilot)
            report['pilot_groups_completed'] = len(pilot)
            write_json(root/'pilot_summary.json', dict(completed_groups=len(pilot), excluded=True,
                elapsed_seconds=time.monotonic()-tick, results={name: estimate(observations(pilot, name),
                    alpha=ALPHA, complete=False) for name,*_ in MATCHUPS} if len(pilot) >= 2 else {}))
            if len(pilot) != pilot_count:
                report['status'] = 'INCOMPLETE_PILOT'
            else:
                plan = common_plan(pilot, pilot_count/max(1e-9, time.monotonic()-tick),
                    max(0., deadline-time.monotonic()), minimum=minimum, maximum=maximum)
                report['plan'] = plan
                write_json(root/'plan.json', plan)  # Freeze before any confirmation deal.
                if not plan['full_selected_sample_fits']:
                    report['status'] = 'INSUFFICIENT_TIME_FOR_SELECTED_SAMPLE'
                else:
                    report['status'] = 'CONFIRMATION'; write_json(root/'report.json', report)
                    main = ScoreRows(plan['selected'], lambda n: progress('confirmatory', n))
                    collect(pool, count=plan['selected'], seed=seed+1, matchups=MATCHUPS,
                        path=root/'confirmatory.jsonl', deadline=deadline, workers=workers, rows=main)
                    report['status'] = 'COMPLETE' if len(main) == plan['selected'] else 'INCOMPLETE_TIME_LIMIT'
        verify_inputs(inputs)
        report['source_preserved'] = True
    except Exception as exc:
        report.update(status='EVALUATION_ERROR', reason=f'{type(exc).__name__}: {exc}')
    finally:
        if main is not None and len(main) >= 2:
            for name, *_ in MATCHUPS:
                r = estimate(observations(main, name), alpha=ALPHA,
                    complete=report['status']=='COMPLETE' and not smoke)
                if smoke: r['conclusion'] = 'smoke_only'
                report['results'][name] = r
        count = len(main) if main is not None else 0
        report.update(completed_groups=count, completed_hands=20*count,
            hands_per_matchup=2*count, elapsed_seconds=time.monotonic()-started)
        write_json(root/'report.json', report)
        render(root, report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'output'): p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--workers', type=int, default=WORKERS)
    p.add_argument('--max-seconds', type=float, default=EVALUATION_SECONDS)
    p.add_argument('--smoke', action='store_true')
    if run_evaluation(**vars(p.parse_args()))['status'] != 'COMPLETE': raise SystemExit(1)


if __name__ == '__main__': main()
