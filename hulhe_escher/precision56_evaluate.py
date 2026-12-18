"""Two primary tests, adjusted secondary comparisons, and shared-deal FO2 scores."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np

from .benchmark import wait_policy
from .checkpointing import sha256_file
from .evaluation_stats import estimate, sample_plan
from .fo2_setup import verify_build
from .learning_evaluate import initialise, collect
from .precision56_config import CHECKPOINT_HOURS, configuration, specification, NETWORKS
from .train import write_json


def observations(rows, coefficients):
    return np.asarray([sum(weight*r[label]['mean_bb'] for label, weight in coefficients.items())
                       for r in rows], float)


def panel(specs, matchups, coefficients, output, *, alpha, seed, workers, seconds,
          smoke=False, descriptive=False):
    """Freeze pilot-planned size; never shrink a sample to fit remaining runtime."""
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    if seconds is not None and (not np.isfinite(seconds) or seconds <= 0):
        raise ValueError('Evaluation seconds must be positive and finite or None')
    deadline = None if seconds is None else time.monotonic()+seconds
    pilot_count, minimum, maximum = (4, 8, 8) if smoke else (10000, 100000, 1000000)
    report = dict(status='STARTING', result=None, smoke=smoke)
    write_json(output/'design.json', dict(policies=specs, matchups=matchups,
        contrast=coefficients, alpha=alpha, pilot_seed=seed, confirmation_seed=seed+1,
        pilot_pairs=pilot_count, minimum=minimum, maximum=maximum, workers=workers,
        wall_seconds=seconds, sample_completion_required=seconds is None,
        inference_scope='Fixed trained policies; not training-seed uncertainty',
        unit='Per-deal contrast of seat-swapped pair averages, in big blinds'))
    main = []
    try:
        with mp.get_context('spawn').Pool(workers, initializer=initialise, initargs=(specs,)) as pool:
            started = time.monotonic()
            pilot = collect(pool, count=pilot_count, seed=seed, matchups=matchups,
                path=output/'pilot.jsonl', deadline=deadline, workers=workers)
            if len(pilot) != pilot_count:
                raise TimeoutError('Incomplete pilot')
            rate = pilot_count/(time.monotonic()-started)
            plan = sample_plan(observations(pilot, coefficients), minimum=minimum,
                maximum=maximum, effect_bb100=2., alpha=alpha)
            plan.update(pilot_excluded=True, pilot_groups_per_second=rate,
                expected_confirmation_seconds=plan['selected']/rate,
                sample_not_reduced_for_runtime=True)
            plan['full_selected_sample_fits'] = (True if deadline is None else
                plan['selected']/rate <= .8*max(0, deadline-time.monotonic()))
            report['plan'] = plan
            write_json(output/'plan.json', plan)
            if not plan['full_selected_sample_fits']:
                report['status'] = 'INSUFFICIENT_TIME_FOR_PLANNED_SAMPLE'
            else:
                collect(pool, count=plan['selected'], seed=seed+1, matchups=matchups,
                    path=output/'confirmatory.jsonl', deadline=deadline, workers=workers, rows=main)
                report['status'] = 'COMPLETE' if len(main)==plan['selected'] else 'INCOMPLETE'
    except Exception as exc:
        report.update(status='EVALUATION_ERROR', reason=f'{type(exc).__name__}: {exc}')
    finally:
        if len(main)>=2:
            report['result'] = estimate(observations(main, coefficients), alpha=alpha,
                                       complete=report['status']=='COMPLETE' and not smoke)
            if smoke:
                report['result'].update(confirmatory=False, conclusion='smoke_only')
            if descriptive:
                report['estimates'] = {}
                for label, *_ in matchups:
                    result = estimate(observations(main, {label: 1.}), complete=False)
                    result.update(confirmatory=False, conclusion='descriptive')
                    report['estimates'][label] = result
        report['completed_groups'] = len(main)
        report['completed_hands'] = 2*len(matchups)*len(main)
        report['adaptations'] = {name: sum(r[name]['adaptations'] for r in main)
                                 for name, *_ in matchups}
        write_json(output/'report.json', report)
    return report


def comparisons(network='standard'):
    design=specification(network)
    alpha=design['secondary_alpha']
    labels = [f'P{h}' for h in CHECKPOINT_HOURS]
    result = [('P56-vs-Historical-P56', [('P56', 'Historical-P56')], .025)]
    result += [(b+'-vs-'+a, [(b, a)], alpha) for a,b in zip(labels, labels[1:])]
    for label in labels[:-1]:
        opponents = (['Historical-P32-1701', 'Historical-P32-1702'] if label=='P32'
                     else ['Historical-'+label])
        result.append((label+'-vs-Historical-'+label, [(label,b) for b in opponents], alpha))
    result.append(('P56-vs-Wide-P56', [('P56','Wide-P56')], alpha))
    if network=='wide':
        result.append(('P56-vs-Precision-Standard-P56', [('P56','Precision-Standard-P56')], alpha))
    return result


def run(root, *, workers=8, seconds=72000, smoke=False, output=None, network='standard'):
    design=specification(network)
    if workers < 1 or seconds <= 0:
        raise ValueError('Workers and evaluation seconds must be positive')
    root = Path(root).resolve()
    output = Path(output).resolve() if output else root/'evaluation'
    output.mkdir(parents=True, exist_ok=False)
    training = json.loads((root/'scaling.json').read_text())
    labels = [f'P{h}' for h in CHECKPOINT_HOURS]
    if (training['status']!='TRAINING_COMPLETE' or not training.get('final_recovery_verified')
            or training.get('labels')!=labels or bool(training['smoke'])!=smoke
            or training['config']!=configuration(smoke,network=network)):
        raise ValueError('Require the completed, restored precision56 training contract')
    if not smoke and training['actual_active_seconds'] < 56*3600:
        raise ValueError('Training stopped before P56')
    deadline = time.monotonic()+seconds
    specs = {}
    for label in labels:
        path, record = wait_policy(root, label, deadline)
        if record['sha256'] != training['checkpoints'][label]['sha256'] or bool(record.get('smoke')) != smoke:
            raise ValueError('Export differs from completed training identity')
        specs[label] = dict(kind='checkpoint', checkpoint=str(path), sha256=record['sha256'])
    sources = json.loads((root/'historical/sources.json').read_text())
    for label, row in sources['policies'].items():
        path = root/'historical'/(label+'.pkl')
        if sha256_file(path) != row['sha256']:
            raise ValueError('Historical policy hash mismatch: '+label)
        specs[label] = dict(kind='checkpoint', checkpoint=str(path), sha256=row['sha256'])
    if bool(sources.get('smoke', False)) != smoke:
        raise ValueError('Historical source smoke mismatch')
    report = dict(status='EVALUATING', smoke=smoke, network=network, head_to_head={},
        primary=['P56-vs-Historical-P56','P56-minus-Historical-P56-vs-FO2'],
        primary_alpha=.025, secondary_family_size=design['secondary_family_size'],
        secondary_alpha=design['secondary_alpha'],
        comparison_caveat=design['comparison_caveat'], checkpoint_hours=list(CHECKPOINT_HOURS))
    write_json(output/'design.json', report)
    def match(index, item, budget):
        name, legs, alpha = item
        ms = [(f'leg{i}', a, b, 1000+100*i) for i,(a,b) in enumerate(legs)]
        needed = {x for a,b in legs for x in (a,b)}
        result = panel({k:specs[k] for k in needed}, ms,
            {name:1/len(ms) for name,*_ in ms}, output/name, alpha=alpha,
            seed=design['evaluation_seed']+index*10, workers=workers, seconds=budget, smoke=smoke)
        report['head_to_head'][name]=result
        write_json(output/'report.json', report)
        return result
    try:
        # Primary tests get protected budgets before the secondary learning curve.
        all_matches = comparisons(network)
        match(0, all_matches[0], min(.12*seconds, deadline-time.monotonic()))
        assets = root/'fo2-assets'
        build = verify_build(assets) if not smoke else None
        fo2_specs = {k:specs[k] for k in [*labels,'Historical-P56']}
        fo2_specs['fo2'] = dict(kind='check_call') if smoke else dict(kind='fo2', assets=str(assets))
        ms = [(k,k,'fo2',10000+100*i) for i,k in enumerate([*labels,'Historical-P56'])]
        report['fo2'] = panel(fo2_specs, ms, {'P56':1.,'Historical-P56':-1.},
            output/'fo2', alpha=.025, seed=design['evaluation_seed']+10000, workers=workers,
            seconds=min(.4*seconds, deadline-time.monotonic()), smoke=smoke, descriptive=True)
        report['fo2']['opponent_variant'] = 'OFFLINE check/call' if smoke else 'Fell Omen 2, free-fold-to-check adaptation'
        report['fo2']['build'] = build
        if not smoke and verify_build(assets)!=build:
            raise ValueError('Fell Omen 2 assets changed during evaluation')
        write_json(output/'fo2/report.json', report['fo2'])
        write_json(output/'report.json', report)
        for i,item in enumerate(all_matches[1:],1):
            match(i, item, (deadline-time.monotonic())/(len(all_matches)-i))
        report['status'] = ('COMPLETE' if report['fo2']['status']=='COMPLETE' and
                            all(x['status']=='COMPLETE' for x in report['head_to_head'].values())
                            else 'EVALUATION_INCOMPLETE')
    except Exception as exc:
        report.update(status='EVALUATION_ERROR', reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(output/'report.json', report)
    if report['status']!='COMPLETE':
        raise RuntimeError('Evaluation incomplete; preserve training and rerun evaluation only')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--seconds',type=float,default=72000);p.add_argument('--smoke',action='store_true')
    p.add_argument('--output',help='Fresh evaluation-only directory; defaults to ROOT/evaluation')
    p.add_argument('--network',choices=NETWORKS,default='standard')
    run(**vars(p.parse_args()))


if __name__=='__main__': main()
