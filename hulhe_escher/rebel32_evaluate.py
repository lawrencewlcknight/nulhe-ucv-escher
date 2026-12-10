"""Predeclared duplicate-deal evaluation of learned public-belief policies."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time

from .checkpointing import sha256_file
from .evaluation_stats import estimate, sample_plan
from .fo2_setup import verify_build
from .learning_evaluate import initialise, collect
from .rebel32_config import specification, CHECKPOINT_HOURS
from .train import write_json


def comparisons():
    labels = [f'P{h}' for h in CHECKPOINT_HOURS]
    return [('P32-vs-UCV-P32', 'P32', 'UCV-P32', .05), ('P32-vs-FO2', 'P32', 'FO2', .05/11)] + [
        (f'{b}-vs-{a}', b, a, .05/11) for a, b in zip(labels, labels[1:])] + [
        (f'{label}-vs-FO2', label, 'FO2', .05/11) for label in reversed(labels[:-1])]


def panel(specs, a, b, output, *, seed, alpha, workers, seconds, smoke=False):
    output.mkdir(parents=True, exist_ok=False)
    design = specification(smoke=smoke)
    pilot_n, minimum, maximum = (4, 8, 8) if smoke else (
        design['pilot_pairs'], design['minimum_pairs'], design['maximum_pairs'])
    write_json(output/'design.json', dict(policies=specs, a=a, b=b, pilot_seed=seed,
        confirmation_seed=seed+1, pilot_pairs=pilot_n, minimum_pairs=minimum, maximum_pairs=maximum,
        effect_bb100=design['effect_bb100'], alpha=alpha, power=.8, workers=workers,
        interval_unit='Independent duplicate-deal group average; both seats swapped',
        policy_kind='Learned policy; no online search', smoke=smoke))
    report = dict(status='STARTING', result=None, smoke=smoke)
    deadline = time.monotonic()+seconds
    main = []
    try:
        with mp.get_context('spawn').Pool(workers, initializer=initialise, initargs=(specs,)) as pool:
            started = time.monotonic()
            pilot = collect(pool, count=pilot_n, seed=seed, matchups=[('score', a, b, 0)],
                            path=output/'pilot.jsonl', deadline=deadline, workers=workers)
            if len(pilot) != pilot_n:
                report['status'] = 'INCOMPLETE_PILOT'
            else:
                rate = pilot_n/(time.monotonic()-started)
                plan = sample_plan([r['score']['mean_bb'] for r in pilot], minimum=minimum,
                                   maximum=maximum, effect_bb100=design['effect_bb100'], alpha=alpha)
                plan.update(pilot_excluded=True, pilot_pairs_per_second=rate,
                            full_selected_sample_fits=plan['selected']/rate <= .8*max(0, deadline-time.monotonic()),
                            expected_confirmation_seconds=plan['selected']/rate,
                            sample_not_reduced_for_runtime=True)
                report['plan'] = plan
                write_json(output/'plan.json', plan)
                if not plan['full_selected_sample_fits']:
                    report['status'] = 'INSUFFICIENT_TIME_FOR_PLANNED_SAMPLE'
                else:
                    collect(pool, count=plan['selected'], seed=seed+1, matchups=[('score', a, b, 0)],
                            path=output/'confirmation.jsonl', deadline=deadline, workers=workers, rows=main)
                    report['status'] = 'COMPLETE' if len(main) == plan['selected'] else 'INCOMPLETE'
    except Exception as exc:
        report.update(status='EVALUATION_ERROR', reason=f'{type(exc).__name__}: {exc}')
    finally:
        if len(main) >= 2:
            report['result'] = estimate([r['score']['mean_bb'] for r in main], alpha=alpha,
                                        complete=report['status'] == 'COMPLETE' and not smoke)
            if smoke:
                report['result'].update(confirmatory=False, conclusion='smoke_only')
        report.update(completed_groups=len(main), completed_hands=2*len(main))
        write_json(output/'report.json', report)
    return report


def run(root, *, workers=8, seconds=72000, smoke=False, output=None):
    root = Path(root).resolve()
    output = Path(output).resolve() if output else root/'evaluation'
    output.mkdir(parents=True, exist_ok=False)
    completed = json.loads((root/'experiment.json').read_text())
    if not completed.get('training_complete') or completed['smoke'] != smoke:
        raise ValueError('Require completed and verified joint-training checkpoints')
    specs = {}
    for hour in CHECKPOINT_HOURS:
        label = f'P{hour}'
        record = json.loads((root/'training'/f'{label}.json').read_text())
        for name, suffix, key, kind in [(label, 'rebel.pt', 'rebel_sha256', 'rebel_public'),
                                      ('UCV-'+label, 'ucv.pkl', 'ucv_sha256', 'checkpoint')]:
            path = root/'training'/f'{label}.{suffix}'
            if sha256_file(path) != record[key] or bool(record['smoke']) != smoke:
                raise ValueError('Checkpoint identity differs from training record')
            specs[name] = dict(kind=kind, checkpoint=str(path), sha256=record[key])
    build = None if smoke else verify_build(root/'fo2-assets')
    specs['FO2'] = dict(kind='check_call') if smoke else dict(kind='fo2', assets=str(root/'fo2-assets'))
    report = dict(status='EVALUATING', primary='P32-vs-UCV-P32', tests={}, smoke=smoke,
                  fo2_build=build, caveats=specification()['caveats'])
    deadline = time.monotonic()+seconds
    cases = comparisons()
    try:
        for index, (name, a, b, alpha) in enumerate(cases):
            remaining = deadline-time.monotonic()
            # Protect the primary test; then P32 FO2 and the learning curve.
            budget = seconds*.5 if index == 0 else max(.001, remaining/(len(cases)-index))
            if remaining <= 1:
                report['tests'][name] = dict(status='NOT_STARTED_TIME_LIMIT')
            else:
                report['tests'][name] = panel({k: specs[k] for k in (a, b)}, a, b, output/name,
                    seed=specification()['evaluation_seed']+index*10, alpha=alpha, workers=workers,
                    seconds=min(budget, remaining), smoke=smoke)
            write_json(output/'report.json', report)
        if not smoke and verify_build(root/'fo2-assets') != build:
            raise ValueError('FO2 assets changed during evaluation')
        report['status'] = ('COMPLETE' if all(v['status'] == 'COMPLETE' for v in report['tests'].values())
                            else 'EVALUATION_INCOMPLETE')
    finally:
        write_json(output/'report.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seconds', type=float, default=72000)
    p.add_argument('--smoke', action='store_true')
    args = vars(p.parse_args())
    if args['workers'] < 1 or args['seconds'] <= 0:
        p.error('Positive workers and seconds required')
    result = run(**args)
    if result['status'] != 'COMPLETE':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
