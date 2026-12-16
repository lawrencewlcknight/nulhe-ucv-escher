"""Predeclared paired-deal tests of fresh public supervision and historical Wide P32."""
import argparse
import json
from pathlib import Path
import time

from .benchmark import wait_policy
from .checkpointing import sha256_file
from .fo2_setup import verify_build
from .precision56_evaluate import panel
from .public_supervision_config import CHECKPOINT_HOURS, configuration, specification, EVALUATION_SEED
from .train import write_json


def comparisons():
    labels = [f'P{hour}' for hour in CHECKPOINT_HOURS]
    return [('P32-vs-Wide-P32', 'P32', 'Wide-P32', .025)] + [
        (f'{new}-vs-{old}', new, old, .01) for old, new in zip(labels, labels[1:])]


def run(root, *, workers=8, seconds=43200, smoke=False, output=None):
    if workers < 1 or seconds <= 0:
        raise ValueError('Workers and evaluation seconds must be positive')
    root = Path(root).resolve()
    output = Path(output).resolve() if output else root/'evaluation'
    training = json.loads((root/'scaling.json').read_text())
    labels = [f'P{hour}' for hour in CHECKPOINT_HOURS]
    if (training['status'] != 'TRAINING_COMPLETE' or not training.get('final_recovery_verified')
            or training.get('labels') != labels or bool(training['smoke']) != smoke
            or training['config'] != configuration(smoke)):
        raise ValueError('Require completed, restored public-supervision training contract')
    if not smoke and training['actual_active_seconds'] < CHECKPOINT_HOURS[-1]*3600:
        raise ValueError('Training stopped before P32')
    output.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic()+seconds
    specs = {}
    for label in labels:
        path, record = wait_policy(root, label, deadline)
        if (record['sha256'] != training['checkpoints'][label]['sha256']
                or bool(record.get('smoke')) != smoke):
            raise ValueError('Export differs from completed training identity')
        specs[label] = dict(kind='checkpoint', checkpoint=str(path), sha256=record['sha256'])
    sources = json.loads((root/'historical/sources.json').read_text())
    if bool(sources.get('smoke', False)) != smoke:
        raise ValueError('Historical source smoke mismatch')
    historical = root/'historical/Wide-P32.pkl'
    expected = sources['files']['Wide-P32.pkl']['sha256']
    if sha256_file(historical) != expected:
        raise ValueError('Historical policy hash mismatch')
    specs['Wide-P32'] = dict(kind='checkpoint', checkpoint=str(historical), sha256=expected)
    design = specification()
    report = dict(status='EVALUATING', smoke=smoke, head_to_head={},
        primary=design['primary'], primary_alpha=.025, secondary_family_size=5,
        secondary_alpha=.01, comparison_caveat=design['comparison_caveat'],
        checkpoint_hours=list(CHECKPOINT_HOURS))
    write_json(output/'design.json', report)

    def match(index, item, budget):
        if budget <= 0:
            raise TimeoutError('No time remains for declared comparison')
        name, a, b, alpha = item
        result = panel({k: specs[k] for k in (a, b)}, [('match', a, b, 1000)],
            {'match': 1.}, output/name, alpha=alpha, seed=EVALUATION_SEED+10*index,
            workers=workers, seconds=budget, smoke=smoke)
        report['head_to_head'][name] = result
        write_json(output/'report.json', report)

    try:
        all_matches = comparisons()
        match(0, all_matches[0], min(.2*seconds, deadline-time.monotonic()))
        assets = root/'fo2-assets'
        build = None if smoke else verify_build(assets)
        fo2_specs = dict(specs)
        fo2_specs['fo2'] = (dict(kind='check_call') if smoke
                            else dict(kind='fo2', assets=str(assets)))
        matchups = [(label, label, 'fo2', 10000+100*index)
                    for index, label in enumerate([*labels, 'Wide-P32'])]
        report['fo2'] = panel(fo2_specs, matchups, {'P32': 1., 'Wide-P32': -1.},
            output/'fo2', alpha=.025, seed=EVALUATION_SEED+10000, workers=workers,
            seconds=min(.4*seconds, deadline-time.monotonic()), smoke=smoke, descriptive=True)
        report['fo2'].update(build=build, opponent_variant=(
            'OFFLINE check/call smoke substitute' if smoke
            else 'Fell Omen 2, free-fold-to-check adaptation'))
        if not smoke and verify_build(assets) != build:
            raise ValueError('Fell Omen 2 assets changed during evaluation')
        write_json(output/'fo2/report.json', report['fo2'])
        write_json(output/'report.json', report)
        for index, item in enumerate(all_matches[1:], 1):
            match(index, item, (deadline-time.monotonic())/(len(all_matches)-index))
        report['status'] = ('COMPLETE' if report['fo2']['status'] == 'COMPLETE'
            and all(row['status'] == 'COMPLETE' for row in report['head_to_head'].values())
            else 'EVALUATION_INCOMPLETE')
    except Exception as exc:
        report.update(status='EVALUATION_ERROR', reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(output/'report.json', report)
    if report['status'] != 'COMPLETE':
        raise RuntimeError('Evaluation incomplete; retain training and rerun evaluation only')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seconds', type=float, default=43200)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', help='New directory for an evaluation-only retry')
    run(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
