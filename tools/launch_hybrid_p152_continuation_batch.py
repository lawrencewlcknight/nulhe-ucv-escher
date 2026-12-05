#!/usr/bin/env python3
"""Prepare Hybrid P152 to P224 as a Google Batch continuation; submission is explicit."""
import argparse
import json
from pathlib import Path

from launch_scaled_p56_continuation_batch import build_bundle as _build_bundle, submit as _submit


def build_bundle(output, *, run_name):
    return _build_bundle(output, variant='hybrid', run_name=run_name, baseline_hours=152, additional_hours=72)


def submit(output):
    plan = json.loads((Path(output)/'launch.json').read_text())
    expected = json.loads((Path(__file__).resolve().parents[1]/
        'hulhe_escher/data/scaled_p152_continuation_sources.json').read_text())['hybrid']
    if plan.get('baseline') != expected:
        raise ValueError('Prepare a new Hybrid P152 plus72 bundle; source identity must match')
    if (plan.get('variant'), plan.get('additional_active_hours'), plan.get('stage_count'),
            plan.get('labels')) != ('hybrid', 72, 12, [f'P{152+6*i}' for i in range(13)]):
        raise ValueError('Prepare a new Hybrid P152 plus72 bundle; the baseline and duration must match')
    _submit(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--submit-prepared', action='store_true')
    args = parser.parse_args()
    if args.submit_prepared:
        if args.run_name or args.execute:
            parser.error('Use --submit-prepared with --output only')
        submit(args.output)
    else:
        if not args.run_name:
            parser.error('Preparing requires --run-name')
        print(json.dumps(build_bundle(args.output, run_name=args.run_name), indent=2))
        if args.execute:
            submit(args.output)


if __name__ == '__main__':
    main()
