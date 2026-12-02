#!/usr/bin/env python3
"""Prepare independent Deep P104, Hybrid P80 or Sequential P56 +72-hour Batch jobs."""
import argparse
import json
from pathlib import Path

from launch_scaled_p56_continuation_batch import build_bundle as scaled_bundle, submit as _submit
from launch_sequential_continuation_batch import build_bundle as sequential_bundle

BASELINES = {'deep':104, 'hybrid':80, 'sequential':56}


def build_bundle(output, *, variant, run_name):
    if variant not in BASELINES:
        raise ValueError('Select deep, hybrid or sequential')
    hours = BASELINES[variant]
    if variant == 'sequential':
        return sequential_bundle(output, run_name=run_name, baseline_hours=hours)
    return scaled_bundle(output, variant=variant, run_name=run_name,
                         baseline_hours=hours, additional_hours=72)


def submit(output, *, variant):
    plan = json.loads((Path(output)/'launch.json').read_text())
    hours = BASELINES[variant]
    data = Path(__file__).resolve().parents[1]/'hulhe_escher/data'
    if variant == 'sequential':
        spec = json.loads((data/'sequential_p56_continuation_source.json').read_text())
    else:
        spec = json.loads((data/f'scaled_p{hours}_continuation_sources.json').read_text())[variant]
    if (plan.get('baseline') != spec or plan.get('additional_active_hours') != 72
            or plan.get('stage_count') != 12
            or plan.get('labels') != [f'P{hours+6*i}' for i in range(13)]):
        raise ValueError('Prepared bundle does not match this architecture and its 72-hour continuation')
    _submit(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=tuple(BASELINES), required=True)
    p.add_argument('--run-name')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--submit-prepared', action='store_true')
    args = p.parse_args()
    if args.submit_prepared:
        if args.run_name or args.execute:
            p.error('Use --submit-prepared with --variant and --output only')
        submit(args.output, variant=args.variant)
    else:
        if not args.run_name:
            p.error('Preparing requires --run-name')
        print(json.dumps(build_bundle(args.output, variant=args.variant, run_name=args.run_name), indent=2))
        if args.execute:
            submit(args.output, variant=args.variant)


if __name__ == '__main__':
    main()
