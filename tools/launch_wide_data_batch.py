#!/usr/bin/env python3
"""Prepare either fresh wide 48-hour data-budget Batch job; submission is explicit."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from batch_runtime import bootstrap, job_spec, PYTHON_IMAGE, VM_IMAGE
from launch_learning_check import source_archive
from launch_scaling_batch import submit as submit_scaling

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hulhe_escher.wide_data_config import ARMS, JOB_HOURS, specification


def build_bundle(output, *, arm, run_name):
    plan = specification(arm)
    if not re.fullmatch(r'[a-z][a-z0-9-]{1,61}[a-z0-9]', run_name):
        raise ValueError('Invalid Batch job name')
    prefix = 'hulhe-wide-data48-' if arm == 'more_data' else 'hulhe-wide-batch48-'
    if not run_name.startswith(prefix):
        raise ValueError(f'Use a new run name starting with {prefix}')
    uri = 'gs://clever-overview-399515-fhp-escher-results/hulhe/'+run_name
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_archive(Path(__file__).resolve().parents[1], output/'source.tar.gz')
    digest = hashlib.sha256((output/'source.tar.gz').read_bytes()).hexdigest()
    command = ['python', '-m', 'hulhe_escher.wide_data_experiment',
               '--output', '/workspace/wide-data', '--arm', arm, '--upload-uri', uri]
    script = bootstrap(command, uri, digest)
    job = job_spec(script, 'fhp-escher-runner@clever-overview-399515.iam.gserviceaccount.com',
        boot_disk_gb=200, max_run_seconds=JOB_HOURS*3600,
        labels=dict(experiment=prefix.rstrip('-'), sampler='objective-mass', arm=arm.replace('_', '-')))
    plan.update(job_name=run_name, project='clever-overview-399515', region='europe-west1', uri=uri,
        source_sha256=digest, machine='c4-standard-16', collection_workers=8, training_threads=8,
        automatic_retries=0, recovery_wall_hours=6, recovery_skip_recent_hours=1,
        memory_headroom_required='max(8 GiB, 12% of host RAM); no automatic upsizing',
        python_container=PYTHON_IMAGE, vm_image=VM_IMAGE,
        cleanup='Batch releases VM/disk; all playable policies and latest full recovery remain in GCS.')
    for name, data in [('launch.json', plan), ('job.json', job), ('scaling-config.json', plan['config'])]:
        (output/name).write_text(json.dumps(data, indent=2)+'\n')
    (output/'batch.sh').write_text(script)
    return plan


def submit(output):
    output = Path(output)
    plan = json.loads((output/'launch.json').read_text())
    expected = specification(plan['arm'])
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError('Prepared experiment differs from the fixed 48-hour contract')
    if json.loads((output/'scaling-config.json').read_text()) != expected['config']:
        raise ValueError('Prepared configuration mismatch')
    submit_scaling(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--run-name')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--submit-prepared', action='store_true')
    args = parser.parse_args()
    if args.submit_prepared:
        if args.arm or args.run_name or args.execute:
            parser.error('Use --submit-prepared with --output only')
        submit(args.output)
    else:
        if not args.arm or not args.run_name:
            parser.error('Preparing requires --arm and --run-name')
        print(json.dumps(build_bundle(args.output, arm=args.arm, run_name=args.run_name), indent=2))
        if args.execute:
            submit(args.output)


if __name__ == '__main__':
    main()
