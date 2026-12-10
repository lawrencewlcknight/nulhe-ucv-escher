#!/usr/bin/env python3
"""Prepare the 32-hour Wide Precision/ReBeL experiment; submission is explicit."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from batch_runtime import bootstrap, job_spec, PYTHON_IMAGE, VM_IMAGE
from launch_learning_check import source_archive
from launch_scaling_batch import submit as submit_bundle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hulhe_escher.rebel32_config import specification, PREFIX, BUCKET, JOB_HOURS


def build_bundle(output, *, run_name):
    if not re.fullmatch(r'[a-z][a-z0-9-]{1,61}[a-z0-9]', run_name) or not run_name.startswith(PREFIX):
        raise ValueError('Use a fresh Batch job name beginning '+PREFIX)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    uri = BUCKET+'/'+run_name
    source_archive(Path(__file__).resolve().parents[1], output/'source.tar.gz')
    digest = hashlib.sha256((output/'source.tar.gz').read_bytes()).hexdigest()
    script = bootstrap(['python', '-m', 'hulhe_escher.rebel32_experiment', '--output',
                        '/workspace/rebel32', '--upload-uri', uri], uri, digest)
    job = job_spec(script, 'fhp-escher-runner@clever-overview-399515.iam.gserviceaccount.com',
                   boot_disk_gb=200, max_run_seconds=JOB_HOURS*3600,
                   labels=dict(experiment='hulhe-wide-rebel32', sampler='objective-mass'))
    plan = dict(specification(), job_name=run_name, project='clever-overview-399515',
                region='europe-west1', uri=uri, source_sha256=digest, machine='c4-standard-16',
                collection_workers=8, search_workers=8, training_threads=8,
                python_container=PYTHON_IMAGE, vm_image=VM_IMAGE)
    job_text = json.dumps(job, indent=2)+'\n'
    plan['job_sha256'] = hashlib.sha256(job_text.encode()).hexdigest()
    for name, value in [('launch.json', plan), ('scaling-config.json', plan['baseline'])]:
        (output/name).write_text(json.dumps(value, indent=2)+'\n')
    (output/'job.json').write_text(job_text)
    (output/'batch.sh').write_text(script)
    return plan


def submit(output):
    output = Path(output).resolve()
    plan = json.loads((output/'launch.json').read_text())
    if (not re.fullmatch(re.escape(PREFIX)+r'[a-z0-9-]+', plan['job_name'])
            or plan['uri'] != BUCKET+'/'+plan['job_name']
            or any(plan.get(key) != value for key, value in specification().items())
            or json.loads((output/'scaling-config.json').read_text()) != specification()['baseline']):
        raise ValueError('Prepared bundle differs from the locked ReBeL32 protocol')
    if hashlib.sha256((output/'job.json').read_bytes()).hexdigest() != plan['job_sha256']:
        raise ValueError('Prepared job checksum mismatch')
    submit_bundle(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--run-name')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--submit-prepared', action='store_true')
    args = p.parse_args()
    if args.submit_prepared:
        if args.execute or args.run_name:
            p.error('--submit-prepared requires only --output')
        submit(args.output)
    else:
        if not args.run_name:
            p.error('--run-name is required')
        print(json.dumps(build_bundle(args.output, run_name=args.run_name), indent=2))
        if args.execute:
            submit(args.output)


if __name__ == '__main__':
    main()
