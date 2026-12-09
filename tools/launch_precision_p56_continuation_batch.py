#!/usr/bin/env python3
"""Prepare Precision P56 plus 72 hours; submit only with an explicit launch flag."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from batch_runtime import bootstrap, job_spec, PYTHON_IMAGE, VM_IMAGE
from launch_learning_check import source_archive

REPO = Path(__file__).resolve().parents[1]
SOURCES = REPO/'hulhe_escher/data/precision_p56_continuation_source.json'
PROJECT = 'clever-overview-399515'
REGION = 'europe-west1'
BUCKET = f'gs://{PROJECT}-fhp-escher-results/hulhe'
SERVICE_ACCOUNT = f'fhp-escher-runner@{PROJECT}.iam.gserviceaccount.com'


def artifacts(run_name, digest):
    if (not re.fullmatch(r'hulhe-precision-p56-plus72-[a-z0-9-]+', run_name)
            or len(run_name) > 63 or run_name.endswith('-')):
        raise ValueError('Use a new hulhe-precision-p56-plus72-... Batch job name, at most 63 characters')
    spec = json.loads(SOURCES.read_text())
    uri = BUCKET+'/'+run_name
    if any(uri == s or uri.startswith(s+'/') or s.startswith(uri+'/') for s in spec['protected_source_uris']):
        raise ValueError('Continuation requires an independent output prefix')
    command = ['python', '-m', 'hulhe_escher.continuation_cloud',
        '--workspace', '/workspace/continuation', '--source-uri', spec['source_uri'],
        '--output-uri', uri, '--expected-baseline-sha256', spec['policy_sha256'],
        '--baseline-hours', '56', '--stage-count', '12',
        '--training-wall-seconds', '324000', '--evaluation-wall-seconds', '64800',
        '--primary-minimum', '100000', '--primary-effect-bb100', '2.0',
        '--require-corrected-sampler', '--precision-source']
    script = bootstrap(command, uri, digest)
    job = job_spec(script, SERVICE_ACCOUNT, boot_disk_gb=200, max_run_seconds=396000,
        labels=dict(experiment='hulhe-precision-p56-plus72', sampler='objective-mass'))
    plan = dict(job_name=run_name, project=PROJECT, region=REGION, uri=uri,
        variant='precision', source_sha256=digest, baseline=spec,
        machine='c4-standard-16', collection_workers=8, training_threads=8, evaluation_workers=8,
        labels=[f'P{56+6*i}' for i in range(13)], additional_active_hours=72, stage_hours=6, stage_count=12,
        initialization='Resume full Precision P56 using its unchanged archived trainer, models, replay, optimizers and RNGs.',
        policy_replay_capacity=4000000, policy_group_sampling='objective_mass',
        regret_target_estimator='precision_combined_v1',
        source_modified=False, config_changed=False, verify_each_stage=True,
        training_wall_hours=90, evaluation_wall_hours=18, max_job_hours=110, automatic_retries=0,
        primary='Precision P128 versus its own P56; alpha .05',
        secondary='12 adjacent comparisons and 12 paired Fell Omen 2 improvements from P56; alpha .05/24, gated by primary success.',
        pilot_pairs=10000, minimum_pairs=100000, maximum_pairs=1000000,
        effect_bb100=2., target_power=.8, evaluation_seed_offset=spec['evaluation_seed_offset'],
        absolute_fo2_scores='Descriptive scores for all 13 policies on shared duplicate deals',
        training_seed=20261115, recovery_wall_hours=6, recovery_skip_recent_hours=1,
        python_container=PYTHON_IMAGE, vm_image=VM_IMAGE,
        cleanup='Batch releases VM/disk; source stays unchanged; new policies, latest full recovery and analytical reports remain in GCS.')
    return plan, job, script


def build_bundle(output, *, run_name):
    artifacts(run_name, '0'*64)  # Validate before creating a local bundle.
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_archive(REPO, output/'source.tar.gz')
    digest = hashlib.sha256((output/'source.tar.gz').read_bytes()).hexdigest()
    plan, job, script = artifacts(run_name, digest)
    for name, value in [('launch.json', plan), ('job.json', job)]:
        (output/name).write_text(json.dumps(value, indent=2)+'\n')
    (output/'batch.sh').write_text(script)
    return plan


def submit(output):
    output = Path(output).resolve()
    plan = json.loads((output/'launch.json').read_text())
    digest = hashlib.sha256((output/'source.tar.gz').read_bytes()).hexdigest()
    expected_plan, expected_job, expected_script = artifacts(plan['job_name'], digest)
    if (plan != expected_plan or json.loads((output/'job.json').read_text()) != expected_job
            or (output/'batch.sh').read_text() != expected_script):
        raise ValueError('Prepared Precision continuation bundle differs; prepare a new bundle')
    # Claim a fresh cloud prefix before uploading anything or starting paid work.
    for name in ('launch.json', 'source.tar.gz', 'job.json'):
        subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                        str(output/name), plan['uri']+'/'+name], check=True)
    subprocess.run(['gcloud', 'batch', 'jobs', 'submit', plan['job_name'],
        '--project', plan['project'], '--location', plan['region'],
        '--config', str(output/'job.json')], check=True)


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
