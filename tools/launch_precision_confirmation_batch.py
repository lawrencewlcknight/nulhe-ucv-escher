#!/usr/bin/env python3
"""Prepare the frozen P128 target-precision confirmation; submit only with --execute."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from batch_runtime import bootstrap, job_spec
from launch_learning_check import source_archive
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hulhe_escher.precision_confirmation_protocol import BUCKET, specification, validate_output_uri


def build_bundle(output, *, run_name, project='clever-overview-399515', region='europe-west1',
                 bucket=BUCKET, service_account='fhp-escher-runner@clever-overview-399515.iam.gserviceaccount.com'):
    if not re.fullmatch(r'[a-z][a-z0-9-]{1,61}[a-z0-9]', run_name):
        raise ValueError('Invalid Batch name')
    if not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+(?:/[a-zA-Z0-9_./-]+)?', bucket):
        raise ValueError('Invalid Cloud Storage URI')
    uri = bucket.rstrip('/')+'/'+run_name
    validate_output_uri(uri)
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    source_archive(Path(__file__).resolve().parents[1], output/'source.tar.gz')
    digest = hashlib.sha256((output/'source.tar.gz').read_bytes()).hexdigest()
    command = ['python', '-m', 'hulhe_escher.precision_confirmation_cloud',
               '--workspace', '/workspace/precision-confirmation', '--output-uri', uri]
    script = bootstrap(command, uri, digest)
    job = job_spec(script, service_account, boot_disk_gb=100, max_run_seconds=6*3600,
                   labels=dict(experiment='hulhe-precision-confirmation', checkpoint='p128'))
    plan = dict(**specification(), job_name=run_name, uri=uri, project=project, region=region,
        source_sha256=digest, machine='c4-standard-16', workers=8, torch_threads_per_worker=1,
        max_task_hours=6, audit_stage_hours=5.5, automatic_retries=0,
        metadata_only_download=True, planning_runtime_hours=[2, 4])
    plan['commands'] = [['gcloud', 'storage', 'cp', '--if-generation-match=0', str(output/name), uri+'/'+name]
                        for name in ('source.tar.gz', 'launch.json', 'job.json')]
    plan['commands'].append(['gcloud', 'batch', 'jobs', 'submit', run_name, '--project', project,
                             '--location', region, '--config', str(output/'job.json')])
    for name, data in [('launch.json', plan), ('job.json', job)]:
        (output/name).write_text(json.dumps(data, indent=2)+'\n')
    (output/'batch.sh').write_text(script)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--project', default='clever-overview-399515')
    parser.add_argument('--region', default='europe-west1')
    parser.add_argument('--bucket', default=BUCKET)
    parser.add_argument('--service-account', default='fhp-escher-runner@clever-overview-399515.iam.gserviceaccount.com')
    parser.add_argument('--execute', action='store_true')
    args = vars(parser.parse_args(argv)); execute = args.pop('execute')
    plan = build_bundle(**args)
    print(json.dumps(plan, indent=2))
    if execute:
        for command in plan['commands']:
            subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
