#!/usr/bin/env python3
"""Prepare public-reuse32; only explicit submission requests paid compute."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

from batch_runtime import bootstrap, job_spec, PYTHON_IMAGE, VM_IMAGE
from launch_learning_check import source_archive
from launch_p14_rebel_comparison import _validate_destination, verify_cloud_destination

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from hulhe_escher.public_reuse_config import (PROJECT, REGION, BUCKET, SERVICE_ACCOUNT,
    PREFIX, specification, source_spec)
from hulhe_escher.public_reuse_experiment import validate_output

PROTOCOL_MEMBER = 'hulhe_escher/public_reuse_config.py'
SOURCES_MEMBER = 'hulhe_escher/data/scaling_corrected_sources.json'


def _json(value):
    return json.dumps(value, indent=2)+'\n'


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _bundle_values(*, run_name, project, region, bucket, service_account, digest):
    _validate_destination(project, region, service_account, run_name)
    if (project, region, bucket.rstrip('/'), service_account) != (PROJECT, REGION, BUCKET, SERVICE_ACCOUNT):
        raise ValueError('PUBLIC REUSE fixes the declared project, region, bucket and service account')
    if not run_name.startswith(PREFIX):
        raise ValueError('Use a new Batch job name beginning '+PREFIX)
    uri = validate_output(bucket.rstrip('/')+'/'+run_name)
    design = specification()
    command = ['python', '-m', 'hulhe_escher.public_reuse_experiment',
               '--output', '/workspace/public-reuse32', '--upload-uri', uri]
    script = bootstrap(command, uri, digest)
    job = job_spec(script, service_account, boot_disk_gb=200,
        max_run_seconds=None,
        labels=dict(experiment='hulhe-public-reuse32', sampler='objective-mass'))
    # One all-hand trajectory can exceed the legacy 128 MiB object store.
    # This supports the production 2 GiB Ray store without /tmp fallback.
    job['taskGroups'][0]['taskSpec']['runnables'][0]['container']['options'] = '--shm-size=4g'
    job['allocationPolicy']['location'] = {'allowedLocations': ['regions/'+region]}
    plan = dict(schema_version=1, job_name=run_name, project=project, region=region,
        bucket=bucket.rstrip('/'), service_account=service_account, uri=uri,
        source_sha256=digest, sources=source_spec(), specification=design,
        config=design['config'], machine=design['machine'], collection_workers=8,
        training_threads=8, boot_disk_gb=200, python_container=PYTHON_IMAGE, vm_image=VM_IMAGE,
        ray_object_store_bytes=2*1024**3, container_shared_memory_gib=4,
        active_training_hours=32, checkpoint_hours=design['checkpoint_hours'],
        max_task_seconds=None, automatic_retries=0,
        source_staging='Submitter copies only pinned historical Wide P32 and provenance into this run',
        cleanup='Batch releases VM and disk; all playable policies and latest verified full recovery remain in GCS')
    plan['job_sha256'] = hashlib.sha256(_json(job).encode()).hexdigest()
    return plan, job, script


def build_bundle(output, *, run_name, project=PROJECT, region=REGION,
                 bucket=BUCKET, service_account=SERVICE_ACCOUNT):
    options = dict(run_name=run_name, project=project, region=region,
                   bucket=bucket, service_account=service_account)
    _bundle_values(**options, digest='0'*64)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_archive(REPO, output/'source.tar.gz')
    plan, job, script = _bundle_values(**options, digest=_sha(output/'source.tar.gz'))
    (output/'launch.json').write_text(_json(plan))
    (output/'launch.sha256').write_text(_sha(output/'launch.json')+'\n')
    (output/'job.json').write_text(_json(job))
    (output/'scaling-config.json').write_text(_json(plan['config']))
    (output/'batch.sh').write_text(script)
    return plan


def validate_prepared(output):
    output = Path(output).resolve()
    if _sha(output/'launch.json') != (output/'launch.sha256').read_text().strip():
        raise ValueError('Prepared launch plan hash mismatch')
    plan = json.loads((output/'launch.json').read_text())
    if _sha(output/'source.tar.gz') != plan['source_sha256']:
        raise ValueError('Prepared source archive hash mismatch')
    if _sha(output/'job.json') != plan['job_sha256']:
        raise ValueError('Prepared job hash mismatch')
    with tarfile.open(output/'source.tar.gz') as archive:
        for member in (PROTOCOL_MEMBER, SOURCES_MEMBER):
            if archive.extractfile(member).read() != (REPO/member).read_bytes():
                raise ValueError('Prepared protocol/source pins differ from current files; prepare a new bundle')
    expected_plan, expected_job, expected_script = _bundle_values(
        run_name=plan['job_name'], project=plan['project'], region=plan['region'],
        bucket=plan['bucket'], service_account=plan['service_account'], digest=plan['source_sha256'])
    if plan != expected_plan or json.loads((output/'job.json').read_text()) != expected_job:
        raise ValueError('Prepared settings differ from the fixed public-reuse protocol')
    if json.loads((output/'scaling-config.json').read_text()) != expected_plan['config']:
        raise ValueError('Prepared training configuration differs from fixed protocol')
    if (output/'batch.sh').read_text() != expected_script:
        raise ValueError('Prepared bootstrap differs from its pinned job script')
    return plan


def submit(output):
    output = Path(output).resolve()
    plan = validate_prepared(output)
    verify_cloud_destination(plan, artifact_description='a historical policy, analysis and verified training recoveries')
    subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                    str(output/'launch.json'), plan['uri']+'/launch.json'], check=True)
    # Staging uses the submitter identity; runtime never needs old-project IAM.
    for name, record in plan['sources']['files'].items():
        subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                        record['uri'], plan['uri']+'/inputs/'+name], check=True)
    for name in ('source.tar.gz', 'job.json', 'scaling-config.json'):
        subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                        str(output/name), plan['uri']+'/'+name], check=True)
    subprocess.run(['gcloud', 'batch', 'jobs', 'submit', plan['job_name'],
        '--project', plan['project'], '--location', plan['region'],
        '--config', str(output/'job.json')], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-name')
    parser.add_argument('--project')
    parser.add_argument('--region')
    parser.add_argument('--bucket')
    parser.add_argument('--service-account')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--execute', action='store_true')
    action.add_argument('--submit-prepared', action='store_true')
    args = vars(parser.parse_args(argv))
    execute, prepared = args.pop('execute'), args.pop('submit_prepared')
    if prepared:
        if any(value is not None for key, value in args.items() if key != 'output'):
            parser.error('Use --submit-prepared with --output only; prepared settings are immutable')
        submit(args['output'])
    else:
        if not args['run_name']:
            parser.error('Preparing requires --run-name')
        options = {key: value for key, value in args.items() if value is not None}
        print(_json(build_bundle(**options)), end='')
        if execute:
            submit(args['output'])


if __name__ == '__main__':
    main()
