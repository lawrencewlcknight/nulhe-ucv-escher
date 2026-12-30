#!/usr/bin/env python3
"""Prepare the frozen Advanced/FO2 test; paid compute requires an explicit action."""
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
from hulhe_escher.advanced_fo2_protocol import (REPLICATION_PROTOCOL, DEFAULT_PROJECT,
    DEFAULT_REGION, DEFAULT_BUCKET, DEFAULT_ACCOUNT, TASK_SECONDS, BUCKET_REGION,
    specification, source_spec, replication_sources)
from hulhe_escher.advanced_fo2_cloud import validate_locations, validate_sources

PREFIX = 'hulhe-wide-p320-advanced-fo2-'
REPLICATION_PREFIX = PREFIX + 'rep-'
PROTOCOL_MEMBER = 'hulhe_escher/advanced_fo2_protocol.py'


def _json(value):
    return json.dumps(value, indent=2) + '\n'


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _bundle_values(*, run_name, project, region, bucket, service_account, digest, replication):
    _validate_destination(project, region, service_account, run_name)
    if not run_name.startswith(PREFIX):
        raise ValueError('Use a new Batch job name beginning ' + PREFIX)
    if run_name.startswith(REPLICATION_PREFIX) != replication:
        raise ValueError('Use --replication with a job name beginning ' + REPLICATION_PREFIX)
    if replication and (project != DEFAULT_PROJECT or region != DEFAULT_REGION
                        or bucket.rstrip('/') != DEFAULT_BUCKET):
        raise ValueError('Replication requires the current project, us-central1 and the archived results bucket')
    uri = bucket.rstrip('/') + '/' + run_name
    uri, _ = validate_locations(uri, uri+'/inputs')
    sources = replication_sources() if replication else validate_sources(source_spec())
    design = specification(replication=replication)
    command = ['python', '-m', 'hulhe_escher.advanced_fo2_cloud',
               '--workspace', '/workspace/advanced-fo2', '--output-uri', uri,
               '--input-uri', uri+'/inputs']
    if replication:
        command.append('--replication')
    script = bootstrap(command, uri, digest)
    job = job_spec(script, service_account, boot_disk_gb=design['boot_disk_gb'], max_run_seconds=TASK_SECONDS,
                   labels=dict(experiment='hulhe-wide-p320-advanced-fo2', checkpoint='wide-p320'))
    job['allocationPolicy']['location'] = {'allowedLocations': ['regions/'+region]}
    job['allocationPolicy']['instances'][0]['policy']['machineType'] = design['machine']
    job['taskGroups'][0]['taskSpec']['computeResource'] = dict(cpuMilli=32000, memoryMib=120000)
    plan = dict(schema_version=1, protocol=design['protocol'], job_name=run_name,
        project=project, region=region, bucket=bucket.rstrip('/'),
        service_account=service_account, uri=uri, source_sha256=digest,
        sources=sources, specification=design, machine=design['machine'], workers=design['workers'],
        boot_disk_gb=design['boot_disk_gb'], python_container=PYTHON_IMAGE, vm_image=VM_IMAGE,
        training=False, replay_downloaded=False, policy_modified=False,
        pilot=False, confirmation_groups=design['evaluation']['groups'],
        planned_hands=4*design['evaluation']['groups'], hands_per_arm=2*design['evaluation']['groups'],
        evaluation_seconds=design['evaluation']['max_seconds'], max_task_seconds=TASK_SECONDS,
        automatic_retries=0,
        source_staging='Submitter copies only the pinned Wide P320 policy and continuation manifest into this new-project run before Batch submission',
        cleanup='Batch releases VM and disk; analytical results remain in the new-project bucket; source inputs remain unchanged')
    if replication:
        job['labels']['experiment'] = REPLICATION_PREFIX.rstrip('-')
        plan.update(bucket_region=BUCKET_REGION,
            source_staging='Copy the verified P320 policy, manifest, original design, report and four-hand scores from the first match.',
            pooled_groups=2*plan['confirmation_groups'], pooled_hands_per_arm=2*plan['hands_per_arm'])
    plan['job_sha256'] = hashlib.sha256(_json(job).encode()).hexdigest()
    return plan, job, script


def build_bundle(output, *, run_name, project=DEFAULT_PROJECT, region=DEFAULT_REGION,
                 bucket=DEFAULT_BUCKET, service_account=DEFAULT_ACCOUNT, replication=False):
    options = dict(run_name=run_name, project=project, region=region,
                   bucket=bucket, service_account=service_account, replication=replication)
    _bundle_values(**options, digest='0'*64)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_archive(REPO, output/'source.tar.gz')
    plan, job, script = _bundle_values(**options, digest=_sha(output/'source.tar.gz'))
    (output/'launch.json').write_text(_json(plan))
    (output/'launch.sha256').write_text(_sha(output/'launch.json')+'\n')
    (output/'job.json').write_text(_json(job))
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
        if archive.extractfile(PROTOCOL_MEMBER).read() != (REPO/PROTOCOL_MEMBER).read_bytes():
            raise ValueError('Prepared protocol differs from current fixed protocol; prepare a new bundle')
    expected_plan, expected_job, expected_script = _bundle_values(
        replication=plan['protocol'] == REPLICATION_PROTOCOL,
        run_name=plan['job_name'], project=plan['project'], region=plan['region'],
        bucket=plan['bucket'], service_account=plan['service_account'], digest=plan['source_sha256'])
    if plan != expected_plan or json.loads((output/'job.json').read_text()) != expected_job:
        raise ValueError('Prepared settings differ from the fixed Advanced FO2 protocol')
    if (output/'batch.sh').read_text() != expected_script:
        raise ValueError('Prepared bootstrap differs from its pinned job script')
    return plan


def submit(output):
    output = Path(output).resolve()
    plan = validate_prepared(output)
    verify_cloud_destination(plan, artifact_description='the frozen Wide P320 policy, provenance and evaluation results',
                             required_bucket_region=plan.get('bucket_region'))
    subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                    str(output/'launch.json'), plan['uri']+'/launch.json'], check=True)
    # These exact cloud-to-cloud copies use the submitter's identity. The VM's
    # account only needs the destination project; it never accesses old replay.
    for name, record in plan['sources']['files'].items():
        subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                        record['uri'], plan['uri']+'/inputs/'+name], check=True)
    for name in ('source.tar.gz', 'job.json'):
        subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                        str(output/name), plan['uri']+'/'+name], check=True)
    subprocess.run(['gcloud', 'batch', 'jobs', 'submit', plan['job_name'],
                    '--project', plan['project'], '--location', plan['region'],
                    '--config', str(output/'job.json')], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-name')
    parser.add_argument('--replication', action='store_true', default=None,
                        help='Use the independent second sample and report both FO2 matches')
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
        if any(value is not None for name, value in args.items() if name != 'output'):
            parser.error('Use --submit-prepared with --output only; prepared settings are immutable')
        submit(args['output'])
    else:
        if not args['run_name']:
            parser.error('Preparing requires --run-name')
        options = {name: value for name, value in args.items() if value is not None}
        print(_json(build_bundle(**options)), end='')
        if execute:
            submit(args['output'])


if __name__ == '__main__':
    main()
