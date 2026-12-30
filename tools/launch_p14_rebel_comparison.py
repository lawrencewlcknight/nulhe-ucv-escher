#!/usr/bin/env python3
"""Prepare the Wide P14/ReBeL P14 comparison; only --execute requests paid compute."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

from batch_runtime import bootstrap, job_spec
from launch_learning_check import source_archive


REPO = Path(__file__).resolve().parents[1]
SOURCE_MEMBER = 'hulhe_escher/data/p14_rebel_sources.json'
SOURCES = REPO / SOURCE_MEMBER
OLD_PROJECT = 'clever-overview-399515'
WORKERS = 8
EVALUATION_SECONDS = 12600
PROCESS_GUARD_SECONDS = 12720
TASK_SECONDS = 14400


def _json(value):
    return json.dumps(value, indent=2) + '\n'


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_output(uri, sources):
    uri = uri.rstrip('/')
    if (not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+(?:/[a-zA-Z0-9_./-]+)?', uri)
            or any(part in ('.', '..', '') for part in uri[5:].split('/'))):
        raise ValueError('Invalid output bucket/prefix')
    bucket = uri[5:].split('/')[0]
    if bucket == OLD_PROJECT + '-fhp-escher-results':
        raise ValueError('Use a destination bucket in the new project, not the old source bucket')
    for name, record in sources['files'].items():
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', name):
            raise ValueError('Invalid pinned input filename')
        if not re.fullmatch(r'[0-9a-f]{64}', record['sha256']):
            raise ValueError('Invalid pinned input checksum')
        parent = record['uri'].rsplit('/', 1)[0]
        if uri == parent or uri.startswith(parent + '/') or parent.startswith(uri + '/'):
            raise ValueError('Output overlaps a source experiment')
    return uri


def _validate_destination(project, region, service_account, run_name):
    if not re.fullmatch(r'[a-z][a-z0-9-]{4,28}[a-z0-9]', project):
        raise ValueError('Invalid destination project ID')
    if project == OLD_PROJECT:
        raise ValueError('This experiment must run in the new project')
    if not re.fullmatch(r'[a-z]+-[a-z]+[0-9]', region):
        raise ValueError('Invalid Batch region')
    if not re.fullmatch(r'[a-z][a-z0-9-]{1,61}[a-z0-9]', run_name):
        raise ValueError('Invalid Batch job name')
    named_account = re.fullmatch(r'[a-z][a-z0-9-]{4,28}[a-z0-9]@' + re.escape(project)
                                 + r'\.iam\.gserviceaccount\.com', service_account)
    compute_account = re.fullmatch(r'([0-9]{6,21})-compute@developer\.gserviceaccount\.com',
                                   service_account)
    if not named_account and not compute_account:
        raise ValueError('Use a service account belonging to the new destination project')
    # Default Compute accounts encode a project number rather than its ID.
    # The read-only submission preflight checks this number against the project.


def _bundle_values(*, run_name, project, region, bucket, service_account, sources, digest):
    _validate_destination(project, region, service_account, run_name)
    uri = validate_output(bucket.rstrip('/') + '/' + run_name, sources)
    command = ['python', '-m', 'hulhe_escher.p14_rebel_comparison_cloud',
               '--workspace', '/workspace/p14-rebel-comparison', '--output-uri', uri,
               '--source-base-uri', uri + '/inputs']
    script = bootstrap(command, uri, digest)
    job = job_spec(script, service_account, boot_disk_gb=100, max_run_seconds=TASK_SECONDS,
                   labels=dict(experiment='hulhe-p14-rebel-comparison', checkpoint='p14'))
    job['allocationPolicy']['location'] = {'allowedLocations': ['regions/' + region]}
    plan = dict(schema_version=1, job_name=run_name, project=project, region=region,
        bucket=bucket.rstrip('/'), service_account=service_account, uri=uri,
        source_sha256=digest, sources=sources, machine='c4-standard-16', workers=WORKERS,
        boot_disk_gb=100, checkpoint_hours=14,
        primary='Rebel-P14 minus Wide-P14', pilot_groups=256, confirmation_groups=5000,
        hands_per_group=2, confirmation_hands=10000, confidence=.95,
        online_search=False, collection=False, retraining=False, replay_download=False, fo2=False,
        evaluation_seconds=EVALUATION_SECONDS, process_guard_seconds=PROCESS_GUARD_SECONDS,
        max_task_seconds=TASK_SECONDS, max_task_hours=4, automatic_retries=0,
        source_staging='Copy only pinned playable policies and provenance records to this new-project run',
        planning_runtime_hours=[2, 4],
        stopping='Pilot excluded; fixed 5000 confirmation groups; report incomplete on timeout',
        unit='Duplicate deal: play both seats and average the two returns',
        cleanup='Batch releases VM and disk; original checkpoints remain unchanged')
    plan['job_sha256'] = hashlib.sha256(_json(job).encode()).hexdigest()
    return plan, job, script


def build_bundle(output, *, run_name, project, bucket, service_account, region='us-central1'):
    sources = json.loads(SOURCES.read_text())
    # Validate before creating files, and never contact Google while preparing.
    _bundle_values(run_name=run_name, project=project, region=region, bucket=bucket,
                   service_account=service_account, sources=sources, digest='0' * 64)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_archive(REPO, output / 'source.tar.gz')
    plan, job, script = _bundle_values(run_name=run_name, project=project, region=region,
        bucket=bucket, service_account=service_account, sources=sources,
        digest=_sha(output / 'source.tar.gz'))
    (output / 'launch.json').write_text(_json(plan))
    (output / 'launch.sha256').write_text(_sha(output / 'launch.json') + '\n')
    (output / 'job.json').write_text(_json(job))
    (output / 'batch.sh').write_text(script)
    return plan


def validate_prepared(output):
    output = Path(output).resolve()
    if _sha(output / 'launch.json') != (output / 'launch.sha256').read_text().strip():
        raise ValueError('Prepared launch plan hash mismatch; prepare a new bundle to change settings')
    plan = json.loads((output / 'launch.json').read_text())
    if _sha(output / 'source.tar.gz') != plan['source_sha256']:
        raise ValueError('Prepared source archive hash mismatch')
    if _sha(output / 'job.json') != plan['job_sha256']:
        raise ValueError('Prepared job hash mismatch')
    with tarfile.open(output / 'source.tar.gz') as archive:
        archived_sources = json.load(archive.extractfile(SOURCE_MEMBER))
    if archived_sources != plan['sources']:
        raise ValueError('Prepared source pins disagree with archived pins')
    expected_plan, expected_job, expected_script = _bundle_values(
        run_name=plan['job_name'], project=plan['project'], region=plan['region'],
        bucket=plan['bucket'], service_account=plan['service_account'],
        sources=archived_sources, digest=plan['source_sha256'])
    if plan != expected_plan or json.loads((output / 'job.json').read_text()) != expected_job:
        raise ValueError('Prepared experiment settings differ from the fixed protocol')
    if (output / 'batch.sh').read_text() != expected_script:
        raise ValueError('Prepared bootstrap differs from the pinned job script')
    return plan


def _cloud_json(command):
    result = subprocess.run(command + ['--format=json'], check=True, text=True, capture_output=True)
    return json.loads(result.stdout)


def verify_cloud_destination(plan, *, artifact_description='the two playable policies and analysis files',
                             required_bucket_region=None):
    """Read-only checks: never create buckets, enable billing, or change IAM."""
    project = _cloud_json(['gcloud', 'projects', 'describe', plan['project']])
    number = str(project['projectNumber'])
    if project.get('projectId') != plan['project'] or project.get('lifecycleState') != 'ACTIVE':
        raise ValueError('Destination project is not active or does not match the launch plan')
    compute_account = re.fullmatch(r'([0-9]{6,21})-compute@developer\.gserviceaccount\.com',
                                   plan['service_account'])
    if compute_account and compute_account.group(1) != number:
        raise ValueError('Default Compute service account project number does not match the destination project')
    services = _cloud_json(['gcloud', 'services', 'list', '--enabled', '--project', plan['project']])
    enabled = {service.get('config', {}).get('name') for service in services}
    missing = sorted({'batch.googleapis.com', 'compute.googleapis.com'} - enabled)
    if missing:
        raise ValueError('Required Google Cloud APIs are not enabled in ' + plan['project'] + ': '
                         + ', '.join(missing) + '. Enable them before submitting this prepared bundle.')
    bucket = 'gs://' + plan['uri'][5:].split('/')[0]
    # Standardized gcloud output omits ownership; raw API metadata retains it.
    info = _cloud_json(['gcloud', 'storage', 'buckets', 'describe', bucket, '--raw',
                        '--project', plan['project']])
    owner = info.get('project_number', info.get('projectNumber'))
    if str(owner) != number:
        raise ValueError('Destination bucket does not belong to the new project')
    location = str(info.get('location', '')).lower()
    if not location:
        raise ValueError('Destination bucket location is missing from cloud metadata')
    if required_bucket_region is not None:
        location_type = str(info.get('locationType', info.get('location_type', ''))).lower()
        if location != required_bucket_region or location_type != 'region':
            raise ValueError('Destination bucket must be regional in ' + required_bucket_region)
    if location != plan['region']:
        print(f'Notice: storage remains in {location}, while Batch compute runs in {plan["region"]}. '
              f'This experiment transfers {artifact_description}; '
              'cross-region transfer charges may apply. No new bucket is created.')
    account = _cloud_json(['gcloud', 'iam', 'service-accounts', 'describe', plan['service_account'],
                           '--project', plan['project']])
    if account.get('projectId') != plan['project'] or account.get('email') != plan['service_account']:
        raise ValueError('Service account does not belong to the destination project')
    if account.get('disabled', False):
        raise ValueError('Destination service account is disabled')


def submit(output):
    output = Path(output).resolve()
    plan = validate_prepared(output)
    verify_cloud_destination(plan)
    # Create-only claim prevents reusing a run prefix, including after partial staging.
    subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                    str(output / 'launch.json'), plan['uri'] + '/launch.json'], check=True)
    # The submitter has source access; the new runtime identity only needs its own bucket.
    # The worker checks pinned SHA256 values before loading any policy.
    for name, record in plan['sources']['files'].items():
        source = record['uri']
        if record.get('generation'):
            source += '#' + str(record['generation'])
        subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0', source,
                        plan['uri'] + '/inputs/' + name], check=True)
    for name in ('source.tar.gz', 'job.json'):
        subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                        str(output / name), plan['uri'] + '/' + name], check=True)
    subprocess.run(['gcloud', 'batch', 'jobs', 'submit', plan['job_name'],
        '--project', plan['project'], '--location', plan['region'],
        '--config', str(output / 'job.json')], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-name')
    parser.add_argument('--project')
    parser.add_argument('--bucket')
    parser.add_argument('--service-account')
    parser.add_argument('--region', help='Default: us-central1 (Iowa)')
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
        for name in ('run_name', 'project', 'bucket', 'service_account'):
            if not args[name]:
                parser.error('Preparing requires --' + name.replace('_', '-'))
        args['region'] = args['region'] or 'us-central1'
        print(_json(build_bundle(**args)), end='')
        if execute:
            submit(args['output'])


if __name__ == '__main__':
    main()
