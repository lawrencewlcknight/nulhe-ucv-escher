#!/usr/bin/env python3
"""Prepare the exact ReBeL P14-to-P32 continuation; only --execute requests compute."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile

from batch_runtime import bootstrap, job_spec, PYTHON_IMAGE, VM_IMAGE
from launch_learning_check import source_archive
from launch_p14_rebel_comparison import _validate_destination, verify_cloud_destination

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from hulhe_escher.rebel32_config import specification as original_specification

SOURCE_MEMBER = 'hulhe_escher/data/rebel_p14_continuation_source.json'
SOURCES = REPO / SOURCE_MEMBER
PROJECT = 'praxis-citron-391817'
BUCKET = 'gs://praxis-citron-391817-fhp-escher-results/hulhe'
SERVICE_ACCOUNT = '494844078624-compute@developer.gserviceaccount.com'
REGION = 'us-central1'
PREFIX = 'hulhe-wide-rebel-p14-resume-'
TRAINING_WALL_HOURS = 24
EVALUATION_WALL_HOURS = 20
JOB_HOURS = 48


def _json(value):
    return json.dumps(value, indent=2) + '\n'


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_sources(sources):
    """Allow only explicit pinned files, preserving the recovery shard layout."""
    if sources.get('schema_version') != 1 or sources.get('label') != 'P14':
        raise ValueError('A schema-1 pinned P14 source manifest is required')
    source_uri = sources.get('source_uri', '').rstrip('/')
    if not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+/[a-zA-Z0-9_./-]+', source_uri):
        raise ValueError('Invalid pinned source experiment URI')
    if not re.fullmatch(r'[0-9a-f]{64}', sources.get('source_fingerprint', '')):
        raise ValueError('Invalid pinned source fingerprint')
    files = sources.get('files')
    if not isinstance(files, dict) or not files:
        raise ValueError('Pinned source files are required')
    for name, record in files.items():
        parts = name.split('/')
        if (not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_./-]*', name)
                or any(part in ('', '.', '..') for part in parts)
                or PurePosixPath(name).is_absolute()
                or any(part.lower().startswith('latest') for part in parts)):
            raise ValueError('Invalid pinned source relative path; latest pointers are forbidden')
        if record.get('uri') != source_uri + '/' + name:
            raise ValueError('Pinned source URI does not match its exact relative path')
        if not re.fullmatch(r'[0-9a-f]{64}', record.get('sha256', '')):
            raise ValueError('Invalid pinned source checksum')
        if (not isinstance(record.get('bytes'), int) or isinstance(record['bytes'], bool)
                or record['bytes'] < 0):
            raise ValueError('Invalid pinned source byte count')
        if not re.fullmatch(r'[0-9]+', str(record.get('generation', ''))):
            raise ValueError('Every source object must pin its Cloud Storage generation')
    return sources


def validate_output(uri, sources):
    uri = uri.rstrip('/')
    if (not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+(?:/[a-zA-Z0-9_./-]+)?', uri)
            or any(part in ('', '.', '..') for part in uri[5:].split('/'))):
        raise ValueError('Invalid output bucket/prefix')
    source = sources['source_uri'].rstrip('/')
    if uri[5:].split('/')[0] == source[5:].split('/')[0]:
        raise ValueError('Use a new-project destination bucket, not the original source bucket')
    return uri


def _bundle_values(*, run_name, project, region, bucket, service_account, sources, digest):
    validate_sources(sources)
    _validate_destination(project, region, service_account, run_name)
    if not run_name.startswith(PREFIX):
        raise ValueError('Use a new Batch job name beginning ' + PREFIX)
    uri = validate_output(bucket.rstrip('/') + '/' + run_name, sources)
    command = ['python', '-m', 'hulhe_escher.rebel_p14_continuation',
               '--output', '/workspace/rebel-p14-continuation', '--upload-uri', uri,
               '--source-uri', uri + '/inputs']
    script = bootstrap(command, uri, digest)
    job = job_spec(script, service_account, boot_disk_gb=200,
                   max_run_seconds=JOB_HOURS * 3600,
                   labels=dict(experiment='hulhe-wide-rebel-p14-resume', checkpoint='p14'))
    job['allocationPolicy']['location'] = {'allowedLocations': ['regions/' + region]}
    plan = dict(schema_version=1, protocol='hulhe_wide_rebel_p14_continuation_v1',
        job_name=run_name, project=project, region=region, bucket=bucket.rstrip('/'),
        service_account=service_account, uri=uri, source_sha256=digest, sources=sources,
        original_specification=original_specification(),
        source_checkpoint='P14', checkpoint_hours=[20, 26, 32], final_checkpoint='P32',
        additional_active_hours_nominal=18,
        active_clock='Preserve restored cumulative active seconds; finish at the original P32 target',
        initialization='Restore the exact P14 UCV and public-belief models, replay, optimizers and RNGs',
        evaluation='Original 12 comparisons, including P32 learned versus UCV-only primary, adjacent checkpoints and Fell Omen 2',
        online_search=False, collection=True, full_joint_resume=True,
        machine='c4-standard-16', collection_workers=8, search_workers=8, training_threads=8,
        boot_disk_gb=200, python_container=PYTHON_IMAGE, vm_image=VM_IMAGE,
        training_wall_hours=TRAINING_WALL_HOURS, evaluation_wall_hours=EVALUATION_WALL_HOURS,
        max_task_seconds=JOB_HOURS * 3600, max_task_hours=JOB_HOURS, automatic_retries=0,
        source_staging='Submitter copies only generation-pinned P14 recovery shards and required earlier exports into the new-project run',
        staged_source_bytes=sum(record['bytes'] for record in sources['files'].values()),
        cleanup='Batch releases VM and disk; the original experiment and P14 source remain unchanged')
    plan['job_sha256'] = hashlib.sha256(_json(job).encode()).hexdigest()
    return plan, job, script


def build_bundle(output, *, run_name, project=PROJECT, bucket=BUCKET,
                 service_account=SERVICE_ACCOUNT, region=REGION):
    sources = json.loads(SOURCES.read_text())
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
        raise ValueError('Prepared experiment settings differ from the fixed continuation protocol')
    if (output / 'batch.sh').read_text() != expected_script:
        raise ValueError('Prepared bootstrap differs from the pinned job script')
    return plan


def submit(output):
    output = Path(output).resolve()
    plan = validate_prepared(output)
    verify_cloud_destination(plan, artifact_description=
        'the pinned P14 full training state and required policy exports '
        f'({plan["staged_source_bytes"] / 1e9:.2f} GB), plus new training checkpoints')
    subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                    str(output / 'launch.json'), plan['uri'] + '/launch.json'], check=True)

    def stage(item):
        name, record = item
        source = record['uri'] + '#' + str(record['generation'])
        subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0', source,
                        plan['uri'] + '/inputs/' + name], check=True)

    # Server-side copies use the submitter's old-project access. The runtime
    # identity needs only its new-project bucket. Never recursively copy a run.
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(stage, plan['sources']['files'].items()))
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
    parser.add_argument('--project', help='Default: ' + PROJECT)
    parser.add_argument('--bucket', help='Default: ' + BUCKET)
    parser.add_argument('--service-account', help='Default: new-project Compute account')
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
        if not args['run_name']:
            parser.error('Preparing requires --run-name')
        args = {name: value for name, value in args.items() if value is not None}
        print(_json(build_bundle(**args)), end='')
        if execute:
            submit(args['output'])


if __name__ == '__main__':
    main()
