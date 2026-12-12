#!/usr/bin/env python3
"""Prepare recovery of the frozen P320 river-learning experiment; only --execute requests compute."""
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
from hulhe_escher.river_learning_protocol import (specification as original_specification,
    SOURCE_URI as BASE_SOURCE_URI, POLICY_SHA256, MANIFEST_SHA256)

SOURCE_MEMBER = 'hulhe_escher/data/river_learning_resume_source.json'
SOURCES = REPO / SOURCE_MEMBER
PROJECT = 'praxis-citron-391817'
BUCKET = 'gs://praxis-citron-391817-fhp-escher-results/hulhe'
SERVICE_ACCOUNT = '494844078624-compute@developer.gserviceaccount.com'
REGION = 'us-central1'
PREFIX = 'hulhe-river-learn-p320-resume-'
EXPERIMENT_HOURS = 22
JOB_HOURS = 24
SOURCE_RUN = 'hulhe-river-learn-p320-20261210-083250'
SOURCE_URI = 'gs://clever-overview-399515-fhp-escher-results/hulhe/' + SOURCE_RUN
PROTOCOL = 'hulhe_wide_p320_river_learning_resume_v1'
STAGING_BATCH_SIZE = 128


def _json(value):
    return json.dumps(value, indent=2) + '\n'


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_sources(sources):
    """Require explicit immutable objects, including the separate frozen P320 source."""
    if sources.get('schema_version') != 1:
        raise ValueError('A schema-1 pinned river-learning source manifest is required')
    source_uri = sources.get('source_uri', '').rstrip('/')
    if source_uri != SOURCE_URI or sources.get('source_run') != SOURCE_RUN:
        raise ValueError('Pinned source experiment must be the original failed P320 river-learning run')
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
        if not _valid_cloud_uri(record.get('uri', '')):
            raise ValueError('Invalid pinned source object URI')
        expected_uri = _expected_source_uri(name)
        if record['uri'] != expected_uri:
            raise ValueError('Pinned source URI does not match its exact relative path')
        if not re.fullmatch(r'[0-9a-f]{64}', record.get('sha256', '')):
            raise ValueError('Invalid pinned source checksum')
        if (not isinstance(record.get('bytes'), int) or isinstance(record['bytes'], bool)
                or record['bytes'] < 0):
            raise ValueError('Invalid pinned source byte count')
        if not re.fullmatch(r'[0-9]+', str(record.get('generation', ''))):
            raise ValueError('Every source object must pin its Cloud Storage generation')
    expected_names = set(_metadata_sources()) | {f'dataset/root-{i:05d}.pkl' for i in range(2560)}
    if set(files) != expected_names:
        raise ValueError('Pinned inputs must contain all 2560 original teacher roots and required metadata only')
    for name, digest in [('source/P320.pkl', POLICY_SHA256), ('source/manifest.json', MANIFEST_SHA256)]:
        if files[name]['sha256'] != digest:
            raise ValueError('Frozen P320 policy and manifest checksums must match the original experiment')
    if sources.get('file_count') != len(files):
        raise ValueError('Pinned source file count is inconsistent')
    if sources.get('total_bytes') != sum(record['bytes'] for record in files.values()):
        raise ValueError('Pinned source total bytes are inconsistent')
    return sources


def _metadata_sources():
    return {
        'source/P320.pkl': BASE_SOURCE_URI + '/P320.pkl',
        'source/manifest.json': BASE_SOURCE_URI + '/continuation.json',
        'dataset/dataset.json': SOURCE_URI + '/experiment/dataset/dataset.json',
        'dataset/panel.json': SOURCE_URI + '/experiment/dataset/panel.json',
        'specification.json': SOURCE_URI + '/experiment/specification.json',
        'failed-report.json': SOURCE_URI + '/experiment/report.json',
    }


def _expected_source_uri(name):
    if name in _metadata_sources():
        return _metadata_sources()[name]
    if re.fullmatch(r'dataset/root-[0-9]{5}\.pkl', name):
        return SOURCE_URI + '/experiment/' + name
    raise ValueError('Unexpected pinned source relative path')


def _valid_cloud_uri(uri):
    return (isinstance(uri, str)
            and re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+/[a-zA-Z0-9_./-]+', uri)
            and all(part not in ('', '.', '..') for part in uri[5:].split('/')))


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
    command = ['python', '-m', 'hulhe_escher.river_learning_resume',
               '--workspace', '/workspace/river-learning-resume', '--output-uri', uri,
               '--input-uri', uri + '/inputs']
    script = bootstrap(command, uri, digest)
    job = job_spec(script, service_account, boot_disk_gb=150,
                   max_run_seconds=JOB_HOURS * 3600,
                   labels=dict(experiment='hulhe-river-learning-resume', checkpoint='wide-p320'))
    job['allocationPolicy']['location'] = {'allowedLocations': ['regions/' + region]}
    plan = dict(schema_version=1, protocol=PROTOCOL,
        job_name=run_name, project=project, region=region, bucket=bucket.rstrip('/'),
        service_account=service_account, uri=uri, source_sha256=digest, sources=sources,
        original_specification=original_specification(),
        source_run=sources['source_run'], source_checkpoint='wide_P320',
        recovery='Rebuild supported descendant samples from all saved teacher roots; restart the four matched fits',
        frozen_teacher_roots=2560, fitting_seeds=[104729, 130363], fitting_epochs=[5, 10, 20],
        initialization='Same original fixed seeds and matched weights; reuse saved root splits, ranges and solved strategies',
        selection='Original validation-only fitting-budget selection; untouched audit and fresh pilot/confirmation',
        evaluation='Original primary candidate-minus-P320 score against Fell Omen 2; direct P320 matches descriptive',
        online_search=False, collection=False, teacher_solves=False, base_retrained=False,
        prior_partial_fits_reused=False,
        machine='c4-standard-16', workers=8, training_threads=8,
        boot_disk_gb=150, python_container=PYTHON_IMAGE, vm_image=VM_IMAGE,
        experiment_ceiling_hours=EXPERIMENT_HOURS,
        max_task_seconds=JOB_HOURS * 3600, max_task_hours=JOB_HOURS, automatic_retries=0,
        source_staging='Submitter copies only generation-pinned teacher artifacts, manifests and the frozen P320 policy into the new-project run',
        staged_source_bytes=sources['total_bytes'],
        cleanup='Batch releases VM and disk; original failed run and P320 policy remain unchanged')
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
        raise ValueError('Prepared experiment settings differ from the fixed recovery protocol')
    if (output / 'batch.sh').read_text() != expected_script:
        raise ValueError('Prepared bootstrap differs from the pinned job script')
    return plan


def submit(output):
    output = Path(output).resolve()
    plan = validate_prepared(output)
    verify_cloud_destination(plan, artifact_description=
        'the saved river teacher roots and frozen P320 policy '
        f'({plan["staged_source_bytes"] / 1e9:.2f} GB), plus analytical results and fitted river models')
    subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                    str(output / 'launch.json'), plan['uri'] + '/launch.json'], check=True)

    def copy_command(command):
        subprocess.run(command, check=True)

    # Batch roots with matching basenames to avoid thousands of gcloud startups.
    # Every URI still pins a generation, and the worker hashes every local byte.
    # Cross-project copies use the submitter's identity; runtime reads only inputs.
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(copy_command, staging_commands(plan)))
    for name in ('source.tar.gz', 'job.json'):
        subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                        str(output / name), plan['uri'] + '/' + name], check=True)
    subprocess.run(['gcloud', 'batch', 'jobs', 'submit', plan['job_name'],
        '--project', plan['project'], '--location', plan['region'],
        '--config', str(output / 'job.json')], check=True)


def staging_commands(plan):
    files = plan['sources']['files']
    roots = sorted(name for name in files if name.startswith('dataset/root-'))
    commands = []
    for offset in range(0, len(roots), STAGING_BATCH_SIZE):
        pinned = [files[name]['uri'] + '#' + str(files[name]['generation'])
                  for name in roots[offset:offset + STAGING_BATCH_SIZE]]
        commands.append(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                         *pinned, plan['uri'] + '/inputs/dataset/'])
    for name in sorted(set(files) - set(roots)):
        record = files[name]
        commands.append(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                         record['uri'] + '#' + str(record['generation']),
                         plan['uri'] + '/inputs/' + name])
    return commands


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
        plan = build_bundle(**args)
        summary = {key: plan[key] for key in ('job_name', 'project', 'region', 'uri',
            'source_run', 'frozen_teacher_roots', 'staged_source_bytes', 'machine',
            'max_task_hours', 'experiment_ceiling_hours')}
        summary.update(status='PREPARED', bundle=str(Path(args['output']).resolve()))
        print(_json(summary), end='')
        if execute:
            submit(args['output'])


if __name__ == '__main__':
    main()
