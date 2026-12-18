#!/usr/bin/env python3
"""Prepare the 64-GiB value-learning Batch run; submit only when requested."""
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
from hulhe_escher.belief_value_protocol import (PROTOCOL, PREFIX, DEFAULT_PROJECT,
    DEFAULT_REGION, DEFAULT_BUCKET, DEFAULT_ACCOUNT, TASK_SECONDS, specification,
    source_spec, resume_specification, resume_source_spec, RESUME_URI,
    refinement_specification, refinement_source_spec, REFINEMENT_URI)
from hulhe_escher.advanced_fo2_cloud import validate_locations, validate_sources

PROTOCOL_MEMBER = 'hulhe_escher/belief_value_protocol.py'


def _json(value):
    return json.dumps(value, indent=2, allow_nan=False)+'\n'


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _bundle_values(*, run_name, project, region, bucket, service_account, digest,
                   resume_p8=False, resume_diagnostic=False):
    if resume_p8 and resume_diagnostic:
        raise ValueError('Choose exactly one pinned recovery')
    resuming = resume_p8 or resume_diagnostic
    _validate_destination(project, region, service_account, run_name)
    if not run_name.startswith(PREFIX):
        raise ValueError('Use a fresh timestamped name beginning '+PREFIX)
    uri, _ = validate_locations(bucket.rstrip('/')+'/'+run_name,
                                bucket.rstrip('/')+'/'+run_name+'/inputs')
    if uri in (RESUME_URI, REFINEMENT_URI):
        raise ValueError('Recovery must use a fresh destination, never overwrite its source')
    design = (refinement_specification() if resume_diagnostic else
              resume_specification() if resume_p8 else specification())
    command = ['python', '-m', 'hulhe_escher.belief_value_cloud',
        '--workspace', '/workspace/belief-value48', '--output-uri', uri,
        '--input-uri', uri+'/inputs']
    if resume_p8:
        command.append('--resume-p8')
    if resume_diagnostic:
        command.append('--resume-diagnostic')
    script = bootstrap(command, uri, digest)
    job = job_spec(script, service_account, boot_disk_gb=design['boot_disk_gb'],
        max_run_seconds=TASK_SECONDS,
        labels=dict(experiment='hulhe-belief-value48', checkpoint='wide-p320'))
    job['allocationPolicy']['location'] = {'allowedLocations': ['regions/'+region]}
    job['allocationPolicy']['instances'][0]['policy']['machineType'] = design['machine']
    if resuming:
        job['taskGroups'][0]['taskSpec'].pop('maxRunDuration')
    # 64 GiB physical RAM; task reservation leaves OS/Batch-agent headroom.
    # The runtime separately requires measured workload usage below 50 GiB.
    job['taskGroups'][0]['taskSpec']['computeResource'] = dict(cpuMilli=32000, memoryMib=60000)
    plan = dict(schema_version=1, protocol=design['protocol'], job_name=run_name,
        project=project, region=region, bucket=bucket.rstrip('/'),
        service_account=service_account, uri=uri, source_sha256=digest,
        sources=validate_sources(source_spec()), specification=design,
        machine=design['machine'], workers=design['workers'], memory_gib=64,
        memory_limit_gib=50, boot_disk_gb=design['boot_disk_gb'],
        python_container=PYTHON_IMAGE, vm_image=VM_IMAGE,
        active_training_hours=48, evaluation_max_hours=10,
        evaluation_parallel=True, evaluation_confirmatory=False,
        base_policy_read_only=True, full_ucv_checkpoint_downloaded=False,
        max_task_seconds=design['max_task_seconds'], automatic_retries=0,
        source_staging='Only pinned Wide P320 policy and provenance; submitter copies to the new-project bucket',
        cleanup='Batch releases the VM and disk; recovery, policies and analysis remain in the results bucket')
    if resuming:
        source = refinement_source_spec() if resume_diagnostic else resume_source_spec()
        plan.update(recovery_source=source,
            evaluation_groups_per_comparison=design['evaluation']['groups_per_comparison'],
            training_target_is_soft=True, platform_maximum_days=14,
            source_staging='Pinned Wide P320 plus the verified '+source['checkpoint']+
                ' auxiliary recovery; original objects remain read-only')
        plan['resume_diagnostic' if resume_diagnostic else 'resume_p8'] = True
    plan['job_sha256'] = hashlib.sha256(_json(job).encode()).hexdigest()
    return plan, job, script


def build_bundle(output, *, run_name, project=DEFAULT_PROJECT, region=DEFAULT_REGION,
                 bucket=DEFAULT_BUCKET, service_account=DEFAULT_ACCOUNT, resume_p8=False,
                 resume_diagnostic=False):
    options = dict(run_name=run_name, project=project, region=region,
                   bucket=bucket, service_account=service_account, resume_p8=resume_p8,
                   resume_diagnostic=resume_diagnostic)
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
        raise ValueError('Prepared launch hash mismatch')
    plan = json.loads((output/'launch.json').read_text())
    if _sha(output/'source.tar.gz') != plan['source_sha256']:
        raise ValueError('Prepared source archive hash mismatch')
    if _sha(output/'job.json') != plan['job_sha256']:
        raise ValueError('Prepared job hash mismatch')
    with tarfile.open(output/'source.tar.gz') as archive:
        if archive.extractfile(PROTOCOL_MEMBER).read() != (REPO/PROTOCOL_MEMBER).read_bytes():
            raise ValueError('Prepared protocol differs; prepare a new bundle')
    expected, job, script = _bundle_values(run_name=plan['job_name'], project=plan['project'],
        region=plan['region'], bucket=plan['bucket'], service_account=plan['service_account'],
        digest=plan['source_sha256'], resume_p8=plan.get('resume_p8', False),
        resume_diagnostic=plan.get('resume_diagnostic', False))
    if plan != expected or json.loads((output/'job.json').read_text()) != job:
        raise ValueError('Prepared settings differ from the locked experiment')
    if (output/'batch.sh').read_text() != script:
        raise ValueError('Prepared bootstrap mismatch')
    return plan


def submit(output):
    output = Path(output).resolve()
    plan = validate_prepared(output)
    verify_cloud_destination(plan, artifact_description='the pinned policy, value-learning recovery and screening results')
    subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                    str(output/'launch.json'), plan['uri']+'/launch.json'], check=True)
    for name, source in plan['sources']['files'].items():
        subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                        source['uri'], plan['uri']+'/inputs/'+name], check=True)
    if plan.get('resume_p8') or plan.get('resume_diagnostic'):
        label = plan['recovery_source']['checkpoint']
        for name, source in plan['recovery_source']['files'].items():
            subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0',
                source['uri'], plan['uri']+'/inputs/recovery/'+label+'/'+name], check=True)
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
    parser.add_argument('--project')
    parser.add_argument('--region')
    parser.add_argument('--bucket')
    parser.add_argument('--service-account')
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument('--resume-p8', action='store_true', default=None,
        help='Resume the pinned failed 20261217 run at P8 without abort deadlines')
    recovery.add_argument('--resume-diagnostic', action='store_true', default=None,
        help='Reuse verified DIAGNOSTIC targets and refine failed solves without quality aborts')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--execute', action='store_true')
    action.add_argument('--submit-prepared', action='store_true')
    args = vars(parser.parse_args(argv))
    execute, prepared = args.pop('execute'), args.pop('submit_prepared')
    if prepared:
        if any(v is not None for k, v in args.items() if k != 'output'):
            parser.error('Use --submit-prepared with --output only')
        submit(args['output'])
    else:
        if not args['run_name']:
            parser.error('Preparing requires --run-name')
        print(_json(build_bundle(**{k: v for k, v in args.items() if v is not None})), end='')
        if execute:
            submit(args['output'])


if __name__ == '__main__':
    main()
