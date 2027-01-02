#!/usr/bin/env python3
"""Prepare the Wide P320 assessment or FO2 evaluations through 20,000 hands."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from batch_runtime import bootstrap, job_spec
from launch_learning_check import source_archive
from launch_p14_rebel_comparison import verify_cloud_destination, _validate_destination

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from hulhe_escher.advanced_fo2_protocol import DEFAULT_ACCOUNT, DEFAULT_PROJECT, DEFAULT_REGION, BUCKET_REGION
from hulhe_escher.combined_engineering import CPUS
from hulhe_escher.combined_fo2_match import design, validate_references, PREFIX, MACHINE_MEMORY_MIB
from hulhe_escher.checkpointing import sha256_file

NATIVE = ('combined_kernel.cpp','parallel_kernel.cpp')


def _json(value):
    return json.dumps(value, indent=2, allow_nan=False)+'\n'


def _bundle(source_hash, **options):
    plan = design(**options)
    name = plan['run_name']
    _validate_destination(DEFAULT_PROJECT, DEFAULT_REGION, DEFAULT_ACCOUNT, name)
    uri = plan['output_uri']
    assessment = plan['stage']=='assessment'
    module = 'hulhe_escher.combined_fo2_cloud' if assessment else 'hulhe_escher.combined_fo2_match'
    command = ['python', '-m', module,
               '--workspace', '/workspace/combined-fo2', '--stage', plan['stage'], '--run-name', name]
    if not assessment:
        command.extend(['--machine', plan['machine']])
    for key in ('assessment_run','control_run','resume_from'):
        if plan[key]:
            command.extend(['--'+key.replace('_','-'), plan[key]])
    script = bootstrap(command, uri, source_hash, cpp=True)
    job = job_spec(script, DEFAULT_ACCOUNT, boot_disk_gb=100,
                   max_run_seconds=3*3600 if assessment else None,
                   labels=dict(experiment=PREFIX[plan['stage']].rstrip('-'), checkpoint='wide-p320'))
    job['allocationPolicy']['location'] = dict(allowedLocations=['regions/'+DEFAULT_REGION])
    job['allocationPolicy']['instances'][0]['policy']['machineType'] = plan['machine']
    job['taskGroups'][0]['taskSpec']['computeResource'] = dict(
        cpuMilli=CPUS*1000, memoryMib=MACHINE_MEMORY_MIB[plan['machine']])
    plan.update(project=DEFAULT_PROJECT, region=DEFAULT_REGION, bucket_region=BUCKET_REGION,
                uri=uri, job_name=name, service_account=DEFAULT_ACCOUNT, source_sha256=source_hash,
                job_sha256=hashlib.sha256(_json(job).encode()).hexdigest(),
                analysis_files=['launch.json','cloud_status.json','design.json','preflight.json',
                                'report.json','summary.md']+([] if assessment else ['binding.json']))
    return plan, job, script


def build_bundle(output, **options):
    _bundle('0'*64, **options)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output/'source.tar.gz'
    source_archive(REPO, source, native_sources=NATIVE)
    plan, job, script = _bundle(sha256_file(source), **options)
    (output/'job.json').write_text(_json(job))
    (output/'batch.sh').write_text(script)
    (output/'launch.json').write_text(_json(plan))
    (output/'launch.sha256').write_text(sha256_file(output/'launch.json')+'\n')
    return plan


def validate_prepared(output):
    output = Path(output).resolve()
    if sha256_file(output/'launch.json') != (output/'launch.sha256').read_text().strip():
        raise ValueError('Prepared launch hash mismatch')
    plan = json.loads((output/'launch.json').read_text())
    source = output/'source.tar.gz'
    if 'machine' not in plan:
        raise ValueError('Old Combined Search bundle. Prepare again for 4,000 hands.')
    options = {k:plan[k] for k in ('stage','run_name','assessment_run','control_run','resume_from','machine')}
    locked, job, script = _bundle(sha256_file(source), **options)
    if (locked != plan or _json(job) != (output/'job.json').read_text()
            or script != (output/'batch.sh').read_text()):
        raise ValueError('Bundle differs from the declared Combined Search design')
    with tarfile.open(source) as archive:
        for name in (*plan['identity']['implementation'], 'combined_fo2_cloud.py', 'combined_fo2_match.py',
                     'advanced_fo2_replication.py', 'evaluation_stats.py',
                     'combined_fo2_evaluate.py','advanced_fo2_protocol.py','data/combined_search_origin.json'):
            member = 'hulhe_escher/'+name
            if archive.extractfile(member).read() != (REPO/member).read_bytes():
                raise ValueError('Stale Combined Search bundle. Prepare again.')
    return plan


def submit(output):
    output = Path(output).resolve()
    plan = validate_prepared(output)
    verify_cloud_destination(plan, artifact_description='Wide P320 and small analytical files',
                             required_bucket_region=BUCKET_REGION)
    def upload(source, name):
        subprocess.run(['gcloud','storage','cp','--if-generation-match=0',str(source),
                        plan['uri']+'/'+name], check=True)
    # Check qualification, control pairing and any recovery journal locally
    # before creating objects. Stage the exact bytes just checked.
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if plan['stage'] != 'assessment':
            for name, remote in plan['references'].items():
                subprocess.run(['gcloud','storage','cp',remote,str(folder/name)], check=True)
            binding, _, rows = validate_references(plan, folder)
            print(f"Using {binding['workers']} concurrent hands with {binding['threads']} threads each. "
                  f"Restoring {len(rows)} completed deals. Estimated full search time "
                  f"{binding['allocation']['projected_search_hours']:.1f} hours.")
            if plan['controls_pending']:
                print("Advanced Search comparison deferred until the matching replication is available.")
        upload(output/'launch.json','launch.json')
        for name, record in plan['policy_inputs'].items():
            upload(record['uri'], 'inputs/'+name)
        for name in plan['references']:
            upload(folder/name, 'inputs/'+name)
        for name in ('source.tar.gz','job.json'):
            upload(output/name,name)
    subprocess.run(['gcloud','batch','jobs','submit',plan['job_name'],'--project',plan['project'],
                    '--location',plan['region'],'--config',str(output/'job.json')], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=PREFIX,
                        help='Use to20k for 12,000 to 20,000 hands. The earlier extension covers 4,000 to 12,000.')
    parser.add_argument('--machine', choices=MACHINE_MEMORY_MIB,
                        help='Both extensions use c4-highcpu-48. Other stages default to c4-standard-48.')
    parser.add_argument('--control-run', help='Optional completed Advanced Search replication for paired results')
    for key in ('run-name','assessment-run','resume-from'):
        parser.add_argument('--'+key)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--execute', action='store_true')
    action.add_argument('--submit-prepared', action='store_true')
    args = vars(parser.parse_args(argv))
    output, execute, prepared = args.pop('output'), args.pop('execute'), args.pop('submit_prepared')
    if prepared:
        if any(x is not None for x in args.values()):
            parser.error('Prepared jobs accept --output only')
        submit(output)
        return
    if not args['stage'] or not args['run_name']:
        parser.error('Specify --stage and --run-name')
    plan = build_bundle(output, **args)
    print(_json({k:plan[k] for k in ('stage','job_name','project','region','uri','scored_hands',
                                      'first_group','last_group','prior_run','cumulative_hands',
                                      'machine','threads','workers','controls_pending') if k in plan}))
    if execute:
        submit(output)


if __name__ == '__main__':
    main()
