#!/usr/bin/env python3
"""Prepare Wide P320 once, then submit the matched FO2 evaluations together."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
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
from hulhe_escher.range_v2_cloud import plan_for, validate_references, PREFIX
from hulhe_escher.range_v2_fo2 import ARMS, NATIVE_SOURCES
from hulhe_escher.checkpointing import sha256_file

NATIVE = NATIVE_SOURCES


def _json(value):
    return json.dumps(value, indent=2, allow_nan=False)+'\n'


def _bundle(source_hash, **options):
    plan = plan_for(**options)
    name = plan['run_name']
    _validate_destination(DEFAULT_PROJECT, DEFAULT_REGION, DEFAULT_ACCOUNT, name)
    uri = plan['uri']
    command = ['python', '-m', 'hulhe_escher.range_v2_cloud',
               '--workspace', '/workspace/range-v2', '--stage', plan['stage'], '--run-name', name]
    if plan['plus8k']:
        command.append('--plus8k')
    for key in ('prepare_run','resume_from'):
        if plan[key]:
            command.extend(['--'+key.replace('_','-'), plan[key]])
    script = bootstrap(command, uri, source_hash, cpp=True)
    job = job_spec(script, DEFAULT_ACCOUNT, boot_disk_gb=100,
                   max_run_seconds=None,
                   labels=dict(experiment=PREFIX[plan['stage']].rstrip('-')+('-plus8k' if plan['plus8k'] else ''),
                               checkpoint='wide-p320'))
    job['allocationPolicy']['location'] = dict(allowedLocations=['regions/'+DEFAULT_REGION])
    job['allocationPolicy']['instances'][0]['policy']['machineType'] = plan['machine']
    job['taskGroups'][0]['taskSpec']['computeResource'] = dict(
        cpuMilli=CPUS*1000, memoryMib=plan['memory_mib'])
    files = ['launch.json','cloud_status.json','design.json','preflight.json',
             'binding.json','report.json','summary.md']
    if not plan['prepare_run']:
        files += ['v1.json','preflop.json','general.json','calibration.json','models.json']
    files += [arm+'-deals.json' for arm in plan['arms']]
    if plan['stage'] == 'both':
        files.append('comparison.json')
    plan.update(project=DEFAULT_PROJECT, region=DEFAULT_REGION, bucket_region=BUCKET_REGION,
                uri=uri, job_name=name, service_account=DEFAULT_ACCOUNT, source_sha256=source_hash,
                job_sha256=hashlib.sha256(_json(job).encode()).hexdigest(),
                analysis_files=files)
    return plan, job, script


def build_bundle(output, *, shared_source=None, **options):
    _bundle('0'*64, **options)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output/'source.tar.gz'
    if shared_source is None:
        source_archive(REPO, source, native_sources=NATIVE)
    else:
        shutil.copyfile(shared_source, source)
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
    options = {k:plan[k] for k in ('stage','run_name','prepare_run','resume_from','plus8k')}
    locked, job, script = _bundle(sha256_file(source), **options)
    if (locked != plan or _json(job) != (output/'job.json').read_text()
            or script != (output/'batch.sh').read_text()):
        raise ValueError('Bundle differs from the Range/DCFR v2 design')
    with tarfile.open(source) as archive:
        for name in (*plan["implementation"], "combined_fo2_match.py", "data/combined_search_origin.json"):
            member = 'hulhe_escher/'+name
            if archive.extractfile(member).read() != (REPO/member).read_bytes():
                raise ValueError('Stale Range v2 bundle. Prepare again.')
    return plan


def evaluation_options(prepare_run, evaluation_stamp=None, *, plus8k=False):
    # Keep names stable unless a replacement pair needs a fresh timestamp.
    if not prepare_run or not prepare_run.startswith(PREFIX['prepare']):
        raise ValueError('Evaluation requires a shared --prepare-run')
    if plus8k and not evaluation_stamp:
        raise ValueError('Specify a fresh --evaluation-stamp for the extension')
    suffix = prepare_run[len(PREFIX['prepare']):]
    if evaluation_stamp is not None:
        stamp = datetime.strptime(evaluation_stamp, '%Y%m%d-%H%M%S')
        if stamp.strftime('%Y%m%d-%H%M%S') != evaluation_stamp or evaluation_stamp == suffix:
            raise ValueError('Use a fresh UTC evaluation timestamp in YYYYMMDD-HHMMSS format')
        suffix = evaluation_stamp
    if plus8k:
        suffix = 'plus8k-'+suffix
    return [dict(stage=arm, run_name=PREFIX[arm]+suffix, prepare_run=prepare_run, plus8k=plus8k) for arm in ARMS]


def build_evaluation(output, prepare_run, evaluation_stamp=None, *, plus8k=False):
    options = evaluation_options(prepare_run, evaluation_stamp, plus8k=plus8k)
    for opts in options:
        _bundle('0'*64, **opts)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    plans = []
    source = None
    for opts in options:
        path = output/opts['stage']
        plans.append(build_bundle(path, shared_source=source, **opts))
        source = path/'source.tar.gz'
    (output/'pair.json').write_text(_json(dict(prepare_run=prepare_run, evaluation_stamp=evaluation_stamp,
                                              plus8k=plus8k, jobs=[p['job_name'] for p in plans])))
    return plans


def prepared_jobs(output):
    if not (output/'pair.json').exists():
        return [(output, validate_prepared(output))]
    pair = json.loads((output/'pair.json').read_text())
    jobs = [(output/arm, validate_prepared(output/arm)) for arm in ARMS]
    options = evaluation_options(pair['prepare_run'], pair.get('evaluation_stamp'), plus8k=pair['plus8k'])
    for (_, plan), opts in zip(jobs, options, strict=True):
        if (any(plan[k] != v for k, v in opts.items()) or plan['resume_from']
                or plan['source_sha256'] != jobs[0][1]['source_sha256']
                or plan['references'] != jobs[0][1]['references']):
            raise ValueError('Expected two matched scoring jobs with one preparation')
    if pair['jobs'] != [plan['job_name'] for _, plan in jobs]:
        raise ValueError('Mismatched evaluation job names')
    return jobs


def stage_inputs(output, plan, folder):
    def upload(source, name):
        subprocess.run(['gcloud','storage','cp','--if-generation-match=0',str(source),
                        plan['uri']+'/'+name], check=True)
    upload(output/'launch.json','launch.json')
    for name, record in plan['policy_inputs'].items():
        upload(record['uri'], 'inputs/'+name)
    for name in plan['references']:
        upload(folder/name, 'inputs/'+name)
    for name in ('source.tar.gz','job.json'):
        upload(output/name,name)


def submit_job(output, plan):
    subprocess.run(['gcloud','batch','jobs','submit',plan['job_name'],'--project',plan['project'],
                    '--location',plan['region'],'--config',str(output/'job.json')], check=True)


def submit(output):
    jobs = prepared_jobs(Path(output).resolve())
    first = jobs[0][1]
    verify_cloud_destination(first, artifact_description='Wide P320, frozen models and recovery files',
                             required_bucket_region=BUCKET_REGION)
    # Freeze one snapshot of all references. Check both jobs against it before
    # uploading anything, and stage both completely before starting either VM.
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, remote in first['references'].items():
            subprocess.run(['gcloud','storage','cp',remote,str(folder/name)], check=True)
        for _, plan in jobs:
            validate_references(plan, folder)
        for path, plan in jobs:
            stage_inputs(path, plan, folder)
    if len(jobs) == 1:
        return submit_job(*jobs[0])
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        pending = {plan['job_name']:pool.submit(submit_job, path, plan) for path, plan in jobs}
        failures = {name:task.exception() for name, task in pending.items() if task.exception()}
    if failures:
        raise RuntimeError('Submission unconfirmed for '+', '.join(failures)+
                           '. Check Batch before retrying only the missing arm.') from next(iter(failures.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=['prepare', 'evaluate', *ARMS, 'both'],
                        help='Default is prepare. Use evaluate with --prepare-run to submit both scoring jobs.')
    parser.add_argument('--evaluation-stamp', help='Fresh UTC YYYYMMDD-HHMMSS suffix for a replacement pair.')
    parser.add_argument('--plus8k', action='store_true',
                        help='Extend the original general and specialist samples with deal IDs 2000 through 5999.')
    for key in ('run-name','prepare-run','resume-from'):
        parser.add_argument('--'+key)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--execute', action='store_true')
    action.add_argument('--submit-prepared', action='store_true')
    args = vars(parser.parse_args(argv))
    output, execute, prepared = args.pop('output'), args.pop('execute'), args.pop('submit_prepared')
    if prepared:
        if args.pop('plus8k') or any(x is not None for x in args.values()):
            parser.error('Prepared jobs accept --output only')
        submit(output)
        return
    args['stage'] = args['stage'] or 'prepare'
    stamp = args.pop('evaluation_stamp')
    if stamp is not None and args['stage'] != 'evaluate':
        parser.error('Use --evaluation-stamp only with --stage evaluate')
    if args['stage'] == 'evaluate':
        if not args['prepare_run'] or args['run_name'] or args['resume_from']:
            parser.error('Use --stage evaluate --prepare-run NAME. Recover individual arms separately.')
        plans = build_evaluation(output, args['prepare_run'], stamp, plus8k=args['plus8k'])
    else:
        if not args['run_name']:
            parser.error('Specify --run-name')
        plans = [build_bundle(output, **args)]
    for plan in plans:
        print(_json({k:plan[k] for k in ('stage','job_name','prepare_run','project','region','uri',
                                         'machine','memory_mib','threads','workers','first_group',
                                         'scored_hands','cumulative_hands_per_arm')}))
    if execute:
        submit(output)


if __name__ == '__main__':
    main()
