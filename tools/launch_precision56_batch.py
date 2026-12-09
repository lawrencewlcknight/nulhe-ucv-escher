#!/usr/bin/env python3
"""Prepare a fresh Precision 56-hour Batch job; submitting is explicit."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from batch_runtime import bootstrap, job_spec, PYTHON_IMAGE, VM_IMAGE
from launch_learning_check import source_archive
from launch_scaling_batch import submit as submit_scaling

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from hulhe_escher.precision56_config import specification, BUCKET, experiment_prefix, JOB_HOURS


def build_bundle(output, *, run_name, network='standard'):
    prefix=experiment_prefix(network)
    if not re.fullmatch(r'[a-z][a-z0-9-]{1,61}[a-z0-9]',run_name) or not run_name.startswith(prefix):
        raise ValueError('Use a new Batch name beginning '+prefix)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    uri=BUCKET+'/'+run_name
    source_archive(Path(__file__).resolve().parents[1],output/'source.tar.gz')
    digest=hashlib.sha256((output/'source.tar.gz').read_bytes()).hexdigest()
    script=bootstrap(['python','-m','hulhe_escher.precision56_experiment',
        '--output','/workspace/precision56','--network',network,'--upload-uri',uri],uri,digest)
    job=job_spec(script,'fhp-escher-runner@clever-overview-399515.iam.gserviceaccount.com',
        boot_disk_gb=200,max_run_seconds=JOB_HOURS*3600,
        labels=dict(experiment=prefix.rstrip('-'),sampler='objective-mass'))
    plan=dict(specification(network),job_name=run_name,project='clever-overview-399515',
        region='europe-west1',uri=uri,source_sha256=digest,machine='c4-standard-16',
        collection_workers=8,training_threads=8,python_container=PYTHON_IMAGE,vm_image=VM_IMAGE)
    plan['job_sha256']=hashlib.sha256((json.dumps(job,indent=2)+'\n').encode()).hexdigest()
    for name,data in [('launch.json',plan),('job.json',job),('scaling-config.json',plan['config'])]:
        (output/name).write_text(json.dumps(data,indent=2)+'\n')
    (output/'batch.sh').write_text(script)
    return plan


def submit(output, *, network='standard'):
    output=Path(output);plan=json.loads((output/'launch.json').read_text())
    expected=specification(network)
    prefix=experiment_prefix(network)
    if (not re.fullmatch(re.escape(prefix)+r'[a-z0-9-]+', plan['job_name'])
            or plan['uri']!=BUCKET+'/'+plan['job_name']):
        raise ValueError('Prepared bundle has the wrong Precision output prefix')
    if any(plan.get(k)!=v for k,v in expected.items()) or json.loads((output/'scaling-config.json').read_text())!=expected['config']:
        raise ValueError('Prepared bundle differs from the locked precision56 contract')
    if network=='wide' or 'job_sha256' in plan:
        if hashlib.sha256((output/'job.json').read_bytes()).hexdigest()!=plan.get('job_sha256'):
            raise ValueError('Prepared Precision job hash mismatch')
    submit_scaling(output)


def main(argv=None, *, network='standard'):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--run-name');p.add_argument('--execute',action='store_true');p.add_argument('--submit-prepared',action='store_true')
    a=p.parse_args(argv)
    if a.submit_prepared:
        if a.run_name or a.execute:p.error('Use --submit-prepared with --output only')
        submit(a.output,network=network)
    else:
        if not a.run_name:p.error('--run-name is required')
        print(json.dumps(build_bundle(a.output,run_name=a.run_name,network=network),indent=2))
        if a.execute:submit(a.output,network=network)


if __name__=='__main__':main()
