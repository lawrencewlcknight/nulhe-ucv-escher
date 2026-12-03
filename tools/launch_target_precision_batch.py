#!/usr/bin/env python3
"""Prepare target-precision audit or its gated strength follow-up; dry by default."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from batch_runtime import bootstrap,job_spec
from launch_learning_check import source_archive
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from hulhe_escher.target_precision_protocol import BUCKET,specification,validate_output_uri


def build_bundle(output,*,run_name,phase='audit',audit_uri=None,project='clever-overview-399515',region='europe-west1',
                 bucket=BUCKET,service_account='fhp-escher-runner@clever-overview-399515.iam.gserviceaccount.com'):
    if not re.fullmatch(r'[a-z][a-z0-9-]{1,61}[a-z0-9]',run_name):raise ValueError('Invalid Batch name')
    for address in (bucket,audit_uri):
        if address is not None and not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+(?:/[a-zA-Z0-9_./-]+)?',address):
            raise ValueError('Invalid Cloud Storage URI')
    if phase not in ('audit','strength') or (phase=='strength')!=(audit_uri is not None):raise ValueError('Strength requires --audit-uri')
    uri=bucket.rstrip('/')+'/'+run_name;validate_output_uri(uri)
    if audit_uri:
        audit_uri=audit_uri.rstrip('/');validate_output_uri(audit_uri)
        if uri==audit_uri or uri.startswith(audit_uri+'/') or audit_uri.startswith(uri+'/'):raise ValueError('Output overlaps audit')
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    source_archive(Path(__file__).resolve().parents[1],output/'source.tar.gz')
    digest=hashlib.sha256((output/'source.tar.gz').read_bytes()).hexdigest()
    command=['python','-m','hulhe_escher.target_precision_cloud','--workspace','/workspace/target-precision','--output-uri',uri,'--phase',phase]
    if audit_uri:command+=['--audit-uri',audit_uri]
    script=bootstrap(command,uri,digest);hours=8 if phase=='audit' else 12
    job=job_spec(script,service_account,boot_disk_gb=100,max_run_seconds=hours*3600,
                 labels=dict(experiment='hulhe-target-precision',phase=phase,checkpoint='p128'))
    plan=dict(**specification(),job_name=run_name,phase=phase,source_audit_uri=audit_uri,uri=uri,project=project,region=region,
        source_sha256=digest,machine='c4-standard-16',max_task_hours=hours,automatic_retries=0,
        workers=8,training_processes=4 if phase=='strength' else 0,threads_per_training_process=2,
        metadata_only_download=True,planning_runtime_hours=[3,6] if phase=='audit' else [4,9])
    commands=[['gcloud','storage','cp','--if-generation-match=0',str(output/name),uri+'/'+name] for name in ('source.tar.gz','launch.json','job.json')]
    commands.append(['gcloud','batch','jobs','submit',run_name,'--project',project,'--location',region,'--config',str(output/'job.json')])
    plan['commands']=commands
    for name,data in [('launch.json',plan),('job.json',job)]: (output/name).write_text(json.dumps(data,indent=2)+'\n')
    (output/'batch.sh').write_text(script);return plan


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--run-name',required=True)
    p.add_argument('--phase',choices=('audit','strength'),default='audit');p.add_argument('--audit-uri')
    p.add_argument('--project',default='clever-overview-399515');p.add_argument('--region',default='europe-west1');p.add_argument('--bucket',default=BUCKET)
    p.add_argument('--service-account',default='fhp-escher-runner@clever-overview-399515.iam.gserviceaccount.com');p.add_argument('--execute',action='store_true')
    args=vars(p.parse_args(argv));execute=args.pop('execute');plan=build_bundle(**args);print(json.dumps(plan,indent=2))
    if execute:
        for command in plan['commands']:subprocess.run(command,check=True)


if __name__=='__main__':main()
