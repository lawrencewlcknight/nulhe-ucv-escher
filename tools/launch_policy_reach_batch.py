#!/usr/bin/env python3
"""Build a temporal policy-reach Batch experiment; submit only with --execute."""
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
from hulhe_escher.policy_reach_protocol import (SNAPSHOTS,BUCKET,FIT_SEEDS,BUDGETS,PROTOCOL,
    TRAJECTORIES_PER_PLAYER_SNAPSHOT,CAPACITY,QUERY_HANDS,validate_output_uri)


def build_bundle(output,*,run_name,project='clever-overview-399515',region='europe-west1',
                 bucket=BUCKET,service_account='fhp-escher-runner@clever-overview-399515.iam.gserviceaccount.com'):
    if not re.fullmatch(r'[a-z][a-z0-9-]{1,61}[a-z0-9]',run_name):raise ValueError('Invalid Batch name')
    if not re.fullmatch(r'gs://[a-z0-9][a-z0-9._-]+(?:/[a-zA-Z0-9_./-]+)?',bucket):raise ValueError('Invalid bucket')
    uri=bucket.rstrip('/')+'/'+run_name;validate_output_uri(uri)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    source_archive(Path(__file__).resolve().parents[1],output/'source.tar.gz')
    digest=hashlib.sha256((output/'source.tar.gz').read_bytes()).hexdigest()
    script=bootstrap(['python','-m','hulhe_escher.policy_reach_cloud',
                      '--workspace','/workspace/policy-reach','--output-uri',uri],uri,digest)
    job=job_spec(script,service_account,boot_disk_gb=200,max_run_seconds=10*3600,
                 labels=dict(experiment='hulhe-policy-reach'))
    plan=dict(protocol=PROTOCOL,job_name=run_name,project=project,region=region,uri=uri,
        source_sha256=digest,snapshots=SNAPSHOTS,machine='c4-standard-16',workers=8,fit_threads=8,
        disk_gb=200,maximum_task_hours=10,coordinator_hours=9,automatic_retries=0,
        adaptive_trajectories=10*TRAJECTORIES_PER_PLAYER_SNAPSHOT,
        fixed_trajectories=10*TRAJECTORIES_PER_PLAYER_SNAPSHOT,replay_capacity_per_stream=CAPACITY,
        fit_seeds=list(FIT_SEEDS),budgets=list(BUDGETS),independent_query_hands=QUERY_HANDS,
        historical_replay_used=False,regret_critic_calibration_updates=0,
        evaluation=dict(pilot_groups=10000,minimum_groups=100000,maximum_groups=400000,
            target_effect_bb100=2.,power=.8,familywise_alpha=.05,alpha_per_test=.025,
            tests=['head_to_head','fo2_improvement'],sample_not_reduced_for_runtime=True),
        cleanup='Batch releases VM and disk; GCS results persist. Historical runs untouched.')
    commands=[['gcloud','storage','cp','--if-generation-match=0',str(output/name),uri+'/'+name]
              for name in ('source.tar.gz','launch.json','job.json')]
    commands.append(['gcloud','batch','jobs','submit',run_name,'--project',project,
                     '--location',region,'--config',str(output/'job.json')])
    plan['commands']=commands
    for name,data in [('launch.json',plan),('job.json',job)]:
        (output/name).write_text(json.dumps(data,indent=2)+'\n')
    (output/'batch.sh').write_text(script)
    return plan


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--run-name',required=True)
    p.add_argument('--project',default='clever-overview-399515');p.add_argument('--region',default='europe-west1')
    p.add_argument('--bucket',default=BUCKET)
    p.add_argument('--service-account',default='fhp-escher-runner@clever-overview-399515.iam.gserviceaccount.com')
    p.add_argument('--execute',action='store_true')
    args=vars(p.parse_args());execute=args.pop('execute');plan=build_bundle(**args)
    print(json.dumps(plan,indent=2))
    if execute:
        for command in plan['commands']:subprocess.run(command,check=True)


if __name__=='__main__':main()
