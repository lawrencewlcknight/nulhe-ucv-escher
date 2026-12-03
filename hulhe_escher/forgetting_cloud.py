"""Independent Google Batch coordinator with bounded execution and final uploads."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

from .experiment_runtime import run_child
from .forgetting_protocol import PIN,PROTOCOL,validate_output_uri
from .p104_cloud import storage
from .policy_replay_artifacts import prepare
from .residual_moment_cloud import prepare_inputs
from .train import write_json


def run_cloud(workspace,output_uri):
    output_uri=output_uri.rstrip('/');validate_output_uri(output_uri)
    root=Path(workspace);root.mkdir(parents=True,exist_ok=False)
    output=root/'results';output.mkdir();tick=time.monotonic();deadline=tick+5.5*3600
    status=dict(protocol=PROTOCOL,status='STARTING',output_uri=output_uri)
    stop=threading.Event();lock=threading.Lock()
    def stage(name):
        status.update(status=name,elapsed_seconds=time.monotonic()-tick)
        write_json(output/'cloud_status.json',status)
    def sync(final=False):
        with lock:
            # Raw training arrays remain scratch. Compact reports and model-only
            # diagnostic snapshots suffice to review the result, not to resume.
            exclude=r'(^cloud_status\.json$|\.tmp$|\.npz$|\.npy$|(^|/)data/)'
            if not final:exclude+=r'|\.pt$|\.log$'
            storage('rsync','--recursive','--exclude',exclude,output,output_uri)
            storage('cp',output/'cloud_status.json',output_uri+'/cloud_status.json')
    def publish():
        while not stop.wait(120):
            try:sync()
            except Exception as exc:print(f'Periodic upload failed: {exc}; final upload remains mandatory.',flush=True)
    stage('STARTING');publisher=threading.Thread(target=publish,daemon=True);publisher.start()
    try:
        stage('PREPARING')
        state,policy,provenance=prepare_inputs(root)
        subset=prepare(PIN['source_uri']+f"/training/state_{PIN['iteration']:06d}",state)
        provenance.update(metadata_only=False,policy_replay_subset=subset)
        write_json(output/'provenance.json',provenance)
        budget=min(4.5*3600,deadline-time.monotonic()-180)
        if budget<600:raise TimeoutError('Insufficient diagnostic budget after input transfer')
        stage('DIAGNOSTIC')
        result=run_child([sys.executable,'-m','hulhe_escher.forgetting_experiment','--state',str(state),
            '--policy',str(policy),'--output',str(output/'diagnostic'),'--workers','8','--threads','8',
            '--max-seconds',str(budget-30)],output/'diagnostic.log',timeout=budget)
        if result['returncode']!=0 or result['timed_out']:raise RuntimeError('Diagnostic failed or exceeded ceiling; partial reports preserved')
        summary=json.loads((output/'diagnostic/summary.json').read_text())
        if summary['status']!='COMPLETE' or not summary['source_preserved']:raise RuntimeError('Incomplete or source-mutating diagnostic')
        status.update(gate_passed=summary['gate']['passed'],selected_weight=summary['selection']['selected_weight'])
        stage('COMPLETE')
    except BaseException as exc:
        status['reason']=f'{type(exc).__name__}: {exc}';stage('FAILED');raise
    finally:
        stop.set();publisher.join(timeout=1);sync(final=True)
    return status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',required=True);p.add_argument('--output-uri',required=True)
    run_cloud(**vars(p.parse_args()))


if __name__=='__main__':main()
