"""Google Batch coordinator: one pinned playable policy, no replay/full models."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

from .checkpointing import sha256_file
from .experiment_runtime import run_child
from .p104_cloud import storage
from .river_resolving_protocol import PIN,PROTOCOL,validate_output_uri
from .train import write_json


def run_cloud(workspace,output_uri):
    output_uri=output_uri.rstrip('/');validate_output_uri(output_uri)
    root=Path(workspace);root.mkdir(parents=True,exist_ok=False)
    output=root/'results';output.mkdir();tick=time.monotonic();deadline=tick+7.5*3600
    status=dict(protocol=PROTOCOL,status='STARTING',output_uri=output_uri)
    stop=threading.Event();lock=threading.Lock()
    def stage(name):
        status.update(status=name,elapsed_seconds=time.monotonic()-tick)
        write_json(output/'cloud_status.json',status)
    def sync(final=False):
        with lock:
            exclude=r'(^cloud_status\.json$|\.tmp$)'+('' if final else r'|\.log$|\.jsonl$')
            storage('rsync','--recursive','--exclude',exclude,output,output_uri)
            storage('cp',output/'cloud_status.json',output_uri+'/cloud_status.json')
    def publish():
        while not stop.wait(120):
            try:sync()
            except Exception as exc:print(f'Periodic upload failed: {exc}; final upload remains mandatory.',flush=True)
    stage('STARTING');publisher=threading.Thread(target=publish,daemon=True);publisher.start()
    try:
        stage('PREPARING')
        source=root/'source';source.mkdir();policy=source/'P128.pkl'
        storage('cp',PIN['source_uri']+'/P128.pkl',policy)
        actual=sha256_file(policy)
        if actual!=PIN['policy_sha256']:raise ValueError('Pinned source policy checksum mismatch')
        write_json(output/'provenance.json',dict(source_uri=PIN['source_uri'],policy_sha256=actual,
            read_only=True,replay_downloaded=False,full_training_state_downloaded=False))
        assets=root/'fo2'
        setup=run_child([sys.executable,'-m','hulhe_escher.fo2_setup','--assets',str(assets)],
            output/'opponent_setup.log',timeout=1200)
        if setup['returncode']!=0 or setup['timed_out']:raise RuntimeError('Pinned Fell Omen 2 setup failed')
        budget=min(7*3600,deadline-time.monotonic()-180)
        if budget<600:raise TimeoutError('Insufficient diagnostic budget after setup')
        stage('EXPERIMENT')
        result=run_child([sys.executable,'-m','hulhe_escher.river_resolving_experiment','--policy',str(policy),
            '--assets',str(assets),'--output',str(output/'experiment'),'--workers','8',
            '--max-seconds',str(budget-30)],output/'experiment.log',timeout=budget)
        if result['returncode']!=0 or result['timed_out']:raise RuntimeError('Experiment failed or exceeded ceiling; partial reports preserved')
        summary=json.loads((output/'experiment/summary.json').read_text())
        if summary['status']!='COMPLETE' or not summary['source_preserved']:raise RuntimeError('Incomplete or source-mutating experiment')
        status.update(selected_budget=summary['selected_budget'],decision=summary['decision']);stage('COMPLETE')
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
