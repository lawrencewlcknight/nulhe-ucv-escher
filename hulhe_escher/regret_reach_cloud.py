"""Standalone Batch runner for the small-game audit; no checkpoint downloads."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

from .experiment_runtime import run_child
from .p104_cloud import storage
from .policy_reach_protocol import validate_output_uri
from .regret_reach_protocol import PROTOCOL
from .train import write_json


def run_cloud(workspace,output_uri):
    output_uri=output_uri.rstrip('/');validate_output_uri(output_uri)
    root=Path(workspace);root.mkdir(parents=True,exist_ok=False)
    output=root/'results';output.mkdir()
    started=time.monotonic();status=dict(status='STARTING',protocol=PROTOCOL,output_uri=output_uri)
    stop=threading.Event();lock=threading.Lock()
    def stage(name):
        status.update(status=name,seconds=time.monotonic()-started)
        write_json(output/'cloud_status.json',status)
    def sync():
        with lock:
            storage('rsync','--recursive','--exclude',r'(^cloud_status\.json$|\.tmp$|\.log$)',output,output_uri)
            storage('cp',output/'cloud_status.json',output_uri+'/cloud_status.json')
    def publish():
        while not stop.wait(120):
            try:sync()
            except Exception as exc:print(f'Periodic upload failed: {exc}; final upload remains.',flush=True)
    stage('STARTING');publisher=threading.Thread(target=publish,daemon=True);publisher.start()
    try:
        stage('AUDITING')
        result=run_child([sys.executable,'-m','hulhe_escher.regret_reach_audit',
            '--output',str(output/'audit'),'--workers','8','--max-seconds','7200'],output/'audit.log',timeout=7260)
        if result['timed_out'] or result['returncode']!=0:raise RuntimeError('Audit failed or timed out; partial analytical results preserved')
        report=json.loads((output/'audit/summary.json').read_text())
        if report['status']!='COMPLETE' or not report['production_source_unchanged']:
            raise RuntimeError('Audit completeness/source checks failed')
        stage('COMPLETE')
    except BaseException as exc:
        status['reason']=f'{type(exc).__name__}: {exc}';stage('FAILED');raise
    finally:
        stop.set();publisher.join(timeout=1);sync()
    return status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',required=True);p.add_argument('--output-uri',required=True)
    run_cloud(**vars(p.parse_args()))


if __name__=='__main__':main()
