"""Bounded Batch coordinator with pinned source and mandatory publication."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

from .advanced_search_cloud import prepare_source
from .checkpointing import sha256_file
from .experiment_runtime import run_child
from .p104_cloud import storage
from .river_learning_protocol import (PROTOCOL,POLICY_SHA256,SOURCE_URI,
    MANIFEST_SHA256,EXPERIMENT_SECONDS,specification,validate_output_uri)
from .train import write_json


def run_cloud(workspace,output_uri):
    output_uri=output_uri.rstrip('/'); validate_output_uri(output_uri)
    root=Path(workspace); root.mkdir(parents=True,exist_ok=False)
    output=root/'results'; output.mkdir()
    started=time.monotonic(); stop=threading.Event(); lock=threading.Lock()
    status=dict(protocol=PROTOCOL,status='STARTING',output_uri=output_uri)
    def stage(name):
        status.update(status=name,elapsed_seconds=time.monotonic()-started)
        write_json(output/'cloud_status.json',status)
    def sync(final=False):
        with lock:
            # Publish generated targets and students at completion so they can
            # be reused. The analytical download uses an explicit allowlist.
            exclude=r'(^cloud_status\.json$|\.tmp$)'
            if not final: exclude+=r'|\.log$|\.jsonl$|\.pt$|\.pkl$'
            storage('rsync','--recursive','--exclude',exclude,output,output_uri)
            storage('cp',output/'cloud_status.json',output_uri+'/cloud_status.json')
    def publish():
        while not stop.wait(120):
            try: sync()
            except Exception as exc: print(f'Periodic publication failed: {exc}; final publication remains mandatory.',flush=True)
    stage('STARTING'); publisher=threading.Thread(target=publish,daemon=True); publisher.start()
    try:
        policy=prepare_source(root/'source')
        write_json(output/'provenance.json',dict(source_uri=SOURCE_URI,policy_sha256=POLICY_SHA256,
            manifest_sha256=MANIFEST_SHA256,source_read_only=True,replay_downloaded=False,
            full_training_state_downloaded=False))
        write_json(output/'specification.json',specification())
        assets=root/'fo2'
        stage('PREPARING_FO2')
        result=run_child([sys.executable,'-m','hulhe_escher.fo2_setup','--assets',str(assets)],
            output/'fo2_setup.log',timeout=1800)
        if result['returncode']!=0 or result['timed_out']: raise RuntimeError('FO2 preparation failed')
        stage('RUNNING_EXPERIMENT')
        command=[sys.executable,'-m','hulhe_escher.river_learning_experiment',
            '--policy',str(policy),'--output',str(output/'experiment'),'--assets',str(assets)]
        result=run_child(command,output/'experiment.log',timeout=EXPERIMENT_SECONDS+120)
        status['source_preserved']=sha256_file(policy)==POLICY_SHA256
        if not status['source_preserved']: raise RuntimeError('Frozen source policy changed')
        if result['returncode']!=0 or result['timed_out']: raise RuntimeError('Experiment failed or exceeded guard; partial reports preserved')
        report=json.loads((output/'experiment/report.json').read_text())
        if report['status']!='COMPLETE': raise RuntimeError('Experiment did not complete confirmation')
        status.update(primary=report['evaluation']['results']['fo2']['delta_bb'],
                      power_limited=report['evaluation']['plan']['power_limited'])
        stage('COMPLETE')
    except BaseException as exc:
        status['reason']=f'{type(exc).__name__}: {exc}'; stage('FAILED'); raise
    finally:
        stop.set(); publisher.join(timeout=1); sync(final=True)
    return status


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',required=True); parser.add_argument('--output-uri',required=True)
    run_cloud(**vars(parser.parse_args(argv)))


if __name__=='__main__': main()
