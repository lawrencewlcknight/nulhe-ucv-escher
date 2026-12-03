"""Independent metadata-only Batch coordinator; original P128 is read-only."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

from .checkpointing import sha256_file
from .experiment_runtime import run_child
from .p104_cloud import storage
from .policy_replay_artifacts import prepare
from .residual_moment_protocol import PIN, PROTOCOL, validate_output_uri
from .residual_moment_runtime import load_runtime
from .train import write_json


def prepare_inputs(root):
    source=Path(root)/'source';source.mkdir()
    state=source/f"state_{PIN['iteration']:06d}"
    prepare(PIN['source_uri']+f"/training/state_{PIN['iteration']:06d}",state,metadata_only=True)
    policy=source/'P128.pkl';storage('cp',PIN['source_uri']+'/P128.pkl',policy)
    runtime=load_runtime(state,policy)
    return state,policy,dict(source_uri=PIN['source_uri'],source_iteration=runtime.source_iteration,
        policy_sha256=sha256_file(policy),manifest_sha256=sha256_file(state/'manifest.json'),
        trainer_fingerprint=PIN['source_fingerprint'],metadata_only=True,source_read_only=True)


def run_cloud(workspace,output_uri):
    output_uri=output_uri.rstrip('/');validate_output_uri(output_uri)
    root=Path(workspace);root.mkdir(parents=True,exist_ok=False)
    output=root/'results';output.mkdir()
    start=time.monotonic();deadline=start+7*3600
    status=dict(status='STARTING',protocol=PROTOCOL,output_uri=output_uri)
    stop=threading.Event();lock=threading.Lock()
    def stage(name):
        status.update(status=name,elapsed_seconds=time.monotonic()-start)
        write_json(output/'cloud_status.json',status)
    def sync(final=False):
        with lock:
            exclude=r'(^cloud_status\.json$|\.tmp$)'+('' if final else r'|\.npz$|\.log$')
            storage('rsync','--recursive','--exclude',exclude,output,output_uri)
            storage('cp',output/'cloud_status.json',output_uri+'/cloud_status.json')
    def publish():
        while not stop.wait(120):
            try:sync()
            except Exception as exc:print(f'Periodic upload failed: {exc}; final upload remains.',flush=True)
    stage('STARTING');publisher=threading.Thread(target=publish,daemon=True);publisher.start()
    def child(name,module,args,cap,receipt):
        budget=min(cap,deadline-time.monotonic()-120)
        if budget<120:raise TimeoutError('Coordinator budget exhausted before '+name)
        stage(name.upper())
        result=run_child([sys.executable,'-m',module,*map(str,args),'--max-seconds',str(budget-30)],
                         output/(name+'.log'),timeout=budget)
        if result['timed_out'] or result['returncode']!=0:
            raise RuntimeError(name+' failed or timed out; partial results preserved')
        data=json.loads((output/receipt).read_text())
        if data['status']!='COMPLETE':raise RuntimeError(name+' incomplete')
        return data
    try:
        child('exact','hulhe_escher.residual_moment_exact',['--output',output/'exact.json'],1200,'exact.json')
        stage('PREPARING');state,policy,provenance=prepare_inputs(root)
        write_json(output/'provenance.json',provenance)
        summary=child('audit','hulhe_escher.residual_moment_audit',
            ['--state',state,'--policy',policy,'--output',output/'audit','--workers',8,
             '--exact-report',output/'exact.json'],6.5*3600,'audit/summary.json')
        if not summary['source_preserved']:raise RuntimeError('Source integrity check failed')
        stage('COMPLETE')
    except BaseException as exc:
        status['reason']=f'{type(exc).__name__}: {exc}';stage('FAILED');raise
    finally:
        stop.set();publisher.join(timeout=1)
        sync(final=True)
    return status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',required=True);p.add_argument('--output-uri',required=True)
    run_cloud(**vars(p.parse_args()))


if __name__=='__main__':main()
