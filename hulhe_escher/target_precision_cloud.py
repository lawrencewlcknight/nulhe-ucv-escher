"""Two independently submitted Batch phases with an enforced precision gate."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time
from .experiment_runtime import run_child
from .p104_cloud import storage
from .residual_moment_cloud import prepare_inputs
from .target_precision_train import validate_audit
from .target_precision_protocol import PROTOCOL,validate_output_uri
from .train import write_json


def run_cloud(workspace,output_uri,phase='audit',audit_uri=None):
    output_uri=output_uri.rstrip('/');validate_output_uri(output_uri)
    if phase not in ('audit','strength'):raise ValueError('Invalid phase')
    if (phase=='strength')!=(audit_uri is not None):raise ValueError('Strength phase requires completed audit URI')
    if audit_uri:
        audit_uri=audit_uri.rstrip('/');validate_output_uri(audit_uri)
        if output_uri==audit_uri or output_uri.startswith(audit_uri+'/') or audit_uri.startswith(output_uri+'/'):
            raise ValueError('Output overlaps source audit')
    root=Path(workspace);root.mkdir(parents=True,exist_ok=False);output=root/'results';output.mkdir()
    status=dict(status='STARTING',protocol=PROTOCOL,phase=phase);stop=threading.Event();lock=threading.Lock()
    def stage(name):status['status']=name;write_json(output/'cloud_status.json',status)
    def sync():
        with lock:
            storage('rsync','--recursive','--exclude',r'(^cloud_status\.json$|\.tmp$|\.log$)',output,output_uri)
            storage('cp',output/'cloud_status.json',output_uri+'/cloud_status.json')
    def publish():
        while not stop.wait(120):
            try:sync()
            except Exception as exc:print(f'Periodic publication failed: {exc}',flush=True)
    stage('STARTING');publisher=threading.Thread(target=publish,daemon=True);publisher.start()
    def child(name,module,args,seconds,receipt):
        stage(name.upper());r=run_child([sys.executable,'-m',module,*map(str,args)],output/(name+'.log'),timeout=seconds)
        if r['timed_out'] or r['returncode']!=0:raise RuntimeError(name+' failed or timed out')
        data=json.loads((output/receipt).read_text())
        if data['status']!='COMPLETE':raise RuntimeError(name+' incomplete')
        return data
    try:
        if phase=='strength':
            storage('cp',audit_uri+'/audit/summary.json',output/'source_audit.json')
            validate_audit(json.loads((output/'source_audit.json').read_text()))
            status['source_audit_uri']=audit_uri
        stage('PREPARING');state,policy,provenance=prepare_inputs(root);write_json(output/'provenance.json',provenance)
        if phase=='audit':
            child('audit','hulhe_escher.target_precision_audit',['--state',state,'--policy',policy,'--output',output/'audit',
                  '--workers',8,'--max-seconds',6.5*3600],6.5*3600+60,'audit/summary.json')
        else:
            child('training','hulhe_escher.target_precision_train',['--state',state,'--policy',policy,
                  '--audit',output/'source_audit.json','--output',output/'training','--max-seconds',4*3600],4*3600+60,'training/summary.json')
            stage('PREPARING_OPPONENT')
            r=run_child([sys.executable,'-m','hulhe_escher.fo2_setup','--assets',str(root/'fo2')],output/'fo2.log',timeout=1200)
            if r['returncode']!=0 or r['timed_out']:raise RuntimeError('FO2 setup failed')
            child('evaluation','hulhe_escher.target_precision_evaluate',['--manifest',output/'training/summary.json',
                  '--output',output/'evaluation','--assets',root/'fo2','--workers',8,'--max-seconds',6*3600],6*3600+60,'evaluation/report.json')
        stage('COMPLETE')
    except BaseException as exc:status['reason']=f'{type(exc).__name__}: {exc}';stage('FAILED');raise
    finally:stop.set();publisher.join(timeout=1);sync()
    return status


def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',required=True);p.add_argument('--output-uri',required=True)
    p.add_argument('--phase',choices=('audit','strength'),default='audit');p.add_argument('--audit-uri')
    run_cloud(**vars(p.parse_args()))


if __name__=='__main__':main()
