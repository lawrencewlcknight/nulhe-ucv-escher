"""Independent, bounded Google Batch job; sources and production learners read-only."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

from .checkpointing import sha256_file
from .experiment_runtime import run_child
from .fo2_setup import prepare as prepare_fo2
from .p104_cloud import storage
from .policy_reach_core import FrozenSnapshot
from .policy_reach_protocol import SNAPSHOTS,BUCKET,PROTOCOL,validate_output_uri
from .policy_replay_artifacts import prepare
from .train import write_json


def prepare_inputs(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=False);rows=[]
    for pin in SNAPSHOTS:
        source=BUCKET+'/'+pin['run'];dest=root/pin['label'];dest.mkdir()
        state=dest/f"state_{pin['iteration']:06d}"
        # No historical policy/regret/critic replay shards are downloaded.
        prepare(source+f"/training/state_{pin['iteration']:06d}",state,metadata_only=True)
        policy=dest/(pin['label']+'.pkl');storage('cp',source+'/'+policy.name,policy)
        if sha256_file(policy)!=pin['policy_sha256']:raise ValueError('Pinned policy mismatch: '+pin['label'])
        if ('state_manifest_sha256' in pin and
                sha256_file(state/'manifest.json')!=pin['state_manifest_sha256']):
            raise ValueError('Pinned state manifest mismatch')
        snapshot=FrozenSnapshot(state,policy)
        if snapshot.iteration!=pin['iteration']:raise ValueError('Pinned iteration mismatch')
        rows.append(dict(label=pin['label'],source_uri=source,state=str(state.resolve()),
            policy=str(policy.resolve()),**snapshot.identity))
    manifest=root/'inputs.json'
    write_json(manifest,dict(protocol=PROTOCOL,smoke=False,snapshots=rows,
        source_read_only=True,historical_replay_downloaded=False,metadata_checksums_verified=True))
    return manifest


def summary(output):
    data={name:json.loads((output/path).read_text()) for name,path in
          [('exact','exact/report.json'),('collection','collection/collection.json'),
           ('fit','fit/experiment.json'),('evaluation','evaluation/report.json')]}
    write_json(output/'summary.json',dict(status='COMPLETE',protocol=PROTOCOL,**data))
    lines=['# Temporal average-policy reach experiment','',
        'Five frozen historical strategies; no new regret learning and no repair of historical replay.',
        'A = adaptive/uncorrected, B = identical adaptive rows with prefix correction, C = fixed uniform.',
        '', '| Comparison | bb/100 | 97.5% interval | Conclusion |','|---|---:|---|---|']
    for name,row in data['evaluation']['results'].items():
        lines.append(f"| {name} | {row['bb_per_100']:+.3f} | {row['interval']} | {row['conclusion']} |")
    lines += ['', 'Two fitting seeds averaged within each deal group; pilot excluded.',
        'Intervals condition on the frozen strategies, collected replay and fitted policies.', '',
        '| Arm | Seed | Selected updates | Exact-query audit weighted KL |','|---|---:|---:|---:|']
    for row in data['fit']['results']:
        metric=row['exact_query_metrics']['audit']['overall']
        value=metric['weighted_kl'] if metric else None
        lines.append(f"| {row['arm']} | {row['fit_seed']} | {row['fit']['selected_update']} | {value} |")
    lines += ['', 'Inspect correction ESS and tails before attributing a null result to absence of bias.',
        'A positive result supports a prospective collection change, not a claim that all historical replay is repaired.']
    (output/'report.md').write_text('\n'.join(lines)+'\n')


def run_cloud(workspace,output_uri):
    output_uri=output_uri.rstrip('/');validate_output_uri(output_uri)
    root=Path(workspace);root.mkdir(parents=True,exist_ok=False)
    output=root/'results';output.mkdir()
    started=time.monotonic();deadline=started+9*3600
    status=dict(status='STARTING',protocol=PROTOCOL,output_uri=output_uri)
    stop=threading.Event();upload_lock=threading.Lock()
    def stage(name):
        status.update(status=name,elapsed_seconds=time.monotonic()-started)
        write_json(output/'cloud_status.json',status)
    def sync(final=False):
        with upload_lock:
            excluded=r'(^cloud_status\.json$|\.tmp$)'+('' if final else r'|\.jsonl$')
            storage('rsync','--recursive','--exclude',excluded,output,output_uri)
            storage('cp',output/'cloud_status.json',output_uri+'/cloud_status.json')
    def publish():
        while not stop.wait(120):
            try:sync()
            except Exception as exc:print(f'Periodic upload failed: {exc}; final publication remains.',flush=True)
    stage('STARTING');publisher=threading.Thread(target=publish,daemon=True);publisher.start()
    def child(name,module,args,cap,receipt):
        remaining=deadline-time.monotonic()
        if remaining<120:raise TimeoutError('Coordinator budget exhausted before '+name)
        budget=min(cap,remaining-60);stage(name.upper())
        (output/name).mkdir(exist_ok=True) if name=='exact' else None
        command=[sys.executable,'-m',module,*map(str,args),'--max-seconds',str(budget-30)]
        result=run_child(command,output/(name+'.log'),timeout=budget)
        if result['timed_out'] or result['returncode']!=0:
            raise RuntimeError(name+' failed or exceeded its stage guard')
        if json.loads((output/receipt).read_text())['status']!='COMPLETE':
            raise RuntimeError(name+' incomplete; partial results preserved')
    try:
        # Correctness gate runs BEFORE any expensive Hold'em collection or fitting.
        child('exact','hulhe_escher.policy_reach_exact',
            ['--output',output/'exact/report.json'],1200,'exact/report.json')
        stage('PREPARING');inputs=prepare_inputs(root/'source')
        write_json(output/'provenance.json',json.loads(inputs.read_text()))
        assets=root/'fo2-assets';prepare_fo2(assets)
        child('collection','hulhe_escher.policy_reach_experiment',
            ['collect','--inputs',inputs,'--output',output/'collection','--scratch',root/'scratch','--workers',8],
            7200,'collection/collection.json')
        child('fit','hulhe_escher.policy_reach_experiment',
            ['fit','--inputs',inputs,'--collection',output/'collection/collection.json',
             '--output',output/'fit','--threads',8],7200,'fit/experiment.json')
        child('evaluation','hulhe_escher.policy_reach_evaluate',
            ['--manifest',output/'fit/experiment.json','--output',output/'evaluation','--assets',assets,'--workers',8],
            21600,'evaluation/report.json')
        summary(output);stage('COMPLETE')
    except BaseException as exc:
        status['reason']=f'{type(exc).__name__}: {exc}';stage('FAILED');raise
    finally:
        stop.set();publisher.join(timeout=1)
        # Lock prevents an older periodic upload overtaking the final receipt.
        sync(final=True)
    return status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',required=True);p.add_argument('--output-uri',required=True)
    run_cloud(**vars(p.parse_args()))


if __name__=='__main__':main()
