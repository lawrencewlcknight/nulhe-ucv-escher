"""Frozen P128 audit: validation selection precedes untouched assessment."""
import argparse
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import torch

from .checkpointing import sha256_file
from .p104_supervision import results
from .supervision_positions import encounters
from .target_precision_positions import select_positions,analyse
from .target_precision_statistics import summarise,select,aggregate
from .target_precision_protocol import specification,ARMS
from .target_precision_runtime import load_runtime
from .target_precision_exact import run as exact_run
from .train import write_json

_RUNTIME=None
_ERROR=None
_DEADLINE=None


def initialise(state,policy,smoke,deadline):
    global _RUNTIME,_ERROR,_DEADLINE
    _DEADLINE=deadline;_ERROR=None
    try:
        torch.set_num_threads(1);_RUNTIME=load_runtime(state,policy,smoke)
    except Exception as exc:_ERROR=repr(exc)


def check():
    if _ERROR:raise RuntimeError(_ERROR)
    if time.monotonic()>_DEADLINE:raise TimeoutError('Target precision budget exhausted')


def collect_task(args):check();return encounters(_RUNTIME,*args,check=check)


def analyse_task(args):
    position,options,output=args;check()
    report,arrays=analyse(_RUNTIME,position,check=check,**options)
    path=Path(output)/(position['id']+'.npz');np.savez_compressed(path,**arrays)
    report['artifact_sha256']=sha256_file(path);replicas={}
    if not options.get('pilot',False):report['statistics'],replicas=summarise(report,arrays)
    write_json(path.with_suffix('.json'),report)
    return report,replicas


def forecast(pilots,positions,config,workers):
    per_street={}
    for street in (4,5):
        estimates=[]
        for r in pilots:
            if len(r['position']['board'])!=street:continue
            s=r['stage_cpu_seconds'];ref=1 if street==5 else config['reference_samples']/8
            mult=config['hidden']*config['repeats']/(r['hidden']*r['repeats'])
            estimates.append(s['ranges']+s['reference']*ref+s['sampling']*mult)
        if not estimates:raise ValueError('Pilot must cover turn and river')
        per_street[street]=max(estimates)
    # Conservatively charge all arms even though assessment retains only two.
    cpu=sum(per_street[len(p['board'])] for p in positions)
    return dict(cpu_seconds=cpu,conservative_wall_seconds=1.5*cpu/workers+300,
                sample_reduction_allowed=False,by_street=per_street)


def run(state,policy,output,workers=8,max_seconds=6.5*3600,smoke=False):
    state,policy,output=map(Path,(state,policy,output))
    if workers<1 or not np.isfinite(max_seconds) or max_seconds<=0:raise ValueError('Invalid runtime budget')
    for source in (state.resolve(),policy.resolve()):
        if source==output.resolve() or source in output.resolve().parents or output.resolve() in source.parents:
            raise ValueError('Output overlaps source')
    output.mkdir(parents=True,exist_ok=False)
    for name in ('pilot','positions'):(output/name).mkdir()
    before={p:sha256_file(p) for p in state.rglob('*') if p.is_file()};before[policy]=sha256_file(policy)
    config=specification(smoke);report=dict(status='RUNNING',**config);reports=[];replicas={};pool=None
    started=time.monotonic();deadline=started+max_seconds
    write_json(output/'protocol.json',config)
    try:
        exact=exact_run(output/'exact.json',min(300,max_seconds))
        pool=mp.get_context('spawn').Pool(workers,initializer=initialise,initargs=(state,policy,smoke,deadline))
        n=config['trajectories'];rows=[]
        for batch in results(pool,collect_task,[(i,min(64,n-i)) for i in range(0,n,64)],deadline):rows.extend(batch)
        panel=select_positions(rows,smoke);write_json(output/'panel.json',panel)
        if panel['status']!='COMPLETE':raise RuntimeError('Insufficient outcome-blind position coverage')
        pilots=[p for p in panel['positions'] if p['partition']=='pilot']
        tasks=[(p,dict(arms=ARMS,hidden=4,repeats=2,reference_samples=8,pilot=True),output/'pilot') for p in pilots]
        pilot=[r for r,_ in results(pool,analyse_task,tasks,deadline)]
        positions=[p for p in panel['positions'] if p['partition']!='pilot']
        projection=forecast(pilot,positions,config,workers);write_json(output/'runtime_projection.json',projection)
        if not smoke and projection['conservative_wall_seconds']>deadline-time.monotonic():
            raise TimeoutError('Full predeclared sample would exceed remaining time')
        decision=None
        for part in ('validation','assessment'):
            arms=ARMS if decision is None else tuple(dict.fromkeys(('current',decision['selected'])))
            options={k:config[k] for k in ('hidden','repeats','reference_samples')};options['arms']=arms
            tasks=[(p,options,output/'positions') for p in positions if p['partition']==part]
            for r,reps in results(pool,analyse_task,tasks,deadline):
                reports.append(r);replicas[r['id']]=reps
                write_json(output/'progress.json',dict(completed=len(reports),phase=part))
            if decision is None:
                decision=select([r for r in reports if r['position']['partition']=='validation'])
                write_json(output/'selection.json',decision)
        selected=decision['selected'];assessment=[r for r in reports if r['position']['partition']=='assessment']
        primary=aggregate(assessment,replicas,selected,bootstrap=40 if smoke else 2000)
        streets={str(s):aggregate([r for r in assessment if len(r['position']['board'])==s],replicas,selected,
                                 bootstrap=40 if smoke else 2000) for s in (4,5)}
        eligible=(not smoke and selected!='current' and primary['estimable'] and primary['components']>=12
            and primary['reduction']>=.2 and primary['interval95'][0]>0 and primary['means_resolved']
            and all(s['estimable'] and s['means_resolved'] and s['reduction']>=-.1 for s in streets.values()))
        report.update(status='COMPLETE',selection=decision,assessment=primary,by_street=streets,
            positions=sorted(reports,key=lambda r:r['id']),runtime_projection=projection,
            exact=exact,eligible_for_strength_followup=bool(eligible),
            source_policy_sha256=sha256_file(policy),source_manifest_sha256=sha256_file(state/'manifest.json'))
    except BaseException as exc:report.update(status='INCOMPLETE',reason=f'{type(exc).__name__}: {exc}');raise
    finally:
        if pool:pool.terminate();pool.join()
        report.update(source_preserved=all(p.exists() and sha256_file(p)==v for p,v in before.items()),
                      elapsed_seconds=time.monotonic()-started)
        if not report['source_preserved']:report['status']='FAILED_SOURCE_INTEGRITY'
        write_json(output/'summary.json',report)
        (output/'report.md').write_text('# Target precision audit\n\n'+report['status']+'\n\n'+
            (f"Validation selected: {report['selection']['selected']}. Strength follow-up eligible: {report['eligible_for_strength_followup']}.\n"
             if report['status']=='COMPLETE' else report.get('reason','Source integrity failure'))+
            '\nSee summary.json for variance × CPU, mean precision, street breakdowns and source identity.\n')
    if not report['source_preserved']:raise RuntimeError('Source changed')
    return report


def main():
    p=argparse.ArgumentParser()
    for name in ('state','policy','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--max-seconds',type=float,default=6.5*3600)
    p.add_argument('--smoke',action='store_true');run(**vars(p.parse_args()))


if __name__=='__main__':main()
