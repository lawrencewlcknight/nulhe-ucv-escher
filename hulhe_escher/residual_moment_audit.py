"""Frozen P128 residual second-moment audit; no learning or exported policies."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch

from .checkpointing import sha256_file
from .train import write_json
from .p104_supervision import results
from .residual_moment_protocol import specification, QUOTAS
from .residual_moment_runtime import load_runtime
from .residual_moment_positions import encounters, select_positions, analyse_position
from .residual_moment_statistics import summarise, aggregate, reach_summary
from .residual_moment_exact import run as exact_gate

_RUNTIME=None
_ERROR=None
_DEADLINE=None


def initialise(state,policy,smoke,deadline):
    global _RUNTIME,_ERROR,_DEADLINE
    _DEADLINE=deadline
    try:
        torch.set_num_threads(1)
        _RUNTIME=load_runtime(state,policy,smoke=smoke)
    except Exception as exc:
        _ERROR=repr(exc)


def check():
    if _ERROR is not None:raise RuntimeError(_ERROR)
    if time.monotonic()>=_DEADLINE:
        raise TimeoutError('Audit stage budget exhausted; sample size was not reduced')


def collect_task(task):
    check()
    return encounters(_RUNTIME,*task,check=check)


def analyse_task(task):
    check();position,options,output=task
    report,arrays=analyse_position(_RUNTIME,position,check=check,**options)
    output=Path(output);artifact=output/(position['id']+'.npz')
    np.savez_compressed(artifact,**arrays)
    report.update(artifact=artifact.name,artifact_sha256=sha256_file(artifact))
    replicas={}
    if not options.get('pilot',False):
        report['statistics'],replicas=summarise(report,arrays)
    write_json(output/(position['id']+'.json'),report)
    return report,replicas


def forecast(pilot,positions,*,workers,hidden,repeats,reference_repeats):
    per_street={}
    for street in QUOTAS:
        estimates=[]
        for row in pilot:
            if len(row['position']['board'])!=street:continue
            stages=row['stage_cpu_seconds']
            ref_multiplier=hidden/row['hidden_draws']
            if street!=5:ref_multiplier*=reference_repeats/row['reference_repeats']
            sampling_multiplier=hidden*repeats/(row['hidden_draws']*row['continuation_repeats'])
            estimates.append(stages['ranges']+stages['reference']*ref_multiplier+stages['sampling']*sampling_multiplier)
        if not estimates:raise ValueError('Pilot must cover every street')
        per_street[street]=max(estimates)
    cpu=sum(per_street[len(p['board'])] for p in positions)
    return dict(estimated_cpu_seconds=cpu,conservative_remaining_wall_seconds=1.5*cpu/workers+300,
        factor=1.5,by_street_cpu_seconds=per_street,
        caveat='Pilot extrapolation; no runtime guarantee and no silent sample reduction.')


def run(state,policy,output,*,workers=8,max_seconds=6.5*3600,smoke=False,exact_report=None):
    state,policy,output=map(Path,(state,policy,output))
    if workers<1 or not np.isfinite(max_seconds) or max_seconds<=0:
        raise ValueError('Positive workers and finite time budget required')
    for source in (state.resolve(),policy.resolve()):
        if output.resolve()==source or source in output.resolve().parents or output.resolve() in source.parents:
            raise ValueError('Output must not overlap source')
    output.mkdir(parents=True,exist_ok=False)
    for name in ('pilot','positions'):(output/name).mkdir()
    start=time.monotonic();deadline=start+max_seconds
    before={p:sha256_file(p) for p in state.rglob('*') if p.is_file()};before[policy]=sha256_file(policy)
    status=dict(status='RUNNING',workers=workers,**specification(smoke));reports=[];replicas={};pool=None
    write_json(output/'protocol.json',status)
    try:
        if exact_report is None:
            exact=exact_gate(output/'exact.json',max_seconds=min(1200,max_seconds))
        else:
            exact=json.loads(Path(exact_report).read_text())
            write_json(output/'exact.json',exact)
        if exact.get('status')!='COMPLETE' or len(exact.get('reach',[]))!=4 or len(exact.get('recursive',[]))!=12:
            raise ValueError('Exact correctness gate has not completed')
        pool=mp.get_context('spawn').Pool(workers,initializer=initialise,initargs=(state,policy,smoke,deadline))
        total=status['trajectories_per_arm']
        tasks=[(i,min(100,total-i)) for i in range(0,total,100)]
        rows=[];batches=[]
        for batch in results(pool,collect_task,tasks,deadline):
            rows.extend(batch.pop('rows'));batches.append(batch)
        write_json(output/'reach.json',reach_summary(batches))
        panel=select_positions(rows,smoke=smoke);write_json(output/'panel.json',panel)
        if panel['status']!='COMPLETE':
            raise RuntimeError('Insufficient outcome-blind panel coverage')
        pilot_positions=[p for p in panel['positions'] if p['partition']=='pilot']
        positions=[p for p in panel['positions'] if p['partition']=='assessment']
        tasks=[(p,dict(hidden=4,repeats=2,reference_repeats=2,pilot=True),output/'pilot') for p in pilot_positions]
        pilot=[r for r,_ in results(pool,analyse_task,tasks,deadline)]
        options=dict(hidden=status['hidden_draws'],repeats=status['continuation_repeats'],
                     reference_repeats=status['reference_repeats'])
        projection=forecast(pilot,positions,workers=workers,**options)
        write_json(output/'runtime_projection.json',projection)
        if not smoke and projection['conservative_remaining_wall_seconds']>deadline-time.monotonic():
            raise TimeoutError('Pilot projects insufficient remaining time; full assessment was not started')
        tasks=[(p,options,output/'positions') for p in positions]
        for report,replica in results(pool,analyse_task,tasks,deadline):
            reports.append(report);replicas[report['id']]=replica
            write_json(output/'progress.json',dict(completed_positions=len(reports),planned=len(positions)))
        reports.sort(key=lambda r:r['id'])
        primary=aggregate(reports,replicas)
        streets={str(s):aggregate([r for r in reports if len(r['position']['board'])==s],replicas) for s in QUOTAS}
        groups={}
        for kind in ('hero','family'):
            groups[kind]={str(value):aggregate([r for r in reports if r['position'][kind]==value],replicas,bootstrap=300)
                for value in sorted({r['position'][kind] for r in reports})}
        estimable=primary['estimable'] and all(v['estimable'] for v in streets.values())
        supported=(estimable and not smoke and primary['components']>=12
            and primary['estimated_efficiency_reduction']>=.20 and primary['interval95'][0]>0
            and primary['means_resolved_within_margin']
            and all(v['means_resolved_within_margin'] and v['estimated_efficiency_reduction']>=-.10 for v in streets.values()))
        status.update(status='COMPLETE',positions=reports,assessment=primary,by_street=streets,
            descriptive_subgroups=groups,runtime_projection=projection,
            evidence_for_short_continuation=bool(supported),
            conclusion=('Supports a short matched continuation with reach-corrected fresh policy replay.' if supported else
                        'No qualifying evidence yet; inspect efficiency, mean precision and street regressions separately.'))
    except BaseException as exc:
        status.update(status='INCOMPLETE',reason=f'{type(exc).__name__}: {exc}',positions=reports);raise
    finally:
        if pool is not None:pool.terminate();pool.join()
        preserved=all(p.exists() and sha256_file(p)==value for p,value in before.items())
        status.update(source_preserved=preserved,elapsed_seconds=time.monotonic()-start)
        if not preserved:status.update(status='FAILED_SOURCE_INTEGRITY')
        write_json(output/'summary.json',status)
        lines=['# P128 residual second-moment sampler audit','',status['status'],'',status.get('conclusion',status.get('reason',''))]
        if status['status']=='COMPLETE' and status['assessment']['estimable']:
            p=status['assessment']
            lines += ['',f"Recursive variance × CPU reduction: **{100*p['estimated_efficiency_reduction']:.1f}%**; "
                f"95% interval [{100*p['interval95'][0]:.1f}%, {100*p['interval95'][1]:.1f}%].",
                f"Paired mean equivalence resolved: **{p['means_resolved_within_margin']}**.",
                '', '| Street | Efficiency reduction | 95% interval |','|---|---:|---|']
            for s,row in status['by_street'].items():
                if row['estimable']:
                    lines.append(f"| { {'0':'Preflop','3':'Flop','4':'Turn','5':'River'}[s]} | "
                        f"{100*row['estimated_efficiency_reduction']:.1f}% | "
                        f"[{100*row['interval95'][0]:.1f}%, {100*row['interval95'][1]:.1f}%] |")
        lines += ['', 'Both folds share hidden-hand draws. Pilot excluded. Uniform and root-only results are descriptive.',
            'No training, replacement policy, or playing-strength claim. Raw arrays are optional; summary.json contains analytical metrics.']
        (output/'report.md').write_text('\n'.join(lines)+'\n')
    if not status['source_preserved']:raise RuntimeError('Source integrity failed')
    return status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('state','policy','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--max-seconds',type=float,default=6.5*3600)
    p.add_argument('--smoke',action='store_true');p.add_argument('--exact-report',type=Path)
    run(**vars(p.parse_args()))


if __name__=='__main__':main()
