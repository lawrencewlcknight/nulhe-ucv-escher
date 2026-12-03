"""Fresh paired-deal strength test of both matched learning seeds."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
from .checkpointing import sha256_file
from .evaluation_stats import estimate
from .fo2_setup import verify_build
from .learning_evaluate import initialise,collect
from .target_precision_protocol import PROTOCOL,FIT_SEEDS,SEED
from .train import write_json


def matchups():
    rows=[]
    for i,seed in enumerate(FIT_SEEDS):
        rows.extend([(f'head_{seed}',f'candidate_{seed}',f'control_{seed}',100+i),
                     (f'candidate_{seed}',f'candidate_{seed}','opponent',200+i),
                     (f'control_{seed}',f'control_{seed}','opponent',200+i)])
    return rows


def observations(rows):
    return dict(head_to_head=np.array([np.mean([r[f'head_{s}']['mean_bb'] for s in FIT_SEEDS]) for r in rows]),
        fo2_improvement=np.array([np.mean([r[f'candidate_{s}']['mean_bb']-r[f'control_{s}']['mean_bb'] for s in FIT_SEEDS]) for r in rows]))


def sample_plan(rows,rate,remaining,smoke):
    from .evaluation_stats import sample_plan as calculate
    obs=observations(rows);minimum,maximum=(8,8) if smoke else (100000,400000)
    plans={k:calculate(v,minimum=minimum,maximum=maximum,effect_bb100=2.,alpha=.025,power=.8) for k,v in obs.items()}
    selected=max(p['selected'] for p in plans.values())
    for p in plans.values():
        p['estimated_detectable_effect_bb100']*=np.sqrt(p['selected']/selected)
        p.update(selected=selected,capped=p['required']>selected)
    return dict(tests=plans,selected=selected,pilot_excluded=True,
                full_sample_fits=selected/rate/.8<=remaining,estimated_seconds=selected/rate,
                sample_not_reduced_for_runtime=True)


def evaluate(manifest,output,assets=None,workers=8,max_seconds=6*3600,smoke=False,opponent='fo2'):
    manifest=Path(manifest);source=json.loads(manifest.read_text())
    if source.get('status')!='COMPLETE' or source.get('protocol')!=PROTOCOL or source.get('smoke')!=smoke or not source.get('source_preserved'):
        raise ValueError('Complete, matching training result required')
    if opponent not in ('fo2','check_call') or (not smoke and opponent!='fo2'):raise ValueError('Production requires FO2')
    expected={(a,s) for a in ('current',source['selected']) for s in FIT_SEEDS}
    if len(source['runs'])!=4 or {(r['arm'],r['seed']) for r in source['runs']}!=expected:raise ValueError('Four predeclared policies required')
    specs={};hashes={manifest:sha256_file(manifest)}
    for r in source['runs']:
        # Resolve within this manifest's directory so downloaded artifacts are portable.
        label='control' if r['arm']=='current' else 'candidate';path=manifest.parent/f"{label}-{r['seed']}"/'policy.pkl'
        if sha256_file(path)!=r['policy_sha256']:raise ValueError('Export identity changed')
        specs[f"{label}_{r['seed']}"]=dict(kind='checkpoint',checkpoint=str(path.resolve()));hashes[path]=sha256_file(path)
    build=verify_build(assets) if opponent=='fo2' else None
    specs['opponent']=dict(kind=opponent,assets=str(Path(assets or '.').resolve()))
    output=Path(output);output.mkdir(parents=True,exist_ok=False);deadline=time.monotonic()+max_seconds
    n=4 if smoke else 10000;confirmation=[]
    report=dict(status='STARTING',protocol=PROTOCOL,smoke=smoke,
        inference='Conditional on two fixed training seeds, averaged within each fresh duplicate deal.',
        primary_tests=['head_to_head','fo2_improvement'],alpha_per_test=.025,
        source_training_sha256=hashes[manifest],opponent_build=build)
    write_json(output/'manifest.json',dict(report,policies=specs,matchups=matchups(),pilot_seed=SEED+100,confirmation_seed=SEED+101))
    try:
        with mp.get_context('spawn').Pool(workers,initializer=initialise,initargs=(specs,)) as pool:
            tick=time.monotonic()
            pilot=collect(pool,count=n,seed=SEED+100,matchups=matchups(),path=output/'pilot.jsonl',deadline=deadline,workers=workers)
            if len(pilot)!=n:raise TimeoutError('Incomplete evaluation pilot')
            plan=sample_plan(pilot,n/(time.monotonic()-tick),deadline-time.monotonic(),smoke);report['plan']=plan
            write_json(output/'plan.json',plan)
            if not plan['full_sample_fits']:raise TimeoutError('Confirmation sample does not fit; sample not reduced')
            collect(pool,count=plan['selected'],seed=SEED+101,matchups=matchups(),path=output/'confirmation.jsonl',
                    deadline=deadline,workers=workers,rows=confirmation)
            if len(confirmation)!=plan['selected']:raise TimeoutError('Incomplete confirmation')
        if any(sha256_file(p)!=h for p,h in hashes.items()):raise ValueError('Policy or manifest changed')
        if build is not None and verify_build(assets)!=build:raise ValueError('FO2 build changed')
        report['status']='COMPLETE'
    except BaseException as exc:report.update(status='INCOMPLETE',reason=f'{type(exc).__name__}: {exc}');raise
    finally:
        if len(confirmation)>1:
            report['results']={k:estimate(v,alpha=.025,complete=report['status']=='COMPLETE' and not smoke) for k,v in observations(confirmation).items()}
            report['absolute_fo2_descriptive']={a:estimate([np.mean([r[f'{a}_{s}']['mean_bb'] for s in FIT_SEEDS]) for r in confirmation],complete=False) for a in ('candidate','control')}
        report['completed_groups']=len(confirmation);write_json(output/'report.json',report)
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--assets')
    p.add_argument('--workers',type=int,default=8);p.add_argument('--max-seconds',type=float,default=21600)
    p.add_argument('--smoke',action='store_true');p.add_argument('--opponent',default='fo2');evaluate(**vars(p.parse_args()))


if __name__=='__main__':main()
