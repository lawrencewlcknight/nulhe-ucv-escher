"""Outcome-blind partitioning and paired frozen target measurements."""
from collections import defaultdict
import time
import numpy as np

from .strategic_audit.library import digest,canonical_board
from .supervision_positions import references
from .supervision_runtime import conditional_ranges
from .target_precision_protocol import SEED


def rng_for(*parts):return np.random.default_rng(np.random.SeedSequence([SEED,*map(int,parts)]))


def select_positions(rows,smoke=False):
    rows=sorted([r for r in rows if len(r['board']) in (4,5)],key=lambda r:r['id'])
    parent=list(range(len(rows)));seen={}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    keys=[]
    for i,r in enumerate(rows):
        kk=[('flop',canonical_board(r['board'][:3])),('board',canonical_board(r['board'])),('deal',r['trajectory'])]
        keys.append(kk)
        for k in kk:
            if k in seen:parent[find(i)]=find(seen[k])
            else:seen[k]=i
    components=defaultdict(list)
    for i in range(len(rows)):components[find(i)].append(i)
    strata=defaultdict(list)
    for ids in components.values():
        component=digest(sorted(set(k for i in ids for k in keys[i]),key=str))
        value=int(component[:8],16)%4
        part='pilot' if value==0 else ('validation' if value==1 else 'assessment')
        for i in ids:
            r=dict(rows[i],component=component,partition=part)
            strata[part,len(r['board']),r['hero']].append(r)
    selected=[];shortages={}
    for part in ('pilot','validation','assessment'):
        for street in (4,5):
            for hero in (0,1):
                n=1 if smoke or part=='pilot' else (6 if part=='validation' else 12)
                candidates=sorted(strata[part,street,hero],key=lambda r:r['priority'])
                if len(candidates)<n:shortages[f'{part}/{street}/{hero}']=[n,len(candidates)]
                selected.extend(dict(r,encounter_weight=len(candidates)/min(n,len(candidates))) for r in candidates[:n])
    return dict(status='COMPLETE' if not shortages else 'INCOMPLETE_COVERAGE',positions=selected,
        shortages=shortages,observed=len(rows),
        split='Connected flop/full-board suit orbits AND complete deals; no target or value used.')


def analyse(runtime,position,*,arms,hidden=32,repeats=4,reference_samples=2048,check=lambda:None,pilot=False):
    if hidden<2 or repeats<2:raise ValueError('Independent hidden blocks and repeats required')
    tag=int(digest([position['id'],pilot])[:8],16);hero=position['hero'];start=time.process_time()
    hands,roots,weights,range_report=conditional_ranges(runtime,position,check)
    range_cpu=time.process_time()-start
    ref,_,_=references(runtime,roots,weights,position,samples=reference_samples,check=check,seed_tag=tag)
    ids=rng_for(10,tag).choice(len(roots),hidden,p=weights[0])
    arrays=dict(hand_ids=ids,range_weights=weights[0],reference=np.array(ref['advantage'][0]),
                reference_cov=np.array(ref['advantage_mean_covariance'][0]))
    for arm in arms:
        arrays[arm]=np.zeros((2,hidden,repeats,3));arrays[arm+'_cpu']=np.zeros((2,hidden,repeats))
    sample_start=time.process_time()
    for fold in (0,1):
        for h,index in enumerate(ids):
            state=roots[int(index)]
            for r in range(repeats):
                for arm in np.roll(np.array(arms),(fold+h+r)%len(arms)):
                    check();tick=time.process_time()
                    value=runtime.target(state,hero,fold,rng_for(11,tag,fold,h,r),str(arm),check,
                        posterior=(roots,weights[0]))
                    cost=time.process_time()-tick
                    arrays[arm][fold,h,r]=value
                    arrays[arm+'_cpu'][fold,h,r]=cost+(range_cpu if arm=='hand4' else 0.)
    report=dict(id=position['id'],position=position,arms=list(arms),hidden=hidden,repeats=repeats,
        legal_mask=roots[0].legal_actions_mask(),bb_scale=runtime.bb_scale,range=range_report,reference=ref,
        stage_cpu_seconds=dict(ranges=range_cpu,reference=ref['cpu_seconds'],sampling=time.process_time()-sample_start),
        total_cpu_seconds=time.process_time()-start,pilot=pilot,
        hand4_cost='Cold posterior build charged to each estimate; reusable roots are an audit acceleration only.',
        target='Opponent-strategy-reach posterior under frozen policies; not proposal-conditioned hidden-hand distribution.')
    if not all(np.isfinite(a).all() for a in arrays.values()):raise FloatingPointError('Nonfinite precision measurements')
    return report,arrays
