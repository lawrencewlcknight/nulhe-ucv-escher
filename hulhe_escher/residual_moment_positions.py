"""Outcome-blind panel and paired conditional estimator samples."""
from collections import defaultdict
import time

import numpy as np

from .position_investigation.common import visible_position, families, orbit
from .strategic_audit.library import digest, canonical_board
from .supervision_runtime import conditional_ranges, exact_river_q
from .residual_moment_runtime import proposal
from .residual_moment_protocol import ARMS, SEED, QUOTAS


def rng_for(*parts):
    return np.random.default_rng(np.random.SeedSequence([SEED,*map(int,parts)]))


def encounters(runtime, start, count, check=lambda:None):
    rows,weights,costs,nodes = [],defaultdict(list),defaultdict(float),defaultdict(int)
    for trajectory in range(start,start+count):
        hero,fold=(trajectory//2)%2,trajectory%2
        for arm in ('current','second_moment'):
            decision=0
            def trace(state, own, ratio):
                nonlocal decision
                position=visible_position(state)
                if own and arm=='current':
                    rows.append(dict(**position,id=f't{trajectory}-d{decision}',trajectory=trajectory,
                        fold=fold,priority=digest([SEED,trajectory,decision]),
                        family=families(runtime.encoder.information_state(state,hero),runtime.encoder)[0]))
                if not own:
                    weights[f'{arm}/{len(position["board"])}'].append(ratio)
                decision+=1
            tick=time.process_time()
            _,draw=runtime.estimate(runtime.game.new_initial_state(),hero,fold,rng_for(1,trajectory),
                                    arm=arm,check=check,trace=trace)
            costs[arm]+=time.process_time()-tick
            nodes[arm]+=draw['nodes']
    return dict(rows=rows,weights=dict(weights),cpu_seconds=dict(costs),nodes=dict(nodes))


def select_positions(rows, *, smoke=False):
    # Pilot clusters are assigned without looking at any prediction or return.
    # Empty preflop boards use the starting-hand orbit, not one universal empty key.
    parent=list(range(len(rows)));seen={}
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    keys=[]
    for i,p in enumerate(rows):
        item=[orbit(p)]
        if p['board']:
            item.append(('full',canonical_board(p['board'])))
        keys.append(item)
        for key in item:
            if key in seen:parent[find(i)]=find(seen[key])
            else:seen[key]=i
    groups=defaultdict(list)
    for i in range(len(rows)):groups[find(i)].append(i)
    strata=defaultdict(list)
    for ids in groups.values():
        component=digest(sorted({k for i in ids for k in keys[i]}))
        part='pilot' if int(component[:8],16)%5==0 else 'assessment'
        for i in ids:
            p=rows[i]
            strata[(part,len(p['board']),p['hero'])].append(dict(p,component=component,partition=part))
    selected=[];shortages={}
    for street in QUOTAS:
        for hero in (0,1):
            candidates=sorted(strata[('pilot',street,hero)],key=lambda p:p['priority'])
            if not candidates:shortages[f'pilot/{street}/{hero}']=[1,0]
            selected.extend(dict(p,encounter_weight=len(candidates)) for p in candidates[:1])
    # Exclude every selected pilot deal before assessment selection/weighting,
    # including its preflop/postflop records in other board components.
    pilot_deals={p['trajectory'] for p in selected}
    for street,total in QUOTAS.items():
        for hero in (0,1):
            count=2 if smoke else total//2
            candidates=sorted([p for p in strata[('assessment',street,hero)]
                if p['trajectory'] not in pilot_deals],key=lambda p:p['priority'])
            if len(candidates)<count:shortages[f'assessment/{street}/{hero}']=[count,len(candidates)]
            selected.extend(dict(p,encounter_weight=len(candidates)/min(count,len(candidates))) for p in candidates[:count])
    # Merge components sharing a selected deal, so folds/boards/deals are not
    # treated as independent observations in the primary bootstrap.
    components={p['component']:p['component'] for p in selected};deals={}
    def component(c):
        while components[c]!=c:
            components[c]=components[components[c]];c=components[c]
        return c
    for p in selected:
        deal=(p['partition'],p['trajectory'])
        if deal in deals:components[component(p['component'])]=component(deals[deal])
        else:deals[deal]=p['component']
    for p in selected:p['component']=component(p['component'])
    return dict(status='COMPLETE' if not shortages else 'INCOMPLETE_COVERAGE',positions=selected,
        shortages=shortages,observed_positions=len(rows),
        selection='Hash-selected street/seat strata; independent pilot orbits/deals excluded from assessment.',
        weighting='Assessment encounter count / selected count in each street/seat stratum.',
        population='Common positions encountered under frozen P128 current sampling. Not all reachable information sets.')


def analyse_position(runtime, position, *, hidden=64, repeats=8, reference_repeats=8,
                     pilot=False, check=lambda:None):
    if min(hidden,repeats,reference_repeats)<2:
        raise ValueError('At least two hidden draws and independent continuations required')
    tag=int(digest([position['id'],pilot])[:8],16);hero=position['hero']
    started=time.process_time()
    hands,roots,weights,range_report=conditional_ranges(runtime,position,check)
    range_cpu=time.process_time()-started
    # Both folds and all arms use identical draws from the opponent-strategy
    # reach posterior. Actual proposal-weighted range differences are reported.
    ids=rng_for(2,tag).choice(len(roots),size=hidden,p=weights[0])
    selected=[roots[int(i)] for i in ids]
    policy=runtime.policy(selected[0]);mask=np.asarray(selected[0].legal_actions_mask(),bool)
    transform=np.eye(3)-policy[:,None];transform[:,~mask]=0
    arrays=dict(hand_ids=ids,opponent_hands=np.asarray(hands),range_weights=weights)
    tick=time.process_time()
    if len(position['board'])==5:
        reference=exact_river_q(runtime,selected,hero,check)[:,None,:]
    else:
        reference=np.zeros((hidden,reference_repeats,3))
        for h,state in enumerate(selected):
            for r in range(reference_repeats):
                for a in np.flatnonzero(mask):
                    reference[h,r,a]=runtime.direct(state.child(int(a)),hero,rng_for(3,tag,h,r),check)
    arrays['reference']=reference@transform
    reference_cpu=time.process_time()-tick
    # A forced-action bank estimates conditional return moments. Its downstream
    # proposal is always A; changing only the root is then integrated exactly.
    bank=np.zeros((2,hidden,repeats,3));bank_cpu=np.zeros_like(bank)
    controls=np.zeros((2,hidden,3));means=controls.copy();variances=controls.copy()
    root_cpu=np.zeros((2,hidden));samples={a:np.zeros((2,hidden,repeats,3)) for a in ARMS}
    costs={a:np.zeros((2,hidden,repeats)) for a in ARMS}
    nodes={a:np.zeros((2,hidden,repeats)) for a in ARMS}
    corrections={a:np.zeros((2,hidden,repeats)) for a in ARMS}
    probabilities={a:np.zeros((2,hidden,repeats)) for a in ARMS}
    sampling_start=time.process_time()
    for fold in (0,1):
        for h,state in enumerate(selected):
            tick=time.process_time()
            q,_,_,_,mu,var=runtime.details(state,hero,fold)
            root_cpu[fold,h]=time.process_time()-tick
            controls[fold,h],means[fold,h],variances[fold,h]=q,mu,var
            for r in range(repeats):
                for action in np.flatnonzero(mask):
                    tick=time.process_time()
                    value,_=runtime.estimate(state.child(int(action)),hero,fold,
                        rng_for(4,tag,fold,h,r),check=check)
                    bank_cpu[fold,h,r,action]=time.process_time()-tick
                    bank[fold,h,r,action]=value
                # Rotate order deterministically to balance warm-cache effects.
                order=np.roll(np.asarray(ARMS), (fold+h+r)%len(ARMS))
                for arm in order:
                    tick=time.process_time()
                    _,draw=runtime.estimate(state.clone(),hero,fold,rng_for(5,tag,fold,h,r),arm=arm,check=check)
                    costs[arm][fold,h,r]=time.process_time()-tick
                    samples[arm][fold,h,r]=draw['advantage']
                    nodes[arm][fold,h,r]=draw['nodes']
                    corrections[arm][fold,h,r]=abs(draw['correction'])
                    probabilities[arm][fold,h,r]=draw['sample_probability']
    arrays.update(bank=bank,bank_cpu=bank_cpu,controls=controls,means=means,variances=variances,root_cpu=root_cpu)
    for arm in ARMS:
        arrays.update({arm:samples[arm],arm+'_cpu':costs[arm],arm+'_nodes':nodes[arm],
                       arm+'_correction':corrections[arm],arm+'_probability':probabilities[arm]})
    report=dict(id=position['id'],position=position,legal_mask=mask.tolist(),policy=policy.tolist(),
        bb_scale=runtime.bb_scale,range=range_report,hidden_draws=hidden,continuation_repeats=repeats,
        reference_repeats=reference.shape[1],reference_exact_given_hand=len(position['board'])==5,
        reference_scope='Same hidden draws across arms/folds/references; river betting exact given each sampled hand, not the entire information set.',
        stage_cpu_seconds=dict(ranges=range_cpu,reference=reference_cpu,sampling=time.process_time()-sampling_start),
        total_cpu_seconds=time.process_time()-started,pilot=pilot)
    return report,arrays
