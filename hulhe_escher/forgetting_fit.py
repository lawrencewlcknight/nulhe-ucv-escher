"""Matched frozen-target sequences and a separate, biased preservation loss.

Nothing in this module changes the production learner or writes regret replay.
Historical labels are cumulative model predictions, never old increments.
"""
from copy import deepcopy
import time

import numpy as np
import torch

from .forgetting_data import partition
from .forgetting_protocol import FIT_SEEDS, PRESERVATION_WEIGHTS
from .train import write_json


def prediction(model,x,masks):
    with torch.no_grad():
        return np.concatenate([(model(torch.from_numpy(x[i:i+2048])).numpy()*masks[i:i+2048])
                               for i in range(0,len(x),2048)]) if len(x) else np.empty((0,3),np.float32)


def discount(iteration,alpha):
    age=float(iteration-1)**alpha
    return age/(age+1.5)


def cumulative_target(previous,increment,iteration,alpha):
    # Keep the production arithmetic/order, including clipping only in new labels.
    age=float(iteration-1)**alpha
    return np.maximum(previous,0)*age/(age+1.5)+increment


def preservation_target(previous,iteration,alpha):
    """Signed self-distillation retains negative-action ordering in RM fallback.

    This is an explicit regulariser, NOT an estimate of unobserved new regrets.
    Positive scaling preserves the teacher's regret-matching probabilities.
    """
    return previous*discount(iteration,alpha)


def probabilities(trainer,raw,masks):
    out=np.asarray([trainer.regret_matching(r,np.flatnonzero(m)) for r,m in zip(raw,masks)],float)
    return out/out.sum(1,keepdims=True)


def history_scores(model,source,trainer,panel,player,part,seen):
    idx=np.flatnonzero((panel['player']==player)&(panel['partition']==part))
    x,m=panel['x'][idx],panel['masks'][idx]
    before,after=prediction(source,x,m),prediction(model,x,m)
    old_pi,new_pi=(probabilities(trainer,before,m),probabilities(trainer,after,m)) if len(idx) else (np.empty((0,3)),np.empty((0,3)))
    tv=np.abs(old_pi-new_pi).sum(1)/2
    delta=((after-before)**2).sum(1)/np.maximum(m.sum(1),1)
    refreshed=np.array([k in seen for k in panel['keys'][idx]],bool)
    groups={'all':np.ones(len(idx),bool),'not_revisited':~refreshed,'revisited':refreshed,
            'sampled_once':panel['counts'][idx]==1,'sampled_repeatedly':panel['counts'][idx]>1}
    groups.update({f'street_{s}':panel['street'][idx]==s for s in range(4)})
    result={}
    for name,mask in groups.items():
        w=panel['counts'][idx][mask]
        result[name]=dict(groups=int(mask.sum()),sampled_rows=int(w.sum()),
            mean_tv=float(np.average(tv[mask],weights=w)) if len(w) else None,
            prediction_mse=float(np.average(delta[mask],weights=w)) if len(w) else None,
            modal_action_changed_fraction=float(np.average((old_pi[mask].argmax(1)!=new_pi[mask].argmax(1)),weights=w)) if len(w) else None)
    return result


def river_scores(models,source,trainers,references):
    rows=[]
    for ref in references:
        p=ref['position']['hero'];x=np.asarray([ref['x']],np.float32);m=np.asarray([ref['masks']],np.float32)
        old=probabilities(trainers[p],prediction(source[p],x,m),m)[0]
        new=probabilities(trainers[p],prediction(models[p],x,m),m)[0]
        values={k:float((new-old)@np.asarray(q)) for k,q in ref['q_bb'].items()}
        rows.append(dict(id=ref['position']['id'],family=ref['position']['family'],
            source_probabilities=old.tolist(),probabilities=new.tolist(),root_value_change_bb=values))
    result=dict(positions=len(rows),rows=rows)
    result['mean_root_value_change_bb']={k:float(np.mean([r['root_value_change_bb'][k] for r in rows]))
        for k in ('opponent_reach','uniform','strong','weak')} if rows else {}
    result['improved']=sum(r['root_value_change_bb']['opponent_reach']>1e-6 for r in rows)
    result['regressed']=sum(r['root_value_change_bb']['opponent_reach'] < -1e-6 for r in rows)
    return result


def fresh_scores(model,data,target,part):
    selected=np.array([partition(k)==part for k in data['keys']])
    result={}
    for name,idx in [('all',np.flatnonzero(selected))]+[(f'street_{s}',np.flatnonzero(selected&(data['street']==s))) for s in range(4)]:
        m=data['masks'][idx];pred=prediction(model,data['x'][idx],m)
        result[name]=dict(rows=len(idx),legal_mse=float(((pred-target[idx])**2).sum()/m.sum()) if len(idx) else None)
    return result


def anchor_indices(panel,player,fresh_keys):
    # Withhold preservation wherever fresh supervision exists, even if held out.
    return np.flatnonzero(panel['anchor']&(panel['player']==player)&
        np.array([k not in fresh_keys for k in panel['keys']]))


def fit(model,optimizer,data,target,*,seed,updates,batch,clip,anchors,anchor_target,weight,anchor_batch,check):
    train=np.array([partition(k)=='train' for k in data['keys']])
    ids=np.flatnonzero(train)
    if not len(ids):raise ValueError('Empty fresh training partition')
    rng=np.random.default_rng(seed);arng=np.random.default_rng([seed,1])
    x=torch.from_numpy(data['x']);m=torch.from_numpy(data['masks']);y=torch.from_numpy(target)
    ax=torch.from_numpy(anchors['x']);am=torch.from_numpy(anchors['masks']);ay=torch.from_numpy(anchor_target)
    tick=time.perf_counter();cpu=time.process_time();model.train()
    for _ in range(updates):
        check();idx=ids if len(ids)<=batch else ids[rng.choice(len(ids),batch,replace=False)]
        loss=((model(x[idx])*m[idx]-y[idx])**2).mean()
        if weight and len(ax):
            ai=np.arange(len(ax)) if len(ax)<=anchor_batch else arng.choice(len(ax),anchor_batch,replace=False)
            loss=loss+weight*((model(ax[ai])*am[ai]-ay[ai])**2).mean()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite fitting loss')
        optimizer.zero_grad();loss.backward()
        if clip is not None:torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True)
        optimizer.step()
    model.eval()
    return dict(updates=updates,train_rows=len(ids),anchor_groups=len(ax),
        seconds=time.perf_counter()-tick,cpu_seconds=time.process_time()-cpu,final_loss=float(loss.detach()))


def sequence(runtime,metadata,panel,stages,references,output,spec,seed,weight,check):
    trainers=runtime.solver.regret_trainers;source=[t.model for t in trainers]
    models=[deepcopy(m).requires_grad_(True) for m in source];optimizers=[]
    for p,(model,t) in enumerate(zip(models,trainers)):
        opt=torch.optim.Adam(model.parameters(),**t.optimizer.defaults)
        saved=metadata['regret_trainers'][p].get('optimizer')
        if saved is None and not spec['smoke']:raise ValueError('P128 Adam state is required')
        if saved is not None:opt.load_state_dict(deepcopy(saved))
        optimizers.append(opt)
    name=f'seed-{seed}-weight-{weight:g}';folder=output/name;folder.mkdir()
    report=dict(seed=seed,weight=weight,stages=[],source_optimizer_restored=all('optimizer' in x for x in metadata['regret_trainers']))
    seen=[set(),set()]
    for stage,data_pair in enumerate(stages):
        check();iteration=runtime.source_iteration+stage+1;row=dict(stage=stage+1,players=[])
        for p,data in enumerate(data_pair):
            check();t=trainers[p];fresh=set(data['keys']);seen[p].update(fresh)
            before_fit=deepcopy(models[p]).requires_grad_(False)
            target_path=output/f'seed-{seed}-weight-0'/f'target-{stage}-{p}.npy'
            if weight==0:
                teacher=t.target_model if stage==0 else models[p]
                y=cumulative_target(prediction(teacher,data['x'],data['masks']),data['increment'],iteration,t.alpha)
                np.save(target_path,y)
            else:y=np.load(target_path,allow_pickle=False)
            if not np.isfinite(y).all():raise FloatingPointError('Nonfinite fresh target')
            idx=anchor_indices(panel,p,fresh)
            anchors={k:panel[k][idx] for k in ('x','masks')}
            ay=preservation_target(prediction(models[p],anchors['x'],anchors['masks']),iteration,t.alpha)
            before_fresh=fresh_scores(models[p],data,y,'validation')
            stats=fit(models[p],optimizers[p],data,y,seed=seed+stage*2+p,updates=spec['updates'],
                batch=spec['minibatch'],clip=t.gradient_clip_norm,anchors=anchors,anchor_target=ay,
                weight=weight,anchor_batch=spec['anchor_minibatch'],check=check)
            stats.update(player=p,iteration=iteration,fresh_rows=len(data['x']),
                training=fresh_scores(models[p],data,y,'train'),
                before_validation=before_fresh,
                validation=fresh_scores(models[p],data,y,'validation'),
                historical_validation=history_scores(models[p],source[p],t,panel,p,'validation',seen[p]),
                adjacent_historical_validation=history_scores(models[p],before_fit,t,panel,p,'validation',fresh))
            row['players'].append(stats)
        row['rivers']=river_scores(models,source,trainers,references)
        torch.save(dict(kind='forgetting_diagnostic_regret_only',seed=seed,weight=weight,stage=stage+1,
                        models=[m.state_dict() for m in models]),folder/f'stage-{stage+1}.pt')
        report['stages'].append(row);write_json(folder/'validation.json',report)
    return report


def mean_tv(row):
    cells=[p['historical_validation']['all'] for p in row['players']]
    count=sum(c['sampled_rows'] for c in cells)
    return sum(c['mean_tv']*c['sampled_rows'] for c in cells if c['sampled_rows'])/count if count else None


def fresh_mse(row):
    cells=[p['validation']['all'] for p in row['players']]
    count=sum(c['rows'] for c in cells)
    return sum(c['legal_mse']*c['rows'] for c in cells if c['rows'])/count if count else None


def harmful_drift(controls,spec):
    rule=spec['gate'];checks=[]
    for run in controls:
        for row in run['stages'][-2:]:
            tv=mean_tv(row);r=row['rivers'];value=r['mean_root_value_change_bb'].get('opponent_reach')
            checks.append(dict(seed=run['seed'],stage=row['stage'],mean_tv=tv,root_value_change_bb=value,
                passes=bool(r['positions']>=rule['minimum_validation_rivers'] and tv is not None
                    and tv>=rule['minimum_mean_tv'] and value is not None
                    and value<=rule['maximum_mean_root_value_change_bb'])))
    return dict(passed=bool(checks) and all(c['passes'] for c in checks),checks=checks,
                assessment_used=False,interpretation='Operational local-harm gate, not statistical proof of forgetting.')


def candidate_weights(gate,smoke):
    return PRESERVATION_WEIGHTS if gate['passed'] or smoke else ()


def select(controls,candidates,spec):
    rules=spec['selection'];decisions=[]
    for weight in PRESERVATION_WEIGHTS:
        paired=[]
        for control in controls:
            match=next((x for x in candidates if x['seed']==control['seed'] and x['weight']==weight),None)
            if match is None:continue
            a,b=control['stages'][-1],match['stages'][-1]
            av=a['rivers']['mean_root_value_change_bb'].get('opponent_reach')
            bv=b['rivers']['mean_root_value_change_bb'].get('opponent_reach')
            at,bt,am,bm=mean_tv(a),mean_tv(b),fresh_mse(a),fresh_mse(b)
            supported=all(v is not None for v in (av,bv,at,bt,am,bm))
            passed=supported and bv-av>=rules['minimum_root_value_gain_bb'] and bt<=at*(1-rules['minimum_drift_reduction']) and bm<=am*rules['maximum_fresh_validation_mse_ratio']
            paired.append(dict(seed=control['seed'],passes=bool(passed),value_gain_bb=bv-av if supported else None,
                historical_tv=[at,bt],fresh_validation_mse=[am,bm]))
        passes=len(paired)==len(FIT_SEEDS) and all(x['passes'] for x in paired)
        decisions.append(dict(weight=weight,passes=passes,pairs=paired,
            mean_gain_bb=float(np.mean([x['value_gain_bb'] for x in paired])) if paired and all(x['value_gain_bb'] is not None for x in paired) else None))
    eligible=[d for d in decisions if d['passes']]
    best=max(eligible,key=lambda d:(d['mean_gain_bb'],-d['weight']))['weight'] if eligible else 0.
    return dict(selected_weight=best,candidates=decisions,assessment_used=False,
                rule='Both seeds must improve local value and historical retention without >5% fresh validation MSE regression; otherwise retain control.')
