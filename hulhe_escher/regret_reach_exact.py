"""Audit unnormalised increments AND the conditional regression target/gradient."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

from unbiased_escher.holdem_fitting import fit_cached_regrets
from .regret_reach_tree import Tree, divide, matching, production_targets, expected_fit
from .regret_reach_protocol import ARMS, ALPHA
from .train import write_json


def prescribed(tree, iteration, *, zero=False):
    rng=np.random.default_rng(12041000+iteration)
    policy=rng.uniform(.05,1.,tree.masks.shape)*tree.masks
    policy/=policy.sum(1,keepdims=True)
    if zero:
        ids=np.arange(tree.count)[::3]
        for i in ids:
            a=rng.choice(np.flatnonzero(tree.masks[i]));policy[i]=0;policy[i,a]=1
    scores=np.exp(rng.uniform(-5,5,tree.masks.shape))*tree.masks
    proposal=.8*scores/scores.sum(1,keepdims=True)+.2*tree.uniform
    return policy,proposal


def independent_counterfactual(tree, policy, hero):
    """Separate OpenSpiel recursion, not indexed-tree reach/oracle calculations."""
    lookup={key:i for i,key in enumerate(tree.keys)};result=np.zeros((tree.count,3))
    def visit(state,reach):
        if state.is_terminal():return state.returns()[hero]/tree.scale
        if state.is_chance_node():
            return sum(p*visit(state.child(a),reach*p) for a,p in state.chance_outcomes())
        actor=state.current_player();i=lookup[(actor,state.information_state_string())]
        values=np.zeros(3)
        for a in state.legal_actions():
            values[a]=visit(state.child(a),reach*(policy[i,a] if actor!=hero else 1.))
        value=float(policy[i]@values)
        if actor==hero:result[i]+=reach*(values-value)*tree.masks[i]
        return value
    visit(tree.game.new_initial_state(),1.)
    return result


def cache_parity():
    n=7;old=np.random.default_rng(1).normal(size=(n,3));delta=np.random.default_rng(2).normal(size=(n,3))
    masks=np.ones((n,3),np.float32);masks[::2,0]=0;old*=masks;delta*=masks
    model=torch.nn.Embedding(n,3);target=deepcopy(model)
    with torch.no_grad():target.weight.copy_(torch.tensor(old));model.weight.zero_()
    captured=[]
    def loss(outputs,targets):
        captured.append(targets.detach().numpy().copy())
        return torch.nn.functional.mse_loss(outputs,targets)
    trainer=SimpleNamespace(buffer=SimpleNamespace(cur_id=n,buffer_size=n,
        infostate_buf=np.arange(n,dtype=np.float32)[:,None],q_value_mask_buf=masks,q_value_buf=delta.astype(np.float32)),
        batch_size=n,output_size=3,device='cpu',alpha=ALPHA,model=model,target_model=target,
        predict=lambda m,x,mask:m(x[:,0].long())*mask,loss_fn=loss,
        optimizer=torch.optim.SGD(model.parameters(),lr=0.),train_steps=1,_clip_gradients=lambda:None)
    fit_cached_regrets(trainer,7)
    expected=production_targets(old,delta,7)
    error=float(np.max(np.abs(captured[0]-expected)))
    np.testing.assert_allclose(captured[0],expected,atol=3e-7,rtol=1e-6)
    return dict(maximum_cached_vs_uncached_target_error=error,rows=n)


def exact_gate(tree, snapshots, check=lambda:None):
    rng=np.random.default_rng(12041009)
    histories=[]
    accumulated={key:np.zeros((tree.count,3)) for key in ('reference','adaptive_raw','fixed_raw','corrected')}
    worst={key:0. for key in ('cf_identity','fixed_scaling','conditional_cancellation','weighted_gradient','independent_reference')}
    discrepancies={key:0. for key in ('raw_adaptive_vs_fixed','naive_increment_only','conditional_vs_cf')}
    for iteration in range(1,snapshots+1):
        check();policy,proposal=prescribed(tree,iteration,zero=iteration%2==0)
        old=rng.normal(size=(tree.count,3))*tree.masks
        outputs=rng.normal(size=(tree.count,3))*tree.masks
        for hero in (0,1):
            d=tree.expectations(policy,proposal,hero)
            expected=tree.expectations(policy,tree.uniform,hero)
            ids=tree.players==hero
            b=np.zeros(tree.count)
            for i,value in zip(d['info_at_nodes'],d['fixed_at_nodes']):b[i]=value
            np.testing.assert_allclose(d['corrected_numerator'],d['cf'],atol=1e-12,rtol=1e-10)
            np.testing.assert_allclose(expected['numerator'],b[:,None]*d['cf'],atol=1e-12,rtol=1e-10)
            conditional=divide(d['numerator'],d['mass'])
            fixed_conditional=divide(expected['numerator'],expected['mass'])
            np.testing.assert_allclose(conditional,fixed_conditional,atol=1e-11,rtol=1e-9)
            previous=production_targets(old,np.zeros_like(old),iteration)
            def gradient(mass,numerator):
                return (2/3)*(mass[:,None]*(outputs-previous)-numerator)/mass.sum()
            weighted_grad=gradient(d['weighted_mass'],d['weighted_numerator'])
            fixed_grad=gradient(expected['mass'],expected['numerator'])
            np.testing.assert_allclose(weighted_grad,fixed_grad,atol=1e-12,rtol=1e-10)
            values=dict(cf_identity=np.max(np.abs(d['corrected_numerator']-d['cf'])),
                fixed_scaling=np.max(np.abs(expected['numerator']-b[:,None]*d['cf'])),
                conditional_cancellation=np.max(np.abs(conditional-fixed_conditional)),
                weighted_gradient=np.max(np.abs(weighted_grad-fixed_grad)))
            if iteration==1:
                independent=independent_counterfactual(tree,policy,hero)
                np.testing.assert_allclose(d['cf'],independent,atol=1e-12,rtol=1e-10)
                values['independent_reference']=np.max(np.abs(d['cf']-independent))
            for key,value in values.items():worst[key]=max(worst[key],float(value))
            discrepancies['raw_adaptive_vs_fixed']=max(discrepancies['raw_adaptive_vs_fixed'],float(np.max(np.abs(d['numerator']-expected['numerator']))))
            discrepancies['naive_increment_only']=max(discrepancies['naive_increment_only'],float(np.max(np.abs(divide(d['weighted_numerator'],d['mass'])-fixed_conditional))))
            discrepancies['conditional_vs_cf']=max(discrepancies['conditional_vs_cf'],float(np.max(np.abs(conditional-d['cf']))))
            for key,increment in [('reference',d['cf']),('adaptive_raw',d['numerator']),
                                  ('fixed_raw',expected['numerator']),('corrected',d['corrected_numerator'])]:
                accumulated[key][ids]=production_targets(accumulated[key],increment,iteration)[ids]
            np.testing.assert_allclose(accumulated['corrected'],accumulated['reference'],atol=1e-11,rtol=1e-9)
            np.testing.assert_allclose(accumulated['fixed_raw'][ids],b[ids,None]*accumulated['reference'][ids],atol=1e-11,rtol=1e-9)
        histories.append(dict(iteration=iteration,corrected_cumulative_error=float(np.max(np.abs(accumulated['corrected']-accumulated['reference'])))))
    if min(discrepancies.values())<1e-5:
        raise AssertionError('Negative controls did not distinguish the objectives')
    return dict(status='COMPLETE',maximum_identity_errors=worst,negative_controls=discrepancies,
        cumulative_history=histories,cached_target_check=cache_parity(),
        interpretation='With information-set-only proposals and perfect recall, proposal reach cancels from the per-state conditional MSE optimum; it does not cancel from loss mass or unnormalised regret sums.')


def exact_learning(tree,iterations,check=lambda:None):
    records=[]
    for arm in ('reference',*ARMS):
        regrets=np.zeros((tree.count,3));policy=tree.uniform.copy()
        numerator=np.zeros_like(policy);denominator=np.zeros(tree.count);curve=[]
        for iteration in range(1,iterations+1):
            check()
            for hero in (0,1):
                # Proposal schedule is fixed before observing this iteration's
                # targets. Policies evolve from each arm's OWN previous update.
                _,proposal=prescribed(tree,iteration)
                if arm in ('reference','fixed_visit','fixed_sum'):proposal=tree.uniform
                d=tree.expectations(policy,proposal,hero)
                regrets=expected_fit(tree,d,regrets,iteration,arm,hero)
                policy[tree.players==hero]=matching(regrets[tree.players==hero],tree.masks[tree.players==hero])
            tree.average_add(numerator,denominator,policy,iteration)
            if iteration==1 or iteration%10==0 or iteration==iterations:
                average=np.divide(numerator,denominator[:,None],out=tree.uniform.copy(),where=denominator[:,None]>0)
                curve.append(dict(iteration=iteration,average_exploitability=tree.exploitability(average),
                                  current_exploitability=tree.exploitability(policy)))
        records.append(dict(arm=arm,curve=curve,final_regret_norm=float(np.linalg.norm(regrets))))
    return dict(status='COMPLETE',iterations=iterations,runs=records,
        note='Exact infinite-data regression or exact per-trajectory sums; independent closed-loop policies, alternating player updates, production discount/clipping/regret matching. Floating-point ties can break trajectory equivalence.')


def run(output,*,snapshots=24,iterations=200,max_seconds=1200):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();deadline=start+max_seconds;status=dict(status='RUNNING')
    def check():
        if time.monotonic()>deadline:raise TimeoutError('Exact audit stage budget exhausted')
    try:
        tree=Tree();status['information_sets']=tree.count
        gate=exact_gate(tree,snapshots,check);write_json(output/'identities.json',gate)
        learning=exact_learning(tree,iterations,check);write_json(output/'learning.json',learning)
        status.update(status='COMPLETE',identities=gate,learning=learning)
    except BaseException as exc:
        status.update(status='INCOMPLETE',reason=f'{type(exc).__name__}: {exc}');raise
    finally:
        status['seconds']=time.monotonic()-start;write_json(output/'summary.json',status)
    return status
