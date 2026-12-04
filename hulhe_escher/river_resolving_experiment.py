"""Frozen-P128 public river solving, held-out assessment and paired strength test."""
import argparse
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import torch

from .checkpointing import sha256_file
from .fo2_setup import DEFAULT_ASSETS,verify_build,asset_manifest,bridge_fingerprint
from .game import load_hulhe_game,serialisable_game_definition
from .river_resolving import load_blueprint,BlueprintTables,resolve,prefix_reach,river_public
from .river_resolving_core import RiverCards,river_tree,terminal_value,counterfactual_values
from .river_resolving_evaluate import advance_to_river,evaluate
from .river_resolving_protocol import specification
from .strategic_audit.library import canonical_board,build_state,digest
from .train import write_json


def correctness_gate():
    """Independent dense and native payoff oracles run before policy selection."""
    public=dict(board=[0,5,10,15,24],actions=[[1,1],[1,1],[1,1],[]])
    cards=RiverCards(public['board']);h=cards.hands
    compatible=~((h[:,None,:,None]==h[None,:,None,:]).any((2,3)))
    sign=np.sign(cards.ranks[:,None].astype(np.int64)-cards.ranks[None,:].astype(np.int64))*compatible
    weights=np.random.default_rng(17).normal(size=len(h))
    mass_error=float(np.max(np.abs(cards.compatible_mass(weights)-compatible@weights)))
    value_error=float(np.max(np.abs(cards.showdown(weights)-sign@weights)))
    if mass_error>1e-10 or value_error>1e-10:raise ArithmeticError('Card-removal reference gate failed')
    root,nodes=river_tree(public);checks=0
    for i in (0,41,707):
        j=int(np.flatnonzero(compatible[i])[0])
        state,_=build_state(dict(public,hero=1,hole=h[j].tolist()),h[i].tolist())
        w0=np.eye(1,len(h),i).ravel();w1=np.eye(1,len(h),j).ravel()
        for path,node in nodes.items():
            if not node.terminal:continue
            leaf=state.clone()
            for action in path:leaf.apply_action(action)
            for player,w,hand in ((0,w1,i),(1,w0,j)):
                if abs(terminal_value(cards,node,w,player)[hand]-leaf.returns()[player]/100)>1e-10:
                    raise ArithmeticError('OpenSpiel payoff reference gate failed')
                checks+=1
    return dict(passed=True,hands=1081,compatible_hands=990,mass_max_error=mass_error,
        payoff_product_max_error=value_error,native_terminal_checks=checks)


def make_panel(blueprint,spec,check):
    """Natural river entries; lock whole public-board suit orbits before fits."""
    total=spec['validation_roots']+spec['assessment_roots'];rows=[];seen=set();game=load_hulhe_game()
    for trial in range(100000):
        check();seed=spec['seed']
        deal=np.random.default_rng(np.random.SeedSequence([seed,trial,112])).choice(52,9,replace=False)
        state=advance_to_river(game,[blueprint,blueprint],deal,seed=seed,pair=trial,leg=0)
        if state.is_terminal():continue
        public=river_public(state);orbit=canonical_board(public['board'])
        if orbit in seen:continue
        seen.add(orbit);index=len(rows)
        rows.append(dict(id=index,hero=index%2,public=public,
            partition='validation' if index<spec['validation_roots'] else 'assessment'))
        if len(rows)==total:return rows
    raise RuntimeError('Insufficient distinct natural river entries')


_blueprint=None
_worker_error=None


def initialise(policy,smoke):
    global _blueprint,_worker_error
    torch.set_num_threads(1);_worker_error=None
    try:_blueprint=load_blueprint(policy,smoke)
    except Exception as exc:_worker_error=f'{type(exc).__name__}: {exc}'


def fixed_opponent_gains(solved,tables,public,hero):
    cards=solved['cards'];root=solved['root'];own=solved['reach'];baseline=solved['blueprint']
    opponent=prefix_reach(public,tables,cards.hands,1-hero)
    # Rank ties receive equal synthetic weight; these are robustness diagnostics,
    # not opponent models used by the solving gadget or candidate selection.
    _,inverse=np.unique(cards.ranks,return_inverse=True)
    strength=inverse/max(1,int(inverse.max()))
    ranges=dict(blueprint=opponent,uniform=np.ones(len(own)),
        strong=np.exp(4*(strength-.5)),weak=np.exp(-4*(strength-.5)))
    result={}
    for label,weight in ranges.items():
        weight=weight/weight.sum();mass=float(own@cards.compatible_mass(weight))
        old=float(own@counterfactual_values(cards,root,baseline,hero,weight))/mass
        for budget,candidate in solved['strategies'].items():
            new=float(own@counterfactual_values(cards,root,candidate,hero,weight))/mass
            result.setdefault(str(budget),{})[label]=dict(control_bb=old,resolved_bb=new,gain_bb=new-old)
    return result


def panel_task(task):
    if _worker_error:raise RuntimeError(_worker_error)
    row,budgets,max_seconds=task;result=dict(row,results={})
    for budget in budgets:
        # Cold table cache for every budget gives a conservative deployable
        # latency measurement and avoids confounding budgets by cache order.
        tables=BlueprintTables(_blueprint)
        solved=resolve(row['public'],tables,row['hero'],(budget,),max_seconds=max_seconds)
        report=solved['report'];certificate=report['results'].get(str(budget))
        gains=fixed_opponent_gains(solved,tables,row['public'],row['hero'])[str(budget)] if certificate else None
        result['results'][str(budget)]=dict(report=report,certificate=certificate,gains=gains)
    return result


def panel_collect(pool,rows,budgets,max_seconds,deadline,path):
    results=[]
    pending=pool.imap(panel_task,[(r,budgets,max_seconds) for r in rows])
    for _ in rows:
        if time.monotonic()>deadline:raise TimeoutError('Panel stage exceeded experiment budget')
        try:result=pending.next(timeout=max(.001,deadline-time.monotonic()))
        except mp.TimeoutError as exc:raise TimeoutError('Panel stage exceeded experiment budget') from exc
        results.append(result);write_json(path,results)
    return results


def select(validation,spec):
    if len(validation)!=spec['validation_roots'] or any(r['partition']!='validation' for r in validation):
        raise ValueError('Selection requires the complete validation-only panel')
    stats={};threshold=spec['selection']
    for budget in spec['budgets']:
        rows=[r['results'][str(budget)] for r in validation]
        nontrivial=[bool(r['certificate'] and r['certificate']['mix']>=threshold['minimum_mix']) for r in rows]
        gains=[r['gains']['blueprint']['gain_bb'] if r['gains'] else 0. for r in rows]
        valid=all(not r['certificate'] or r['certificate']['final_max_excess_bb']<=1e-7+1e-12 for r in rows)
        stats[str(budget)]=dict(nontrivial_fraction=float(np.mean(nontrivial)),
            mean_gain_bb=float(np.mean(gains)),mean_seconds=float(np.mean([r['report']['wall_seconds'] for r in rows])),
            eligible=bool(valid and np.mean(nontrivial)>=threshold['minimum_nontrivial_fraction']
                and np.mean(gains)>threshold['minimum_mean_gain_bb']))
    eligible=[b for b in spec['budgets'] if stats[str(b)]['eligible']]
    chosen=max(eligible,key=lambda b:(stats[str(b)]['mean_gain_bb'],-b)) if eligible else None
    return dict(selected_budget=chosen,candidates=stats,assessment_used=False,
        reason='Passed predeclared benefit/coverage gate' if chosen else 'No candidate passed; stop before paid strength evaluation')


def run(policy,output,*,assets=DEFAULT_ASSETS,workers=8,max_seconds=7*3600,smoke=False):
    if workers<1 or max_seconds<=0:raise ValueError('Positive workers/time required')
    policy=Path(policy).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);spec=specification(smoke);before=sha256_file(policy)
    tick=time.monotonic();deadline=tick+max_seconds
    def check():
        if time.monotonic()>deadline:raise TimeoutError('Experiment stage deadline')
    report=dict(status='STARTING',source_preserved=False,selected_budget=None,smoke=smoke)
    write_json(output/'manifest.json',dict(spec,policy=str(policy),game=serialisable_game_definition(),
        workers=workers,max_seconds=max_seconds,source_actual_sha256=before))
    try:
        blueprint=load_blueprint(policy,smoke)
        write_json(output/'correctness.json',correctness_gate())
        panel=make_panel(blueprint,spec,check);write_json(output/'panel.json',dict(rows=panel,sha256=digest(panel)))
        with mp.get_context('spawn').Pool(workers,initializer=initialise,initargs=(str(policy),smoke)) as pool:
            validation=panel_collect(pool,[r for r in panel if r['partition']=='validation'],spec['budgets'],
                spec['max_solve_seconds'],deadline,output/'validation.json')
            selection=select(validation,spec);write_json(output/'selection.json',selection)
            selected=selection['selected_budget'];report['selected_budget']=selected
            if selected is None:
                report.update(status='COMPLETE',decision='NO_CANDIDATE_PASSED',evaluation=None);return report
            assessment=panel_collect(pool,[r for r in panel if r['partition']=='assessment'],[selected],
                spec['max_solve_seconds'],deadline,output/'assessment.json')
            report['assessment_roots']=len(assessment)
        # Deployable recipe references immutable weights; no retraining or model
        # rewrite. Wrapper resolves a complete public strategy when first needed.
        write_json(output/'resolver.json',dict(protocol=spec['protocol'],source_sha256=before,
            source_label='standard_P128',iterations=selected,max_solve_seconds=spec['max_solve_seconds'],
            policy_class='hulhe_escher.river_resolving.RiverResolvedPolicy'))
        if not smoke:
            write_json(output/'opponent.json',dict(build=verify_build(assets),commit=asset_manifest()['commit'],
                bridge_sha256=bridge_fingerprint(),variant='free-fold-to-check adaptation'))
        check()
        evaluation=evaluate(policy,assets,output/'strength',iterations=selected,
            max_solve_seconds=spec['max_solve_seconds'],workers=workers,seed=spec['seed']+100,
            design=spec['evaluation'],max_seconds=deadline-time.monotonic(),smoke=smoke)
        report.update(status='COMPLETE' if evaluation['status'] in ('COMPLETE','INFEASIBLE_WITHIN_BUDGET') else 'INCOMPLETE',
            decision=evaluation['status'],evaluation=evaluation)
    except BaseException as exc:
        report.update(status='FAILED',reason=f'{type(exc).__name__}: {exc}');raise
    finally:
        report.update(source_preserved=sha256_file(policy)==before,elapsed_seconds=time.monotonic()-tick)
        write_json(output/'summary.json',report)
        if not report['source_preserved']:raise RuntimeError('Source policy changed')
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy',required=True);p.add_argument('--output',required=True)
    p.add_argument('--assets',default=str(DEFAULT_ASSETS));p.add_argument('--workers',type=int,default=8)
    p.add_argument('--max-seconds',type=float,default=7*3600);p.add_argument('--smoke',action='store_true')
    result=run(**vars(p.parse_args(argv)))
    if result['status']!='COMPLETE':raise SystemExit(1)


if __name__=='__main__':main()
