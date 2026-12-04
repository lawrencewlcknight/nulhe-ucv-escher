"""Paired full-game evaluation with exact integration of river action randomness.

The evaluator knows the deal for settlement. The resolver receives ONLY the
public prefix and seat; its strategy is fixed before our own hand is looked up.
"""
import atexit
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import torch

from .evaluation_stats import estimate,sample_plan
from .fell_omen2 import FellOmen2Policy,validate_probabilities
from .evaluate import AlwaysCallPolicy
from .game import load_hulhe_game
from .river_resolving import load_blueprint,RiverResolvedPolicy,river_public
from .train import write_json


def advance_to_river(game,policies,deal,*,seed,pair,leg):
    """Same deal/seat RNG convention as learning_evaluate.duplicate_pair."""
    state=game.new_initial_state();chance=iter(deal);dealt=0
    rng=[np.random.default_rng(np.random.SeedSequence([seed,pair,leg,seat])) for seat in (0,1)]
    while not state.is_terminal():
        if state.is_chance_node():
            state.apply_action(int(next(chance)));dealt+=1;continue
        if dealt==9:return state
        actor=state.current_player();p=policies[actor].action_probabilities(state)
        p=validate_probabilities([p.get(a,0) for a in range(3)],state.legal_actions())
        state.apply_action(int(rng[actor].choice(list(p),p=list(p.values()))))
    return state


def river_pair_values(state,hero,blueprint,opponent,*,strategy=None,hand=None):
    """Exact expectation for this dealt pair, NOT a perfect-information solve.

    All policy lookups use their own information. Both scores use the same
    opponent probabilities, including at branches unreachable by one policy.
    """
    def visit(state,path):
        if state.is_terminal():return np.repeat(state.returns()[hero]/100.,2)
        if state.is_chance_node():raise ValueError('River evaluation cannot contain future chance')
        actor=state.current_player();legal=state.legal_actions()
        p=(blueprint if actor==hero else opponent).action_probabilities(state)
        p=validate_probabilities([p.get(a,0) for a in range(3)],legal)
        control=np.array([p[a] for a in legal])
        resolved=strategy[path][hand,legal] if actor==hero and strategy is not None else control
        children=np.array([visit(state.child(a),path+(a,)) for a in legal])
        return np.array([control@children[:,0],resolved@children[:,1]])
    return visit(state,())


def paired_group(blueprint,wrapper,opponents,seed,pair):
    game=load_hulhe_game()
    deal=np.random.default_rng(np.random.SeedSequence([seed,pair,314159])).choice(52,9,replace=False)
    row=dict(pair=pair,scores={},solves=[])
    for label,opponent in opponents.items():
        legs=[]
        for hero in (0,1):
            policies=[blueprint,opponent] if hero==0 else [opponent,blueprint]
            state=advance_to_river(game,policies,deal,seed=seed,pair=pair,leg=hero)
            if state.is_terminal():value=np.repeat(state.returns()[hero]/100.,2)
            else:
                # Never condition the public solve on either actually dealt hand.
                solved=wrapper.public_solution(river_public(state),hero)
                strategy=solved['strategies'].get(wrapper.iterations)
                own=tuple(np.flatnonzero(np.asarray(state.information_state_tensor(hero))[2:54]))
                hand=solved['cards'].lookup[own] if strategy is not None else None
                value=river_pair_values(state,hero,blueprint,opponent,strategy=strategy,hand=hand)
                report=solved['report'];certificate=report['results'].get(str(wrapper.iterations),{})
                row['solves'].append(dict(opponent=label,hero=hero,status=report['status'],
                    seconds=report['wall_seconds'],mix=certificate.get('mix',0),
                    bound_excess_bb=certificate.get('final_max_excess_bb')))
            legs.append(value)
        control,resolved=np.mean(legs,axis=0)
        row['scores'][label]=dict(control_bb=float(control),resolved_bb=float(resolved),delta_bb=float(resolved-control))
    return row


_context=None
_error=None


def initialise(policy,assets,smoke,iterations,max_solve_seconds):
    global _context,_error
    from multiprocessing.util import Finalize
    import signal
    torch.set_num_threads(1);_error=None;opponents={}
    def close():
        for opponent in opponents.values():
            if hasattr(opponent,'close'):opponent.close()
    def terminate(*_):close();raise SystemExit(0)
    signal.signal(signal.SIGTERM,terminate);Finalize(None,close,exitpriority=10);atexit.register(close)
    try:
        blueprint=load_blueprint(policy,smoke)
        opponents['fo2']=AlwaysCallPolicy() if smoke else FellOmen2Policy(load_hulhe_game(),assets,free_fold='check')
        opponents['p128']=blueprint
        wrapper=RiverResolvedPolicy(blueprint,iterations,max_solve_seconds)
        _context=(blueprint,wrapper,opponents)
    except Exception as exc:_error=f'{type(exc).__name__}: {exc}';close()


def batch(task):
    if _error:raise RuntimeError(_error)
    seed,start,count=task
    return [paired_group(*_context,seed,i) for i in range(start,start+count)]


def collect(pool,count,seed,workers,deadline,path):
    import json
    rows=[]
    with Path(path).open('x') as handle:
        for start in range(0,count,workers*2):
            stop=min(count,start+workers*2)
            iterator=pool.imap(batch,[(seed,i,1) for i in range(start,stop)])
            for _ in range(start,stop):
                if time.monotonic()>=deadline:return rows
                try:group=iterator.next(timeout=max(.001,deadline-time.monotonic()))
                except mp.TimeoutError:return rows
                for row in group:handle.write(json.dumps(row,allow_nan=False)+'\n');rows.append(row)
                handle.flush()
    return rows


def summarise(rows,complete):
    report={}
    for label in ('fo2','p128'):
        report[label]={metric:estimate([r['scores'][label][metric] for r in rows],complete=complete)
            for metric in ('delta_bb','control_bb','resolved_bb')} if len(rows)>=2 else None
    solves=[s for r in rows for s in r['solves']]
    report['inference']=dict(river_solves=len(solves),fallbacks=sum(s['mix']==0 for s in solves),
        mean_seconds=float(np.mean([s['seconds'] for s in solves])) if solves else None,
        p95_seconds=float(np.quantile([s['seconds'] for s in solves],.95)) if solves else None)
    report['primary']='fo2.delta_bb; all other intervals descriptive, not separately confirmatory.'
    for label in ('fo2','p128'):
        if report[label]:
            for metric,stat in report[label].items():
                if (label,metric)!=('fo2','delta_bb'):stat['confirmatory']=False
    return report


def evaluate(policy,assets,output,*,iterations,max_solve_seconds,workers,seed,design,max_seconds,smoke=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    deadline=time.monotonic()+max_seconds
    report=dict(status='STARTING',smoke=smoke,opponent_variant='check_call_fixture' if smoke else 'FO2_free_fold_to_check')
    try:
        with mp.get_context('spawn').Pool(workers,initializer=initialise,
                initargs=(str(policy),str(assets),smoke,iterations,max_solve_seconds)) as pool:
            tick=time.monotonic()
            pilot=collect(pool,design['pilot_groups'],seed,workers,deadline,output/'pilot.jsonl')
            write_json(output/'pilot.json',summarise(pilot,False))
            if len(pilot)!=design['pilot_groups']:report['status']='INCOMPLETE_PILOT';return report
            plan=sample_plan([r['scores']['fo2']['delta_bb'] for r in pilot],
                minimum=design['minimum_groups'],maximum=design['maximum_groups'],
                effect_bb100=design['target_effect_bb100'],alpha=design['alpha'],power=design['power'])
            rate=len(pilot)/(time.monotonic()-tick)
            plan.update(groups_per_second=rate,estimated_confirmation_seconds=plan['selected']/rate,
                remaining_seconds=max(0,deadline-time.monotonic()),candidate_frozen_before_pilot=True)
            plan['fits_budget']=plan['estimated_confirmation_seconds']<=.8*plan['remaining_seconds']
            write_json(output/'plan.json',plan);report['plan']=plan
            if not plan['fits_budget']:report['status']='INFEASIBLE_WITHIN_BUDGET';return report
            rows=collect(pool,plan['selected'],seed+1,workers,deadline,output/'confirmation.jsonl')
            complete=len(rows)==plan['selected']
            report.update(status='COMPLETE' if complete else 'INCOMPLETE_CONFIRMATION',
                completed_groups=len(rows),results=summarise(rows,complete and not smoke))
    except BaseException as exc:
        report.update(status='FAILED',reason=f'{type(exc).__name__}: {exc}');raise
    finally:write_json(output/'report.json',report)
    return report
