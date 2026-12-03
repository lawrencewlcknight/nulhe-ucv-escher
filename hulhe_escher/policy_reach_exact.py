"""Exhaustive expectations: chance, hidden cards, both players and zero reach."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np
import pyspiel

from .policy_reach_core import grouped, prefix_step, ratio_value
from .train import write_json


def toy_check():
    # Exact rational trajectory counts from the production two-stage audit.
    rows = dict(features=np.ones((100,1),np.float32),
        targets=np.array([[.9,.1,0]]*80+[[.1,.9,0]]*20,np.float32),
        masks=np.tile([1.,1.,0.],(100,1)).astype(np.float32),
        iteration=np.array([1.]*80+[2.]*20), ratio=np.array([.5/.8]*80+[.5/.2]*20))
    a,_,_ = grouped(rows,corrected=False,final_iteration=2)
    b,_,_ = grouped(rows,corrected=True,final_iteration=2)
    np.testing.assert_allclose(a[1][0], [.5,.5,0],atol=1e-7)
    np.testing.assert_allclose(b[1][0], [.26,.74,0],atol=1e-7)
    return dict(adaptive=a[1][0].tolist(),corrected=b[1][0].tolist(),expected=[.26,.74,0])


def table_policy(state, snapshot, *, proposal=False, zero_reach=False):
    # Depends only on the acting player's information; hidden opponent cards
    # never enter a strategy. Proposals vary across snapshots and infosets.
    key = f'{snapshot}|{state.information_state_string()}|{proposal}'.encode()
    digest = hashlib.sha256(key).digest()
    legal = state.legal_actions()
    values = np.array([1+digest[a] for a in legal], dtype=float)
    if zero_reach and not proposal and digest[5] % 3 == 0:
        values[:] = 0; values[digest[6] % len(legal)] = 1
    values /= values.sum()
    if proposal: values = .8*values + .2/len(legal)
    result = np.zeros(3); result[legal] = values
    return result


def enumerate_mass(game, arm, *, zero_reach, deadline, proposal_fn=None):
    """Optional proposal hook lets isolated diagnostics check their own sampler."""
    out = defaultdict(lambda:np.zeros(4))  # unnormalised mass, action numerator
    histories = 0
    def visit(state, traverser, snapshot, probability, log_ratio):
        nonlocal histories
        histories += 1
        if histories % 2048 == 0 and time.monotonic() > deadline:
            raise TimeoutError('Exact enumeration budget exceeded')
        if state.is_terminal(): return
        if state.is_chance_node():
            for action,p in state.chance_outcomes():
                visit(state.child(action),traverser,snapshot,probability*p,log_ratio)
            return
        actor, legal = state.current_player(),state.legal_actions()
        policy = table_policy(state,snapshot,zero_reach=zero_reach)
        if actor == traverser:
            q = np.zeros(3); q[legal] = 1/len(legal)
            if arm != 'fixed':
                q = (table_policy(state,snapshot,proposal=True) if proposal_fn is None
                     else proposal_fn(state,snapshot))
        else:
            q = policy
            w = probability*(snapshot+1)**2
            if arm == 'corrected': w *= ratio_value(log_ratio)
            out[(actor,state.information_state_string())] += w*np.r_[1,policy]
        for action in legal:
            if q[action] == 0: continue
            prefix = log_ratio
            if actor == traverser:
                prefix = prefix_step(prefix,1/len(legal),q[action])
            visit(state.child(action),traverser,snapshot,probability*q[action],prefix)
    for snapshot in range(3):
        for traverser in range(2):
            visit(game.new_initial_state(),traverser,snapshot,1.,0.)
    return out,histories


def run(output, max_seconds=1200):
    output = Path(output)
    start = time.monotonic(); deadline = start+max_seconds
    report = dict(status='RUNNING',toy=toy_check(),leduc=[])
    try:
        game = pyspiel.load_game('leduc_poker')
        for zero in (False,True):
            arms = {name:enumerate_mass(game,name,zero_reach=zero,deadline=deadline)
                    for name in ('adaptive','corrected','fixed')}
            reference = arms['fixed'][0]; errors = {}
            for name in ('adaptive','corrected'):
                assert arms[name][0].keys() == reference.keys()
                keys = sorted(reference)
                actual = np.stack([arms[name][0][k] for k in keys])
                expected = np.stack([reference[k] for k in keys])
                errors[name] = float(np.max(np.abs(actual-expected)))
                if name == 'corrected':
                    np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=1e-14)
            if errors['adaptive'] < 1e-6:
                raise AssertionError('Negative control failed to expose adaptive bias')
            report['leduc'].append(dict(zero_own_reach=zero,information_sets=len(reference),
                players=sorted({k[0] for k in reference}),
                enumerated_histories={k:v[1] for k,v in arms.items()},
                maximum_unnormalized_mass_or_numerator_error=errors))
        report['status'] = 'COMPLETE'
    except BaseException as exc:
        report.update(status='FAILED',reason=str(exc)); raise
    finally:
        report['seconds'] = time.monotonic()-start
        write_json(output,report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True);p.add_argument('--max-seconds',type=float,default=1200)
    run(**vars(p.parse_args()))


if __name__ == '__main__': main()
