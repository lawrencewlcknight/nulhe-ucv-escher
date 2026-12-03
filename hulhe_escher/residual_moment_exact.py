"""Exhaustive estimator and temporal-reach correctness gate, before Hold'em."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import pyspiel

from unbiased_escher.estimator import control_variate_advantage
from .policy_reach_exact import enumerate_mass, table_policy
from .residual_moment_runtime import proposal
from .train import write_json


def toy():
    means, variances = np.array([0.,1.,4.]), np.full(3,.01)
    policy, mask = np.full(3,1/3),np.ones(3)
    result = {}
    for arm in ('current','second_moment'):
        sample = proposal(means,variances,mask,arm)
        draws,weights = [],[]
        for action in range(3):
            for sign in (-1,1):
                draw = control_variate_advantage(np.zeros(3),beta=np.ones(3),
                    sampled_action=action,sample_probability=sample[action],
                    sampled_return=means[action]+sign*.1,policy=policy,legal_actions_mask=mask)
                draws.append(draw.advantages);weights.append(sample[action]/2)
        draws,weights = np.asarray(draws),np.asarray(weights)
        mean = weights@draws
        np.testing.assert_allclose(mean,means-policy@means,atol=1e-12)
        result[arm] = dict(proposal=sample.tolist(),mean_advantage=mean.tolist(),
            total_advantage_variance=float(weights@np.sum((draws-mean)**2,axis=1)))
    np.testing.assert_allclose(result['current']['total_advantage_variance'],25.3933333333333)
    np.testing.assert_allclose(result['second_moment']['total_advantage_variance'],9.80814596,rtol=1e-8)
    return result


def synthetic(state, snapshot=0):
    raw = hashlib.sha256(f'{snapshot}|{state.information_state_string()}'.encode()).digest()
    means = np.array([raw[a]/12.-10 for a in range(3)])
    variances = np.array([10**(raw[a+3]/64.-3) for a in range(3)])
    controls = np.array([raw[a+6]/8.-16 for a in range(3)])
    return means,variances,controls


def recursive_check(game, arm, hero, zero, deadline):
    errors, count = [],0
    def visit(state):
        nonlocal count
        count += 1
        if count % 512 == 0 and time.monotonic() > deadline:
            raise TimeoutError('Exact recursive check exceeded budget')
        if state.is_terminal():
            value = state.returns()[hero]
            return value,value*value
        if state.is_chance_node():
            children = [(p,visit(state.child(a))) for a,p in state.chance_outcomes()]
            return tuple(sum(p*v[i] for p,v in children) for i in (0,1))
        legal = state.legal_actions();mask = np.asarray(state.legal_actions_mask(),bool)
        policy = table_policy(state,0,zero_reach=zero)
        mu,var,control = synthetic(state)
        control *= mask
        sample = proposal(mu,var,mask,arm) if state.current_player()==hero else policy
        children = {a:visit(state.child(a)) for a in legal}
        value = sum(policy[a]*children[a][0] for a in legal)
        mean,second,advantages = 0.,0.,np.zeros(3)
        for a in legal:
            if sample[a] == 0:
                continue
            child,child_second = children[a]
            draw = control_variate_advantage(control,beta=np.ones(3),sampled_action=a,
                sample_probability=sample[a],sampled_return=child,policy=policy,legal_actions_mask=mask)
            mean += sample[a]*draw.policy_value
            second += sample[a]*(draw.policy_value**2 + (policy[a]/sample[a])**2*max(0.,child_second-child**2))
            advantages += sample[a]*draw.advantages
        errors.append(abs(mean-value))
        if state.current_player()==hero:
            expected = np.array([children[a][0]-value if a in legal else 0. for a in range(3)])
            errors.append(float(np.max(np.abs(advantages-expected))))
        return mean,second
    value,second = visit(game.new_initial_state())
    error = max(errors)
    if error > 1e-9:
        raise AssertionError(f'Recursive estimator expectation changed: {error}')
    return dict(nodes=count,maximum_mean_error=error,root_mean=value,root_variance=second-value**2)


def run(output, max_seconds=1200):
    output=Path(output)
    start=time.monotonic();deadline=start+max_seconds
    report=dict(status='RUNNING',toy=toy(),recursive=[],reach=[])
    try:
        game=pyspiel.load_game('leduc_poker')
        for zero in (False,True):
            for hero in (0,1):
                for arm in ('current','second_moment','uniform'):
                    report['recursive'].append(dict(arm=arm,hero=hero,deterministic_policies=zero,
                        **recursive_check(game,arm,hero,zero,deadline)))
            fixed,_=enumerate_mass(game,'fixed',zero_reach=zero,deadline=deadline)
            for arm in ('current','second_moment'):
                def sampler(s,t):
                    means,variances,_=synthetic(s,t)
                    return proposal(means,variances,s.legal_actions_mask(),arm)
                corrected,nodes=enumerate_mass(game,'corrected',zero_reach=zero,
                    deadline=deadline,proposal_fn=sampler)
                assert fixed.keys()==corrected.keys()
                keys=sorted(fixed)
                expected=np.stack([fixed[k] for k in keys])
                actual=np.stack([corrected[k] for k in keys])
                np.testing.assert_allclose(actual,expected,atol=1e-13,rtol=2e-12)
                report['reach'].append(dict(arm=arm,deterministic_policies=zero,
                    infosets=len(keys),nodes=nodes,maximum_error=float(np.max(np.abs(actual-expected)))))
        report['status']='COMPLETE'
    except BaseException as exc:
        report.update(status='FAILED',reason=f'{type(exc).__name__}: {exc}');raise
    finally:
        report['seconds']=time.monotonic()-start
        write_json(output,report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True);p.add_argument('--max-seconds',type=float,default=1200)
    run(**vars(p.parse_args()))


if __name__=='__main__':main()
