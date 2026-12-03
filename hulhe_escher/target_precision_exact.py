"""Exhaustively enumerate RNG paths through the actual experimental estimator."""
import argparse
from types import SimpleNamespace
from pathlib import Path
import time
import numpy as np
from .target_precision_runtime import PrecisionRuntime,centered_proposal
from .residual_moment_runtime import proposal
from .target_precision_protocol import ARMS,PROTOCOL
from .train import write_json


class Branch(Exception):
    def __init__(self,choices,probabilities):self.choices=choices;self.probabilities=probabilities


class Tape:
    def __init__(self,choices):self.choices=iter(choices)
    def choice(self,a,size=None,p=None):
        if size is not None:return np.array([self.choice(a,p=p) for _ in range(size)])
        choices=np.arange(a) if np.isscalar(a) else np.asarray(a)
        probabilities=np.ones(len(choices))/len(choices) if p is None else np.asarray(p)
        try:return next(self.choices)
        except StopIteration:raise Branch(choices,probabilities)


class State:
    def __init__(self,path=(),hero=0,hidden=0):self.path=path;self.hero=hero;self.hidden=hidden
    def clone(self):return State(self.path,self.hero,self.hidden)
    def is_chance_node(self):return False
    def is_terminal(self):return bool(self.path) and (self.path[-1]==0 or len(self.path)>=3)
    def current_player(self):return -4 if self.is_terminal() else (self.hero if len(self.path)%2==0 else 1-self.hero)
    def legal_actions(self):return [] if self.is_terminal() else [0,1,2]
    def legal_actions_mask(self):return np.ones(3)
    def child(self,a):return State((*self.path,a),self.hero,self.hidden)
    def returns(self):
        v=sum((i+1)*(a-1) for i,a in enumerate(self.path))+self.hidden
        return [v,-v]


class Runtime(PrecisionRuntime):
    def __init__(self,zero=False):self.solver=SimpleNamespace(max_utility=1.);self.zero=zero
    def street(self,state):return 5
    def chance(self,state,rng):return state
    def policy(self,state):return np.array([0.,.3,.7]) if self.zero else np.array([.1,.3,.6])
    def details(self,state,hero,fold,arm='current'):
        q=np.array([1.,-.5,2.])*(1 if hero==0 else -1)+fold*.7
        mu=np.array([0.,2.,-3.]);var=np.array([.02,.5,.01]);p=self.policy(state);mask=np.ones(3)
        return q,proposal(mu,var,mask,arm),p,mask,mu,var


def expectation(function,check=lambda:None):
    pending=[([],1.)];mean=None;mass=0.;paths=0
    while pending:
        check();tape,weight=pending.pop()
        try:
            value=np.asarray(function(Tape(tape)))
            mean=weight*value if mean is None else mean+weight*value
            mass+=weight;paths+=1
        except Branch as branch:
            for a,p in zip(branch.choices,branch.probabilities):
                if p>0:pending.append(([*tape,int(a)],weight*p))
    np.testing.assert_allclose(mass,1.,atol=1e-12)
    return mean,paths


def run(output,max_seconds=300):
    output=Path(output)
    deadline=time.monotonic()+max_seconds;rows=[]
    def check():
        if time.monotonic()>deadline:raise TimeoutError('Exact precision gate exceeded budget')
    for zero in (False,True):
        runtime=Runtime(zero)
        for hero in (0,1):
            state=State(hero=hero);p=runtime.policy(state)
            q=np.array([runtime.exact_value(state.child(a),hero,check) for a in range(3)])
            expected=q-p@q
            for fold in (0,1):
                for arm in ARMS:
                    if arm=='hand4':continue
                    mean,paths=expectation(lambda rng:runtime.target(state,hero,fold,rng,arm,check),check)
                    np.testing.assert_allclose(mean,expected,atol=1e-10)
                    rows.append(dict(hero=hero,fold=fold,zero_policy=zero,arm=arm,
                                     paths=paths,error=float(np.max(np.abs(mean-expected)))))
    pi=np.array([.05,.2,.75]);mu=np.array([1.,2.,4.]);var=np.array([.1,.2,.3]);mask=np.ones(3)
    expected=np.sqrt((var+mu*mu)*(1-2*pi+3*pi*pi));expected/=expected.sum()
    np.testing.assert_allclose(centered_proposal(mu,var,pi,mask,floor=1e-12),expected,atol=1e-11)
    # Posterior averaging is expectation-linear. Check exact weighted hidden
    # outcomes and the four-independent-draw variance/cost identity separately.
    posterior=np.array([.1,.2,.7]);outcomes=np.array([-3.,1.,4.])
    mean=posterior@outcomes;variance=posterior@(outcomes-mean)**2
    four,paths=expectation(lambda rng:np.mean(outcomes[rng.choice(3,4,p=posterior)]),check)
    np.testing.assert_allclose(four,mean,atol=1e-12)
    report=dict(status='COMPLETE',protocol=PROTOCOL,recursive=rows,
        hidden_average=dict(mean=mean,enumerated_mean=float(four),paths=paths,
            variance=variance,four_sample_variance=variance/4,cost_multiplier=4,
            note='Four iid samples alone leave variance times CPU unchanged before overhead.'),
        maximum_error=max(r['error'] for r in rows))
    write_json(output,report);return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--max-seconds',type=float,default=300);run(**vars(p.parse_args()))


if __name__=='__main__':main()
