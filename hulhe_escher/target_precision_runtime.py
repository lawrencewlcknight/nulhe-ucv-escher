"""Training-only payoff integration; policy inference remains information-set-only."""
import numpy as np

from unbiased_escher.estimator import control_variate_advantage, residual_adaptive_sampling_policy
from .position_investigation.common import visible_position
from .residual_moment_runtime import MomentRuntime, load_runtime as load_moment
from .supervision_runtime import conditional_ranges
from .game import SMALL_BET_CHIPS
from .target_precision_protocol import ARMS, RIVER_NODES


def centered_proposal(means, variances, policy, mask, floor=.2, minimum=1e-5):
    """Minimise the predicted trace of centred-regret variance before mixing.

    A sampled action's residual multiplies e_a - pi_a * 1, whose squared
    legal-coordinate norm is 1 - 2*pi_a + L*pi_a**2. Historical predicted moments
    need not equal moments under the changed downstream proposal.
    """
    mu, var, pi, mask = map(lambda x: np.asarray(x, float), (means, variances, policy, mask))
    legal=mask.astype(bool)
    if not legal.any() or not all(np.isfinite(x[legal]).all() for x in (mu,var,pi)):
        raise ValueError('Invalid regret-moment inputs')
    factor=np.maximum(0., 1-2*pi+legal.sum()*pi*pi)
    score=(np.maximum(var, minimum)+mu*mu)*factor
    return residual_adaptive_sampling_policy(score,mask,uniform_floor_mass=floor,minimum_variance=minimum)


def small_subtree(state, limit=RIVER_NODES, check=lambda:None):
    """Outcome-independent topology guard: abort at chance or the node limit."""
    pending=[state];nodes=0
    while pending:
        check();s=pending.pop();nodes+=1
        if nodes>limit or s.is_chance_node():return False,nodes
        if not s.is_terminal():pending.extend(s.child(a) for a in s.legal_actions())
    return True,nodes


class PrecisionRuntime(MomentRuntime):
    def subtree_guard(self, state, check):
        return small_subtree(state, check=check)

    def street(self,state):
        return len(visible_position(state)['board'])

    def exact_value(self,state,hero,check):
        check()
        if state.is_terminal():return float(state.returns()[hero]/self.solver.max_utility)
        if state.is_chance_node():raise ValueError('Exact betting subtree encountered future cards')
        p=self.policy(state)
        return sum(p[a]*self.exact_value(state.child(a),hero,check)
                   for a in state.legal_actions() if p[a]>0)

    def estimate(self,state,hero,fold,rng,*,arm='current',check=lambda:None,root=True,
                 trace=None,log_ratio=0.):
        if arm not in ARMS or arm=='hand4':raise ValueError('Use target() for hidden-hand averaging')
        if arm=='current':
            return MomentRuntime.estimate(self,state,hero,fold,rng,check=check,
                trace=trace,log_ratio=log_ratio,root=root)
        if trace is not None:raise ValueError('Experimental probes must not write traversal rows')
        check();self.chance(state,rng)
        if state.is_terminal():return float(state.returns()[hero]/self.solver.max_utility),None
        actor=state.current_player();legal=state.legal_actions()
        mask=np.asarray(state.legal_actions_mask(),bool)
        river=arm in ('river_exact','combined') and self.street(state)==5
        exact=river and self.subtree_guard(state,check)[0]
        enumerate_root=root and actor==hero and arm in ('all_actions','combined')
        if exact or enumerate_root:
            p=self.policy(state);q=np.zeros(3)
            for a in legal:
                child=state.child(a)
                q[a]=(self.exact_value(child,hero,check) if exact else
                      self.estimate(child,hero,fold,rng,arm=arm,root=False,check=check)[0])
            value=float(p@q)
            return value,dict(advantage=np.where(mask,q-value,0.),q=q,exact_subtree=bool(exact))
        sampler='second_moment' if arm=='second_moment' else 'current'
        q,sample,p,_,mu,var=self.details(state,hero,fold,sampler)
        if arm in ('regret_moment','combined'):
            sample=centered_proposal(mu,var,p,mask)
        if arm in ('terminal_exact','all_actions','river_exact','combined'):
            q=q.copy();known=[]
            for a in legal:
                child=state.child(a)
                if child.is_terminal():
                    q[a]=child.returns()[hero]/self.solver.max_utility;known.append(a)
            if len(known)==len(legal):
                value=float(p@q)
                return value,dict(advantage=np.where(mask,q-value,0.),q=q,exact_subtree=True)
        if actor!=hero:sample=p
        action=int(rng.choice(3,p=sample))
        value,_=self.estimate(state.child(action),hero,fold,rng,arm=arm,root=False,check=check)
        estimate=control_variate_advantage(q,beta=np.ones(3),sampled_action=action,
            sample_probability=float(sample[action]),sampled_return=value,policy=p,legal_actions_mask=mask)
        return estimate.policy_value,dict(advantage=estimate.advantages,q=estimate.q_values,exact_subtree=False)

    def target(self,state,hero,fold,rng,arm,check=lambda:None,posterior=None):
        if arm!='hand4':return self.estimate(state.clone(),hero,fold,rng,arm=arm,check=check)[1]['advantage']
        if posterior is None:
            _,roots,weights,_=conditional_ranges(self,visible_position(state),check)
            posterior=(roots,weights[0])
        roots,weights=posterior
        # The supplied state is already a posterior draw in this experiment.
        # Three extra independent compatible hands give four unbiased draws.
        states=[state]+[roots[int(i)] for i in rng.choice(len(roots),3,p=weights)]
        return np.mean([self.estimate(s.clone(),hero,fold,rng,check=check)[1]['advantage'] for s in states],axis=0)


def load_runtime(state,policy,smoke=False):
    checked=load_moment(state,policy,smoke=smoke)
    checked.__class__=PrecisionRuntime
    return checked


def attached_runtime(solver):
    """Inference view of a learner frozen during one collection dispatch."""
    runtime=object.__new__(PrecisionRuntime)
    runtime.solver=solver;runtime.encoder=solver.feature_encoder;runtime.game=solver.game
    runtime.config={};runtime.bb_scale=solver.max_utility/SMALL_BET_CHIPS
    return runtime
