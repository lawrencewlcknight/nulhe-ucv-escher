"""Use the actual production dfs with indexed Leduc states and diagnostic adapters."""
from types import SimpleNamespace

import numpy as np

from unbiased_escher.estimator import residual_adaptive_sampling_policy
from unbiased_escher.solver import UnbiasedControlVariateEscher
from vr_deep_cfr.solver import DeepCumuAdv


class Calibration:
    """Lagged moment table: isolates reach weighting from calibration approximation."""
    def __init__(self, tree, seed):
        self.tree=tree
        rng=np.random.default_rng(seed)
        self.variance=np.exp(rng.uniform(-5,0,(2,tree.count,3)))
        self.mean=np.zeros_like(self.variance)
        self.count=np.zeros_like(self.variance)
        self.total=np.zeros_like(self.variance);self.squares=np.zeros_like(self.variance)

    def predict_all(self, features, iteration, disagreement, hero):
        i=int(features[0])
        return self.mean[hero,i],self.variance[hero,i],np.array([[hero,i,a] for a in range(3)])

    def add(self, features, value):
        h,i,a=map(int,features)
        self.count[h,i,a]+=1;self.total[h,i,a]+=value;self.squares[h,i,a]+=value*value

    def update(self):
        valid=self.count>=2
        mean=np.divide(self.total,self.count,out=np.zeros_like(self.total),where=self.count>0)
        var=np.divide(self.squares,self.count,out=np.zeros_like(self.squares),where=self.count>0)-mean**2
        self.mean[valid]=.5*self.mean[valid]+.5*mean[valid]
        self.variance[valid]=np.maximum(1e-5,.5*self.variance[valid]+.5*np.maximum(var[valid],0))
        self.count.fill(0);self.total.fill(0);self.squares.fill(0)

    def proposals(self, hero):
        return np.asarray([residual_adaptive_sampling_policy(v,m,uniform_floor_mass=.2,minimum_variance=1e-5)
            for v,m in zip(self.variance[hero],self.tree.masks)])


class State:
    def __init__(self, collector, node=0, own=1., fixed=1.):
        self.collector=collector;self.node=node;self.own=own;self.fixed=fixed

    def current_player(self):return int(self.collector.tree.actor[self.node])
    def is_terminal(self):return self.current_player()==-4
    def legal_actions(self):return np.flatnonzero(self.collector.tree.edge[self.node]).tolist()
    def legal_actions_mask(self):return self.collector.tree.edge[self.node,:3].astype(float)
    def num_distinct_actions(self):return 3
    def returns(self):
        v=self.collector.tree.terminal[self.node]*self.collector.tree.scale
        return [v,-v]
    def chance_outcomes(self):
        t=self.collector.tree
        return [(a,float(t.chance[self.node,a])) for a in self.legal_actions()]
    def child(self, action):
        c=self.collector;t=c.tree;own,fixed=self.own,self.fixed
        if self.current_player()==c.hero:
            i=t.info[self.node];own*=c.proposal[i,action];fixed*=t.uniform[i,action]
        return State(c,int(t.children[self.node,action]),own,fixed)
    def apply_action(self,action):
        child=self.child(action)
        self.node,self.own,self.fixed=child.node,child.own,child.fixed


class Collector:
    def __init__(self,tree,calibration):
        self.tree=tree;self.calibration=calibration
        s=object.__new__(UnbiasedControlVariateEscher)
        self.solver=s
        s.nodes_touched=0;s.action_size=3;s.max_utility=tree.scale
        s.fixed_control_variate_beta=1.;s.sampling_uniform_floor_mass=.2
        s.calibration_minimum_variance=1e-5;s._minimum_sample_probability=1.
        s.calibration_trainer=calibration
        s.skip_chance_state=lambda state:DeepCumuAdv.skip_chance_state(s,state)
        s.get_infostate_tensor=self.info
        s.get_history_tensor=lambda state:np.array([state.node],np.float32)
        s._record_estimate_diagnostics=lambda **kwargs:None
        s.q_value_trainer=SimpleNamespace(get_baseline_and_disagreement=self.controls,add_data=lambda *a:None)
        s.ave_policy_trainer=SimpleNamespace(add_data=lambda *a:None)
        s.regret_trainers=[SimpleNamespace(get_policy=lambda state,t:self.policy[tree.info[state.node]],
                                          add_data=self.add) for _ in (0,1)]

    def info(self,state,player=None):
        self.last_state=state
        return np.array([self.tree.info[state.node]],np.float32)

    def controls(self,state,hero):
        # Imperfect but predictable two-fold controls; exact value is not leaked
        # into the action sampler or the neural learner's state representation.
        q=self.q[state.node]*(1 if hero==0 else -1)
        error=.03*np.sin((state.node+1)*np.arange(1,4)+self.fold)
        return (.75*q+error)*state.legal_actions_mask(),np.zeros(3)

    def add(self,features,advantage,mask,iteration):
        s=self.last_state
        if s.own<=0 or not np.isfinite(s.own):raise FloatingPointError('Invalid own proposal reach')
        self.rows.append((int(features[0]),np.asarray(advantage),s.fixed/s.own,1./s.own,self.trajectory))

    def collect(self,policy,hero,iteration,arm,trajectories,seed,check=lambda:None):
        self.policy=policy;self.hero=hero;self.rows=[]
        self.q=self.tree.oracle(policy)[1]
        fixed=arm in ('fixed_visit','fixed_sum')
        self.proposal=self.tree.uniform if fixed else self.calibration.proposals(hero)
        self.solver.num_iteration=iteration
        original=self.solver._traverser_sampling_policy
        if fixed:self.solver._traverser_sampling_policy=lambda **kw:np.asarray(kw['legal_mask'])/np.sum(kw['legal_mask'])
        # Production dfs uses NumPy's global stream. Restore it even on failure;
        # fitting and evaluation have separate random streams.
        saved=np.random.get_state();np.random.seed(seed)
        before=self.solver.nodes_touched
        try:
            for n in range(trajectories):
                check();self.fold=n%2;self.trajectory=n
                state=self.solver.skip_chance_state(State(self))
                self.solver.dfs(state,hero)
        finally:
            self.solver._traverser_sampling_policy=original
            np.random.set_state(saved)
        ids=np.array([r[0] for r in self.rows],int)
        advantages=np.array([r[1] for r in self.rows],float).reshape(-1,3)
        return dict(ids=ids,advantages=advantages,
            ratio=np.array([r[2] for r in self.rows]),inverse_own=np.array([r[3] for r in self.rows]),
            trajectory=np.array([r[4] for r in self.rows],int),
            nodes=self.solver.nodes_touched-before,trajectories=trajectories)


def fitting_data(tree, rows, hero, arm):
    ids=rows['ids'];advantages=rows['advantages']
    if arm in ('fixed_visit','adaptive_visit','weighted_visit'):
        weights=rows['ratio'] if arm=='weighted_visit' else np.ones(len(ids))
        return ids,advantages,weights
    if arm not in ('fixed_sum','cf_sum'):raise ValueError('Unknown arm')
    weights=rows['inverse_own'] if arm=='cf_sum' else np.ones(len(ids))
    sums=np.zeros((tree.count,3))
    np.add.at(sums,ids,advantages*weights[:,None])
    all_ids=np.flatnonzero(tree.players==hero)
    # Dividing by TRAJECTORIES, not observed rows, includes zero contributions
    # from every trajectory that missed this information set.
    return all_ids,sums[all_ids]/rows['trajectories'],np.ones(len(all_ids))
