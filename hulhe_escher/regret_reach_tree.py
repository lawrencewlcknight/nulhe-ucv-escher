"""Independent complete-tree counterfactual reference and production update adapter."""
from types import SimpleNamespace

import numpy as np
import pyspiel
import torch
from open_spiel.python import policy as spiel_policy
from open_spiel.python.algorithms import exploitability

from vr_deep_cfr.solver import RegretTrainer
from vr_deep_cfr.variants import VRDCFRPlusRegretTrainer
from .regret_reach_protocol import ALPHA


def production_targets(previous, increments, iteration):
    """Execute the real nonpredictive target rule, without an optimiser or network."""
    old=torch.as_tensor(previous,dtype=torch.float64)
    delta=torch.as_tensor(increments,dtype=torch.float64)
    adapter=SimpleNamespace(alpha=ALPHA,target_model=old,model=torch.zeros_like(old),
        predict=lambda model,x,mask:model,loss_fn=lambda outputs,target:target)
    with torch.no_grad():
        target=VRDCFRPlusRegretTrainer.compute_loss(adapter,(None,delta,None,None),iteration)
    return target.numpy()


def matching(regrets, masks):
    adapter=SimpleNamespace(use_regret_matching_argmax=True,uniform_regret_ties=True)
    return np.asarray([RegretTrainer.regret_matching(adapter,r,np.flatnonzero(m)) for r,m in zip(regrets,masks)])


class Tree:
    def __init__(self, name='leduc_poker'):
        self.game=pyspiel.load_game(name)
        self.scale=max(self.game.max_utility(),abs(self.game.min_utility()))
        records=[];infos={};representatives=[];depths=[]
        def visit(state,depth):
            index=len(records);records.append(None)
            while len(depths)<=depth:depths.append([])
            depths[depth].append(index)
            actor=state.current_player();info=-1
            if actor>=0:
                key=(actor,state.information_state_string())
                if key not in infos:
                    infos[key]=len(infos);representatives.append(state.clone())
                info=infos[key]
            actions=state.legal_actions() if not state.is_terminal() else []
            chance=dict(state.chance_outcomes()) if state.is_chance_node() else {}
            children={a:visit(state.child(a),depth+1) for a in actions}
            records[index]=(actor,info,actions,chance,children,state.returns()[0]/self.scale if state.is_terminal() else 0.)
            return index
        visit(self.game.new_initial_state(),0)
        self.keys=list(infos);self.representatives=representatives
        self.count=len(infos);self.depths=[np.asarray(d,int) for d in depths]
        n=len(records);width=max(max(r[2],default=0) for r in records)+1
        self.actor=np.array([r[0] for r in records]);self.info=np.array([r[1] for r in records])
        self.children=np.zeros((n,width),int);self.edge=np.zeros((n,width),bool)
        self.chance=np.zeros((n,width));self.terminal=np.array([r[5] for r in records])
        for i,(_,_,actions,chance,children,_) in enumerate(records):
            for a in actions:
                self.children[i,a]=children[a];self.edge[i,a]=True
                self.chance[i,a]=chance.get(a,0.)
        # The production Hold'em adapters have three action outputs. Padding
        # also permits a fast two-action Kuhn check of the same traversal.
        self.masks=np.zeros((self.count,3),bool)
        for i,state in enumerate(representatives):
            self.masks[i,state.legal_actions()]=True
        self.players=np.array([s.current_player() for s in representatives])
        self.features=np.asarray([s.information_state_tensor() for s in representatives],np.float32)
        self.uniform=self.masks/self.masks.sum(1,keepdims=True)
        self.nodes={p:np.flatnonzero(self.actor==p) for p in (0,1)}

    def oracle(self, policy):
        value=self.terminal.copy()
        for level in reversed(self.depths):
            chance=level[self.actor[level]==-1]
            value[chance]=(self.chance[chance]*value[self.children[chance]]).sum(1)
            active=level[self.actor[level]>=0]
            value[active]=(policy[self.info[active]]*value[self.children[active,:3]]).sum(1)
        q=value[self.children[:,:3]].copy()
        q[~self.edge[:,:3]]=0.
        return value,q

    def reaches(self, policy, proposal, hero):
        n=len(self.actor);cf=np.ones(n);own=np.ones(n);fixed=np.ones(n);strategy=np.ones(n)
        for level in self.depths:
            for node in level:
                actor=self.actor[node]
                for action in np.flatnonzero(self.edge[node]):
                    child=self.children[node,action]
                    c,o,b,s=cf[node],own[node],fixed[node],strategy[node]
                    if actor==-1:c*=self.chance[node,action]
                    elif actor==hero:
                        i=self.info[node];o*=proposal[i,action];b*=self.uniform[i,action];s*=policy[i,action]
                    else:c*=policy[self.info[node],action]
                    cf[child],own[child],fixed[child],strategy[child]=c,o,b,s
        return cf,own,fixed,strategy

    def expectations(self, policy, proposal, hero):
        value,q=self.oracle(policy);cf,own,fixed,strategy=self.reaches(policy,proposal,hero)
        ids=self.nodes[hero];info=self.info[ids];sign=1 if hero==0 else -1
        advantage=(q[ids]-value[ids,None])*self.masks[info]*sign
        def mass(weights):return np.bincount(info,weights=weights,minlength=self.count)
        def numerator(weights):return np.stack([mass(weights*advantage[:,a]) for a in range(3)],axis=1)
        active_mass=mass(cf[ids]*own[ids]);reference_mass=mass(cf[ids]*fixed[ids])
        return dict(cf=numerator(cf[ids]),counterfactual_mass=mass(cf[ids]),
            mass=active_mass,numerator=numerator(cf[ids]*own[ids]),
            fixed_mass=reference_mass,fixed_numerator=numerator(cf[ids]*fixed[ids]),
            corrected_numerator=numerator(cf[ids]*own[ids]/own[ids]),
            weighted_mass=mass(cf[ids]*own[ids]*fixed[ids]/own[ids]),
            weighted_numerator=numerator(cf[ids]*own[ids]*fixed[ids]/own[ids]),
            own_at_nodes=own[ids],fixed_at_nodes=fixed[ids],info_at_nodes=info,
            q=q,values=value,own_strategy=strategy,cf_reach=cf)

    def exploitability(self, probabilities):
        tab=spiel_policy.TabularPolicy(self.game)
        for i,(player,key) in enumerate(self.keys):
            tab.action_probability_array[tab.state_lookup[key]]=probabilities[i,:self.game.num_distinct_actions()]
        return float(exploitability.exploitability(self.game,tab))

    def average_add(self, numerator,denominator,policy,iteration):
        # Enumerate each information set once; perfect recall makes own reach
        # identical at all histories in the information set, including zero reach.
        for player in (0,1):
            _,_,_,own=self.reaches(policy,self.uniform,player)
            for i in np.flatnonzero(self.players==player):
                node=self.nodes[player][np.flatnonzero(self.info[self.nodes[player]]==i)[0]]
                weight=iteration**2*own[node]
                numerator[i]+=weight*policy[i];denominator[i]+=weight


def divide(numerator,mass):
    return np.divide(numerator,mass[:,None],out=np.zeros_like(numerator),where=mass[:,None]>0)


def expected_fit(tree, data, old, iteration, arm, hero):
    ids=tree.players==hero
    if arm in ('fixed_visit','adaptive_visit'):
        increments=divide(data['numerator'],data['mass']);seen=data['mass']>0
    elif arm=='weighted_visit':
        increments=divide(data['weighted_numerator'],data['weighted_mass']);seen=data['weighted_mass']>0
    elif arm=='fixed_sum':
        increments=data['fixed_numerator'];seen=ids
    elif arm in ('cf_sum','reference'):
        increments=data['corrected_numerator'] if arm=='cf_sum' else data['cf'];seen=ids
    else:raise ValueError('Unknown arm')
    result=old.copy();target=production_targets(old,increments,iteration)
    result[ids&seen]=target[ids&seen]
    return result
