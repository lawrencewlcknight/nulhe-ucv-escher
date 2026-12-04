"""Full-hand river CFR and independently checked counterfactual constraints.

No card abstraction, hidden-hand sampling, or optimisation at a known opponent
hand. All strategies are indexed by public history and the acting player's hand.
"""
from dataclasses import dataclass,field
from itertools import combinations
import numpy as np

from .card_features import rank_cards
from .strategic_audit.library import build_state


class UnsupportedRange(ValueError):
    """A zero/tiny counterfactual range cannot be certified numerically."""


class RiverCards:
    """Exact O(number of hands) payoff products with card removal and ties.

    Dense compatibility/showdown matrices are useful independent test oracles,
    but need not be repeatedly multiplied in the iterative solver.
    """
    def __init__(self,board):
        if len(board)!=5 or len(set(board))!=5:raise ValueError('Five distinct public cards required')
        self.board=tuple(board)
        available=[c for c in range(52) if c not in board]
        self.hands=np.array(list(combinations(available,2)),dtype=int)
        self.ranks=rank_cards(np.column_stack((self.hands,np.tile(board,(len(self.hands),1)))))[0]
        self.order=np.argsort(self.ranks,kind='stable');ordered=self.ranks[self.order]
        self.lo=np.searchsorted(ordered,self.ranks,'left');self.hi=np.searchsorted(ordered,self.ranks,'right')
        ids=[];lo=[];hi=[]
        for card in available:
            idx=np.flatnonzero((self.hands==card).any(1))
            idx=idx[np.argsort(self.ranks[idx],kind='stable')];r=self.ranks[idx]
            ids.append(idx);lo.append(np.searchsorted(r,r,'left'));hi.append(np.searchsorted(r,r,'right'))
        self.block_ids=np.array(ids);self.block_lo=np.array(lo);self.block_hi=np.array(hi)
        self.block_rows=np.arange(len(available))[:,None]
        self.lookup={tuple(hand):i for i,hand in enumerate(self.hands)}

    def compatible_mass(self,weight):
        weight=np.asarray(weight,dtype=float)
        cards=np.bincount(self.hands.ravel(),weights=np.repeat(weight,2),minlength=52)
        # Same hand is excluded twice by the two card sums: add it back once.
        return weight.sum()-cards[self.hands].sum(1)+weight

    def showdown(self,weight):
        """sum_j compatible(i,j) * sign(rank_i-rank_j) * weight_j."""
        weight=np.asarray(weight,dtype=float)
        c=np.r_[0.,np.cumsum(weight[self.order])]
        value=c[self.lo]+c[self.hi]-c[-1]
        blocked=np.c_[np.zeros(len(self.block_ids)),np.cumsum(weight[self.block_ids],axis=1)]
        contribution=(blocked[self.block_rows,self.block_lo]+blocked[self.block_rows,self.block_hi]-blocked[:,-1,None])
        # The twice-subtracted identical hand has zero showdown payoff.
        return value-np.bincount(self.block_ids.ravel(),weights=contribution.ravel(),minlength=len(weight))


@dataclass
class Node:
    path:tuple
    actor:int
    legal:tuple=()
    children:dict=field(default_factory=dict)
    fold_value:float|None=None
    stake:float|None=None

    @property
    def terminal(self):return not self.children


def river_tree(public):
    board=list(public['board']);actions=[list(a) for a in public['actions']]
    if len(board)!=5 or len(actions)!=4 or actions[-1]:raise ValueError('Resolve at the start of the public river')
    available=[c for c in range(52) if c not in board]
    state,spent=build_state(dict(board=board,actions=actions,hero=1,hole=available[:2]))
    nodes={}
    def walk(state,spent,path):
        if state.is_chance_node():raise ValueError('No future chance is allowed in a river tree')
        node=Node(path,state.current_player());nodes[path]=node
        if state.is_terminal():
            if path[-1]==0:node.fold_value=float(state.returns()[0]/100.)
            else:
                if spent[0]!=spent[1]:raise ValueError('Unmatched showdown contributions')
                node.stake=spent[0]/100.
            return node
        node.legal=tuple(state.legal_actions())
        for action in node.legal:
            nxt=spent.copy()
            if action==1:nxt[node.actor]=max(spent)
            if action==2:nxt[node.actor]=max(spent)+200
            node.children[action]=walk(state.child(action),nxt,path+(action,))
        return node
    return walk(state,spent,()),nodes


def terminal_value(cards,node,other_reach,player):
    if node.fold_value is not None:
        return (1 if player==0 else -1)*node.fold_value*cards.compatible_mass(other_reach)
    return node.stake*cards.showdown(other_reach)


def counterfactual_values(cards,root,strategies,player,other_reach,*,best_response=False,check=lambda:None):
    """Integrate hidden hands BEFORE taking each infoset's best response."""
    def visit(node,reach):
        check()
        if node.terminal:return terminal_value(cards,node,reach,player)
        if node.actor==player:
            values=np.stack([visit(node.children[a],reach) for a in node.legal],axis=1)
            return values.max(1) if best_response else (values*strategies[node.path][:,node.legal]).sum(1)
        return sum(visit(node.children[a],reach*strategies[node.path][:,a]) for a in node.legal)
    return visit(root,np.asarray(other_reach,dtype=float))


def regret_policy(regrets,legal):
    positive=np.maximum(regrets[:,legal],0);mass=positive.sum(1,keepdims=True)
    out=np.zeros_like(regrets)
    out[:,legal]=np.divide(positive,mass,out=np.full_like(positive,1/len(legal)),where=mass>0)
    return out


def mix_realisation(root,blueprint,candidate,hero,fraction):
    """Convex mixture of complete own sequence plans, not pointwise averaging."""
    if not 0<=fraction<=1:raise ValueError('Mixture outside [0,1]')
    result=dict(blueprint);n=len(next(iter(blueprint.values())))
    def visit(node,old,new):
        if node.terminal:return
        if node.actor!=hero:
            for child in node.children.values():visit(child,old,new)
            return
        mass=(1-fraction)*old+fraction*new
        numerator=(1-fraction)*old[:,None]*blueprint[node.path]+fraction*new[:,None]*candidate[node.path]
        result[node.path]=np.divide(numerator,mass[:,None],out=blueprint[node.path].copy(),where=mass[:,None]>0)
        for a,child in node.children.items():visit(child,old*blueprint[node.path][:,a],new*candidate[node.path][:,a])
    visit(root,np.ones(n),np.ones(n));return result


def certify(cards,root,blueprint,candidate,hero,own_reach,*,tolerance=1e-7,minimum_mix=1/1024,check=lambda:None):
    """Check EVERY supported opponent hand; fall back as a whole public strategy.

    Tolerance is conditional bb per opponent root hand, not full-game exploitability.
    Even an accepted finite-iteration solution is a numerical bound, not exact GTO.
    """
    mass=np.maximum(cards.compatible_mass(own_reach),0)
    support=mass>0
    if not support.any() or np.min(mass[support])<1e-12:raise UnsupportedRange('Degenerate counterfactual range')
    base=counterfactual_values(cards,root,blueprint,1-hero,own_reach,best_response=True,check=check)
    def excess(strategy):
        v=counterfactual_values(cards,root,strategy,1-hero,own_reach,best_response=True,check=check)
        delta=(v[support]-base[support])/mass[support]
        if not np.isfinite(delta).all():raise FloatingPointError('Nonfinite counterfactual certificate')
        return float(delta.max()),float(delta.mean())
    raw,_=excess(candidate);fraction=1.;result=candidate
    if raw>tolerance:
        low,high=0.,1.
        for _ in range(16):
            check();middle=(low+high)/2
            if excess(mix_realisation(root,blueprint,candidate,hero,middle))[0]<=tolerance:low=middle
            else:high=middle
        fraction=low
        if fraction<minimum_mix:fraction=0.
        result=mix_realisation(root,blueprint,candidate,hero,fraction) if fraction else blueprint
    final,mean=excess(result)
    if final>tolerance+1e-12:raise ArithmeticError('Post-mix certificate failed')
    return result,dict(accepted=fraction>0,mix=fraction,supported_opponent_hands=int(support.sum()),
        candidate_max_excess_bb=raw,final_max_excess_bb=final,mean_margin_bb=-mean,tolerance_bb=tolerance,
        criterion='All conditional opponent best-response values <= blueprint bounds + tolerance.')


def solve(cards,root,nodes,blueprint,hero,own_reach,budgets,check=lambda:None):
    """CFR+ max-margin gadget: opponent selects its hand adversarially.

    Chance deals our hand conditional on that selection and our blueprint prefix
    reach. Subtract the opponent's blueprint CBR bound at each selected hand.
    The opponent's historical action reach is deliberately absent. Its internal
    solved strategy is never deployed. Return our own-reach-weighted averages.
    """
    budgets=tuple(sorted(set(budgets)))
    if not budgets or budgets[0]<1:raise ValueError('Positive iteration budgets required')
    n=len(cards.hands);own_reach=np.asarray(own_reach,dtype=float)
    mass=np.maximum(cards.compatible_mass(own_reach),0);support=mass>0
    if not support.any() or np.min(mass[support])<1e-12:raise UnsupportedRange('Degenerate counterfactual range')
    inv=np.divide(1.,mass,out=np.zeros_like(mass),where=support)
    bound=counterfactual_values(cards,root,blueprint,1-hero,own_reach,best_response=True,check=check)*inv
    decisions=[node for node in nodes.values() if not node.terminal]
    regrets={node.path:np.zeros((n,3)) for node in decisions}
    average={node.path:np.zeros((n,3)) for node in decisions if node.actor==hero}
    root_regret=np.zeros(n);snapshots={}
    for iteration in range(1,budgets[-1]+1):
        check();policies={node.path:regret_policy(regrets[node.path],node.legal) for node in decisions}
        root_positive=np.maximum(root_regret,0)*support
        selection=root_positive/root_positive.sum() if root_positive.sum()>0 else support/support.sum()
        values={}
        for player in (hero,1-hero):
            def visit(node,other,own):
                if node.terminal:return terminal_value(cards,node,other,player)
                pi=policies[node.path]
                if node.actor==player:
                    action_values=np.stack([visit(node.children[a],other,own*pi[:,a]) for a in node.legal],axis=1)
                    value=(action_values*pi[:,node.legal]).sum(1)
                    delta=action_values-value[:,None]
                    # Conditional root chance normalisation is constant for an
                    # opponent infoset. Our analogous per-hand factor cancels RM.
                    if player!=hero:delta=delta*inv[:,None]
                    regrets[node.path][:,node.legal]=np.maximum(0,regrets[node.path][:,node.legal]+delta)
                    if player==hero:average[node.path]+=iteration*own[:,None]*pi
                    return value
                return sum(visit(node.children[a],other*pi[:,a],own) for a in node.legal)
            other=selection*inv if player==hero else own_reach
            values[player]=visit(root,other,np.ones(n))
        advantage=values[1-hero]*inv-bound
        root_regret=np.maximum(0,root_regret+advantage-float(selection@advantage))*support
        if iteration in budgets:
            strategy=dict(blueprint)
            for path,total in average.items():
                normaliser=total.sum(1,keepdims=True)
                strategy[path]=np.divide(total,normaliser,out=blueprint[path].copy(),where=normaliser>0)
            snapshots[iteration]=strategy
    return snapshots
