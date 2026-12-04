"""Independent dense, enumeration and LP oracles for public river solving."""
from copy import deepcopy
from itertools import product
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.optimize import linprog
import torch

from test_p104_supervision import frozen
from hulhe_escher.checkpointing import LoadedHULHEPolicy
from hulhe_escher.game import load_hulhe_game
from hulhe_escher.river_resolving_core import (RiverCards,Node,river_tree,terminal_value,
    counterfactual_values,solve,certify,mix_realisation)
from hulhe_escher.river_resolving import BlueprintTables,prepare_public,RiverResolvedPolicy,river_public
from hulhe_escher.strategic_audit.library import build_state,replace_cards

PUBLIC=dict(board=[0,5,10,15,24],actions=[[1,1],[1,1],[1,1],[]])


def dense(cards):
    h=cards.hands
    compatible=~((h[:,None,:,None]==h[None,:,None,:]).any((2,3)))
    sign=np.sign(cards.ranks[:,None].astype(np.int64)-cards.ranks[None,:].astype(np.int64))*compatible
    return compatible,sign


def test_card_removal_fast_products_match_dense_including_ties():
    cards=RiverCards(PUBLIC['board']);c,s=dense(cards)
    assert len(cards.hands)==1081 and np.all(c.sum(1)==990)
    weight=np.random.default_rng(3).normal(size=1081)
    np.testing.assert_allclose(cards.compatible_mass(weight),c@weight,atol=1e-12)
    np.testing.assert_allclose(cards.showdown(weight),s@weight,atol=1e-12)


def test_all_terminal_types_match_open_spiel_payoffs():
    cards=RiverCards(PUBLIC['board']);root,nodes=river_tree(PUBLIC);c,s=dense(cards)
    rng=np.random.default_rng(7)
    for _ in range(12):
        i=int(rng.integers(1081));j=int(rng.choice(np.flatnonzero(c[i])))
        # At river entry player 1 acts first; our chosen i is player 0's hand.
        state,_=build_state(dict(PUBLIC,hero=1,hole=cards.hands[j].tolist()),cards.hands[i].tolist())
        for path,node in nodes.items():
            if not node.terminal:continue
            leaf=state.clone()
            for action in path:leaf.apply_action(action)
            w=np.eye(1,1081,j).ravel()
            actual=terminal_value(cards,node,w,0)[i]
            assert actual==pytest.approx(leaf.returns()[0]/100)
            w=np.eye(1,1081,i).ravel()
            assert terminal_value(cards,node,w,1)[j]==pytest.approx(leaf.returns()[1]/100)


class ToyCards:
    hands=np.array([[0,1],[2,3]])
    def compatible_mass(self,w):return np.full(2,np.sum(w))
    def showdown(self,w):return np.array([[0.,-1.],[1.,0.]])@w


def test_maxmargin_cfr_agrees_with_independent_linear_program():
    cards=ToyCards();root=Node((),0,(0,1,2),{
        0:Node((0,),-4,fold_value=-1.),1:Node((1,),-4,stake=1.),2:Node((2,),-4,stake=2.)})
    nodes={():root,**{c.path:c for c in root.children.values()}}
    blueprint={():np.array([[.5,.25,.25],[.5,.25,.25]])};reach=np.array([.3,.7])
    bound=counterfactual_values(cards,root,blueprint,1,reach,best_response=True)
    payoff=np.stack([np.full((2,2),-1.),np.array([[0.,-1.],[1.,0.]]),2*np.array([[0.,-1.],[1.,0.]])],axis=-1)
    inequalities=np.c_[(-payoff*reach[:,None,None]).transpose(1,0,2).reshape(2,6),np.ones(2)]
    equal=np.zeros((2,7));equal[0,:3]=1;equal[1,3:6]=1
    lp=linprog([0.]*6+[-1.],A_ub=inequalities,b_ub=bound,A_eq=equal,b_eq=[1.,1.],
               bounds=[(0,1)]*6+[(None,None)],method='highs')
    assert lp.success
    candidate=solve(cards,root,nodes,blueprint,0,reach,(2000,))[2000]
    v=counterfactual_values(cards,root,candidate,1,reach,best_response=True)
    assert np.min(bound-v)==pytest.approx(-lp.fun,abs=.025)
    accepted,report=certify(cards,root,blueprint,candidate,0,reach)
    assert report['accepted'] and report['final_max_excess_bb']<=1e-7


def test_best_response_integrates_hidden_hands_before_choosing():
    cards=ToyCards();root=Node((),1,(0,1),{0:Node((0,),-4,fold_value=.1),1:Node((1,),-4,stake=1.)})
    strategy={():np.full((2,3),1/3)};reach=np.array([.2,.8])
    actual=counterfactual_values(cards,root,strategy,1,reach,best_response=True)
    expected=np.maximum(-.1*np.sum(reach),cards.showdown(reach))
    np.testing.assert_allclose(actual,expected)
    clairvoyant=np.maximum(-.1,np.array([[0.,-1.],[1.,0.]]))@reach
    assert not np.allclose(actual,clairvoyant)


@pytest.mark.parametrize('hero',[0,1])
def test_full_hidden_information_gadget_matches_normal_form_lp(hero):
    """Both players act; independently enumerate plans, hands and root choices."""
    cards=ToyCards();sign=1 if hero==0 else -1
    last=Node((2,2),hero,(0,1),{0:Node((2,2,0),-4,fold_value=-2*sign),1:Node((2,2,1),-4,stake=3)})
    opponent=Node((2,),1-hero,(0,1,2),{0:Node((2,0),-4,fold_value=sign),1:Node((2,1),-4,stake=2),2:last})
    root=Node((),hero,(1,2),{1:Node((1,),-4,stake=1),2:opponent})
    nodes={():root,(2,):opponent,(2,2):last}
    blueprint={():np.array([[0,.3,.7],[0,.8,.2]]),(2,):np.full((2,3),1/3),
        (2,2):np.array([[.7,.3,0],[.2,.8,0]])}
    reach=np.array([.3,.7]);payoff=np.array([[0.,-1.],[1.,0.]])
    def independent_values(strategy):
        result=[]
        for j in (0,1):
            for opponent_action in (0,1,2):
                value=0.
                for i in (0,1):
                    after=(-1 if opponent_action==0 else -2*payoff[i,j] if opponent_action==1 else
                        2*strategy[(2,2)][i,0]-3*payoff[i,j]*strategy[(2,2)][i,1])
                    value+=reach[i]*(-payoff[i,j]*strategy[()][i,1]+after*strategy[()][i,2])
                result.append(value)
        return np.array(result)
    bound=independent_values(blueprint).reshape(2,3).max(1)
    columns=[]
    for choices in product((0,1),repeat=4):
        strategy={():np.zeros((2,3)),(2,2):np.zeros((2,3))}
        for i in (0,1):
            strategy[()][i,1+choices[i]]=1;strategy[(2,2)][i,choices[i+2]]=1
        columns.append(independent_values(strategy))
    matrix=np.array(columns).T
    lp=linprog([0.]*16+[-1.],A_ub=np.c_[matrix,np.ones(6)],b_ub=np.repeat(bound,3),
        A_eq=[([1.]*16)+[0.]],b_eq=[1.],bounds=[(0,1)]*16+[(None,None)],method='highs')
    assert lp.success
    candidate=solve(cards,root,nodes,blueprint,hero,reach,(3000,))[3000]
    achieved=np.min(bound-independent_values(candidate).reshape(2,3).max(1))
    assert achieved==pytest.approx(-lp.fun,abs=.02)
    np.testing.assert_allclose(counterfactual_values(cards,root,candidate,1-hero,reach,best_response=True),
        independent_values(candidate).reshape(2,3).max(1),atol=1e-10)


def test_realisation_mixture_is_not_pointwise_policy_averaging():
    child=Node((1,),0,(0,1),{0:Node((1,0),-4,fold_value=0),1:Node((1,1),-4,fold_value=0)})
    root=Node((),0,(0,1),{0:Node((0,),-4,fold_value=0),1:child})
    b={():np.array([[.9,.1,0]]),(1,):np.array([[.1,.9,0]])}
    c={():np.array([[.1,.9,0]]),(1,):np.array([[.9,.1,0]])}
    mixed=mix_realisation(root,b,c,0,.5)
    assert mixed[(1,)][0,1]==pytest.approx(.18)
    assert mixed[()][0,1]*mixed[(1,)][0,1]==pytest.approx(.5*(.1*.9+.9*.1))


def test_failed_certificate_falls_back_to_entire_blueprint():
    cards=ToyCards();root=Node((),0,(0,1),{0:Node((0,),-4,fold_value=-1),1:Node((1,),-4,stake=1)})
    b={():np.array([[0.,1.,0],[0.,1.,0]])};bad={():np.array([[1.,0.,0],[1.,0.,0]])}
    accepted,r=certify(cards,root,b,bad,0,np.array([.5,.5]))
    assert not r['accepted'] and r['mix']==0 and r['final_max_excess_bb']==0
    np.testing.assert_array_equal(accepted[()],b[()])


def test_public_ranges_do_not_use_opponent_reach_and_tables_match_model(frozen):
    _,_,_,path=frozen;policy=LoadedHULHEPolicy(load_hulhe_game(),path);tables=BlueprintTables(policy)
    cards,root,nodes,blueprint,reach=prepare_public(PUBLIC,tables,0)
    assert len(cards.hands)==1081 and reach.sum()==pytest.approx(1)
    for path in ((),(1,),(2,)):
        node=nodes[path];hand=cards.hands[17].tolist()
        state,_=build_state(dict(board=PUBLIC['board'],actions=PUBLIC['actions'][:3]+[list(path)],hero=node.actor,hole=hand))
        expected=policy.action_probabilities(state)
        np.testing.assert_allclose(blueprint[path][17],[expected.get(a,0) for a in range(3)],atol=1e-7)
    # Independently multiply only player 0's own pre-river action likelihoods.
    hand=cards.hands[17].tolist();weights=[]
    for i in (17,31):
        product=1.
        for street in range(3):
            offset=0 if street==0 else 1
            for k in range(2):
                if offset^(k%2)!=0:continue
                state,_=build_state(dict(board=PUBLIC['board'][:(0,3,4)[street]],
                    actions=PUBLIC['actions'][:street]+[PUBLIC['actions'][street][:k]],hero=0,hole=cards.hands[i].tolist()))
                product*=policy.action_probabilities(state)[1]
        weights.append(product)
    assert reach[17]/reach[31]==pytest.approx(weights[0]/weights[1],rel=1e-5)


def test_playable_wrapper_is_private_information_safe_and_reuses_whole_tree(frozen):
    _,_,_,path=frozen;blueprint=LoadedHULHEPolicy(load_hulhe_game(),path)
    wrapper=RiverResolvedPolicy(blueprint,iterations=8,max_seconds=60.)
    state,_=build_state(dict(PUBLIC,hero=1,hole=[30,31]))
    a=wrapper.action_probabilities(state)
    other=replace_cards(state,opponent=[40,41])
    assert wrapper.action_probabilities(other)==a
    assert len(wrapper.records)==1 and wrapper.records[0]['hands_per_player']==1081
    after=state.child(1).child(2)
    assert after.current_player()==1
    wrapper.action_probabilities(after)
    assert len(wrapper.records)==1
    pre=load_hulhe_game().new_initial_state()
    for card in (30,31,40,41):pre.apply_action(card)
    assert wrapper.action_probabilities(pre)==blueprint.action_probabilities(pre)
