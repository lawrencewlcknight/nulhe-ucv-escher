import numpy as np
import pytest

from hulhe_escher.evaluate import AlwaysCallPolicy
from hulhe_escher.river_learning_evaluate import (group_scores,river_values,plan_confirmation,summarise)
from hulhe_escher.river_learning_protocol import specification
from hulhe_escher.river_resolving_core import RiverCards,river_tree
from hulhe_escher.river_resolving_evaluate import river_pair_values
from hulhe_escher.strategic_audit.library import build_state


def test_seed_average_and_seats_are_one_independent_observation():
    entries=[dict(arm=arm,seed=seed) for arm in ('control','candidate') for seed in (1,2)]
    row=group_scores([[0,1,3,5,7],[2,3,5,7,9]],entries)
    assert row['baseline_bb']==1
    assert row['control_bb']==3
    assert row['candidate_bb']==7
    assert row['delta_bb']==6
    assert row['candidate_control_bb']==4
    with pytest.raises(ValueError,match='Both matched'): group_scores([[0,1]],entries[:1])


def test_exact_river_arms_match_native_always_call_payoff():
    public=dict(board=[0,5,10,15,24],actions=[[1,1],[1,1],[1,1],[]])
    cards=RiverCards(public['board'])
    state,_=build_state(dict(public,hero=1,hole=[1,2]),[3,4])
    _,nodes=river_tree(public)
    profile={path:np.tile([0.,1.,0.],(len(cards.hands),1)) for path,n in nodes.items() if not n.terminal}
    terminal=state.clone()
    while not terminal.is_terminal(): terminal.apply_action(1)
    got=river_values(state,1,AlwaysCallPolicy(),AlwaysCallPolicy(),[profile]*4,cards.lookup[(1,2)])
    np.testing.assert_allclose(got,terminal.returns()[1]/100)


@pytest.mark.parametrize('hero', [0, 1])
def test_stochastic_arm_columns_match_independent_pair_evaluator(hero):
    public=dict(board=[0,5,10,15,24],actions=[[2,1],[2,1],[1,1],[]])
    cards=RiverCards(public['board'])
    holes=((1,2),(3,4))
    state,_=build_state(dict(public,hero=1,hole=list(holes[1])),holes[0])
    _,nodes=river_tree(public)
    class StochasticPolicy:
        def __init__(self,reverse): self.reverse=reverse
        def action_probabilities(self,state):
            legal=state.legal_actions()
            # Legal-action weights differ between opponents and public nodes.
            # Their value depends only on public history, never hidden cards.
            weights=np.array([1.+(3-a if self.reverse else a)+.03*len(state.history())*a
                              for a in legal])
            return dict(zip(legal,weights/weights.sum()))
    blueprint,opponent=StochasticPolicy(False),StochasticPolicy(True)
    rng=np.random.default_rng(991+hero)
    profiles=[]
    for arm in range(4):
        profile={}
        for path,node in nodes.items():
            if node.terminal: continue
            table=np.zeros((len(cards.hands),3))
            weight=rng.uniform(.05,1.+arm,(len(cards.hands),len(node.legal)))
            table[:,node.legal]=weight/weight.sum(1,keepdims=True)
            profile[path]=table
        profiles.append(profile)
    hand=cards.lookup[holes[hero]]
    actual=river_values(state,hero,blueprint,opponent,profiles,hand)
    for column,profile in enumerate(profiles,1):
        reference=river_pair_values(state,hero,blueprint,opponent,strategy=profile,hand=hand)
        np.testing.assert_allclose(actual[[0,column]],reference,rtol=1e-12,atol=1e-12)
    assert len(set(np.round(actual[1:],12)))==4


def observations(xs):
    return [dict(scores={label:dict(delta_bb=x,baseline_bb=0.,candidate_bb=x,control_bb=x/2,
        control_delta_bb=x/2,candidate_control_bb=x/2) for label in ('fo2','p320')},inference=[]) for x in xs]


def test_plan_uses_variance_and_throughput_never_mean():
    design=specification()['evaluation']
    a=plan_confirmation(observations([-1.,1.]*20),design,1.,15000.)
    b=plan_confirmation(observations([99.,101.]*20),design,1.,15000.)
    assert a==b
    assert a['selected']==12000 and a['feasible'] and a['power_limited']
    assert a['pilot_excluded'] and a['fixed_before_confirmation']
    small=plan_confirmation(observations([-1.,1.]*20),design,1.,100.)
    assert not small['feasible']


def test_only_primary_complete_nondegenerate_result_is_confirmatory():
    report=summarise(observations([1.,2.,3.]),True)
    assert report['fo2']['delta_bb']['confirmatory']
    assert not report['p320']['delta_bb']['confirmatory']
    assert not report['fo2']['candidate_control_bb']['confirmatory']
    assert not summarise(observations([1.,2.,3.]),False)['fo2']['delta_bb']['confirmatory']
    assert not summarise(observations([1.,1.,1.]),True)['fo2']['delta_bb']['confirmatory']
