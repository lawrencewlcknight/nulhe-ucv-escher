"""Frozen UCV current-strategy priors retain exact hand/action meaning."""
import numpy as np
import pytest
import torch

from hulhe_escher.config import make_solver
from hulhe_escher.precision56_config import configuration
from hulhe_escher.rebel_prior import FrozenUCVPrior
from hulhe_escher.rebel_public import HAND_INDEX, NUM_HANDS, PublicBeliefState
from hulhe_escher.search_game import SearchGame


@pytest.fixture(scope='module')
def solver():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    result = make_solver(configuration(smoke=True, network='wide'), seed=431)
    result.iteration()
    yield result
    if hasattr(result, 'close'):
        result.close()
    torch.set_num_threads(previous)


def decision(holes=(48, 49, 0, 1), *, second=False):
    state = SearchGame().new_initial_state()
    for card in holes:
        state.apply_action(card)
    if second:
        state.apply_action(1)
    return state


@pytest.mark.parametrize('second', [False, True])
def test_prior_matches_current_regret_strategy_for_actual_native_infoset(solver, second):
    state = decision(second=second)
    pbs = PublicBeliefState.from_state(state)
    prior = FrozenUCVPrior.from_solver(solver)
    table = prior(pbs)
    native = solver.regret_trainers[pbs.actor].get_policy(state._native, solver.num_iteration)
    own_hand = tuple(sorted(state.decision_view().hole_cards))
    np.testing.assert_allclose(table[HAND_INDEX[own_hand]], native, rtol=1e-5, atol=1e-7)
    assert table.shape == (NUM_HANDS, 3)
    np.testing.assert_allclose(table.sum(1), 1)
    assert not table[:, [action for action in range(3) if action not in pbs.legal]].any()
    assert all(parameter.requires_grad for trainer in solver.regret_trainers for parameter in trainer.model.parameters())
    assert not any(parameter.requires_grad for model in prior.models for parameter in model.parameters())


def test_prior_reads_no_actual_opponent_holding_and_cache_returns_independent_arrays(solver):
    prior = FrozenUCVPrior.from_solver(solver)
    first = PublicBeliefState.from_state(decision((48, 49, 0, 1)))
    second = PublicBeliefState.from_state(decision((48, 49, 2, 3)))
    original = prior(first)
    rows = prior.rows
    np.testing.assert_array_equal(original, prior(second))
    assert prior.rows == rows == NUM_HANDS
    mutated = prior(first)
    mutated[:] = 0
    np.testing.assert_array_equal(prior(first), original)


def test_prior_snapshot_and_serialization_remain_exact_after_source_model_changes(solver):
    prior = FrozenUCVPrior.from_solver(solver)
    pbs = PublicBeliefState.from_state(decision())
    expected = prior(pbs)
    state = prior.state_dict()
    restored = FrozenUCVPrior.from_state_dict(state)
    np.testing.assert_array_equal(restored(pbs), expected)
    parameter = next(solver.regret_trainers[0].model.parameters())
    saved = parameter.detach().clone()
    try:
        with torch.no_grad():
            parameter.add_(1)
        prior.cache.clear()
        np.testing.assert_array_equal(prior(pbs), expected)
    finally:
        with torch.no_grad():
            parameter.copy_(saved)
    broken = dict(state, models=state['models'][:1], metadata=state['metadata'][:1])
    with pytest.raises(ValueError, match='Both player'):
        FrozenUCVPrior.from_state_dict(broken)


def test_prior_masks_board_blockers_only_and_rejects_non_decisions(solver):
    prior = FrozenUCVPrior.from_solver(solver)
    state = decision()
    state.apply_action(1)
    state.apply_action(1)
    with pytest.raises(ValueError, match='only at a decision'):
        prior(PublicBeliefState.from_state(state))
    for card in (4, 9, 14):
        state.apply_action(card)
    pbs = PublicBeliefState.from_state(state)
    reach = pbs.reach.copy()
    reach[pbs.actor, ::2] = 0
    pbs = pbs.with_reach(reach)
    table = prior(pbs)
    assert not table[~pbs.valid_hands].any()
    np.testing.assert_allclose(table[pbs.valid_hands].sum(1), 1)
    zero_own = pbs.valid_hands & (pbs.reach[pbs.actor] == 0)
    assert zero_own.any() and (table[zero_own].sum(1) > 0).all()
