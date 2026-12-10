"""Whole-game public beliefs, exact blockers, and joint suit coordinates."""
from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from hulhe_escher.rebel_public import (
    FEATURE_SIZE, HANDS, HAND_ARRAY, HAND_INDEX, NUM_HANDS,
    PublicBeliefState, blocker_mass, encode_public, public_state,
)
from hulhe_escher.search_game import SearchGame


def make_state(board=(), holes=(48, 49, 50, 51)):
    state = SearchGame().new_initial_state()
    for card in holes:
        state.apply_action(card)
    cards = iter(board)
    for _ in range(0 if not board else len(board)-2):
        state.apply_action(1)
        state.apply_action(1)
        while state.is_chance_node():
            state.apply_action(next(cards))
    return state


@pytest.mark.parametrize('board', [(), (0, 5, 10), (0, 5, 10, 15), (0, 5, 10, 15, 20)])
def test_complete_public_encoding_ignores_both_actual_private_hands(board):
    first = PublicBeliefState.from_state(make_state(board))
    second = PublicBeliefState.from_state(make_state(board, (36, 37, 38, 39)))
    assert first.public_key == second.public_key
    np.testing.assert_array_equal(first.reach, second.reach)
    np.testing.assert_array_equal(encode_public(first).features, encode_public(second).features)
    assert encode_public(first).features.shape == (FEATURE_SIZE,)
    assert first.valid_hands.sum() == (52-len(board))*(51-len(board))//2
    rebuilt = public_state(first)
    assert PublicBeliefState.from_state(rebuilt).public_key == first.public_key
    assert set(rebuilt._cards[:4]).isdisjoint(board)
    assert tuple(rebuilt._cards[:4]) != (48, 49, 50, 51)


def test_chance_and_terminal_phases_have_no_private_deal_legal_mask():
    state = make_state()
    state.apply_action(1)
    state.apply_action(1)
    chance = PublicBeliefState.from_state(state)
    assert chance.phase == 'chance' and chance.board == () and chance.legal == ()
    assert public_state(chance).is_chance_node()
    state.apply_action(0)
    with pytest.raises(ValueError, match='0, 3, 4, or 5'):
        PublicBeliefState.from_state(state)
    folded = make_state()
    folded.apply_action(0)
    terminal = PublicBeliefState.from_state(folded)
    assert terminal.phase == 'terminal' and terminal.legal == ()
    assert public_state(terminal).is_terminal()


def test_exact_blocker_joint_and_counterfactual_zero_own_reach_coverage():
    pbs = PublicBeliefState.from_state(make_state((0, 5, 10)))
    rng = np.random.default_rng(11)
    reach = rng.random((2, NUM_HANDS))
    reach[0, ::2] = 0
    pbs = pbs.with_reach(reach)
    overlap = (HAND_ARRAY[:, None, :, None] == HAND_ARRAY[None, :, None, :]).any(axis=(2, 3))
    expected = pbs.reach[0, :, None]*pbs.reach[1, None, :]*(~overlap)
    expected /= expected.sum()
    np.testing.assert_allclose(pbs.joint(), expected, atol=1e-15)
    np.testing.assert_allclose(blocker_mass(pbs.reach[1], pbs.board)[pbs.valid_hands],
                               ((~overlap) @ pbs.reach[1])[pbs.valid_hands], atol=1e-15)
    zero_own = pbs.valid_hands & (pbs.reach[0] == 0)
    assert zero_own.any() and (pbs.compatible_mass(0)[zero_own] > 0).all()
    np.testing.assert_allclose(pbs.reach.sum(1), 1)
    assert not pbs.reach.flags.writeable


def test_action_update_uses_every_hand_strategy_and_only_acting_factor():
    pbs = PublicBeliefState.from_state(make_state())
    policy = np.zeros((NUM_HANDS, 3))
    policy[:, 1] = np.linspace(.01, .99, NUM_HANDS)
    policy[:, 2] = 1-policy[:, 1]
    child = pbs.after_action(1, policy)
    np.testing.assert_allclose(child.reach[0], policy[:, 1]/policy[:, 1].sum())
    np.testing.assert_array_equal(child.reach[1], pbs.reach[1])
    assert child.actor == 1
    invalid = policy.copy()
    invalid[0] = 0
    with pytest.raises(ValueError, match='Every board-compatible'):
        pbs.after_action(1, invalid)


def test_joint_suit_mapping_preserves_every_card_and_both_ranges():
    rng = np.random.default_rng(9)
    pbs = PublicBeliefState.from_state(make_state((0, 5, 10, 15, 20)), rng.random((2, NUM_HANDS)))
    suits = np.array((2, 0, 3, 1))
    card_map = 4*(np.arange(52)//4)+suits[np.arange(52)%4]
    hand_map = np.asarray([HAND_INDEX[tuple(sorted(card_map[list(hand)]))] for hand in HANDS])
    reach = np.empty_like(pbs.reach)
    reach[:, hand_map] = pbs.reach
    other = replace(pbs, board=tuple(card_map[list(pbs.board)]), reach=reach)
    first, second = encode_public(pbs), encode_public(other)
    np.testing.assert_array_equal(first.features, second.features)
    values = rng.normal(size=(2, NUM_HANDS))
    np.testing.assert_array_equal(first.original(first.canonical(values)), values)
    np.testing.assert_array_equal(first.to_canonical, second.to_canonical[hand_map])


def test_suit_symmetric_inputs_record_output_orbits_without_losing_ranges():
    pbs = PublicBeliefState.from_state(make_state())
    encoding = encode_public(pbs)
    # Preflop hand-class symmetry consists of 13 pairs, 78 suited, 78 offsuit.
    assert len(np.unique(encoding.orbits)) == 169
    assert encoding.features[:2*NUM_HANDS].shape == (2*NUM_HANDS,)
    assert np.count_nonzero(encoding.features[:2*NUM_HANDS]) == 2*NUM_HANDS


def test_uncanonicalized_features_keep_every_hand_and_unordered_flop_then_turn_river():
    board = (10, 5, 0, 15, 20)
    pbs = PublicBeliefState.from_state(make_state(board))
    encoded = encode_public(pbs, canonicalize=False)
    np.testing.assert_array_equal(encoded.to_canonical, np.arange(NUM_HANDS))
    np.testing.assert_array_equal(encoded.orbits, np.arange(NUM_HANDS))
    np.testing.assert_array_equal(encoded.features[:2*NUM_HANDS].reshape(2, NUM_HANDS), pbs.reach.astype(np.float32))
    slots = encoded.features[2*NUM_HANDS:2*NUM_HANDS+5*52].reshape(5, 52)
    np.testing.assert_array_equal(slots.argmax(1), (*sorted(board[:3]), *board[3:]))
    assert slots.sum() == 5
    assert pbs.board == board
    for flop in permutations(board[:3]):
        permuted = replace(pbs, board=flop + board[3:])
        np.testing.assert_array_equal(encode_public(permuted, canonicalize=False).features, encoded.features)
    swapped_stages = replace(pbs, board=board[:3] + (board[4], board[3]))
    assert not np.array_equal(encode_public(swapped_stages, canonicalize=False).features, encoded.features)


def test_invalid_empty_and_incompatible_factor_distributions_fail():
    pbs = PublicBeliefState.from_state(make_state())
    for reach in (np.zeros((2, NUM_HANDS)), -np.ones((2, NUM_HANDS)), np.full((2, NUM_HANDS), np.nan)):
        with pytest.raises(ValueError):
            pbs.with_reach(reach)
    reach = np.zeros((2, NUM_HANDS))
    reach[:, HAND_INDEX[(0, 1)]] = 1
    with pytest.raises(ValueError, match='No compatible'):
        pbs.with_reach(reach)
