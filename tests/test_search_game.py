"""Native-rule parity, private-information boundary, and unchanged encodings."""
from dataclasses import replace

import numpy as np
import pytest

from hulhe_escher.features import make_feature_encoder
from hulhe_escher.game import load_hulhe_game
from hulhe_escher.search_game import SearchGame, decision_view, state_from_view
from hulhe_escher.advanced_search import AdvancedSearchConfig


def test_adapter_tracks_native_payoffs_raises_and_information_at_every_street():
    game = SearchGame()
    rng = np.random.default_rng(101)
    encoder = make_feature_encoder()
    observed_streets = set()
    for hand in range(12):
        state, native = game.new_initial_state(), load_hulhe_game().new_initial_state()
        while not native.is_terminal():
            assert state.legal_actions() == native.legal_actions()
            if native.is_chance_node():
                action = int(rng.choice(native.legal_actions()))
            else:
                view = state.decision_view()
                observed_streets.add(view.street)
                assert view == decision_view(native)
                rebuilt = state_from_view(view)
                assert rebuilt.decision_view() == view
                np.testing.assert_array_equal(encoder.information_state(native),
                                              encoder.information_state(rebuilt._native))
                # Alternate maximal betting and check-throughs; others random.
                action = (max(native.legal_actions()) if hand < 4 else
                          1 if hand < 8 else int(rng.choice(native.legal_actions())))
            state.apply_action(action); native.apply_action(action)
        assert state.returns() == native.returns()
        assert sum(state.returns()) == 0
        if hand < 4:
            assert state._spent() == (2400, 2400)
        if 4 <= hand < 8:
            assert state._spent() == (100, 100)
    assert observed_streets == {0, 1, 2, 3}


def test_all_hypothetical_hands_are_encoded_without_live_opponent_cards():
    state = SearchGame().new_initial_state()
    for card in (48, 49, 0, 1): state.apply_action(card)
    state.apply_action(1)
    view = state.decision_view()  # The live opponent has aces.
    other_view = replace(view, hole_cards=(48, 49))
    rebuilt = state_from_view(other_view)
    assert rebuilt.decision_view() == other_view
    assert len(set(rebuilt._cards)) == 4
    assert not set(rebuilt._cards[:2]) & {48, 49}


def test_configuration_cannot_enable_unused_early_solver_or_prune_limit_actions():
    with pytest.raises(ValueError): AdvancedSearchConfig(early_search_enabled=True)
    with pytest.raises(ValueError): AdvancedSearchConfig(late_max_raises=2)


def test_full_native_river_tree_and_certificate_match_independent_limit_solver():
    from hulhe_escher.range_search import RangeSearch
    from hulhe_escher.search_beliefs import HANDS, HAND_INDEX, BlueprintOracle
    from hulhe_escher.river_resolving_core import RiverCards, river_tree, counterfactual_values

    class Uniform:
        def action_probabilities(self, state):
            legal = state.legal_actions()
            return {a: 1/len(legal) for a in legal}

    game = SearchGame(); state = game.new_initial_state()
    for card in (48, 49, 0, 1): state.apply_action(card)
    board = (12, 17, 22, 27, 32); cards = iter(board)
    while state.is_chance_node() or state.decision_view().street < 3:
        state.apply_action(next(cards) if state.is_chance_node() else 1)
    rng = np.random.default_rng(19)
    reach = rng.random((2, len(HANDS)))
    search = RangeSearch(game, state, reach, BlueprintOracle(Uniform(), 50000), average_delay=8)
    river_cards = RiverCards(board)
    root, native_nodes = river_tree(dict(board=list(board), actions=[[1, 1]]*3+[[]]))
    by_path = {}

    def visit(node, path=()):
        native = native_nodes[path]
        if node.kind == 'decision':
            assert node.actions == native.legal  # Includes the third and fourth bets.
            by_path[path] = node
        else:
            assert native.terminal
        for action, child in node.children.items(): visit(child, path+(action,))
    visit(search.root)
    assert len(by_path) == len(search.nodes)
    search.advance(120)
    indices = [HAND_INDEX[tuple(h)] for h in river_cards.hands]
    result = search.river_certificate()
    for name, use_average in [('search', True), ('blueprint', False)]:
        strategies = {}
        for path, node in by_path.items():
            rows = np.zeros((len(indices), 3))
            source = search._average(node) if use_average else node.default
            rows[:, node.actions] = source[indices]
            strategies[path] = rows
        responses = []
        for player in (0, 1):
            own, other = search.reach[player, indices], search.reach[1-player, indices]
            for best in (False, True):
                values = counterfactual_values(river_cards, root, strategies, player,
                                              other, best_response=best)
                expected = float(own @ values / search.joint_mass)
                if best: responses.append(expected)
                elif player == 0:
                    assert expected == pytest.approx(result[name+'_expected_p0_bb'], abs=1e-10)
        np.testing.assert_allclose(responses, result[name+'_best_response_values_bb'], atol=1e-10)
        assert sum(responses) == pytest.approx(result[name+'_nash_conv_bb'], abs=1e-10)
    assert result['search_nash_conv_bb'] < result['blueprint_nash_conv_bb']
