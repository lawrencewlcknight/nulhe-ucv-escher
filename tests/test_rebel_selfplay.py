"""Independent chance enumeration and public-only ReBeL trajectory checks."""
from itertools import combinations
from dataclasses import replace
from types import SimpleNamespace
import time

import numpy as np
import pytest

from hulhe_escher.rebel_public import PublicBeliefState, HAND_ARRAY, HAND_INDEX
from hulhe_escher.rebel_search import SearchConfig, SolveResult, PolicyTarget, context
from hulhe_escher.rebel_selfplay import (advance_board, chance_value_estimate, run_episode,
                                       sample_board, sample_private_pair)
from hulhe_escher.search_game import SearchGame


def initial():
    game = SearchGame()
    state = game.new_initial_state()
    for card in (0, 1, 2, 3):
        state.apply_action(card)
    return PublicBeliefState.from_state(state)


def table(pbs, *, sampled=False):
    result = np.zeros((len(HAND_ARRAY), 3))
    if sampled:
        result[pbs.valid_hands, 1] = 1.
    else:
        weights = np.stack((1.+HAND_ARRAY[:, 0] % 3, 2.+HAND_ARRAY[:, 1] % 5,
                            1.+HAND_ARRAY[:, 0] % 7), axis=1)
        weights[:, [a for a in range(3) if a not in pbs.legal]] = 0.
        result = weights / weights.sum(1, keepdims=True)
        result[~pbs.valid_hands] = 0.
    return result


class Frozen:
    def values(self, pbs):
        return np.zeros((2, len(HAND_ARRAY)))

    def policy(self, pbs, prior):
        return prior


def fake_solver(records):
    def solve(pbs, values, initializer, config, rng, deadline, **kwargs):
        records.append(pbs)
        current, average, targets = {}, {}, []

        def walk(node):
            if node.phase != 'decision':
                return
            key = context(node)
            current[key], average[key] = table(node, sampled=True), table(node)
            targets.append(PolicyTarget(node, average[key]))
            for action in node.legal:
                walk(node.after_action(action, average[key]))

        walk(pbs)
        value = np.tile(np.linspace(-2., 3., len(HAND_ARRAY)), (2, 1))
        value[:, ~pbs.valid_hands] = 0.
        return SolveResult(pbs, value, tuple(targets), current, average, 2, {'complete': True})
    return solve


@pytest.mark.parametrize('count', [1, 2])
def test_uniform_board_importance_matches_exhaustive_small_deck(count):
    deck = 9
    old_board = (8,)
    hands = np.array(list(combinations(range(deck), 2)))
    valid = ~np.isin(hands, old_board).any(1)
    rng = np.random.default_rng(33)
    reach = rng.uniform(.01, 1., (2, len(hands)))
    reach[:, ~valid] = 0.
    reach /= reach.sum(1, keepdims=True)
    parent = SimpleNamespace(board=old_board, reach=reach)
    outcomes = list(combinations([c for c in range(deck) if c not in old_board], count))
    estimates = []
    exact = np.zeros_like(reach)
    for board in outcomes:
        child_valid = valid & ~np.isin(hands, board).any(1)
        child_values = np.zeros_like(reach)
        for player in (0, 1):
            for index, own in enumerate(hands):
                if not child_valid[index]:
                    continue
                compatible = child_valid & ~np.isin(hands, own).any(1)
                weights = reach[1-player] * compatible
                payoff = (own.sum()-hands.sum(1)) * (1+sum(board))
                child_values[player, index] = weights @ payoff / weights.sum()
        estimates.append(chance_value_estimate(parent, child_values, board, hands=hands, deck_size=deck))
    for player in (0, 1):
        for index, own in enumerate(hands):
            if not valid[index]:
                continue
            compatible = valid & ~np.isin(hands, own).any(1)
            weights = reach[1-player] * compatible
            weights /= weights.sum()
            for other, weight in zip(hands, weights):
                if not weight:
                    continue
                remaining = set(range(deck))-set(old_board)-set(own)-set(other)
                boards = list(combinations(sorted(remaining), count))
                exact[player, index] += weight*np.mean([
                    (own.sum()-other.sum())*(1+sum(board)) for board in boards])
    np.testing.assert_allclose(np.mean(estimates, axis=0), exact, atol=1e-12)
    assert all(np.all(value[:, ~valid] == 0.) for value in estimates)


def test_chance_estimator_keeps_importance_scale_and_zeros_own_collisions():
    pbs = initial()
    values = np.full((2, len(HAND_ARRAY)), 10_000.)
    target = chance_value_estimate(pbs, values, (0, 1, 2))
    assert np.all(target[:, np.isin(HAND_ARRAY, (0, 1, 2)).any(1)] == 0.)
    # Uniform factors give an own-hand survival correction >1, not clipped EVs.
    assert target.max() > 10_000.
    assert np.isfinite(target).all()


def test_next_board_rebuild_ignores_dummy_private_cards():
    pbs = initial()
    for action in (1, 1):
        pbs = pbs.after_action(action, table(pbs))
    assert pbs.phase == 'chance'
    child = advance_board(pbs, (0, 1, 2))
    assert child.board == (0, 1, 2) and child.phase == 'decision'
    assert child.reach.shape == (2, 1326)
    assert np.all(child.reach[:, np.isin(HAND_ARRAY, child.board).any(1)] == 0.)
    native = child.public_state()
    private = native._native.history()[:4]
    assert not set(private) & set(child.board)


def test_posterior_board_sampling_integrates_and_discards_hidden_pair():
    pbs = initial()
    reach = np.zeros_like(pbs.reach)
    reach[0, HAND_INDEX[(10, 11)]] = 1.
    reach[1, HAND_INDEX[(12, 13)]] = 1.
    pbs = pbs.with_reach(reach)
    for action in (1, 1):
        pbs = pbs.after_action(action, table(pbs))
    rng = np.random.default_rng(17)
    assert sample_private_pair(pbs, rng) == (HAND_INDEX[(10, 11)], HAND_INDEX[(12, 13)])
    outcomes = [sample_board(pbs, rng, posterior=True) for _ in range(30)]
    assert all(not set(cards) & {10, 11, 12, 13} for cards in outcomes)
    assert any(set(sample_board(pbs, rng, posterior=False)) & {10, 11, 12, 13} for _ in range(50))


def test_zero_support_uniform_board_is_not_rejection_resampled():
    pbs = initial()
    reach = np.zeros_like(pbs.reach)
    reach[0, HAND_INDEX[(10, 11)]] = 1.
    reach[1, HAND_INDEX[(12, 13)]] = 1.
    pbs = pbs.with_reach(reach)
    for action in (1, 1):
        pbs = pbs.after_action(action, table(pbs))
    rng = SimpleNamespace(choice=lambda *args, **kwargs: np.array([0, 1, 10]))
    outcome = sample_board(pbs, rng, posterior=False)
    assert outcome == (0, 1, 10)
    with pytest.raises(ValueError, match='Empty board-compatible'):
        advance_board(pbs, outcome)


def test_episode_solves_all_streets_and_independent_chance_labels():
    roots = []
    episode = run_episode(Frozen(), table,
        {'search': SearchConfig(iterations=2), 'exploration_epsilon': 0.},
        np.random.default_rng(11), time.monotonic()+60, solve_fn=fake_solver(roots))
    assert episode.stats['street_roots'] == 4
    assert episode.stats['solves'] == 7 and episode.stats['chance_labels'] == 3
    assert [len(pbs.board) for pbs in roots] == [0, 3, 3, 4, 4, 5, 5]
    assert all(roots[i].board != roots[i+1].board for i in (1, 3, 5))
    assert all(row.target.shape == (2, 1326) for row in episode.value_targets)
    assert all(row.target.shape == row.prior.shape == (1326, 3) for row in episode.policy_targets)
    assert len(episode.policy_targets) > len(roots)
    assert episode.stats['labels_complete'] and not episode.stats['likelihood_uses_exploration']
    # Average-profile likelihoods propagate even though current policy always calls.
    root = initial()
    for _ in range(2):
        root = root.after_action(1, table(root))
    expected = advance_board(root, roots[1].board)
    np.testing.assert_allclose(roots[1].reach, expected.reach)
    assert not np.allclose(roots[1].reach[0, roots[1].valid_hands],
                          1/np.count_nonzero(roots[1].valid_hands))
    # Search roots contain public-only placeholder holes, never a trajectory deal.
    for pbs in roots:
        actual = tuple(pbs.public_state()._native.history()[:4])
        assert actual == tuple(c for c in range(52) if c not in pbs.board)[:4]


def test_exploration_changes_path_without_entering_belief_likelihood():
    roots = []
    episode = run_episode(Frozen(), table,
        {'search': SearchConfig(iterations=2), 'exploration_epsilon': 1.},
        np.random.default_rng(5), time.monotonic()+60, solve_fn=fake_solver(roots))
    assert episode.stats['exploratory_actions'] > 0
    assert any(row['action'] != 1 for row in episode.stats['public_path'] if row['exploratory'])
    assert all(row['actor'] == episode.stats['exploration_seats_by_street'][row['street']]
               for row in episode.stats['public_path'] if row['exploratory'])
    assert not episode.stats['likelihood_uses_exploration']


def test_one_exploration_seat_is_redrawn_for_each_visited_street():
    class AlternatingSeats:
        def __init__(self):
            self.base = np.random.default_rng(11)
            self.draws = []

        def integers(self, high):
            assert high == 2
            seat = len(self.draws) % 2
            self.draws.append(seat)
            return seat

        def __getattr__(self, name):
            return getattr(self.base, name)

    rng = AlternatingSeats()
    episode = run_episode(Frozen(), table,
        {'search': SearchConfig(iterations=2), 'exploration_epsilon': 0.},
        rng, time.monotonic()+60, solve_fn=fake_solver([]))
    assert episode.stats['street_roots'] == 4
    assert rng.draws == [0, 1, 0, 1]
    assert list(episode.stats['exploration_seats_by_street'].values()) == rng.draws
    assert len(episode.stats['exploration_seats_by_street']) == 4


def test_native_all_hand_search_and_episode_integrate_across_four_streets():
    episode = run_episode(Frozen(), table,
        {'search': SearchConfig(iterations=2, warm_start_iterations=1), 'exploration_epsilon': 0.},
        np.random.default_rng(17), time.monotonic()+60)
    assert episode.stats['street_roots'] == 4 and episode.stats['chance_labels'] == 3
    assert episode.stats['counterfactual_hand_updates'] > 1326
    assert episode.stats['tree_nodes'] > episode.stats['solves']
    assert episode.stats['value_queries'] > 0
    assert all(row['diagnostics']['global_hand_rows'] == 1326
               and row['diagnostics']['complete'] for row in episode.stats['search_diagnostics'])
    assert all(np.isfinite(row.target).all() for row in episode.value_targets)


def test_incomplete_episode_never_returns_partial_labels():
    roots = []
    base = fake_solver(roots)

    def fail_second(*args, **kwargs):
        if roots:
            raise TimeoutError('unfinished independent chance solve')
        return base(*args, **kwargs)

    with pytest.raises(TimeoutError, match='unfinished'):
        run_episode(Frozen(), table, {'search': SearchConfig(iterations=2), 'exploration_epsilon': 0.}, np.random.default_rng(11),
                    time.monotonic()+60, solve_fn=fail_second)
    with pytest.raises(TimeoutError, match='discarded'):
        run_episode(Frozen(), table, SearchConfig(iterations=2), np.random.default_rng(11),
                    time.monotonic()-1, solve_fn=base)
    def partial(*args, **kwargs):
        return replace(base(*args, **kwargs), diagnostics={'complete': False})
    with pytest.raises(ValueError, match='Incomplete search'):
        run_episode(Frozen(), table, SearchConfig(iterations=2), np.random.default_rng(11),
                    time.monotonic()+60, solve_fn=partial)
