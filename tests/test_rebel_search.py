"""Independent dense-deal checks for the full-range ReBeL search contract."""
import time

import numpy as np
import pytest

from hulhe_escher.search_game import SearchGame
from hulhe_escher.search_beliefs import HANDS, HAND_INDEX, rebuild_public
from hulhe_escher.rebel_public import PublicBeliefState, blocker_mass
from hulhe_escher.rebel_search import (SearchConfig, IncompleteSearch, _Search,
    context, linear_cfv_difference, regret_matching, solve)


BOARD = (12, 17, 22, 27, 32)
SMALL = ((0, 1), (0, 8), (8, 9), (36, 37), (44, 45), (48, 49))
IDS = np.asarray([HAND_INDEX[h] for h in SMALL])
H = len(HANDS)


def state_at(board_size=5, holes=((48, 49), (0, 1))):
    game = SearchGame()
    state = game.new_initial_state()
    for card in (*holes[0], *holes[1]):
        state.apply_native_action(card)
    cursor = 0
    while len(state._cards) < board_size + 4:
        if state.is_chance_node():
            state.apply_native_action(BOARD[cursor])
            cursor += 1
        else:
            state.apply_native_action(1)
    return state


def prior(pbs):
    result = np.zeros((H, 3))
    result[:, pbs.legal] = 1. / len(pbs.legal)
    result[~pbs.valid_hands] = 0.
    return result


def zero_values(pbs):
    return np.zeros((2, H))


def small_pbs(state=None):
    state = state_at() if state is None else state
    ranges = np.zeros((2, H))
    ranges[0, IDS] = (.4, .1, .2, .05, .1, .15)
    ranges[1, IDS] = (.15, .1, .05, .4, .2, .1)
    return PublicBeliefState.from_state(state, ranges)


def make_search(pbs=None, *, warm=0, iterations=8, algorithm="cfr_avg", evaluator=zero_values):
    return _Search(small_pbs() if pbs is None else pbs, evaluator, prior if warm else None,
                   SearchConfig(iterations=iterations, warm_start_iterations=warm, algorithm=algorithm),
                   np.random.default_rng(932), None, None)


def _dense_native_oracle(initial_state, ranges, count):
    """Scalar public-tree CFR, six private types, native terminal payoffs.

Does not use the search nodes, kernels, backup, averaging or RM helpers.
Its chance model enumerates every compatible pair of private hands.
"""
    game = initial_state.get_game()
    tree, tables, policies, sums = {}, {}, {}, {}
    def key(state):
        return state.current_player(), tuple(state._cards[4:]), tuple(state._public_history)
    def build(state):
        k = key(state)
        if state.is_terminal():
            pay = np.zeros((2, len(SMALL), len(SMALL)))
            for i, first in enumerate(SMALL):
                for j, second in enumerate(SMALL):
                    if set(first) & set(second):
                        continue
                    native = rebuild_public(game, state._public_history, BOARD, (first, second))
                    pay[:, i, j] = np.asarray(native.returns()) / 100.
            tree[k] = (None, pay)
        else:
            actions = state.legal_actions()
            tree[k] = (state.current_player(), {a: build(state.child(a)) for a in actions})
            tables[k] = np.zeros((len(SMALL), 3))
            policies[k] = np.zeros((len(SMALL), 3))
            policies[k][:, actions] = 1 / len(actions)
            sums[k] = np.zeros((len(SMALL), 3))
        return k
    root = build(initial_state)
    def realization(k, plan, paths):
        paths[k] = plan
        actor, kids = tree[k]
        if actor is not None:
            for action, child in kids.items():
                nxt = plan.copy()
                nxt[actor] *= policies[k][:, action]
                realization(child, nxt, paths)
    updates = [0, 0]
    value_sum, value_mass = np.zeros((2, len(SMALL))), np.zeros(2)
    for step in range(count):
        player = step % 2
        weight = updates[player] + 1
        paths = {}
        realization(root, np.ones_like(ranges), paths)
        for k, (actor, children) in tree.items():
            if actor == 1-player:
                sums[k] += weight * paths[k][actor, :, None] * policies[k]
        def backup(k):
            actor, children = tree[k]
            if actor is None:
                opponent = ranges[1-player] * paths[k][1-player]
                return children[0] @ opponent if player == 0 else children[1].T @ opponent
            q = {a: backup(child) for a, child in children.items()}
            if actor == player:
                value = sum(policies[k][:, a] * row for a, row in q.items())
                for a, row in q.items():
                    tables[k][:, a] += weight * (row - value)
                return value
            return sum(q.values())
        cf = backup(root)
        compatibility = np.array([[not bool(set(a) & set(b)) for b in SMALL] for a in SMALL])
        mass = compatibility @ ranges[1-player]
        value_sum[player] += weight * cf / mass
        value_mass[player] += weight
        for k, (actor, children) in tree.items():
            if actor != player:
                continue
            for hand in range(len(SMALL)):
                actions = list(children)
                positive = [max(0, tables[k][hand, a]) for a in actions]
                total = sum(positive)
                if total:
                    for a, p in zip(actions, positive):
                        policies[k][hand, a] = p / total
                else:
                    nonnegative = [a for a in actions if tables[k][hand, a] >= 0]
                    chosen = nonnegative or actions
                    policies[k][hand] = 0
                    for a in chosen:
                        policies[k][hand, a] = 1 / len(chosen)
        updates[player] += 1
    average = {}
    for k in sums:
        denominator = sums[k].sum(axis=1)
        average[k] = np.zeros_like(sums[k])
        for hand in range(len(SMALL)):
            if denominator[hand] > 0:
                average[k][hand] = sums[k][hand] / denominator[hand]
            else:
                average[k][hand, list(tree[k][1])] = 1 / len(tree[k][1])
    return tables, average, value_sum / value_mass[:, None], tree


def test_complete_native_river_cfr_matches_independent_six_hand_oracle():
    state = state_at()
    pbs = small_pbs(state)
    expected_r, expected_policy, expected_value, tree = _dense_native_oracle(state, pbs.reach[:, IDS], 12)
    search = make_search(pbs, iterations=12)
    for _ in range(12):
        search.step()
    result = search.finish()
    assert len(search.nodes) == len(tree)
    assert result.diagnostics["complete"]
    assert result.diagnostics["player_updates"] == [6, 6]
    for node in search.decisions:
        assert set(node.children) == set(node.state.legal_actions())
        np.testing.assert_allclose(node.regrets[IDS], expected_r[node.key], atol=1e-11)
    for target in result.policy_targets:
        np.testing.assert_allclose(target.policy[IDS], expected_policy[context(target.pbs)], atol=1e-11)
    np.testing.assert_allclose(result.root_values[:, IDS], expected_value, atol=1e-11)
    assert len(result.policy_targets) == len(search.decisions)


def test_linear_counterfactual_difference_reduces_to_exact_terminal_operator():
    # General dense zero-sum terminal game, deliberately changing normalization
    # and with private-card incompatibilities. Naked conditional differences
    # would fail this equality by a large amount.
    rng = np.random.default_rng(271)
    compatibility = np.array([[not bool(set(a) & set(b)) for b in SMALL] for a in SMALL])
    payoff = rng.normal(size=(len(SMALL), len(SMALL))) * compatibility
    first = rng.random(len(SMALL)) * .1
    second = rng.random(len(SMALL)) * 3.
    first_weight, next_weight = 15., 16.
    average = (first_weight*first + next_weight*second)/(first_weight+next_weight)
    def predict(reach):
        mass = compatibility @ reach
        conditional = (payoff @ reach) / mass
        return mass * conditional
    result = linear_cfv_difference(predict(average), predict(first),
                                   first_weight+next_weight, first_weight)
    np.testing.assert_allclose(result, payoff @ second, atol=1e-13)


def test_terminal_cfr_avg_and_cfr_d_are_identical_for_full_river_tree():
    first, second = make_search(algorithm="cfr_avg"), make_search(algorithm="cfr_d")
    for _ in range(8):
        first.step(); second.step()
    np.testing.assert_array_equal(first.finish().root_values, second.finish().root_values)
    for a, b in zip(first.decisions, second.decisions):
        np.testing.assert_array_equal(a.regrets, b.regrets)


def test_exact_best_response_warm_start_uses_substitute_regrets_not_policy_prior():
    search = make_search(warm=15)
    # Independent full-tree BR over dense compatible native deals for every
    # selected own hand. Opponent actions stay uniformly distributed.
    def br(node, player, opp_reach):
        if node.kind == "terminal":
            result = np.zeros(len(SMALL))
            for i, own in enumerate(SMALL):
                for j, other in enumerate(SMALL):
                    if set(own) & set(other):
                        continue
                    hands = (own, other) if player == 0 else (other, own)
                    native = rebuild_public(node.state.get_game(), node.pbs.public_history, BOARD, hands)
                    result[i] += opp_reach[j] * native.returns()[player] / 100.
            return result
        q = np.stack([br(child, player, opp_reach if node.pbs.actor == player else
                            opp_reach/len(node.legal)) for child in node.children.values()], axis=1)
        if node.pbs.actor == player:
            best = q.max(axis=1)
            np.testing.assert_allclose(node.regrets[IDS][:, node.legal], 15*(q-best[:, None]), atol=1e-12)
            return best
        return q.sum(axis=1)
    for player in (0, 1):
        br(search.root, player, search.reach[1-player, IDS])
    assert all(np.all(node.regrets <= 0) for node in search.decisions)
    assert any(np.any(node.regrets < 0) for node in search.decisions)
    assert search.average_weight.tolist() == [120., 120.]
    np.testing.assert_array_equal(search._average()[search.root.key], search.root.default)
    # The maximal zero-regret action must be selected, even when all regrets
    # are nonpositive. A uniform fallback here would erase the BR warm start.
    regrets = np.tile((-2., 0., -1.), (H, 1))
    matched = regret_matching(regrets, (0, 1, 2), np.ones(H, bool))
    np.testing.assert_array_equal(matched[:, 1], np.ones(H))


def test_all_hands_include_zero_own_reach_and_private_deal_does_not_enter_search():
    first = small_pbs(state_at(holes=((48, 49), (0, 1))))
    second = small_pbs(state_at(holes=((36, 37), (44, 45))))
    a = solve(first, zero_values, config=SearchConfig(iterations=4), rng=np.random.default_rng(8))
    b = solve(second, zero_values, config=SearchConfig(iterations=4), rng=np.random.default_rng(8))
    np.testing.assert_array_equal(a.root_values, b.root_values)
    valid = first.valid_hands
    zero_own = valid & (first.reach[0] == 0) & (blocker_mass(first.reach[1], BOARD) > 0)
    assert zero_own.sum() > 1000
    assert np.any(np.abs(a.root_values[0, zero_own]) > .1)
    assert a.diagnostics["global_hand_rows"] == 1326
    assert a.diagnostics["legal_hand_rows"] == 1081
    for target in a.policy_targets:
        np.testing.assert_allclose(target.policy[valid].sum(axis=1), 1., atol=1e-14)
        assert np.all(target.policy[~valid] == 0)


def test_dynamic_average_belief_leaves_and_coherent_sampled_round():
    seen = []
    def value(pbs):
        assert pbs.phase == "chance"
        seen.append((context(pbs), pbs.reach.copy()))
        # Belief-dependent values ensure each updated leaf query matters.
        result = np.zeros((2, H))
        for player in (0, 1):
            result[player] = np.linspace(-1, 1, H) * (1+pbs.reach[1-player, IDS].sum())
        return result
    search = make_search(small_pbs(state_at(4)), evaluator=value, iterations=6)
    for _ in range(6):
        search.step()
    result = search.finish()
    assert len(seen) == len(search.leaves)*6
    assert result.sampled_iteration in (2, 4, 6)
    assert set(result.sampled_profile) == set(result.sampled_belief_profile) == {
        context(x.pbs) for x in result.policy_targets}
    by_node = {}
    for key, reaches in seen:
        by_node.setdefault(key, []).append(reaches)
    assert any(any(not np.array_equal(rows[0], row) for row in rows[1:]) for rows in by_node.values())
    assert result.diagnostics["player_updates"] == [3, 3]


def test_sampled_profiles_reconstruct_linear_average_realization_plans():
    class AlwaysReplace:
        def random(self):
            return 0.
    search = make_search(iterations=8)
    search.rng = AlwaysReplace()
    sums = {n.key: np.zeros((H, 3)) for n in search.decisions}
    for _ in range(4):
        search.step(); search.step()
        _, plans = search._propagate(search.sampled_profile)
        weight = search.player_updates[0]
        for node in search.decisions:
            sums[node.key] += weight * plans[node.key][node.pbs.actor, :, None] * search.sampled_profile[node.key]
    for node in search.decisions:
        np.testing.assert_allclose(sums[node.key], node.strategy_sum, atol=1e-13)


def test_deadline_and_structure_limit_never_return_partial_labels():
    pbs = small_pbs()
    with pytest.raises(IncompleteSearch):
        solve(pbs, zero_values, config=SearchConfig(iterations=4), deadline=time.monotonic()-1)
    with pytest.raises(IncompleteSearch, match="Full native"):
        solve(pbs, zero_values, config=SearchConfig(iterations=4, max_nodes=2))
    search = make_search(iterations=4)
    search.step()
    with pytest.raises(IncompleteSearch, match="Partial"):
        search.finish()


def test_nonfinite_value_prediction_is_rejected():
    pbs = small_pbs(state_at(4))
    with pytest.raises(ValueError, match="finite"):
        solve(pbs, lambda _: np.full((2, H), np.nan), config=SearchConfig(iterations=4))


def test_bound_value_method_batches_without_changing_search_targets():
    class Evaluator:
        def __init__(self):
            self.batches = []

        def values(self, pbs):
            return np.tile(np.arange(H) / H, (2, 1)) * pbs.valid_hands

        def many_values(self, pbss):
            self.batches.append(len(pbss))
            return np.stack([self.values(pbs) for pbs in pbss])

    evaluator = Evaluator()
    pbs = small_pbs(state_at(4))
    config = SearchConfig(iterations=4)
    batched = solve(pbs, evaluator.values, config=config, rng=np.random.default_rng(8))
    scalar = solve(pbs, lambda p: evaluator.values(p), config=config, rng=np.random.default_rng(8))
    assert evaluator.batches == [batched.diagnostics['chance_leaves']] * 4
    np.testing.assert_array_equal(batched.root_values, scalar.root_values)
    for first, second in zip(batched.policy_targets, scalar.policy_targets):
        np.testing.assert_array_equal(first.policy, second.policy)


@pytest.mark.parametrize('warm', (0, 15))
def test_cfr_avg_reduces_to_cfr_d_for_fixed_counterfactual_leaf_operator(warm):
    # Independent artificial zero-sum continuation payoff K(h,j)=s(h)-s(j).
    # Its conditional means vary with opponent blockers and normalized PBS
    # factors, while K itself is fixed. This exercises the COMPLETE average-
    # belief propagation and separate-player finite-difference clocks, rather
    # than checking only the standalone algebraic helper.
    score = np.arange(H, dtype=np.float64) / H
    def continuation(pbs):
        values = np.zeros((2, H))
        for player in (0, 1):
            opponent = pbs.reach[1-player]
            mass = blocker_mass(opponent, pbs.board)
            moment = blocker_mass(opponent*score, pbs.board)
            mean = np.divide(moment, mass, out=np.zeros(H), where=mass > 0)
            values[player] = (score-mean) * sum(pbs.contributions)/100.
        values[:, ~pbs.valid_hands] = 0
        return values

    pbs = small_pbs(state_at(4))
    average = make_search(pbs, warm=warm, iterations=12, evaluator=continuation)
    direct = make_search(pbs, warm=warm, iterations=12, evaluator=continuation, algorithm='cfr_d')
    for _ in range(12):
        average.step(); direct.step()
    for first, second in zip(average.decisions, direct.decisions):
        np.testing.assert_allclose(first.regrets, second.regrets, atol=2e-10, rtol=1e-11)
        np.testing.assert_allclose(first.strategy_sum, second.strategy_sum, atol=2e-10, rtol=1e-11)
    np.testing.assert_allclose(average.finish().root_values, direct.finish().root_values,
                               atol=2e-11, rtol=1e-11)


def test_preflop_and_flop_have_full_native_tree_and_correct_hand_masks():
    for board_size, expected in ((0, 1326), (3, 1176)):
        pbs = PublicBeliefState.from_state(state_at(board_size))
        result = solve(pbs, zero_values, config=SearchConfig(iterations=2), rng=np.random.default_rng(7))
        assert result.diagnostics["legal_hand_rows"] == expected
        assert result.diagnostics["chance_leaves"] > 0
        assert result.diagnostics["policy_hand_rows"] == expected*len(result.policy_targets)
        assert all(tuple(t.pbs.board) == tuple(pbs.board) for t in result.policy_targets)
