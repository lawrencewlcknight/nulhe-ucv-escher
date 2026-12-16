"""Actual early collector expectation against independent explicit hand pairs."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hulhe_escher import public_supervision_training as training
from hulhe_escher.search_beliefs import HAND_ARRAY, HANDS, HAND_INDEX
from hulhe_escher.search_game import SearchGame
from hulhe_escher.rebel_public import PublicBeliefState


@pytest.mark.parametrize("hero", [0, 1])
@pytest.mark.parametrize("actor", [0, 1])
def test_real_collector_early_action_expectation_includes_opponent_policy_once(
    monkeypatch, hero, actor
):
    n = len(HANDS)
    reach = np.stack((np.linspace(.1, .9, n), np.linspace(.8, .03, n)))
    first = np.linspace(.02, .97, n)
    policy = np.column_stack((first, 1-first, np.zeros(n)))
    payoffs = [-1.25, 3.75]  # player 0 big-blind payoff after each action

    class Leaf:
        phase = "terminal"
        board = ()

        def __init__(self, action):
            self.action = action

        def public_state(self, game):
            value = 100 * payoffs[self.action]
            return SimpleNamespace(returns=lambda: [value, -value])

    root = SimpleNamespace(phase="decision", board=(), actor=actor, legal=(0, 1))
    root.public_state = lambda game: SimpleNamespace(child=lambda action: Leaf(action))
    monkeypatch.setattr(training, "PublicBeliefState", SimpleNamespace(from_state=lambda s: s))

    # Independent full compatible-pair matrix; no call to the runtime's blocker
    # summation, control-variate helper or counterfactual evaluator.
    compatible = ~np.any(
        HAND_ARRAY[:, None, :, None] == HAND_ARRAY[None, :, None, :], axis=(2, 3)
    )
    true_actions = np.zeros((n, 3))
    sign = 1 if hero == 0 else -1
    for action in (0, 1):
        opponent_weights = reach[1-hero].copy()
        if actor != hero:
            opponent_weights *= policy[:, action]
        true_actions[:, action] = sign * payoffs[action] * (
            compatible * opponent_weights[None, :]
        ).sum(1)
    expected_value = ((policy * true_actions).sum(1) if actor == hero
                      else true_actions.sum(1))
    expectation = np.zeros(n)
    recorded_advantages = np.zeros((n, 3))
    for draw in (0, 1):
        collector = object.__new__(training.PublicCollector)
        collector.hero, collector.game = hero, None
        collector.solver = SimpleNamespace(nodes_touched=0, _minimum_sample_probability=1.)
        collector.stats = {key: 0 for key in training.STAT_KEYS}
        collector.rng = SimpleNamespace(choice=lambda options, selected=draw: selected)
        collector.policy = lambda pbs: policy
        # Deliberately bad, action-asymmetric baseline to detect omitted/double
        # policy weighting rather than relying on the zero-control special case.
        baseline = np.broadcast_to([207., -89., 0.], (n, 3)).copy()
        events, records = [], []
        collector.baseline = lambda *args: (events.append("baseline") or baseline.copy(), [])
        collector.critic_rows = lambda *args: events.append("critic_after_return")
        collector.record = lambda pbs, pol, r, advantages: records.append(advantages.copy())
        expectation += .5 * collector.visit(root, reach.copy())
        assert collector.solver._minimum_sample_probability == .5
        recorded_advantages += .5 * records[0]
        assert events == ["baseline", "critic_after_return"]
    np.testing.assert_allclose(expectation, expected_value, rtol=2e-13, atol=2e-11)
    if actor == hero:
        expected_advantages = true_actions - expected_value[:, None]
        expected_advantages[:, 2] = 0
        np.testing.assert_allclose(recorded_advantages, expected_advantages, rtol=2e-13, atol=2e-11)
    else:
        double_weighted_wrong = (policy * true_actions).sum(1)
        assert np.max(np.abs(expected_value - double_weighted_wrong)) > 10


@pytest.mark.parametrize("hero,actor", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_real_baseline_uses_raw_reach_private_count_utility_units_and_player_sign(
    monkeypatch, hero, actor
):
    ids = np.array([4, 213])
    valid = np.zeros(len(HANDS), bool)
    valid[ids] = True
    pbs = SimpleNamespace(valid_hands=valid, board=(), public_history=(),
                          actor=actor, legal=(0, 1))
    reach = np.stack((np.linspace(.1, .9, len(HANDS)), np.linspace(.8, .03, len(HANDS))))
    policy = np.tile([.3, .7, 0.], (len(HANDS), 1))
    built = []

    def rebuild(game, history, board, holes):
        built.append(holes)
        return SimpleNamespace(_native=holes)

    monkeypatch.setattr(training, "rebuild_public", rebuild)

    class RNG:
        def choice(self, options, size, replace=False):
            return np.arange(size) if np.isscalar(options) else np.asarray(options)[:size]

    normalized_prediction = torch.tensor([.1, -.2, .3], dtype=torch.float64)
    member = SimpleNamespace(device="cpu", target_model=lambda x: normalized_prediction.expand(len(x), -1))
    solver = SimpleNamespace(public_baseline_hands=1, public_critic_rows=2,
        feature_encoder=SimpleNamespace(full_state=lambda state: np.zeros(3, np.float32)),
        q_value_trainer=SimpleNamespace(heldout_member_indices=lambda: [0], members=[member]))
    collector = object.__new__(training.PublicCollector)
    collector.hero, collector.solver, collector.rng = hero, solver, RNG()
    collector.game, collector.scale_bb = None, 20.
    actual, traces = collector.baseline(pbs, reach, policy)
    assert len(traces) == 2 and len(built) == 2
    for row, hid in enumerate(ids):
        other = built[row][1-hero]
        assert set(other).isdisjoint(HANDS[hid])
        other_id = HAND_INDEX[other]
        expected = normalized_prediction.numpy().copy() * 20 * (1 if hero == 0 else -1)
        expected *= 1225 * reach[1-hero, other_id]
        if actor != hero:
            expected *= policy[other_id]
        expected[2] = 0
        np.testing.assert_allclose(actual[hid], expected, rtol=2e-15, atol=2e-13)
    assert not actual[~valid].any()


@pytest.mark.parametrize("board_count", [4, 5])
def test_dense_callback_supplies_legal_later_street_critic_transitions(board_count):
    """Turn TD reaches a real river; river TD receives exact terminal payoffs."""
    game = SearchGame()
    state = game.new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_action(card)
    board = (12, 17, 22, 27, 32)
    cursor = 0
    while len(state._cards) < board_count + 4:
        if state.is_chance_node():
            state.apply_action(board[cursor])
            cursor += 1
        else:
            state.apply_action(1)
    state = state.child(1)  # one check; another call ends the street/hand
    pbs = PublicBeliefState.from_state(state)
    rows, recorded = [], []

    class RNG:
        def choice(self, options, size=None, replace=False, p=None):
            if size is not None:
                return np.asarray(options)[:size]
            # Native chance has >=44 outcomes. Decision actions are <=3.
            return 1 if len(options) <= 3 else options[0]

    solver = SimpleNamespace(public_critic_rows=3, max_utility=game.engine.max_utility(),
        q_value_trainer=SimpleNamespace(add_data=lambda *row: rows.append(row)),
        get_history_tensor=lambda s: s,
        get_infostate_tensor=lambda s: np.asarray(s.information_state_tensor(s.current_player())))
    collector = object.__new__(training.PublicCollector)
    collector.hero, collector.game, collector.solver = 0, game, solver
    collector.rng = RNG()
    collector.stats = {key: 0 for key in training.STAT_KEYS}
    collector.record = lambda *args: recorded.append(args)
    target = SimpleNamespace(pbs=pbs, policy=np.zeros((len(HANDS), 3)),
        factor_reach=np.ones((2, len(HANDS))), advantages=np.zeros((len(HANDS), 3)))
    collector.dense_record(target)
    assert len(recorded) == 1 and len(rows) == 3
    assert collector.stats["public_dense_decisions"] == 1
    assert collector.stats["public_critic_rows"] == 3
    for before, action, after, info, legal, player, done, reward in rows:
        assert action == 1
        assert not before.is_terminal()
        cards = [event.action for event in after.full_history() if event.player == -1]
        assert len(cards) == 9 and len(set(cards)) == 9
        assert cards[4:4+board_count] == list(board[:board_count])
        if board_count == 4:
            assert not done and not after.is_chance_node()
            assert player in (0, 1) and info is not None and legal is not None
            assert reward == 0
        else:
            assert done and after.is_terminal()
            assert info is None and legal is None
            assert reward == pytest.approx(after.returns()[0]/solver.max_utility)
