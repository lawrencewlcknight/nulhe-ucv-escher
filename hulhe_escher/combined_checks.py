"""Unscored public fixtures and independent checks of the native solver."""
from dataclasses import replace
import hashlib

import numpy as np

from .combined_oracle import CombinedOracle
from .combined_range_search import CombinedRangeSearch, warmup_compiled
from .parallel_range_search import warmup_compiled as warmup_certificate
from .range_search import RangeSearch
from .search_beliefs import HANDS, HAND_ARRAY, HAND_INDEX, BlueprintOracle
from .search_game import SearchGame

# Native action codes. Use two different board textures and betting histories.
POSITIONS = {
    'turn_open': ((4, 49, 22, 37, 9, 27, 31, 10), ((1,1), (1,1), ())),
    'turn_facing_bet': ((17, 28, 51, 1, 15, 42, 35, 39), ((2,1), (2,1), (2,))),
    'river_open': ((20, 41, 16, 6, 32, 17, 13, 27, 23), ((2,1), (1,2,1), (2,1), ())),
    'river_facing_raise': ((31, 0, 13, 50, 7, 14, 34, 45, 47), ((1,1), (2,1), (1,1), (2,2))),
}


def fixture(game, name):
    cards, streets = POSITIONS[name]
    state = game.new_initial_state()
    deck = iter(cards)
    for actions in streets:
        while state.is_chance_node():
            state.apply_native_action(next(deck))
        for action in actions:
            state.apply_action(action)
    if state.decision_view().street != len(streets)-1 or tuple(state._cards) != cards:
        raise ValueError('Engineering fixture diverged from native Limit betting')
    return state


def verify_inference(game, blueprint):
    reference, fast = BlueprintOracle(blueprint, 100000), CombinedOracle(blueprint, 100000)
    max_error, hands = 0., 0
    for name in ('turn_open', 'river_open'):
        state = fixture(game, name)
        for _ in range(2):
            view = state.decision_view()
            ids = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
            prior = reference.many([replace(view, hole_cards=HANDS[i]) for i in ids])
            expected = np.array([[row.get(a, 0.) for a in range(3)] for row in prior])
            actual = fast.full_range(view, ids)
            np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-6)
            max_error = max(max_error, float(np.max(abs(actual-expected))))
            hands += len(ids)
            state.apply_action(2)
    if fast.branch_hits != 2:
        raise RuntimeError('Board branch reuse was not exercised')
    return dict(holdings=hands, max_absolute_error=max_error, cache_hits=fast.branch_hits)


def _numpy_turn_round(solver):
    """Enumerate all public draws against the same two-seat NumPy profile."""
    own = solver._kernel(solver.board).valid.astype(np.float64)
    updates, profile = {}, {}
    for card in sorted(solver.board_counts):
        for player in (0,1):
            pending = {}
            solver._walk(solver.root, player, own, solver.reach[1-player], profile, card, pending)
            for k, (regret, average) in pending.items():
                if k not in updates:
                    updates[k] = (regret / 48, average / 48)
                else:
                    updates[k][0][:] += regret / 48
                    updates[k][1][:] += average / 48
    solver.iterations += 1
    for k, (regret, average) in updates.items():
        node = solver.nodes[k]
        node.regrets += solver.iterations * regret
        node.strategy_sum += max(0, solver.iterations-solver.average_delay) * average


def _fingerprint(solver):
    h = hashlib.sha256()
    for node in solver.nodes.values():
        h.update(node.regrets.tobytes())
        h.update(node.strategy_sum.tobytes())
    return h.hexdigest()


def verify_numerics(threads=4):
    class Prior:
        def action_probabilities(self, state):
            return {a: (7. if a == 1 else 1.) for a in state.legal_actions()}

    game = SearchGame()
    checks = {}
    for name in ('turn_open', 'river_open'):
        state = fixture(game, name)
        turn = name.startswith('turn')
        if turn:
            # Facing the fourth bet: fold or call, followed by every legal
            # river action. Both seats and all 48 chance branches are tested.
            for _ in range(4):
                state.apply_action(2)
        args = game, state, np.random.default_rng(7331).uniform(.01, 1., (2,len(HANDS))), BlueprintOracle(Prior(), 50000)
        ref = RangeSearch(*args, average_delay=1)
        native = CombinedRangeSearch(*args, threads=threads, average_delay=1, batch_size=48 if turn else 1)
        try:
            for n in (1, 2, 3):
                if turn:
                    _numpy_turn_round(ref)
                else:
                    ref.advance(1)
                stats = native.advance(1)
                if native.iterations != n or set(native.nodes) != set(ref.nodes):
                    raise RuntimeError('Incomplete or different public tree')
                if turn and (len(native.board_counts) != 48 or set(native.board_counts.values()) != {n}):
                    raise RuntimeError('Incomplete full sweep')
                for key, node in native.nodes.items():
                    for field in ('regrets', 'strategy_sum'):
                        np.testing.assert_allclose(getattr(node, field), getattr(ref.nodes[key], field),
                                                   rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose(native.root_policy(), ref.root_policy(), atol=1e-9, rtol=1e-9)
                before = _fingerprint(native)
                native._abort_after_card = 13 if turn else -1
                native._abort_after_seat = -1 if turn else 1
                interrupted = native.advance(1)
                if (interrupted['stopped_reason'] != 'deadline' or native.iterations != n or
                        _fingerprint(native) != before):
                    raise RuntimeError('Interrupted learning changed live tables')
                native._abort_after_card = native._abort_after_seat = -1
            if not turn:
                left, right = native.river_certificate(), ref.river_certificate()
                for key in ('search_nash_conv_bb','blueprint_nash_conv_bb'):
                    np.testing.assert_allclose(left[key], right[key], atol=1e-9, rtol=1e-9)
            checks[name] = dict(tables=len(native.nodes), rounds=n, interruptions=n,
                                card_evaluations=stats['completed_card_evaluations'])
        finally:
            native.close()
    return checks


def verify_public_chance(game):
    """Compare one full native update with 44 literal OpenSpiel showdowns."""
    state = fixture(game, 'turn_open')
    for _ in range(4):
        state.apply_action(2)
    actor = state.current_player()
    own = HAND_INDEX[tuple(sorted(state.decision_view().hole_cards))]
    other = HAND_INDEX[tuple(sorted(set(state._cards[:4])-set(HANDS[own])))]
    reach = np.zeros((2,len(HANDS)))
    reach[actor,own] = reach[1-actor,other] = 1.
    fold = state.child(0).returns()[actor]/100.
    call = state.child(1)
    values = [call.child(card).child(1).child(1).returns()[actor]/100.
              for card in call.legal_actions()]
    if len(values) != 44:
        raise RuntimeError('Expected 44 unblocked river cards')
    class CheckCall:
        def action_probabilities(self, state):
            return {a:float(a==1) for a in state.legal_actions()}
    solver = CombinedRangeSearch(game, state, reach, BlueprintOracle(CheckCall(), 50000),
                                 threads=2, batch_size=48)
    try:
        for card in solver.board_counts:
            solver._prepare(solver.root, card)
        # For this diagnostic only, freeze a check-through continuation before
        # the first round. No neural or native ranking is used by the reference.
        for node in solver.nodes.values():
            node.default.fill(0)
            node.default[:, node.actions.index(1)] = solver._kernel(node.board).valid
        stats = solver.advance(1)
        if stats['completed_card_evaluations'] != 48:
            raise RuntimeError('Partial public enumeration')
        regret = solver.root.regrets[own]
        difference = regret[solver.actions.index(1)] - regret[solver.actions.index(0)]
        expected = float(np.mean(values))-fold
        np.testing.assert_allclose(difference, expected, atol=1e-10, rtol=0.)
        return dict(public_cards=48, compatible_cards=len(values), call_minus_fold_bb=expected)
    finally:
        solver.close()


def preflight(game, blueprint, *, thread_counts):
    return dict(backend=warmup_compiled(), certificate=warmup_certificate(),
                numerics={str(t):verify_numerics(t) for t in thread_counts},
                chance=verify_public_chance(game),
                inference=verify_inference(game, blueprint),
                status='VERIFIED')
