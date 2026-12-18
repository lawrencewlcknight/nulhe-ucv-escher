"""Small native-game mathematical gate for PUBLIC REUSE, without a deadline.

This checks production collection and critic units using finite enumerations.
It allocates no policy learner, runs no training, and makes no strength or
throughput claim. Full training/recovery and memory checks are separate gates.
"""
import argparse
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from .public_reuse_critic import RangeActionCritic, make_record
from .public_reuse_training import ReuseCollector, STAT_KEYS
from .public_supervision_core import evaluate_public_subtree
from .public_supervision_preflight import native_oracle
from .rebel_public import PublicBeliefState, blocker_mass
from .search_beliefs import HANDS, HAND_INDEX
from .search_game import SearchGame
from .train import write_json


def _street_state(board_count):
    """Rebuild a native public fixture with board-only dummy private deals."""
    game = SearchGame()
    state = game.new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_action(card)
    board = iter((12, 17, 22, 27, 32))
    while len(state._cards) < board_count + 4:
        state.apply_action(next(board) if state.is_chance_node() else 1)
    return game, state


def _capped_river(actor):
    if actor not in (0, 1):
        raise ValueError('Actor must be zero or one')
    game, state = _street_state(5)
    if actor == 0:
        state.apply_action(1)
    while 2 in state.legal_actions():
        state.apply_action(2)
    pbs = PublicBeliefState.from_state(state)
    if pbs.actor != actor or pbs.legal != (0, 1):
        raise AssertionError('Native capped-river fixture changed')
    return game, pbs


def _policy(pbs):
    first = .2 + .1 * (np.arange(len(HANDS)) % 4)
    result = np.column_stack((first, 1-first, np.zeros(len(HANDS))))
    result[~pbs.valid_hands] = 0.
    return result


def _factors(pbs):
    result = np.stack((np.linspace(.01, .03, len(HANDS)),
                       np.linspace(.02, .05, len(HANDS))))
    result[:, ~pbs.valid_hands] = 0.
    return result


def action_expectation(actor):
    """Enumerate real collector draws with deliberately incorrect controls.

    Both seats and every hand/action are checked, so double multiplication of
    opponent policy cannot hide behind a zero control or an actor-only test.
    The real collector also replaces its fold control with exact native payoff.
    """
    game, pbs = _capped_river(actor)
    reaches = _factors(pbs)
    exact = evaluate_public_subtree(pbs, _policy, reaches)
    target = next(row for row in exact.targets if row.pbs.public_key == pbs.public_key)
    baseline = np.stack((np.tile([7., -13., 0.], (len(HANDS), 1)),
                         np.tile([-4., 23., 0.], (len(HANDS), 1))))
    expected_value = np.zeros((2, len(HANDS)))
    expected_actions = np.zeros((2, len(HANDS), 3))
    fold_errors = []
    query_calls = 0
    for draw in pbs.legal:
        collector = object.__new__(ReuseCollector)
        def predict(*args):
            nonlocal query_calls
            query_calls += 1
            return baseline.copy()
        collector.solver = SimpleNamespace(nodes_touched=0, _minimum_sample_probability=1.,
            range_critic=SimpleNamespace(raw_values=predict, version=1))
        collector.game, collector.hero, collector.scale_bb = game, actor, 24.
        collector.stats = {key: 0 for key in STAT_KEYS}
        collector.river_coin_used, collector.kernels = True, {}
        collector.policy = _policy
        collector.rng = SimpleNamespace(choice=lambda choices, action=draw: action)
        records = []
        collector.record = lambda public, policy, reach, q, **kwargs: records.append(q.copy())
        expected_value += collector.visit(pbs, reaches.copy()) / len(pbs.legal)
        if len(records) != 1 or collector.solver._minimum_sample_probability != .5:
            raise AssertionError('Expected exactly one uniformly sampled public decision')
        expected_actions += records[0] / len(pbs.legal)
        # The fold target is exact on every draw, including an unsampled fold.
        fold_errors.append(float(np.max(np.abs(records[0][:, :, 0] - target.all_action_values[:, :, 0]))))
    np.testing.assert_allclose(expected_value, exact.root_values, rtol=1e-12, atol=2e-12)
    np.testing.assert_allclose(expected_actions, target.all_action_values, rtol=1e-12, atol=2e-12)
    if max(fold_errors) > 2e-12 or query_calls != len(pbs.legal):
        raise AssertionError('Exact fold control or per-decision baseline query changed')
    maximum = max(float(np.max(np.abs(expected_value-exact.root_values))),
                  float(np.max(np.abs(expected_actions-target.all_action_values))), *fold_errors)
    return dict(passed=True, actor=int(actor), seats_checked=2, hand_rows=len(HANDS),
        action_draws=len(pbs.legal), baseline_queries=query_calls,
        baseline_maximum_error=float(np.max(np.abs(baseline-target.all_action_values))),
        maximum_absolute_error=maximum, exact_fold_for_every_draw=True,
        opponent_action_probability_included_once=True)


def chance_expectation():
    """Check all 48 public proposals against explicit 44-card private deals."""
    game, state = _street_state(4)
    state.apply_action(1)
    state.apply_action(1)
    pbs = PublicBeliefState.from_state(state)
    if pbs.phase != 'chance':
        raise AssertionError('Native turn chance fixture changed')
    ids = [HAND_INDEX[h] for h in ((0, 1), (0, 8), (8, 9), (36, 37), (44, 45))]
    reaches = np.zeros((2, len(HANDS)))
    reaches[0, ids] = (.2, .3, .7, .4, .1)
    reaches[1, ids] = (.3, .6, .2, .4, .5)
    available = [card for card in range(52) if card not in pbs.board]
    if len(available) != 48:
        raise AssertionError('Turn public proposal must have 48 outcomes')

    def continuation(child, reach):
        if np.any(reach[:, ~child.valid_hands]):
            raise AssertionError('Chance failed to mask raw factors on the dealt board')
        # The unit payoff depends on the river card; the continuation preserves
        # raw compatible opponent reach and each seat's own board mask.
        value = (child.board[-1]+1.) / 52.
        return np.stack([blocker_mass(reach[1-player], child.board)*value*
                         (1 if player == 0 else -1) for player in (0, 1)])

    actual = np.zeros((2, len(HANDS)))
    for card in available:
        collector = object.__new__(ReuseCollector)
        collector.solver = SimpleNamespace(nodes_touched=0)
        collector.stats = {key: 0 for key in STAT_KEYS}
        collector.game = game
        collector.rng = SimpleNamespace(
            choice=lambda choices, count, replace=False, selected=card: np.array([selected]))
        collector.visit = continuation
        actual += ReuseCollector.visit(collector, pbs, reaches.copy()) / len(available)
    # Independent oracle: no blocker kernel, proposal ratio or vector backup.
    expected = np.zeros((2, len(ids)))
    deals = 0
    for player in (0, 1):
        for own_row, own in enumerate(ids):
            for opponent in ids:
                if set(HANDS[own]) & set(HANDS[opponent]):
                    continue
                cards = [card for card in available
                         if card not in HANDS[own] and card not in HANDS[opponent]]
                if len(cards) != 44:
                    raise AssertionError('A private deal must leave 44 legal river cards')
                deals += 1
                for card in cards:
                    expected[player, own_row] += (reaches[1-player, opponent] *
                        (card+1.) / 52. / 44. * (1 if player == 0 else -1))
    np.testing.assert_allclose(actual[:, ids], expected, atol=2e-14, rtol=1e-13)
    return dict(passed=True, public_proposals=48, private_deal_outcomes=44,
        seat_private_deals=deals, seats_checked=2,
        maximum_absolute_error=float(np.max(np.abs(actual[:, ids]-expected))),
        raw_reaches_preserved=True)


def critic_units():
    """Round-trip exact both-seat labels through the real conditional critic."""
    _, pbs = _capped_river(0)
    factors = _factors(pbs)
    policy = _policy(pbs)
    exact = evaluate_public_subtree(pbs, _policy, factors)
    target = next(row for row in exact.targets if row.pbs.public_key == pbs.public_key)
    row = make_record(pbs, policy, factors, target.all_action_values,
                      24., 0, 'preflight-public-root', True)
    model = RangeActionCritic(seed=121832, width=8, depth=1, inference_only=True)
    if model.raw_values(pbs, policy, factors, 24.).any():
        raise AssertionError('An untrained critic must start at exactly zero')
    with torch.no_grad():
        model.target_model.net[-1].bias.copy_(torch.from_numpy(row['targets'].ravel()))
    raw = model.raw_values(pbs, policy, factors, 24.)
    np.testing.assert_allclose(raw, target.all_action_values, rtol=2e-7, atol=2e-12)
    zero = factors.copy()
    zero[0] = 0.
    reconstructed_zero = model.raw_values(pbs, policy, zero, 24.)
    if reconstructed_zero[1].any() or not reconstructed_zero[0].any():
        raise AssertionError('Critic confused zero own reach with zero opponent reach')
    return dict(passed=True, inference_only=True, zero_initial_output=True,
        zero_opponent_mass_masked=True, zero_own_reach_preserved=True,
        maximum_absolute_error=float(np.max(np.abs(raw-target.all_action_values))),
        units='raw_child_counterfactual_sum / compatible_opponent_mass / utility_scale_bb')


def run(output):
    """Write every completed check, returning a pass/fail report without fitting."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    original_threads = torch.get_num_threads()
    results = {}
    checks = (('native_oracle', native_oracle),
              ('action_actor_0', lambda: action_expectation(0)),
              ('action_actor_1', lambda: action_expectation(1)),
              ('chance_expectation', chance_expectation), ('critic_units', critic_units))
    try:
        torch.set_num_threads(1)
        for name, check in checks:
            try:
                results[name] = check()
            except Exception as exc:
                results[name] = dict(passed=False, error_type=type(exc).__name__, error=str(exc))
    finally:
        torch.set_num_threads(original_threads)
    report = dict(schema='hulhe_public_reuse_math_preflight_v1',
        passed=all(result.get('passed') is True for result in results.values()),
        checks=results, seconds=time.monotonic()-started, wall_clock_deadline=None,
        training_performed=False,
        scope='Production estimator and critic-unit mathematical checks plus independent '
              'native-game oracle; full learner integration and memory gates run separately.')
    write_json(output/'report.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='New directory for report.json')
    report = run(**vars(parser.parse_args()))
    print('PUBLIC REUSE mathematical preflight: ' + ('PASS' if report['passed'] else 'FAIL'))
    raise SystemExit(0 if report['passed'] else 1)
