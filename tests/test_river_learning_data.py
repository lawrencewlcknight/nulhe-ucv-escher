"""Independent game-theoretic, posterior, partition and failure checks."""
from itertools import product
import pickle
import time

import numpy as np
import pytest
from scipy.optimize import linprog

from hulhe_escher.evaluate import AlwaysCallPolicy
from hulhe_escher.river_learning_data import (EfficientBlueprintTables, build_root, data_settings,
    load_root, make_panel, prepare_root, profile_diagnostics, profile_samples, root_reaches,
    solve_teacher, split_for_family, rebuild_profile_samples)
from hulhe_escher.river_resolving_core import Node, RiverCards, UnsupportedRange
from hulhe_escher.strategic_audit.library import canonical_board

PUBLIC = dict(board=[0, 5, 10, 15, 24], actions=[[1, 1], [1, 1], [1, 1], []])


class ToyCards:
    hands = np.array([[0, 1], [2, 3]])
    ranks = np.array([0, 1])
    def compatible_mass(self, weights):
        return np.full(2, np.sum(weights))
    def showdown(self, weights):
        return np.array([[0., -1.], [1., 0.]]) @ weights


def small_game():
    response = Node((2,), 1, (0, 1), {
        0: Node((2, 0), -4, fold_value=1.),
        1: Node((2, 1), -4, stake=2.),
    })
    root = Node((), 0, (1, 2), {1: Node((1,), -4, stake=1.), 2: response})
    nodes = {(): root, (2,): response}
    return ToyCards(), root, nodes


def test_two_player_cfr_matches_independent_normal_form_minimax():
    cards, root, nodes = small_game()
    reach = np.array([[.4, .6], [.7, .3]])
    plans = list(product((0, 1), repeat=2))
    matrix = np.zeros((4, 4))
    for a, p0 in enumerate(plans):
        for b, p1 in enumerate(plans):
            for h0, h1 in product(range(2), repeat=2):
                showdown = np.sign(h0-h1)
                payoff = showdown if p0[h0] == 0 else 1. if p1[h1] == 0 else 2*showdown
                matrix[a, b] += reach[0, h0]*reach[1, h1]*payoff
    lp = linprog([0.]*4+[-1.], A_ub=np.c_[-matrix.T, np.ones(4)], b_ub=np.zeros(4),
                 A_eq=[[1.]*4+[0.]], b_eq=[1.], bounds=[(0, 1)]*4+[(None, None)], method='highs')
    assert lp.success
    strategy, report = solve_teacher(cards, root, nodes, reach, 1500, average_delay=16)
    exact = profile_diagnostics(cards, root, strategy, reach)
    assert exact['nash_conv_bb'] < .01
    assert exact['values_bb'][0] == pytest.approx(-lp.fun, abs=.01)
    assert set(report['snapshots']) == {'750', '1500'}
    assert report['converged_claim'] is False
    assert report['snapshots']['1500']['nash_conv_bb'] <= report['snapshots']['750']['nash_conv_bb'] + .002
    for path, node in nodes.items():
        np.testing.assert_allclose(strategy[path].sum(1), 1.)
        assert np.all(strategy[path][:, list(set(range(3))-set(node.legal))] == 0)


def test_descendant_beliefs_values_and_node_mass_use_exported_profile():
    cards, root, nodes = small_game()
    reach = np.array([[.4, .6], [.7, .3]])
    strategy = {(): np.array([[0., .8, .2], [0., .25, .75]]),
                (2,): np.array([[.7, .3, 0.], [.1, .9, 0.]])}
    samples, unreachable = profile_samples(cards, root, strategy, reach)
    assert not unreachable
    by_path = {s['path']: s for s in samples}
    downstream = reach.copy()
    downstream[0] *= strategy[()][:, 2]
    expected_mass = downstream[0].sum()
    downstream /= downstream.sum(1, keepdims=True)
    np.testing.assert_allclose(by_path[(2,)]['reach'], downstream)
    assert by_path[(2,)]['node_probability'] == pytest.approx(expected_mass)
    assert by_path[()]['node_probability'] == pytest.approx(1.)
    # Hand-by-hand expectation independently enumerates the opponent and its
    # policy. Opponent actual cards are integrated, not fed into policy inputs.
    for h0 in range(2):
        expected = sum(reach[1, h1]*(strategy[(2,)][h1, 0] +
                          strategy[(2,)][h1, 1]*2*np.sign(h0-h1)) for h1 in range(2))
        assert by_path[(2,)]['values'][0, h0] == pytest.approx(expected)
    assert all(s['pot_scale_bb'] == 2. for s in samples)


def test_zero_reach_nodes_are_recorded_and_not_given_fictitious_targets():
    cards, root, nodes = small_game()
    reach = np.full((2, 2), .5)
    strategy = {(): np.tile([0., 1., 0.], (2, 1)), (2,): np.tile([0., 1., 0.], (2, 1))}
    samples, unreachable = profile_samples(cards, root, strategy, reach)
    assert [s['path'] for s in samples] == [()]
    assert unreachable == [(2,)]


def test_full_hand_root_exploration_and_opponent_floor_respect_actual_likelihoods():
    cards = RiverCards(PUBLIC['board'])
    tables = EfficientBlueprintTables(AlwaysCallPolicy())
    public = dict(PUBLIC, actions=[[2, 1], [1, 1], [1, 1], []])
    with pytest.raises(UnsupportedRange):
        root_reaches(public, tables, cards.hands)
    reach = root_reaches(public, tables, cards.hands, epsilon=.1)
    np.testing.assert_allclose(reach, 1/1081)
    # Only player zero took the impossible raise; smoothing player one cannot
    # invent positive probability for an action the known own policy forbids.
    with pytest.raises(UnsupportedRange):
        root_reaches(public, tables, cards.hands, likelihood_floors=(0., 1e-6))
    smoothed = root_reaches(public, tables, cards.hands, likelihood_floors=(1e-6, 0.))
    np.testing.assert_allclose(smoothed, 1/1081)


def test_panel_is_deterministic_and_locks_suit_canonical_flop_families():
    settings = data_settings({'data': {'seed': 11, 'exploration_probability': .5}}, smoke=True)
    first = make_panel(AlwaysCallPolicy(), settings)
    assert first == make_panel(AlwaysCallPolicy(), settings)
    assert [sum(r['split'] == split for r in first) for split in ('train', 'validation', 'audit')] == [2, 1, 1]
    families = {}
    for row in first:
        assert 'hole' not in row['public'] and len(row['public']['board']) == 5
        family = tuple(row['family'])
        families.setdefault(family, row['split'])
        assert families[family] == row['split']
        assert row['split'] == split_for_family(family, settings)
        assert row['exploratory'] == (row['exploration_epsilon'] > 0)
        rotated = [4*(c//4)+(c+1)%4 for c in row['public']['board'][:3]]
        assert canonical_board(rotated) == family
    assert len({r['id'] for r in first}) == 4


def test_full_hand_smoke_builds_teacher_and_records_failed_root(tmp_path, monkeypatch):
    settings = data_settings({}, smoke=True)
    row = dict(id='root-00000', family=list(canonical_board(PUBLIC['board'][:3])),
               split='train', public=PUBLIC, exploration_epsilon=0., exploratory=False,
               collection_mode='blueprint')
    complete = build_root(row, AlwaysCallPolicy(), settings, time.monotonic()+120)
    assert complete['diagnostics']['status'] == 'COMPLETE', complete['diagnostics']
    assert complete['hands'].shape == (1081, 2)
    assert complete['root_reach'].shape == (2, 1081)
    assert complete['samples']['control'] and complete['samples']['candidate']
    assert complete['diagnostics']['teacher_selected_by_outcomes'] is False
    path = tmp_path/'root.pkl'
    path.write_bytes(pickle.dumps(complete))
    assert load_root(path)['id'] == row['id']
    failed = build_root(row, AlwaysCallPolicy(), settings, time.monotonic()-1)
    assert failed['diagnostics']['status'] == 'FAILED'
    assert 'TimeoutError' in failed['diagnostics']['reason']
    path.write_bytes(pickle.dumps(failed))
    with pytest.raises(ValueError, match='Incomplete'):
        load_root(path)


def test_saved_profile_repair_preserves_teachers_and_rejects_invalid_roots():
    settings = data_settings({}, smoke=True)
    row = dict(id='root-repair', family=list(canonical_board(PUBLIC['board'][:3])),
               split='train', public=PUBLIC, exploration_epsilon=0., exploratory=False,
               collection_mode='blueprint')
    original = build_root(row, AlwaysCallPolicy(), settings, time.monotonic()+120)
    assert original['diagnostics']['status'] == 'COMPLETE'
    original_bytes = pickle.dumps(original)
    repaired = rebuild_profile_samples(original)
    assert pickle.dumps(original) == original_bytes
    for key in ('public', 'root_reach', 'teacher', 'blueprint', 'hands', 'id', 'family', 'split'):
        assert repaired[key] is original[key]
    report = repaired['diagnostics']['sample_support_repair']
    assert report['source_profiles_retained'] and not report['teacher_resolved']
    assert all(not r['removed_paths'] and not r['added_paths'] for r in report['arms'].values())
    bad = dict(original, root_reach=np.zeros_like(original['root_reach']))
    with pytest.raises(UnsupportedRange):
        rebuild_profile_samples(bad)
    profile = {p: q.copy() for p, q in original['teacher'].items()}
    profile[()][0] *= 2
    with pytest.raises(ValueError, match='invalid saved policy'):
        rebuild_profile_samples(dict(original, teacher=profile))
