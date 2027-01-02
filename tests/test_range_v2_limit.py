"""Limit-specific invariants of the P368 Range/DCFR v2 port."""
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
import pytest
import torch

from hulhe_escher import offline_preflop as pf
from hulhe_escher import range_v2_fo2 as match
from hulhe_escher import range_v2_study as study
from hulhe_escher import range_v2_private as cal
from hulhe_escher.combined_checks import fixture, _fingerprint
from hulhe_escher.combined_oracle import CombinedOracle
from hulhe_escher.combined_search import CombinedSearchConfig
from hulhe_escher.offline_continuation import range_features
from hulhe_escher.offline_rollouts import sample_cards, payoffs
from hulhe_escher.range_dcfr_model import Example, Predictor, ResidualNet, features
from hulhe_escher.range_dcfr_search import DiscountedTurn
from hulhe_escher.range_public import PBS, PUBLIC_FEATURE_SIZE, HAND_FEATURE_SIZE
from hulhe_escher.range_search import RangeSearch
from hulhe_escher.range_v2_model import (PredictorV2, RangeNet, initial_styles,
                                          update_styles, size_emission)
from hulhe_escher.search_beliefs import HANDS, HAND_INDEX, public_context
from hulhe_escher.search_game import SearchGame

ROOT = Path(__file__).resolve().parents[1]
INF = float("inf")


class Flat:
    def action_probabilities(self, state):
        legal = state.legal_actions()
        return {a: 1/len(legal) for a in legal}


def flat_rows(pbs):
    legal = np.array([a in pbs.legal for a in range(3)])
    return np.tile(legal / legal.sum(), (len(HANDS), 1))


def model(offsets=None):
    v1 = Predictor(ResidualNet(), 0., [])
    return PredictorV2(RangeNet(), v1, np.full((16, 2), .5), offsets)


def root(game):
    s = game.new_initial_state()
    for i in range(4):
        s.apply_action(i)
    return s


def profile(tree):
    x = tree.mask / tree.mask.sum(1, keepdims=True)
    return np.repeat(x[:, None, :], pf.N, axis=1)


def test_kernel_matches_both_sources_and_packs_explicitly(tmp_path):
    from tools.launch_learning_check import source_archive
    origin = json.loads((ROOT/"hulhe_escher/data/range_v2_origin.json").read_text())
    assert len(origin["archives"]) == 2
    source_archive(ROOT, tmp_path/"src.tar.gz", native_sources=match.NATIVE_SOURCES)
    with tarfile.open(tmp_path/"src.tar.gz") as tar:
        data = tar.extractfile("hulhe_escher/range_dcfr_kernel.cpp").read()
        assert hashlib.sha256(data).hexdigest() == origin["inputs"]["combined_kernel.cpp"]


def test_full_preflop_game_and_deals(tmp_path):
    game = SearchGame()
    t = pf.Tree(game)
    assert t.shape == (8, 169, 3)
    assert len(t.fold) == len(t.paths) == 7
    assert t.flop_bb.tolist() == [1, 2, 3, 4, 2, 3, 4]
    assert np.bincount(pf.LABELS).tolist() == [6]*13 + [4]*78 + [12]*78
    weights, _, counts, _ = pf.deals()
    assert counts.sum() == 1326*1225
    np.testing.assert_allclose(weights, weights.T)
    np.testing.assert_allclose(weights.sum(0), np.bincount(pf.LABELS)/1326)
    cells = np.arange(169*169)
    holes = pf.draw_holes(cells, np.random.default_rng(11))
    assert (np.diff(np.sort(holes), axis=1) > 0).all()
    for seat in (0, 1):
        codes = [pf.LABELS[HAND_INDEX[tuple(h)]] for h in holes[:, 2*seat:2*seat+2]]
        np.testing.assert_array_equal(codes, cells//169 if seat == 0 else cells%169)
    a = profile(t)
    t.save(tmp_path/"pref.npz", a)
    x = t.load(tmp_path/"pref.npz")
    assert not x.flags.writeable
    for path in t.lookup:
        s = root(game)
        for act in path:
            s.apply_action(act)
        rows = t.rows(s.decision_view(), x)
        assert len(rows) == 1326 and set(rows[0]) == set(s.legal_actions())
    a[1, 0] = [1., 0., 0.]
    with pytest.raises(ValueError):
        t.validate(a)


def test_preflop_restricted_best_response_and_holdings():
    t = pf.Tree(SearchGame())
    init = profile(t)
    # Without any betting continuation value, nobody needs to fold.
    v = pf.GameValues(t, np.zeros((7, 169, 169)))
    first = v.audit(init)
    result, checks = pf.solve(v, init, 20, 100, INF, interval=10)
    assert checks[-1]["nashconv_bb"] < min(.002, first["nashconv_bb"])
    np.testing.assert_allclose(v.audit(result)["ev_bb"], [0, 0], atol=.001)
    joint, mass, desc = range_features(t, result)
    assert joint.shape == (7, 169, 169) and desc.shape == (7, 10)
    assert 0 < mass.sum() <= 1.0000001
    holes, runout, signs = sample_cards(np.arange(10), np.random.default_rng(1), 4)
    assert all(len(set(h) | set(b)) == 9 for h, b in zip(holes, runout))
    assert set(signs) <= {-1, 0, 1}
    assert np.all(payoffs(t, np.zeros((169,169)), np.zeros((7,169,169)), 4) == 0)


def numpy_discounted_round(solver):
    # Independent reference using Python tree traversal, exact hidden-card
    # blocking, simultaneous updates for both seats, and 48 public outcomes.
    own = solver._kernel(solver.board).valid.astype(float)
    updates, frozen = {}, {}
    for card in sorted(solver.board_counts):
        for seat in (0, 1):
            pending = {}
            solver._walk(solver.root, seat, own, solver.reach[1-seat], frozen, card, pending)
            for key, (r, a) in pending.items():
                if key not in updates:
                    updates[key] = [r/48, a/48]
                else:
                    updates[key][0] += r/48
                    updates[key][1] += a/48
    old = solver.iterations**1.5
    solver.iterations += 1
    for key, (r, a) in updates.items():
        node = solver.nodes[key]
        node.regrets *= np.where(node.regrets > 0, old/(1+old), .5)
        node.regrets += r
        node.strategy_sum += max(0, solver.iterations-solver.average_delay)**2 * a


def test_native_discounted_matches_python_full_tree_and_atomicity():
    game = SearchGame()
    s = fixture(game, "turn_open")
    for _ in range(4):
        s.apply_action(2)
    args = game, s, np.random.default_rng(34).uniform(.1, 1., (2,1326)), CombinedOracle(Flat(), 5000)
    ref = RangeSearch(*args, average_delay=1)
    native = DiscountedTurn(*args, threads=2, average_delay=1)
    try:
        for n in range(1, 4):
            numpy_discounted_round(ref)
            native.advance(1)
            assert native.iterations == n and len(native.board_counts) == 48
            assert set(native.board_counts.values()) == {n}
            assert set(native.nodes) == set(ref.nodes)
            for k, node in native.nodes.items():
                for field in ("regrets", "strategy_sum"):
                    np.testing.assert_allclose(getattr(node, field), getattr(ref.nodes[k], field),
                                               atol=1e-9, rtol=1e-9)
        before = _fingerprint(native)
        native._abort_after_card = 48
        assert native.advance(1)["stopped_reason"] == "deadline"
        assert native.iterations == 3 and before == _fingerprint(native)
    finally:
        native.close()


def test_offline_policy_commitments_and_frozen_flop():
    game = SearchGame()
    t = pf.Tree(game)
    a = profile(t)
    a[0, 0] = [0., 1., 0.]
    p = match.TimedOfflinePolicy(game, Flat(), CombinedSearchConfig(), model(), t, a)
    s = root(game)
    key = public_context(s.decision_view())
    assert p.action_probabilities(s) == {0:0., 1:1., 2:0.}
    assert len(p.beliefs.committed_policies[key]) == 1326
    np.testing.assert_array_equal(p.beliefs.likelihood(s.decision_view(), 1), a[0, pf.LABELS, 1])
    for act in (1, 1, 4, 5, 6, 1):
        s.apply_action(act)
    assert p.action_probabilities(s) == Flat().action_probabilities(s)
    p.beliefs.at(s.decision_view())
    assert len(p.beliefs.updates) == 2
    p.beliefs.at(s.decision_view())
    assert len(p.beliefs.updates) == 2
    p.reset_hand()
    assert not p.beliefs.updates and not p.beliefs.own_contexts


@pytest.mark.parametrize("name", ("turn_open","river_facing_raise"))
def test_six_style_model_legal_blocker_probabilities_and_freeze(name, tmp_path):
    game = SearchGame()
    state = fixture(game, name)
    pbs = PBS.from_state(state)
    prior = flat_rows(pbs)
    public, hand, _, mass = features(pbs, prior)
    assert public.shape == (PUBLIC_FEATURE_SIZE,) and hand.shape == (1326, HAND_FEATURE_SIZE+12)
    assert not mass[~pbs.valid].any() and np.isclose(mass.sum(), 1.)
    example = Example(9, pbs, prior, prior, HAND_INDEX[state.decision_view().hole_cards])
    example.save(tmp_path/"ex.npz")
    loaded = Example.load(tmp_path/"ex.npz")
    assert pbs.public_key == loaded.pbs.public_key
    general = model()
    general.save(tmp_path/"general.npz")
    general = PredictorV2.load(tmp_path/"general.npz", general.v1)
    with pytest.raises(ValueError):
        PredictorV2.load(tmp_path/"general.npz", general.v1, private=True)
    styles = initial_styles()
    rows, experts, _ = general.forecast(pbs, prior, styles)
    assert experts.shape == (1326,6,3)
    np.testing.assert_allclose(rows.sum(1), 1., atol=1e-6)
    assert not rows[:, [a not in pbs.legal for a in range(3)]].any()
    for action in pbs.legal:
        obs = size_emission(pbs, action)
        np.testing.assert_array_equal(obs, np.eye(3)[action])
        updated = update_styles(styles, experts, obs)
        np.testing.assert_allclose(updated.sum(1), 1.)
    with pytest.raises(ValueError):
        size_emission(pbs, 99)
    same = PredictorV2(general.net, general.v1, general.weights, np.zeros((16,2,3)))
    np.testing.assert_array_equal(same.forecast(pbs, prior, styles)[0], rows)


def test_private_likelihood_integrates_one_fixed_hand_including_no_moves():
    a = np.array([[.9,.1,0.],[.1,.9,0.],[.9,.1,0.]], dtype="f")
    choice = (a, np.zeros(3, dtype="f"), 0, np.array([1.,0.,0.], dtype="f"))
    mask = np.array([True, True, False])
    obs = [([choice,choice],mask), ([],mask)]
    scores = cal.log_evidence(obs, torch.zeros(16, 2, 3))
    np.testing.assert_allclose(scores.numpy(), [np.log((.9**2+.1**2)/2), 0], atol=1e-6)
    assert torch.isfinite(cal.fit_offsets(obs, INF, epochs=1)).all()


def test_calibration_prefix_has_no_future_board_or_actual_private_deal():
    game = SearchGame()
    a = cal.Observation(1, (19,20), (5,7,9,11,24), (1,1)*4)
    b = cal.Observation(1, (31,32), (5,7,9,0,1), (1,1)*4)
    left = list(cal.opponent_moves(game, a))
    right = list(cal.opponent_moves(game, b))
    assert left[:2] == right[:2]
    assert [len(v.board_cards) for v, _ in left] == [0,3,4,5]
    assert set(vars(cal.collect_hand(game, Flat(), Flat(), 1))) == {"hero","hole","board","actions"}
    with pytest.raises(ValueError):
        list(cal.opponent_moves(game, cal.Observation(1,(5,8),(),(1,))))
    assert cal.CALIBRATION_SEED != match.REPLICATION_SEED


def test_paired_report_requires_same_ids_averages_within_deal():
    def make(arm, delta):
        return [dict(group_id=i, seed=match.REPLICATION_SEED, legs=[i%3+delta,-1],
                     decisions=[], arm=arm, calibrated=(arm=="specialist")) for i in range(match.GROUPS)]
    general, specialist, control = (make(a, x) for a,x in
                                    (("general",1),("specialist",2),("combined",0)))
    result = match.comparison(general, specialist[::-1], control)
    assert result["independent_deals"] == 2000 and result["hands_per_arm"] == 4000
    for key in ("general_minus_combined","specialist_minus_general"):
        assert result["results"][key]["bb_per_100"] == 50
    with pytest.raises(ValueError):
        match.comparison(general, specialist[:-1])
    with pytest.raises(ValueError):
        match.comparison(general, specialist[1:]+specialist[1:2])


def test_both_training_paths_and_disjoint_splits(tmp_path):
    from hulhe_escher.range_dcfr_model import train
    game = SearchGame()
    examples, deals = [], []
    for i in range(10):
        state = game.new_initial_state()
        for a in (0,1,2,3,1,1,4,5,6,1,1,7+i):
            state.apply_action(a)
        pbs = PBS.from_state(state)
        prior = flat_rows(pbs)
        target = study.behavioural_rows("aggressive", pbs, prior)
        x = Example(i, pbs, prior, target, HAND_INDEX[state.decision_view().hole_cards])
        x.save(tmp_path/f"deal-{i}-0.npz")
        examples.append(x)
        deals.append(dict(index=i, records=[dict(style="aggressive", action=1, street=2)]))
    v1, report = train(examples, INF, epochs=1)
    assert np.isfinite(report["loss"]).all()
    assert not set(report["training_ids"]) & set(report["calibration_ids"])
    v1.save(tmp_path/"v1.npz")
    net, metrics = study.train_net(tmp_path, deals, INF, epochs=1)
    assert metrics["optimized_positions"] == 8
    learner = PredictorV2(net, Predictor.load(tmp_path/"v1.npz"), np.zeros((16, 2)))
    tune = study.evaluate(tmp_path, deals, learner, "tune", INF)
    assert np.sum(tune["counts"]) == 1
    assert study.evaluate(tmp_path, deals, learner, "test", INF)["overall"]["positions"] == 1


def test_matched_candidate_plays_both_seats_and_enforces_arm_boundary():
    game = SearchGame()
    tree = pf.Tree(game)
    a = profile(tree)
    a[0] = [1, 0, 0]

    class Fold:
        def action_probabilities(self, state):
            assert 0 in state.legal_actions()
            return {i: float(i == 0) for i in state.legal_actions()}

    agents = [model(), model(np.ones((16, 2, 3)))]
    for arm, p in zip(match.ARMS, agents):
        for group_id in (10, 2000, 5999):
            row = match.candidate_group(game, Flat(), Fold(), 8, arm, group_id,
                                        tree=tree, profile=a, predictor=p)
            assert row["group_id"] == group_id
            assert row["legs"] == [-.5, .5] and row["preflop"] == 1
            assert row["seed"] == match.REPLICATION_SEED and row["updated_ranges"] == 0
        with pytest.raises(ValueError, match="registered sample"):
            match.candidate_group(game, Flat(), Fold(), 8, arm, 6000,
                                  tree=tree, profile=a, predictor=p)
    with pytest.raises(ValueError):
        match.candidate_group(game, Flat(), Fold(), 8, "general", 0,
                              tree=tree, profile=a, predictor=agents[-1])
    with pytest.raises(ValueError, match="eight threads"):
        match.candidate_group(game, Flat(), Fold(), 12, "general", 0,
                              tree=tree, profile=a, predictor=agents[0])


def test_private_study_freezes_before_audit(tmp_path, monkeypatch):
    monkeypatch.setattr(cal, "FIT", 2)
    monkeypatch.setattr(cal, "TUNE", 1)
    monkeypatch.setattr(cal, "HOLDOUT", 1)
    def records():
        for i in range(4):
            if i == 3:
                assert (tmp_path/"specialist.npz").exists()
            yield i, cal.Observation(i%2, (22,23), (), (0,))
    baseline = model()
    report = cal.private_study(tmp_path, SearchGame(), Flat(), baseline, records())
    assert baseline.offsets is None and np.isfinite(report["mean_gain_nats_per_hand"])
    assert report["held_out_hands"] == 1
