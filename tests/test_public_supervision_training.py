"""Real Wide-model collection, native encodings, exact scratch and recovery."""
from copy import deepcopy
import time

import numpy as np
import pytest
import torch

from hulhe_escher.config import make_solver
from hulhe_escher.game import HULHE_GAME_NAME
from hulhe_escher.public_supervision_config import configuration
from hulhe_escher.public_supervision_training import (
    CollectionPolicy, PublicCollector, PublicScratch, install_public_scratch,
)
from hulhe_escher.rebel_public import PublicBeliefState
from hulhe_escher.search_beliefs import HANDS, HAND_INDEX, rebuild_public
from hulhe_escher.search_game import SearchGame
from unbiased_escher.grouped_parallel_solver import StructuredGroupedTraversalWorker
from unbiased_escher.parallel_solver import ParallelUnbiasedControlVariateEscher


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def decision(street=0, holes=(48, 49, 0, 1)):
    state = SearchGame().new_initial_state()
    for card in holes:
        state.apply_action(card)
    board = iter((12, 17, 22, 27, 32))
    for index in range(street):
        state.apply_action(1)
        state.apply_action(1)
        for _ in range(3 if index == 0 else 1):
            state.apply_action(next(board))
    return state


@pytest.fixture(scope="module")
def solver():
    torch.set_num_threads(1)
    return make_solver(configuration(True), seed=431)


class ConstantScores(torch.nn.Module):
    def __init__(self, scores):
        super().__init__()
        self.register_buffer("scores", torch.tensor(scores, dtype=torch.float32))

    def forward(self, values):
        return self.scores if values.ndim == 1 else self.scores.expand(len(values), -1)


@pytest.mark.parametrize("scores", [(-3., -2., -5.), (-1., -1., -5.),
                                    (0., 0., 0.), (2., 3., 5.)])
def test_collection_policy_matches_production_signed_regret_matching(solver, monkeypatch, scores):
    state = decision()
    pbs = PublicBeliefState.from_state(state)
    trainer = solver.regret_trainers[pbs.actor]
    monkeypatch.setattr(trainer, "model", ConstantScores(scores))
    actual = CollectionPolicy(solver)(pbs)
    expected = trainer.get_policy(state._native, solver.num_iteration)
    hid = HAND_INDEX[tuple(sorted(state.decision_view().hole_cards))]
    expected = np.asarray(expected, dtype=np.float64)
    expected /= expected.sum()
    np.testing.assert_array_equal(actual[hid], expected)
    np.testing.assert_allclose(actual[pbs.valid_hands], np.broadcast_to(expected, (1326, 3)), atol=1e-15)


def test_collection_feature_rows_match_native_encoder_without_other_hand_leakage(solver):
    first, second = decision(2), decision(2, holes=(40, 41, 0, 1))
    public = PublicBeliefState.from_state(first)
    collector = CollectionPolicy(solver)
    ids, features = collector.features(public)
    same_ids, same_features = collector.features(PublicBeliefState.from_state(second))
    np.testing.assert_array_equal(ids, same_ids)
    np.testing.assert_array_equal(features, same_features)
    for index in (0, len(ids)//2, len(ids)-1):
        own = HANDS[ids[index]]
        excluded = set(own + public.board)
        other = tuple(c for c in range(52) if c not in excluded)[:2]
        holes = (own, other) if public.actor == 0 else (other, own)
        native = rebuild_public(first.get_game(), public.public_history, public.board, holes)._native
        expected = solver.feature_encoder.information_state(native, public.actor)
        np.testing.assert_array_equal(features[index], expected)
        # Critic features must retain both legal private hands, whereas policy
        # features above must be independent of the actual opposing holding.
        history = solver.feature_encoder.full_state(native)
        assert history.shape == (solver.feature_encoder.full_state_size,)
        assert np.isfinite(history).all()


def test_zero_own_reach_removes_policy_mass_but_not_regret_counterfactuals(solver):
    old_regrets = [t.buffer for t in solver.regret_trainers]
    old_policy = solver.ave_policy_trainer.buffer
    try:
        for trainer in solver.regret_trainers:
            trainer.buffer = PublicScratch(solver.infostate_size, 5000)
        solver.ave_policy_trainer.buffer = PublicScratch(solver.infostate_size, 5000, weighted=True)
        pbs = PublicBeliefState.from_state(decision(3))
        reach = np.ones((2, len(HANDS))) * pbs.valid_hands
        reach[pbs.actor] = 0
        collector = PublicCollector(solver, pbs.actor, np.random.default_rng(72))
        pi = collector.policy(pbs)
        delta = np.zeros((len(HANDS), 3))
        delta[pbs.valid_hands, list(pbs.legal)[0]] = .5
        collector.record(pbs, pi, reach, delta)
        assert len(solver.regret_trainers[pbs.actor].buffer) == 1081
        collector.hero = 1-pbs.actor
        before = solver._architecture_stats["public_zero_own_reach_rows"]
        collector.record(pbs, pi, reach)
        assert len(solver.ave_policy_trainer.buffer) == 0
        assert solver._architecture_stats["public_zero_own_reach_rows"] - before == 1081
        reach[pbs.actor, pbs.valid_hands] = .125
        collector.record(pbs, pi, reach)
        np.testing.assert_array_equal(solver.ave_policy_trainer.buffer.sample_weight_buf[:1081], .125)
    finally:
        for trainer, buffer in zip(solver.regret_trainers, old_regrets, strict=True):
            trainer.buffer = buffer
        solver.ave_policy_trainer.buffer = old_policy


def _worker_kwargs(config):
    remove = {"cache_frozen_critic_targets", "max_num_iterations", "preserve_evaluation_rng",
              "evaluate_initial_policy", "early_evaluation_node_thresholds"}
    return {key: value for key, value in config.items() if key not in remove}


def _same(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left: _same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True): _same(a, b)
    elif torch.is_tensor(left):
        torch.testing.assert_close(left, right, rtol=0., atol=0.)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    else:
        assert left == right


def test_real_worker_scratch_and_restored_collection_are_exact(solver):
    snapshot = ParallelUnbiasedControlVariateEscher._inference_snapshot(solver)
    worker = StructuredGroupedTraversalWorker(HULHE_GAME_NAME, _worker_kwargs(configuration(True)), 55, 1)
    assert isinstance(worker._solver.regret_trainers[0].buffer, PublicScratch)
    assert worker._solver.regret_trainers[0].buffer is worker._solver.regret_trainers[1].buffer
    saved = deepcopy(worker.continuation_state())
    expected = worker.collect(1, 0, 1, snapshot, 1, 1)
    worker.restore_continuation_state(saved)
    actual = worker.collect(1, 0, 1, snapshot, 1, 2)
    for key in ("regret", "average_policy", "q_folds", "calibration", "nodes_touched"):
        _same(expected[key], actual[key])
    assert "sample_weights" in actual["average_policy"]
    assert actual["regret"]["infostates"].shape[1] == solver.infostate_size
    assert len(actual["regret"]["iterations"]) == actual["architecture_stats"]["public_regret_rows"]
    assert len(actual["average_policy"]["iterations"]) == actual["architecture_stats"]["public_policy_rows"]
    for key in expected["architecture_stats"]:
        if not key.endswith("seconds"):
            _same(expected["architecture_stats"][key], actual["architecture_stats"][key])
    assert np.isfinite(actual["regret"]["values"]).all()


def test_complete_real_wide_public_episode_streams_every_target_without_scratch_loss(solver, record_property):
    old_regrets = [t.buffer for t in solver.regret_trainers]
    old_policy = solver.ave_policy_trainer.buffer
    original_models = [deepcopy(t.model.state_dict()) for t in solver.regret_trainers]
    try:
        # Keep actual Wide modules and all production inference operations, but
        # make their fixed strategy exactly uniform so every branch has reach.
        with torch.no_grad():
            for trainer in solver.regret_trainers:
                for parameter in trainer.model.parameters(): parameter.zero_()
        regret = PublicScratch(solver.infostate_size, 180000)
        for trainer in solver.regret_trainers:
            trainer.buffer = regret
        solver.ave_policy_trainer.buffer = PublicScratch(solver.infostate_size, 180000, weighted=True)
        solver._reset_architecture_diagnostics()
        class CheckCallPrefix:
            """Select one valid public-proposal outcome, keeping genuine card RNG."""
            def __init__(self): self.rng = np.random.default_rng(72)
            def choice(self, choices, size=None, **kwargs):
                if size is None and isinstance(choices, tuple) and set(choices) <= {0, 1, 2}:
                    return 1
                return self.rng.choice(choices, size=size, **kwargs)
        collector = PublicCollector(solver, 0, CheckCallPrefix())
        started = time.perf_counter()
        result = collector.run()
        elapsed = time.perf_counter() - started
        record_property("complete_public_episode_seconds", elapsed)
        print(f"complete Wide public episode: {elapsed:.3f}s, {len(regret)} regret rows", flush=True)
        stats = solver._architecture_stats
        assert stats["public_sampled_decisions"] == 4
        assert solver._minimum_sample_probability == 1./3.
        assert stats["public_dense_roots"] == 1
        assert stats["public_dense_decisions"] == 100
        assert stats["public_tree_nodes"] == 270
        assert stats["public_turn_rows"] + stats["public_river_rows"] == 108570
        assert len(regret) == stats["public_regret_rows"]
        assert len(solver.ave_policy_trainer.buffer) == stats["public_policy_rows"]
        assert len(regret) > 40000
        assert np.isfinite(result).all()
        assert np.isfinite(regret.q_value_buf[:len(regret)]).all()
        assert np.any(np.abs(regret.q_value_buf[:len(regret)]) > 0)
        weights = solver.ave_policy_trainer.buffer.sample_weight_buf[:len(solver.ave_policy_trainer.buffer)]
        assert weights.min() > 0 and weights.min() < weights.max()
        assert all(parameter.requires_grad for trainer in solver.regret_trainers
                   for parameter in trainer.model.parameters())
    finally:
        for trainer, buffer in zip(solver.regret_trainers, old_regrets, strict=True):
            trainer.buffer = buffer
        for trainer, model in zip(solver.regret_trainers, original_models, strict=True):
            trainer.model.load_state_dict(model)
        solver.ave_policy_trainer.buffer = old_policy


def test_scratch_append_preserves_nonuniform_weights_and_rejects_overflow_atomically():
    scratch = PublicScratch(2, 5, weighted=True)
    def payload(weights):
        n = len(weights)
        return dict(infostates=np.arange(n*2).reshape(n, 2), values=np.ones((n, 3)),
                    legal_masks=np.ones((n, 3)), iterations=np.full((n, 1), 7),
                    sample_weights=np.asarray(weights))
    scratch.add_batch(payload([.01, .4, .03]))
    scratch.add_batch(payload([.9, .15]))
    np.testing.assert_array_equal(scratch.sample_weight_buf[:5], [.01, .4, .03, .9, .15])
    previous = scratch.infostate_buf.copy()
    with pytest.raises(RuntimeError, match="no truncated replay"):
        scratch.add_batch(payload([.5]))
    assert len(scratch) == 5
    np.testing.assert_array_equal(scratch.infostate_buf, previous)
