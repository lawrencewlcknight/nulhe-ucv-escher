"""Root-vector supervision, persistent UCV prior, and exact learner resume."""
from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest
import torch
from torch import nn

from hulhe_escher.rebel_networks import (
    FrozenRebelModels, PublicRootReplay, RangePolicyNetwork, RangeValueNetwork, RebelLearner,
)
from hulhe_escher.rebel_public import (
    FEATURE_SIZE, HANDS, HAND_INDEX, NUM_HANDS, PublicBeliefState, encode_public,
)
from hulhe_escher.search_game import SearchGame


@pytest.fixture(autouse=True)
def one_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def fixture_pbs(seed=1):
    state = SearchGame().new_initial_state()
    for card in (48, 49, 50, 51):
        state.apply_action(card)
    return PublicBeliefState.from_state(state, np.random.default_rng(seed).random((2, NUM_HANDS)))


def fixture_prior(pbs):
    prior = np.zeros((NUM_HANDS, 3), dtype=np.float32)
    prior[:, pbs.legal] = np.array((.1, .3, .6))[:len(pbs.legal)]
    prior /= prior.sum(1, keepdims=True)
    return prior


def test_dense_full_range_networks_paper_six_layer_1536_gelu_layernorm_architecture():
    features = torch.zeros((2, FEATURE_SIZE))
    priors = torch.ones((2, NUM_HANDS, 3))/3
    # Inspect the full production architecture one model at a time.
    for factory, output_size, shape in ((RangeValueNetwork, 2652, (2, 2, NUM_HANDS)),
                                        (RangePolicyNetwork, 3978, (2, NUM_HANDS, 3))):
        model = factory()
        assert [layer.out_features for layer in model.net if isinstance(layer, nn.Linear)] == [1536]*6 + [output_size]
        assert sum(isinstance(layer, nn.GELU) for layer in model.net) == 6
        assert sum(isinstance(layer, nn.LayerNorm) for layer in model.net) == 6
        assert not any(isinstance(layer, nn.ReLU) for layer in model.net)
        with torch.inference_mode():
            output = model(features) if factory is RangeValueNetwork else model(features, priors)
            assert output.shape == shape
            assert torch.count_nonzero(output) == 0
        del model, output
    value, policy = RangeValueNetwork(32, 2), RangePolicyNetwork(32, 2)
    assert not ({id(p) for p in value.parameters()} & {id(p) for p in policy.parameters()})
    assert policy.net[0].in_features == FEATURE_SIZE + 3*NUM_HANDS


def test_random_value_initialization_has_active_hidden_and_layernorm_gradients():
    learner = RebelLearner(width=32, depth=2, zero_value_output=False)
    pbs = fixture_pbs()
    assert np.any(learner.values(pbs) != 0)
    learner.add_value(pbs, np.ones((2, NUM_HANDS)))
    learner.train_values(1)
    first = learner.value_model.net[0]
    normalizer = learner.value_model.net[2]
    assert first.weight.grad is not None and torch.count_nonzero(first.weight.grad) > 0
    assert isinstance(normalizer, nn.LayerNorm)
    assert normalizer.weight.grad is not None and torch.count_nonzero(normalizer.weight.grad) > 0


def test_initial_policy_uses_smoothed_complete_ucv_prior_and_value_ignores_it():
    learner = RebelLearner(width=32, depth=2)
    pbs = fixture_pbs()
    prior = fixture_prior(pbs)
    first = learner.policy(pbs, prior)
    reference = .99*prior + .01/3
    np.testing.assert_allclose(first, reference, rtol=1e-6, atol=1e-7)
    different = prior[:, ::-1].copy()
    np.testing.assert_allclose(learner.policy(pbs, different), .99*different + .01/3, atol=1e-7)
    np.testing.assert_array_equal(learner.values(pbs), 0)
    prior[:, 0] = 0
    prior /= prior.sum(1, keepdims=True)
    assert (learner.policy(pbs, prior) > 0).all()


def test_value_supervises_zero_own_reach_using_opponent_compatibility():
    pbs = fixture_pbs()
    reach = np.zeros((2, NUM_HANDS))
    reach[0, HAND_INDEX[(48, 49)]] = 1
    reach[1, HAND_INDEX[(0, 1)]] = 1
    pbs = pbs.with_reach(reach)
    learner = RebelLearner(width=32, depth=2, replay_capacity=4)
    target = np.zeros((2, NUM_HANDS), dtype=np.float32)
    index = HAND_INDEX[(4, 5)]
    target[0, index] = 3
    learner.add_value(pbs, target)
    record = learner.value_replay.records[-1]
    encoding = encode_public(pbs, canonicalize=learner.canonicalize)
    weights = encoding.original(record['weights'])
    assert pbs.reach[0, index] == 0 and weights[0, index] == 1
    assert weights[0, HAND_INDEX[(0, 2)]] == 0
    before_policy = {name: parameter.clone() for name, parameter in learner.policy_model.state_dict().items()}
    assert learner.train_values(1) > 0
    assert learner.values(pbs)[0, index] > 0
    for name, tensor in learner.policy_model.state_dict().items():
        torch.testing.assert_close(tensor, before_policy[name], rtol=0, atol=0)


def test_value_huber_and_policy_probability_mse_losses_are_exact():
    learner = RebelLearner(width=32, depth=2)
    pbs = fixture_pbs()
    learner.add_value(pbs, np.full((2, NUM_HANDS), 3, dtype=np.float32))
    assert learner.train_values(1) == pytest.approx(2.5)
    prior = fixture_prior(pbs)
    target = np.zeros_like(prior)
    target[:, 1] = 1
    learner.add_policy(pbs, target, prior)
    expected = np.mean((.99*prior[0] + .01/3 - target[0])**2)
    assert learner.train_policy(1) == pytest.approx(float(expected), rel=1e-6)


def test_replay_is_root_fifo_fixed_float32_and_immutable():
    replay = PublicRootReplay(2)
    for value in range(3):
        replay.append(dict(feature=np.full((2, 5), value, dtype=np.float64)))
    assert len(replay) == 2 and replay.total_added == 3
    assert replay.records[0]['feature'][0, 0] == 1
    assert replay.records[0]['feature'].dtype == np.float32
    assert not replay.records[0]['feature'].flags.writeable
    assert replay.sample(2, np.random.default_rng(3))['feature'].shape == (2, 2, 5)
    with pytest.raises(ValueError, match='same named, fixed-shape'):
        replay.append(dict(feature=np.zeros(4)))


def test_exact_resume_includes_models_optimizer_moments_fifo_counters_rng(tmp_path):
    learner = RebelLearner(width=32, depth=2, replay_capacity=4, seed=31, prior_uniform_mix=.025)
    for seed in range(6):
        pbs = fixture_pbs(seed)
        prior = fixture_prior(pbs)
        learner.add_value(pbs, np.full((2, NUM_HANDS), seed/5, dtype=np.float32))
        learner.add_policy(pbs, prior[:, ::-1].copy(), prior)
    learner.train_values(3)
    learner.train_policy(3)
    path = tmp_path/'learner.pt'
    learner.save(path)
    resumed = RebelLearner.load(path)
    assert resumed.prior_uniform_mix == learner.prior_uniform_mix == .025
    assert resumed.value_replay.total_added == 6 and len(resumed.value_replay) == 4
    assert resumed.value_steps == resumed.policy_steps == 1
    assert resumed.value_optimizer.state and resumed.policy_optimizer.state
    for _ in range(3):
        assert learner.train_values(3) == resumed.train_values(3)
        assert learner.train_policy(3) == resumed.train_policy(3)
    for name in ('value_model', 'policy_model'):
        for key, tensor in getattr(learner, name).state_dict().items():
            torch.testing.assert_close(tensor, getattr(resumed, name).state_dict()[key], rtol=0, atol=0)
    assert learner.rng.bit_generator.state == resumed.rng.bit_generator.state
    assert learner.value_steps == resumed.value_steps == 4


@pytest.mark.parametrize('canonicalize', [False, True])
def test_frozen_snapshot_stays_fixed_and_exports_no_training_state(canonicalize):
    learner = RebelLearner(width=32, depth=2, canonicalize=canonicalize, prior_uniform_mix=.025)
    pbs = fixture_pbs()
    snapshot = learner.frozen_models()
    before = snapshot.values(pbs)
    learner.add_value(pbs, np.ones((2, NUM_HANDS)))
    learner.train_values(1)
    np.testing.assert_array_equal(snapshot.values(pbs), before)
    assert not np.array_equal(learner.values(pbs), before)
    state = snapshot.state_dict()
    assert 'value_replay' not in state and 'value_optimizer' not in state
    loaded = FrozenRebelModels.from_state_dict(state)
    assert state['canonicalize'] == loaded.canonicalize == canonicalize
    assert state['prior_uniform_mix'] == loaded.prior_uniform_mix == snapshot.prior_uniform_mix == .025
    np.testing.assert_array_equal(loaded.values(pbs), snapshot.values(pbs))
    np.testing.assert_array_equal(loaded.policy(pbs, fixture_prior(pbs)), snapshot.policy(pbs, fixture_prior(pbs)))
    assert not any(parameter.requires_grad for parameter in loaded.value_model.parameters())


def test_many_values_matches_individual_full_hand_predictions():
    learner = RebelLearner(width=32, depth=2)
    pbss = [fixture_pbs(seed) for seed in range(4)]
    for pbs in pbss:
        learner.add_value(pbs, np.ones((2, NUM_HANDS), dtype=np.float32))
    learner.train_values(4)
    learner.train_values(4)
    frozen = learner.frozen_models()
    actual = frozen.many_values(pbss)
    assert actual.shape == (4, 2, NUM_HANDS)
    np.testing.assert_allclose(actual, np.stack([frozen.values(pbs) for pbs in pbss]), rtol=1e-6, atol=1e-8)
    assert frozen.many_values([]).shape == (0, 2, NUM_HANDS)


def test_trained_predictions_follow_joint_suit_permutation():
    pbs = fixture_pbs()
    learner = RebelLearner(width=32, depth=2, canonicalize=True)
    target = np.random.default_rng(12).normal(size=(2, NUM_HANDS)).astype(np.float32)
    learner.add_value(pbs, target)
    learner.train_values(1)
    prior = fixture_prior(pbs)
    learner.add_policy(pbs, prior[:, ::-1].copy(), prior)
    learner.train_policy(1)
    suits = np.array((1, 3, 0, 2))
    mapping = 4*(np.arange(52)//4)+suits[np.arange(52)%4]
    hand_map = np.array([HAND_INDEX[tuple(sorted(mapping[list(hand)]))] for hand in HANDS])
    reach = np.empty_like(pbs.reach)
    reach[:, hand_map] = pbs.reach
    permuted = replace(pbs, reach=reach)
    permuted_prior = np.empty_like(prior)
    permuted_prior[hand_map] = prior
    np.testing.assert_allclose(learner.values(permuted)[:, hand_map], learner.values(pbs), atol=1e-8)
    np.testing.assert_allclose(learner.policy(permuted, permuted_prior)[hand_map], learner.policy(pbs, prior), atol=1e-8)


def test_default_learner_keeps_all_1326_outputs_distinct_without_suit_merging():
    pbs = fixture_pbs().with_reach(np.ones((2, NUM_HANDS)))
    learner = RebelLearner(width=32, depth=2)
    assert learner.canonicalize is False
    target = np.zeros((2, NUM_HANDS), dtype=np.float32)
    original, suit_equivalent = HAND_INDEX[(0, 1)], HAND_INDEX[(2, 3)]
    target[0, original] = 1
    learner.add_value(pbs, target)
    record = learner.value_replay.records[-1]
    np.testing.assert_array_equal(record['orbits'], np.arange(NUM_HANDS))
    learner.train_values(1)
    values = learner.values(pbs)
    assert values[0, original] > 0
    assert values[0, suit_equivalent] == 0


def test_raw_feature_trained_policy_and_values_are_invariant_to_flop_deal_order():
    state = SearchGame().new_initial_state()
    for card in (48, 49, 50, 51):
        state.apply_action(card)
    state.apply_action(1)
    state.apply_action(1)
    for card in (10, 5, 0):
        state.apply_action(card)
    pbs = PublicBeliefState.from_state(state)
    learner = RebelLearner(width=32, depth=2, zero_value_output=False)
    prior = fixture_prior(pbs)
    target = np.zeros_like(prior)
    target[:, pbs.legal[-1]] = 1
    learner.add_value(pbs, np.ones((2, NUM_HANDS), dtype=np.float32))
    learner.add_policy(pbs, target, prior)
    learner.train_values(1)
    learner.train_policy(1)
    expected_values = learner.values(pbs)
    expected_policy = learner.policy(pbs, prior)
    for flop in permutations(pbs.board):
        same_public_observation = replace(pbs, board=flop)
        np.testing.assert_array_equal(learner.values(same_public_observation), expected_values)
        np.testing.assert_array_equal(learner.policy(same_public_observation, prior), expected_policy)
        np.testing.assert_array_equal(encode_public(same_public_observation, canonicalize=False).to_canonical,
                                      np.arange(NUM_HANDS))


def test_probability_mse_can_revive_zero_prior_actions_without_changing_raw_prior_replay():
    pbs = fixture_pbs().with_reach(np.ones((2, NUM_HANDS)))
    learner = RebelLearner(width=32, depth=2, learning_rate=.0003, replay_capacity=1, seed=112)
    prior = np.zeros((NUM_HANDS, 3), dtype=np.float32)
    prior[:, 1] = 1
    target = np.zeros_like(prior)
    target[:, 2] = 1
    learner.add_policy(pbs, target, prior)
    np.testing.assert_array_equal(learner.policy_replay.records[-1]['prior'], prior)
    before = learner.policy(pbs, prior)[:, 2].mean()
    first_loss = learner.train_policy(1)
    gradients = learner.policy_model.net[-1].bias.grad.reshape(NUM_HANDS, 3)
    assert gradients[:, 2].abs().mean() > 1e-7
    for _ in range(99):
        last_loss = learner.train_policy(1)
    after = learner.policy(pbs, prior)[:, 2].mean()
    assert before == pytest.approx(.01/3, rel=1e-6)
    assert after > 5*before
    assert last_loss < first_loss-.01


def test_log_reference_smoothing_preserves_illegal_zeros_without_imposing_output_floor():
    state = fixture_pbs().public_state()
    state.apply_action(1)
    pbs = PublicBeliefState.from_state(state)
    assert pbs.legal == (1, 2)
    learner = RebelLearner(width=32, depth=2)
    prior = np.zeros((NUM_HANDS, 3), dtype=np.float32)
    prior[:, 1] = 1
    initial = learner.policy(pbs, prior)
    np.testing.assert_allclose(initial[:, 1], .995, atol=1e-7)
    np.testing.assert_allclose(initial[:, 2], .005, atol=1e-7)
    assert not initial[:, 0].any()
    with torch.no_grad():
        learner.policy_model.net[-1].bias.reshape(NUM_HANDS, 3)[:, 2] = -20
    learned = learner.policy(pbs, prior)
    assert not learned[:, 0].any()
    assert (learned[:, 2] < .005*1e-6).all()
    np.testing.assert_allclose(learned.sum(1), 1)


@pytest.mark.parametrize('mixture', [0., -.01, 1.1, np.nan, np.inf])
def test_log_reference_requires_a_positive_valid_uniform_mixture(mixture):
    with pytest.raises(ValueError, match='prior uniform mixture'):
        RebelLearner(width=32, depth=2, prior_uniform_mix=mixture)


def test_checkpoint_rejects_old_schema_and_invalid_serialized_prior_mixture():
    learner = RebelLearner(width=32, depth=2)
    full = learner.state_dict()
    with pytest.raises(ValueError, match='schema/configuration'):
        learner.load_state_dict(dict(full, schema='hulhe_rebel_full_range_v2'))
    frozen = learner.frozen_models().state_dict()
    with pytest.raises(ValueError, match='schema differs'):
        FrozenRebelModels.from_state_dict(dict(frozen, schema='hulhe_rebel_full_range_v2_frozen'))
    for invalid in (0., np.nan, np.inf, 1.1):
        with pytest.raises(ValueError, match='prior uniform mixture'):
            FrozenRebelModels.from_state_dict(dict(frozen, prior_uniform_mix=invalid))
