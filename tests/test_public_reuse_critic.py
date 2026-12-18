"""Counterfactual normalization, frozen targets and exact critic recovery."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from hulhe_escher.public_reuse_critic import RangeActionCritic, make_record
from hulhe_escher.rebel_public import FEATURE_SIZE, NUM_HANDS, PublicBeliefState, blocker_mass
from hulhe_escher.search_beliefs import HAND_ARRAY, HAND_INDEX


def fixture(street=3):
    board = (12, 17, 22, 27, 32)[:street + 2] if street else ()
    history = (0.,) * 4
    for stage in range(1, street + 1):
        history += (-.5, -.5) + (0.,) * (3 if stage == 1 else 1)
    pbs = PublicBeliefState(history, board, 'decision', 1, (1, 2), (100., 100.),
                           np.ones((2, NUM_HANDS)))
    policy = np.zeros((NUM_HANDS, 3))
    policy[:, 1] = .2 + .1 * (np.arange(NUM_HANDS) % 4)
    policy[:, 2] = 1. - policy[:, 1]
    policy[~pbs.valid_hands] = 0.
    factors = np.zeros((2, NUM_HANDS))
    ids = [HAND_INDEX[hand] for hand in ((0, 1), (0, 8), (8, 9), (36, 37), (44, 45))]
    factors[0, ids] = (.3, .8, .1, .2, .4)
    factors[1, ids] = (.4, .2, .3, .6, 0.)
    return pbs, policy, factors


def record(street=3, generation=0, root_id='root', value=2.):
    pbs, policy, factors = fixture(street)
    raw = np.zeros((2, NUM_HANDS, 3))
    for player in (0, 1):
        raw[player, :, 1:] = blocker_mass(factors[1-player], pbs.board)[:, None] * value * 4.
    return make_record(pbs, policy, factors, raw, 4., generation, root_id, True)


def critic(**kwargs):
    torch.set_num_threads(1)
    return RangeActionCritic(seed=41, width=8, depth=1, batch_size=4, train_steps=2,
                            learning_rate=.002, **kwargs)


def assert_nested_equal(first, second):
    if isinstance(first, torch.Tensor):
        assert torch.equal(first, second)
    elif isinstance(first, np.ndarray):
        np.testing.assert_array_equal(first, second)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_nested_equal(first[key], second[key])
    elif isinstance(first, (tuple, list)):
        assert len(first) == len(second)
        for a, b in zip(first, second):
            assert_nested_equal(a, b)
    else:
        assert first == second


def test_blocker_normalization_retains_opponent_action_probability_and_zero_own_reach():
    pbs, policy, factors = fixture()
    raw = np.zeros((2, NUM_HANDS, 3))
    masses = np.zeros((2, NUM_HANDS))
    for player in (0, 1):
        for hand in np.flatnonzero(pbs.valid_hands):
            compatible = ~np.isin(HAND_ARRAY, HAND_ARRAY[hand]).any(1) & pbs.valid_hands
            masses[player, hand] = factors[1-player, compatible].sum()
            for action in pbs.legal:
                # Constant utility makes the acting opponent's action
                # probability independently visible in the target below.
                probability = policy[:, action] if player != pbs.actor else np.ones(NUM_HANDS)
                raw[player, hand, action] = (factors[1-player, compatible] *
                                             probability[compatible]).sum() * 10.
    row = make_record(pbs, policy, factors, raw, 5., 7, 'known-root', False)
    expected = np.divide(raw, masses[:, :, None], out=np.zeros_like(raw),
                         where=masses[:, :, None] > 0) / 5.
    np.testing.assert_allclose(row['targets'], expected, rtol=1e-7)
    own_zero = HAND_INDEX[(44, 45)]
    assert factors[pbs.actor, own_zero] == 0.
    assert row['masks'][pbs.actor, own_zero, 1]
    assert row['targets'][pbs.actor, own_zero, 1] == 2.
    assert 0 < row['targets'][1-pbs.actor, own_zero, 1] < 2.
    assert not row['masks'][:, :, 0].any()
    assert not row['masks'][:, ~pbs.valid_hands].any()
    np.testing.assert_allclose(row['features'][:2 * NUM_HANDS].reshape(2, NUM_HANDS),
                               factors / factors.sum(1)[:, None], rtol=1e-7)
    np.testing.assert_array_equal(row['features'][FEATURE_SIZE:].reshape(NUM_HANDS, 3),
                                  policy.astype(np.float32))
    assert row['generation'] == 7 and row['source'] == 'sampled'

    # A constant head independently verifies reconstruction of both raw masses
    # and utility scale, preserving the original global hand/action ordering.
    model = critic(inference_only=True)
    with torch.no_grad():
        model.target_model.net[-1].bias.copy_(torch.from_numpy(row['targets'].ravel()))
    np.testing.assert_allclose(model.raw_values(pbs, policy, factors, 5.), raw, rtol=1e-7)
    scaled = factors * np.array((3., 7.))[:, None]
    result = model.raw_values(pbs, policy, scaled, 5.)
    np.testing.assert_allclose(result, raw * np.array((7., 3.))[:, None, None], rtol=1e-7)


def test_zero_range_and_incompatible_point_masses_have_finite_counterfactual_inputs():
    pbs, policy, factors = fixture()
    factors[0] = 0.
    raw = np.ones((2, NUM_HANDS, 3))
    row = make_record(pbs, policy, factors, raw, 2., 0, 'zero', True)
    assert row['masks'][0].any() and not row['masks'][1].any()
    assert not row['targets'][1].any()
    assert np.isfinite(row['features']).all()
    model = critic(inference_only=True)
    with torch.no_grad():
        model.target_model.net[-1].bias.fill_(1.)
    assert not model.raw_values(pbs, policy, factors, 2.)[1].any()
    factors[1] = 0.
    empty = make_record(pbs, policy, factors, raw, 2., 0, 'empty', True)
    assert not empty['masks'].any() and not empty['targets'].any()
    np.testing.assert_array_equal(model.raw_values(pbs, policy, factors, 2.), 0.)

    index = HAND_INDEX[(0, 1)]
    factors[:, index] = (2., 3.)
    incompatible = make_record(pbs, policy, factors, raw, 2., 0, 'incompatible', True)
    encoded = incompatible['features'][:2 * NUM_HANDS].reshape(2, NUM_HANDS)
    assert np.all(encoded[:, index] == 1.) and encoded.sum() == 2.
    assert not incompatible['masks'][:, index].any()
    assert incompatible['masks'][:, HAND_INDEX[(8, 9)], 1].all()


def test_initial_zero_inference_and_target_are_frozen_until_fit():
    before_rng = torch.random.get_rng_state().clone()
    model = critic()
    assert torch.equal(before_rng, torch.random.get_rng_state())
    pbs, policy, factors = fixture()
    initial = model.inference_state()
    np.testing.assert_array_equal(model.raw_values(pbs, policy, factors, 4.), 0.)
    model.add_records([record()])
    assert_nested_equal(initial, model.inference_state())
    with torch.no_grad():
        model.model.net[-1].bias.add_(.1)
    np.testing.assert_array_equal(model.raw_values(pbs, policy, factors, 4.), 0.)
    frozen = critic(inference_only=True)
    frozen.load_inference_state(initial)
    diagnostic = model.train_model(0)
    assert diagnostic['optimizer_steps'] == 2 and diagnostic['version'] == 1
    assert np.any(model.raw_values(pbs, policy, factors, 4.))
    np.testing.assert_array_equal(frozen.raw_values(pbs, policy, factors, 4.), 0.)
    assert frozen.replay is None and frozen.optimizer is None and frozen.model is None
    assert torch.equal(before_rng, torch.random.get_rng_state())
    # Returned snapshots never alias live tensors.
    assert all(torch.equal(tensor, frozen.inference_state()['model'][key])
               for key, tensor in initial['model'].items())


def test_checkpoint_restores_exact_next_fit_optimizer_replay_and_private_rng():
    model = critic(max_age=3)
    model.add_records([record(street=street, root_id=(street, i), value=1. + i)
                       for street in (2, 3) for i in range(3)])
    model.train_model(0)
    saved = model.state_dict()
    restored = critic(max_age=3)
    restored.load_state_dict(saved)
    assert_nested_equal(model.state_dict(), restored.state_dict())
    torch.manual_seed(987)
    np.random.seed(123)
    expected = model.train_model(1)
    torch.manual_seed(43)
    np.random.seed(789)
    actual = restored.train_model(1)
    assert_nested_equal(expected, actual)
    assert_nested_equal(model.state_dict(), restored.state_dict())
    # Continuing either instance cannot mutate the previously saved checkpoint.
    assert saved['inference']['version'] == 1 and saved['steps'] == 2
    assert model.version == 2 and model.steps == 4


def test_fifo_unique_roots_and_generation_pruning():
    model = critic(capacity=3, max_age=1)
    model.add_records([record(root_id='old', generation=0),
                       record(root_id='replace', generation=1, value=9.),
                       record(root_id='keep', generation=2)])
    model.add_records([record(root_id='replace', generation=2, value=3.)])
    assert list(model.replay) == ['old', 'keep', 'replace']
    assert model.replay['replace']['targets'].max() == 3.
    model.add_records([record(root_id='replace', generation=1, value=8.)])
    assert model.replay['replace']['targets'].max() == 3.
    metrics = model.train_model(2)
    assert metrics['pruned_roots'] == 1 and set(model.replay) == {'keep', 'replace'}
    model.add_records([record(root_id='next', generation=2), record(root_id='last', generation=2)])
    assert list(model.replay) == ['replace', 'next', 'last']
    metrics = model.train_model(4)
    assert metrics['pruned_roots'] == 3 and metrics['optimizer_steps'] == 0
    assert model.version == 1 and len(model.replay) == 0


def test_street_sampling_weights_roots_equally_despite_unequal_replay_counts():
    model = critic()
    model.add_records([record(street=2, root_id='turn', value=2.)] +
                      [record(street=3, root_id=('river', i), value=3.) for i in range(9)])
    groups = {street: [row for row in model.replay.values() if row['street'] == street]
              for street in (2, 3)}
    sampled = model._sample(groups)
    labels = sampled['targets'].amax(dim=(1, 2, 3)).numpy()
    assert np.count_nonzero(labels == 2.) == np.count_nonzero(labels == 3.) == 2


def test_invalid_records_and_nonfinite_model_outputs_fail():
    model = critic()
    malformed = deepcopy(record())
    malformed['targets'][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='targets'):
        model.add_records([malformed])
    assert not model.replay
    pbs, policy, factors = fixture()
    with pytest.raises(ValueError, match='scale'):
        model.raw_values(pbs, policy, factors, 0.)
    bad_policy = policy.copy()
    bad_policy[:, 0] = .1
    with pytest.raises(ValueError, match='illegal'):
        model.raw_values(pbs, bad_policy, factors, 4.)
    with torch.no_grad():
        model.target_model.net[-1].bias.fill_(float('nan'))
    with pytest.raises(FloatingPointError, match='prediction'):
        model.raw_values(pbs, policy, factors, 4.)
