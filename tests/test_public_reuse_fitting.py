"""Conditioning changes regression allocation, while preserving CFR targets."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from unbiased_escher.holdem_fitting import (
    StreetStratifiedSampler, fit_cached_regrets, stratified_street_indices,
)
from vr_deep_cfr.solver import RegretTrainer


@pytest.mark.parametrize('batch_size', (2, 9, 16))
def test_street_quotas_replacement_and_rng_determinism(batch_size):
    streets = np.array([0] * 19 + [1] + [3] * 4)
    left = np.random.default_rng(73)
    right = np.random.default_rng(73)
    sampler = StreetStratifiedSampler(streets, batch_size, left)
    for _ in range(3):
        actual = sampler.sample()
        expected = stratified_street_indices(streets, batch_size, right)
        np.testing.assert_array_equal(actual, expected)
        assert len(actual) == batch_size
        quota, extra = divmod(batch_size, 3)
        counts = np.bincount(streets[actual], minlength=4)
        np.testing.assert_array_equal(counts[[0, 1, 3]],
                                      [quota + int(index < extra) for index in range(3)])
        assert counts[2] == 0
        for street in (0, 1, 3):
            selected = actual[streets[actual] == street]
            if len(selected) <= np.count_nonzero(streets == street):
                assert len(np.unique(selected)) == len(selected)


def trainer_fixture(*, public_reuse, batch_size=8):
    streets = np.array([0] * 9 + [1] * 3 + [2] * 2 + [3])
    size = len(streets)
    features = np.column_stack((np.arange(size), np.eye(4)[streets])).astype(np.float32)
    rng = np.random.default_rng(361)
    scales = np.array([1., 4., 16., 32.])
    masks = np.ones((size, 3), dtype=np.float32)
    masks[::2, 0] = 0
    previous = (rng.normal(size=(size, 3)) * scales[streets, None] * masks).astype(np.float32)
    increments = (rng.normal(size=(size, 3)) * scales[streets, None] * masks).astype(np.float32)
    model = torch.nn.Embedding(size, 3)
    with torch.no_grad():
        model.weight.copy_(torch.from_numpy(previous))
    target = deepcopy(model)
    training_ids, labels = [], []

    def predict(network, rows, legal):
        if torch.is_grad_enabled():
            training_ids.append(rows[:, 0].long().numpy().copy())
        return network(rows[:, 0].long()) * legal

    def loss(prediction, values):
        labels.append(values.detach().numpy().copy())
        return torch.nn.functional.mse_loss(prediction, values)

    trainer = SimpleNamespace(
        buffer=SimpleNamespace(cur_id=size, buffer_size=size, rng=np.random.default_rng(14),
            infostate_buf=features, q_value_mask_buf=masks, q_value_buf=increments),
        batch_size=batch_size, output_size=3, device='cpu', alpha=1.5, model=model,
        target_model=target, predict=predict, loss_fn=loss,
        optimizer=torch.optim.SGD(model.parameters(), lr=0), train_steps=3,
        _clip_gradients=lambda: None, public_reuse=public_reuse,
        feature_encoder=SimpleNamespace(replay_context_columns=lambda: (slice(0, 1), slice(1, 5))))
    if public_reuse:
        trainer.regret_street_scales = scales
    return trainer, streets, previous, increments, training_ids, labels


def test_scaled_cache_recurrence_is_not_scaled_twice_and_errors_are_training_only():
    trainer, streets, previous, increments, training_ids, labels = trainer_fixture(public_reuse=True)
    iteration = 6
    age = (iteration - 1) ** trainer.alpha
    expected = np.maximum(previous, 0) * age / (age + 1.5) + increments
    fit_cached_regrets(trainer, iteration)
    for indices, targets in zip(training_ids, labels):
        np.testing.assert_allclose(targets, expected[indices], rtol=2e-7, atol=2e-6)
        np.testing.assert_array_equal(np.bincount(streets[indices], minlength=4), [2] * 4)
    stats = trainer.last_target_cache_stats
    assert stats['error_evaluation'] == 'training_replay_not_heldout'
    assert stats['root_group_validation_available'] is False
    for street, name in enumerate(('preflop', 'flop', 'turn', 'river')):
        record = stats['public_supervision_by_street'][name]
        assert record['regret_scale'] == trainer.regret_street_scales[street]
        error = np.square(previous[streets == street].astype(np.float64) -
                          expected[streets == street].astype(np.float64)).mean()
        assert record['training_mse_before'] == pytest.approx(error, rel=1e-6)
        assert record['training_mse_after'] == record['training_mse_before']


@pytest.mark.parametrize('batch_size', (8, 64))
def test_legacy_minibatch_indices_targets_and_rng_path_are_unchanged(batch_size):
    trainer, streets, previous, increments, training_ids, labels = trainer_fixture(
        public_reuse=False, batch_size=batch_size)
    rng = deepcopy(trainer.buffer.rng)
    size = len(streets)
    expected_ids = [np.arange(size) if batch_size >= size else
                    rng.choice(size, size=batch_size, replace=False) for _ in range(trainer.train_steps)]
    fit_cached_regrets(trainer, 4)
    age = 3 ** trainer.alpha
    expected = np.maximum(previous, 0) * age / (age + 1.5) + increments
    for actual, selected, targets in zip(training_ids, expected_ids, labels):
        np.testing.assert_array_equal(actual, selected)
        np.testing.assert_allclose(targets, expected[selected], rtol=2e-7, atol=2e-6)
    assert trainer.buffer.rng.bit_generator.state == rng.bit_generator.state
    assert 'public_supervision_by_street' not in trainer.last_target_cache_stats


def test_positive_street_scaling_commutes_with_recurrence_and_signed_regret_matching():
    scales = torch.tensor([1., 4., 16., 32.])[:, None]
    matching = SimpleNamespace(use_regret_matching_argmax=True, uniform_regret_ties=True)
    mask = torch.tensor([[1., 1., 1.], [0., 1., 1.], [1., 1., 1.], [1., 1., 1.]])
    raw = torch.zeros((4, 3))
    scaled = raw.clone()
    increments = [torch.tensor([[2., -1., 3.], [0., -2., -2.], [-3., -1., -5.], [0., 0., 0.]]),
                  torch.tensor([[-3., 4., -2.], [0., 3., -4.], [2., -4., 3.], [-1., -1., -1.]])]
    for step, delta in enumerate(increments, 1):
        age = (step - 1) ** 1.5
        raw = raw.clamp_min(0) * age / (age + 1.5) + delta
        scaled = scaled.clamp_min(0) * age / (age + 1.5) + delta * scales
        torch.testing.assert_close(scaled, raw * scales, rtol=0, atol=0)
        torch.testing.assert_close(RegretTrainer.batched_regret_matching(matching, scaled, mask),
                                   RegretTrainer.batched_regret_matching(matching, raw, mask), rtol=0, atol=0)
