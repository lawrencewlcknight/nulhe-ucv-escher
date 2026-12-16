"""Independent finite-game oracles for public all-hand training estimators."""
from itertools import combinations
from math import comb

import numpy as np
import pytest

from hulhe_escher.public_supervision_estimators import (
    compatible_opponent_count,
    public_chance_importance,
    sampled_public_action_values,
)


def test_private_card_blockers_and_public_chance_match_full_deal_enumeration():
    """Compare public sampling with explicit legal chance at every private deal.

    The payoff deliberately depends jointly on both hands and on public cards,
    so a missing blocker or chance correction cannot cancel accidentally.
    """
    deck_size = 9
    deck = set(range(deck_size))
    old_board = (0,)
    available = sorted(deck - set(old_board))
    hands = list(combinations(available, 2))
    opponent_reach = {
        hand: (0.03 + ((hand[0] * 11 + hand[1] * 7) % 17) / 19)
        for hand in hands
    }

    def payoff(own, other, new_board):
        return (
            2.3 * own[0] - 0.7 * own[1] + 1.1 * other[0] - 0.4 * other[1]
            + sum((c + own[1]) * (other[0] + 1) for c in new_board) / 13
        )

    for dealt_cards in (1, 2, 3):
        public_outcomes = list(combinations(available, dealt_cards))
        factor = public_chance_importance(
            len(old_board), dealt_cards, deck_size=deck_size
        )
        for own in hands:
            # Reference loops over valid real private deals FIRST, then their
            # real chance distributions. It does not use the public factor.
            reference = 0.0
            for other in hands:
                if set(own) & set(other):
                    continue
                real_cards = sorted(set(available) - set(own) - set(other))
                real_outcomes = list(combinations(real_cards, dealt_cards))
                reference += opponent_reach[other] * np.mean([
                    payoff(own, other, outcome) for outcome in real_outcomes
                ])
            estimated = 0.0
            for public in public_outcomes:
                if set(own) & set(public):
                    continue  # scattering zeros for blocked own holdings
                child = sum(
                    opponent_reach[other] * payoff(own, other, public)
                    for other in hands
                    if not (set(other) & (set(own) | set(public)))
                )
                estimated += child * factor / len(public_outcomes)
            np.testing.assert_allclose(estimated, reference, rtol=2e-14, atol=2e-14)


def test_control_variate_expectation_for_both_actors_and_arbitrary_baselines():
    """All draws of a nonuniform proposal reproduce independent exact values."""
    values = np.array([[2.0, -5.0, 7.0], [-3.0, 4.0, 0.5]])
    baseline = np.array([[11.0, -2.0, 3.0], [5.0, -6.0, -1.0]])
    proposal = np.array([0.12, 0.51, 0.37])
    policy = np.array([[0.1, 0.2, 0.7], [0.4, 0.5, 0.1]])
    expectation = sum(
        proposal[a] * sampled_public_action_values(
            baseline, values[:, a], a, proposal[a]
        )
        for a in range(3)
    )
    np.testing.assert_allclose(expectation, values, atol=2e-15)
    np.testing.assert_allclose((expectation * policy).sum(1), (values * policy).sum(1))
    # For the nonacting player opponent reach is already in each action value.
    np.testing.assert_allclose(expectation.sum(1), values.sum(1))
    assert not np.allclose((expectation * policy).sum(1), values.sum(1))
    np.testing.assert_array_equal(baseline, [[11.0, -2.0, 3.0], [5.0, -6.0, -1.0]])


def test_sampled_private_hand_baseline_is_predictable_not_an_exact_oracle():
    """Average over baseline randomness AND actions; neither baseline is right."""
    values = np.array([[3.0, -2.0], [0.1, 6.0]])
    proposal = np.array([0.31, 0.69])
    baselines = [np.zeros((2, 2)), np.full((2, 2), 93.0), -values * 17]
    probabilities = [0.15, 0.25, 0.60]
    expectation = np.zeros_like(values)
    for weight, baseline in zip(probabilities, baselines):
        for action, probability in enumerate(proposal):
            expectation += weight * probability * sampled_public_action_values(
                baseline, values[:, action], action, probability
            )
    np.testing.assert_allclose(expectation, values, atol=3e-14)


def test_fixed_public_visit_regression_preserves_counterfactual_regret_scaling():
    """Population squared-loss optimum, including discounted prior predictions.

    Opponent reaches vary over iterations and hidden hands. Regressing the
    opponent-reach-weighted target under fixed public sampling gives scaled
    CFR increments. Replacing raw reach with its current normalisation does not.
    """
    opponent_reaches = np.array([[0.9, 0.05, 0.2], [0.01, 0.8, 0.06]])
    advantages = np.array([
        [[3.0, -1.0], [-2.0, 4.0], [5.0, -3.0]],
        [[-1.0, 2.0], [6.0, -2.0], [-4.0, 1.0]],
    ])
    private_probability = np.full(3, 1 / 3)
    previous = np.array([2.1, 0.0])
    discount = 0.83
    fixed_public_visit = 0.17
    for reaches, values in zip(opponent_reaches, advantages):
        weighted_targets = discount * previous + reaches[:, None] * values
        # Minimiser of sum_j p(visit,j) ||prediction-target_j||^2.
        probabilities = fixed_public_visit * private_probability
        fitted = (probabilities[:, None] * weighted_targets).sum(0) / probabilities.sum()
        exact_cf = (reaches[:, None] * values).sum(0)
        np.testing.assert_allclose(fitted, discount * previous + exact_cf / 3)
        normalised_wrong = (reaches[:, None] * values).sum(0) / reaches.sum()
        assert not np.allclose(normalised_wrong, exact_cf / 3)
        # Target-only inverse-public-reach correction is not an unbiased
        # conditional regression target; absent trajectories are not zero rows.
        inverse_visit_wrong = discount * previous + exact_cf / (3 * fixed_public_visit)
        assert not np.allclose(fitted, inverse_visit_wrong)


def test_hand_dependent_visit_can_distort_the_conditional_target():
    """Negative control: sampling changes hidden-hand composition at one infoset."""
    values = np.array([[8.0, -2.0], [-1.0, 7.0]])
    reaches = np.array([0.7, 0.2])
    fixed_target = (reaches[:, None] * values).mean(0)
    history_proposal = np.array([0.9, 0.1])
    biased = (history_proposal[:, None] * reaches[:, None] * values).sum(0)
    assert np.max(np.abs(biased - fixed_target)) > 1


def test_fixed_state_scaling_commutes_with_cumulative_clipping_and_discount():
    """Distinct state scales preserve regret matching across changing targets."""
    counterfactual = np.zeros((3, 3))
    learned = np.zeros_like(counterfactual)
    counts = np.array([6.0, 10.0, 15.0])
    increments = np.array([
        [[4, -1, 2], [-3, 5, 1], [0, 0, 0]],
        [[-5, 4, -3], [7, -8, 2], [1, -2, 3]],
        [[2, -6, 7], [-1, 2, -4], [-6, 5, -1]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ], dtype=float)
    for step, delta in enumerate(increments, start=1):
        age = (step - 1) ** 1.5
        discount = age / (age + 1.5)
        counterfactual = discount * np.maximum(counterfactual, 0) + delta
        learned = discount * np.maximum(learned, 0) + delta / counts[:, None]
        np.testing.assert_allclose(learned, counterfactual / counts[:, None], atol=1e-15)
        for actual, expected in zip(learned, counterfactual):
            a, e = np.maximum(actual, 0), np.maximum(expected, 0)
            a = a / a.sum() if a.sum() else np.full(3, 1 / 3)
            e = e / e.sum() if e.sum() else np.full(3, 1 / 3)
            np.testing.assert_allclose(a, e, atol=1e-15)


def test_average_policy_uses_own_reach_with_fixed_public_sampling():
    strategies = np.array([[0.9, 0.1], [0.1, 0.9], [0.6, 0.4]])
    own_reach = np.array([0.2, 0.9, 0.0])
    iteration_weight = np.array([1.0, 4.0, 9.0])
    desired_mass = iteration_weight * own_reach
    desired = (desired_mass[:, None] * strategies).sum(0) / desired_mass.sum()
    fixed_inclusion = 0.027
    replay_mass = fixed_inclusion * desired_mass
    actual = (replay_mass[:, None] * strategies).sum(0) / replay_mass.sum()
    np.testing.assert_allclose(actual, desired)
    assert not np.allclose(strategies.mean(0), desired)
    # Changing the proposal over generations would reintroduce temporal bias.
    changing_mass = desired_mass * np.array([0.9, 0.1, 0.7])
    changing = (changing_mass[:, None] * strategies).sum(0) / changing_mass.sum()
    assert not np.allclose(changing, desired)


def test_holdem_normalisers_are_fixed_counts_not_current_range_mass():
    assert compatible_opponent_count(0) == 1225
    assert compatible_opponent_count(3) == 1081
    assert compatible_opponent_count(4) == 1035
    assert compatible_opponent_count(5) == 990
    assert public_chance_importance(0, 3) == comb(52, 3) / comb(48, 3)
    assert public_chance_importance(4, 1) == 48 / 44
    for arguments in [(-1, 1), (49, 1), (5, -1), (5, 44)]:
        with pytest.raises(ValueError):
            public_chance_importance(*arguments)


def test_control_variate_rejects_invalid_shape_probability_and_nonfinite_values():
    with pytest.raises(ValueError):
        sampled_public_action_values(np.zeros((2, 3)), np.zeros(3), 0, 0.5)
    for probability in (0, -0.1, 1.01, np.nan):
        with pytest.raises(ValueError):
            sampled_public_action_values(np.zeros((2, 3)), np.zeros(2), 0, probability)
    with pytest.raises(FloatingPointError):
        sampled_public_action_values(np.full((2, 3), np.nan), np.zeros(2), 0, 0.5)
