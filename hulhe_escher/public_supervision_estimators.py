"""Exact factors for public sampling and predictable control variates.

Values inside the public traversal are *unnormalised* counterfactual sums over
compatible opponent hands. They must not be divided by the current range mass.
See ``docs/PUBLIC_SUPERVISION_MATHEMATICS.md`` for the probability convention.
"""
from math import comb

import numpy as np


def compatible_opponent_count(board_count: int, *, deck_size: int = 52) -> int:
    """Number of opponent holdings conditional on the board and our two cards."""
    if not 0 <= board_count <= deck_size - 4:
        raise ValueError("The board must leave room for both two-card hands")
    return comb(deck_size - board_count - 2, 2)


def public_chance_importance(
    board_count: int, dealt_cards: int, *, deck_size: int = 52
) -> float:
    """Correct public cards sampled without conditioning on either private hand.

    Both the proposal and real chance use unordered sets of ``dealt_cards``.
    For one card this is (52-b)/(48-b). Blocked private-hand pairs contribute
    zero, and surviving child values are scattered into the parent hand basis.
    """
    remaining = deck_size - board_count
    if not 0 <= board_count <= deck_size - 4:
        raise ValueError("The board must leave room for both two-card hands")
    if not 0 <= dealt_cards <= remaining - 4:
        raise ValueError("Too many public cards for the remaining deck")
    return comb(remaining, dealt_cards) / comb(remaining - 4, dealt_cards)


def sampled_public_action_values(
    baseline,
    child_values,
    sampled_action: int,
    sample_probability: float,
):
    """Unbiased action-value vector from one child and a predictable baseline.

    ``baseline`` has shape (..., actions), and ``child_values`` has shape (...).
    At a nontraverser node the action-specific opponent reach must already be
    included in both the baseline and the child. These action values are then
    summed, rather than multiplied by opponent policy a second time.
    """
    baseline = np.asarray(baseline, dtype=np.float64)
    child_values = np.asarray(child_values, dtype=np.float64)
    if baseline.ndim < 1 or child_values.shape != baseline.shape[:-1]:
        raise ValueError("Child values must match all baseline axes except actions")
    if not 0 <= sampled_action < baseline.shape[-1]:
        raise ValueError("Sampled action is outside the baseline action axis")
    if not np.isfinite(sample_probability) or not 0 < sample_probability <= 1:
        raise ValueError("The sampled action needs a positive proposal probability")
    if not np.isfinite(baseline).all() or not np.isfinite(child_values).all():
        raise FloatingPointError("Nonfinite control-variate values")
    estimate = baseline.copy()
    estimate[..., sampled_action] += (
        child_values - baseline[..., sampled_action]
    ) / sample_probability
    if not np.isfinite(estimate).all():
        raise FloatingPointError("Nonfinite importance-corrected action values")
    return estimate
