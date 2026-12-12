"""Exact blocker support, including ranges below subtraction roundoff."""
import numpy as np
import pytest

from hulhe_escher.river_resolving_core import (
    Node, RiverCards, UnsupportedRange, compatible_joint_distribution)
from hulhe_escher.river_learning_data import profile_samples
from hulhe_escher.river_learning_model import joint_marginals


@pytest.fixture(scope='module')
def cards():
    return RiverCards([0, 5, 10, 15, 24])


def index(cards, hand):
    return cards.lookup[tuple(sorted(hand))]


def test_same_card_support_is_exactly_zero_for_all_46_hands(cards):
    # The production root-02235 failure had this support: both players had 46
    # hands, every one containing card 42. No legal private-hand pairing exists.
    shared = (cards.hands == 42).any(1)
    assert shared.sum() == 46
    reach = np.zeros((2, len(cards.hands)))
    reach[:, shared] = np.random.default_rng(2235).random((2, 46))
    for weights in reach:
        assert np.all(cards.compatible_mass(weights)[shared] == 0)
        assert np.all(cards.showdown(weights)[shared] == 0)
    with pytest.raises(UnsupportedRange, match='No compatible hand-pair mass'):
        joint_marginals(cards, reach)


@pytest.mark.parametrize('tiny', [1e-18, 1e-80, 1e-250])
def test_tiny_positive_mass_keeps_exact_conditional_values(cards, tiny):
    own = index(cards, (1, 2)); blocked = index(cards, (1, 3)); other = index(cards, (4, 6))
    reach = np.zeros((2, len(cards.hands)))
    reach[0, own] = 1.
    reach[1, blocked] = 1.; reach[1, other] = tiny
    assert cards.compatible_mass(reach[1])[own] == pytest.approx(tiny, rel=1e-14, abs=0)
    expected = float(np.sign(int(cards.ranks[own])-int(cards.ranks[other])))
    assert cards.showdown(reach[1])[own] / tiny == pytest.approx(expected, abs=1e-14)
    marginals = joint_marginals(cards, reach)
    assert marginals[0, own] == 1.
    assert marginals[1, other] == 1.
    assert marginals[1, blocked] == 0.
    root = Node((), 0, (1,), {1: Node((1,), -4, stake=2.)})
    policy = {(): np.tile([0., 1., 0.], (len(cards.hands), 1))}
    samples, unreachable = profile_samples(cards, root, policy, reach)
    assert len(samples) == 1 and not unreachable
    assert samples[0]['values'][0, own] == pytest.approx(2*expected, abs=1e-14)
    assert np.isfinite(samples[0]['values']).all()
    np.testing.assert_array_equal(joint_marginals(cards, samples[0]['reach']), marginals)


def test_tiny_joint_product_and_factor_scaling_keep_support(cards):
    reach = np.zeros((2, len(cards.hands)))
    a, b = index(cards, (1, 2)), index(cards, (3, 4))
    reach[0, index(cards, (3, 42))] = 1.
    reach[1, index(cards, (1, 42))] = 1.
    reach[0, a] = reach[1, b] = 1e-200
    _, marginal, log_mass = compatible_joint_distribution(cards, reach)
    assert log_mass == pytest.approx(-400*np.log(10.))
    assert marginal[0, a] == marginal[1, b] == 1.
    # Independent scaling is arbitrary for the two factor ranges.
    scaled = reach * np.array([1e100, 1e90])[:, None]
    np.testing.assert_allclose(joint_marginals(cards, scaled), marginal, rtol=1e-14, atol=0)


def test_descendant_support_agrees_with_consumer_and_omits_only_impossible(cards):
    shared = (cards.hands == 42).any(1)
    n = len(cards.hands)
    node2 = Node((2, 2), 0, (1,), {1: Node((2, 2, 1), -4, stake=2.)})
    node1 = Node((2,), 1, (1, 2), {1: Node((2, 1), -4, stake=1.), 2: node2})
    root = Node((), 0, (1, 2), {1: Node((1,), -4, stake=1.), 2: node1})
    narrow = np.zeros((n, 3)); narrow[:, 1] = ~shared; narrow[:, 2] = shared
    profile = {(): narrow, (2,): narrow, (2, 2): np.tile([0., 1., 0.], (n, 1))}
    reach = np.ones((2, n))
    samples, unreachable = profile_samples(cards, root, profile, reach)
    assert [s['path'] for s in samples] == [(), (2,)]
    assert unreachable == [(2, 2)]
    for sample in samples:
        np.testing.assert_allclose(joint_marginals(cards, sample['reach']).sum(1), 1.)
        assert np.max(np.abs(sample['values'])) <= 2. + 1e-12


def test_normal_path_keeps_fast_card_removal(cards, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError('Uniform dense support should not require direct fallback')
    monkeypatch.setattr(cards, '_direct_products', fail)
    reach = np.ones(len(cards.hands))
    np.testing.assert_array_equal(cards.compatible_mass(reach), 990.)
    assert np.isfinite(cards.showdown(reach)).all()
