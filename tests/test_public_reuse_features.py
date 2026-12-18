"""The public batching optimization preserves every existing v5 input bit."""
from types import SimpleNamespace

import numpy as np
import pytest

from hulhe_escher.features import HULHEFeatureEncoder, LegacyHULHEFeatureEncoder
from hulhe_escher.public_reuse_features import PublicFeatureCache, all_hand_features
from hulhe_escher.public_supervision_training import CollectionPolicy
from hulhe_escher.rebel_public import PublicBeliefState
from hulhe_escher.search_game import SearchGame


def random_decisions(seed):
    rng = np.random.default_rng(seed)
    state = SearchGame().new_initial_state()
    deck = iter(rng.permutation(52).tolist())
    result = {}
    while not state.is_terminal():
        if state.is_chance_node():
            state.apply_action(next(deck))
        else:
            pbs = PublicBeliefState.from_state(state)
            result.setdefault((pbs.street, pbs.actor), pbs)
            state.apply_action(int(rng.choice([a for a in state.legal_actions() if a != 0])))
    return result


@pytest.mark.parametrize("seed", (91, 389))
def test_all_rows_match_native_collection_on_random_betting_paths(seed):
    encoder = HULHEFeatureEncoder()
    actual = PublicFeatureCache(encoder)
    reference = CollectionPolicy(SimpleNamespace(feature_encoder=encoder), cache_size=1)
    decisions = random_decisions(seed)
    assert set(decisions) == {(street, actor) for street in range(4) for actor in range(2)}
    for (street, actor), pbs in decisions.items():
        ids, features = actual.features(pbs)
        expected_ids, expected = reference.features(pbs)
        assert features.dtype == np.float32
        assert features.shape == (len(ids), encoder.policy_size)
        np.testing.assert_array_equal(ids, expected_ids)
        np.testing.assert_array_equal(features, expected, err_msg=f"street={street}, actor={actor}")


def test_one_native_replay_per_node_and_card_features_once_per_board(monkeypatch):
    encoder = HULHEFeatureEncoder()
    cache = PublicFeatureCache(encoder)
    decisions = random_decisions(91)
    first, second = decisions[(3, 0)], decisions[(3, 1)]
    calls = dict(native=0, cards=0)
    original_state = PublicBeliefState.public_state
    original_cards = encoder.card_module.card_features

    def native(*args, **kwargs):
        calls['native'] += 1
        return original_state(*args, **kwargs)

    def cards(*args, **kwargs):
        calls['cards'] += 1
        return original_cards(*args, **kwargs)

    monkeypatch.setattr(PublicBeliefState, 'public_state', native)
    monkeypatch.setattr(encoder.card_module, 'card_features', cards)
    ids, features = cache.features(first)
    assert calls == dict(native=1, cards=len(ids))
    cache.features(second)
    assert calls == dict(native=2, cards=len(ids))
    expected = features.copy()
    ids[:] = -1
    features[:] = -1
    _, fresh = cache.features(first)
    np.testing.assert_array_equal(fresh, expected)


def test_bounded_board_cache_and_convenience_api_ignore_factor_reaches():
    encoder = HULHEFeatureEncoder()
    cache = PublicFeatureCache(encoder, max_boards=1)
    decisions = random_decisions(91)
    first, second = decisions[(0, 0)], decisions[(3, 0)]
    cache.features(first)
    cache.features(second)
    assert len(cache._boards) == 1
    assert () not in cache._boards
    ids, expected = all_hand_features(encoder, second)
    reach = second.reach.copy()
    reach[:, ids[::2]] = 0
    other_ids, actual = all_hand_features(encoder, second.with_reach(reach))
    np.testing.assert_array_equal(other_ids, ids)
    np.testing.assert_array_equal(actual, expected)


def test_reject_non_v5_or_non_decision_inputs():
    with pytest.raises(ValueError, match='v5'):
        PublicFeatureCache(LegacyHULHEFeatureEncoder())
    with pytest.raises(ValueError, match='positive'):
        PublicFeatureCache(HULHEFeatureEncoder(), max_boards=0)
    state = SearchGame().new_initial_state()
    for card in (0, 1, 2, 3):
        state.apply_action(card)
    state.apply_action(1)
    state.apply_action(1)
    with pytest.raises(ValueError, match='decision'):
        PublicFeatureCache(HULHEFeatureEncoder()).features(PublicBeliefState.from_state(state))
