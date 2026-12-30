"""Limit public beliefs and the P368 hand features for range prediction."""
from functools import lru_cache
import math

import numpy as np

from .card_features import rank_cards
from .rebel_public import HISTORY_SLOTS, PublicBeliefState
from .search_beliefs import HAND_ARRAY, HANDS

H = len(HANDS)
_HAND_ONEHOT = np.zeros((H, 52), dtype=np.float32)
_HAND_ONEHOT[np.arange(H)[:, None], HAND_ARRAY] = 1
_HAND_ONEHOT.flags.writeable = False
_WINDOWS = np.asarray([0x100F, *(31 << start for start in range(9))])
_BIT_COUNTS = np.asarray([value.bit_count() for value in range(8192)])
_HAS_STRAIGHT = ((np.arange(8192)[:, None] & _WINDOWS) == _WINDOWS).any(axis=1)
PUBLIC_FEATURE_SIZE = 156 + HISTORY_SLOTS + 3 + 2 + 4 + 3 + 1
HAND_FEATURE_SIZE = 52 + 7 + 9 + 5 + 1 + 3 + 5


def _cards(cards, counts):
    cards = tuple(cards)
    if (len(cards) not in counts or len(set(cards)) != len(cards)
            or any(not isinstance(c, (int, np.integer)) or isinstance(c, bool)
                   or not 0 <= c < 52 for c in cards)):
        raise ValueError("Invalid visible cards")
    return tuple(map(int, cards))


class PBS(PublicBeliefState):
    @property
    def native_actions(self):
        return tuple(a if a in self.legal else None for a in range(3))

    @property
    def valid(self):
        return self.valid_hands

    def public_dict(self):
        return dict(public_history=self.public_history, board=self.board, phase=self.phase,
                    actor=self.actor, legal=self.legal, contributions=self.contributions)

    def marginals(self):
        joint = self.reach * np.stack([self.compatible_mass(i) for i in (0, 1)])
        return joint / joint.sum(axis=1, keepdims=True)


def _public_features(pbs):
    if pbs.phase != "decision":
        raise ValueError("Expected a public betting decision")
    board = np.zeros((3, 52), dtype=np.float32)
    for channel, cards in enumerate((pbs.board[:3], pbs.board[3:4], pbs.board[4:5])):
        board[channel, list(cards)] = 1
    history = np.zeros(HISTORY_SLOTS, dtype=np.float32)
    history[:len(pbs.public_history)] = pbs.public_history
    call = max(pbs.contributions) - pbs.contributions[pbs.actor]
    amounts = [a / 2400. for a in pbs.contributions] + [call / 200.]
    return np.concatenate((board.ravel(), history, amounts, np.eye(2)[pbs.actor],
        np.eye(4)[pbs.street], [a in pbs.legal for a in range(3)],
        [len(pbs.public_history) / HISTORY_SLOTS])).astype(np.float32)


@lru_cache(maxsize=96)
def _hand_features(board):
    """Batched own/public hand features; no hidden opponent is observed."""
    board = _cards(board, (0, 3, 4, 5))
    features = np.zeros((H, HAND_FEATURE_SIZE), dtype=np.float32)
    features[:, :52] = _HAND_ONEHOT
    hr = HAND_ARRAY // 4 + 2
    hole_mask = (1 << (hr[:, 0] - 2)) | (1 << (hr[:, 1] - 2))
    pair = hr[:, 0] == hr[:, 1]
    features[:, 52:59] = np.column_stack((hr.max(axis=1) / 14., hr.min(axis=1) / 14., pair,
        HAND_ARRAY[:, 0] % 4 == HAND_ARRAY[:, 1] % 4, abs(hr[:, 0] - hr[:, 1]) / 12.,
        ((hole_mask[:, None] & _WINDOWS) == hole_mask[:, None]).any(axis=1) & ~pair,
        (hr >= 10).mean(axis=1)))
    if board:
        valid = ~np.isin(HAND_ARRAY, board).any(axis=1)
        ids = np.flatnonzero(valid)
        hands = HAND_ARRAY[ids]
        visible = np.column_stack((hands, np.broadcast_to(board, (len(ids), len(board)))))
        ranks, categories, kickers = rank_cards(visible)
        features[ids, 59 + categories] = 1
        features[ids, 68:73] = kickers / 14.
        features[ids, 73] = 1
        _, groups = np.unique(ranks, return_inverse=True)
        size = int(groups.max()) + 1
        counts = np.bincount(groups, minlength=size)
        by_card = np.bincount(np.concatenate((hands[:, 0] * size + groups, hands[:, 1] * size + groups)),
                             minlength=52 * size).reshape(52, size)
        prefix = np.concatenate(([0], np.cumsum(counts)))
        card_prefix = np.column_stack((np.zeros(52), np.cumsum(by_card, axis=1)))
        a, b = hands.T
        wins = prefix[groups] - card_prefix[a, groups] - card_prefix[b, groups]
        ties = counts[groups] - by_card[a, groups] - by_card[b, groups] + 1
        features[ids, 74:77] = np.column_stack((wins, ties, wins + .5 * ties)) / math.comb(50 - len(board), 2)
        rank_counts = np.eye(13, dtype=np.int8)[visible // 4].sum(axis=1)
        suit_counts = np.eye(4, dtype=np.int8)[visible % 4].sum(axis=1)
        masks = ((rank_counts > 0) * (1 << np.arange(13))).sum(axis=1)
        max_suit = suit_counts.max(axis=1)
        windows = _BIT_COUNTS[masks[:, None] & _WINDOWS].max(axis=1)
        possible_straight = _HAS_STRAIGHT[masks[:, None] | (1 << np.arange(13))]
        straight_outs = ((4 - rank_counts) * possible_straight).sum(axis=1) * ~_HAS_STRAIGHT[masks]
        flush_outs = ((13 - suit_counts) * (suit_counts == 4)).sum(axis=1) * (max_suit < 5)
        can_draw = len(board) < 5
        backdoor = ((suit_counts == 3).sum(axis=1) * math.comb(10, 2) / math.comb(47, 2)
                    * (max_suit == 3)) if len(board) == 3 else np.zeros(len(ids))
        features[ids, 77:82] = np.column_stack((max_suit / 7., windows / 5.,
            straight_outs / (50 - len(board)) * can_draw, flush_outs / (50 - len(board)) * can_draw, backdoor))
        features[~valid] = 0
    features.flags.writeable = False
    return features
