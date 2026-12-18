"""Exact v5 policy features for every holding at one public decision.

Only public betting is replayed in the native engine. Card-dependent features
are shared across all decisions on a board; neither ranges nor an actual
opponent holding are inputs to this encoder.
"""
from collections import OrderedDict
from weakref import WeakKeyDictionary

import numpy as np

from .betting_features import betting_features, public_rounds
from .features import ENCODER_ID
from .search_beliefs import HAND_ARRAY, HANDS


def _canonical_cards(hands, board):
    """Vectorized equivalent of the v5 stable, descending suit ordering."""
    channels = np.zeros((len(hands), 4, 4, 13), dtype=np.float32)
    rows = np.arange(len(hands))[:, None]
    channels[rows, 0, hands % 4, hands // 4] = 1
    for index, card in enumerate(board):
        channel = 1 if index < 3 else index - 1
        channels[:, channel, card % 4, card // 4] = 1
    signatures = np.packbits(channels.transpose(0, 2, 1, 3).reshape(-1, 4, 52).astype(bool),
                             axis=-1, bitorder="big")
    # Seven packed bytes fit exactly in int64. Stable ties keep native suit
    # order, just as Python's sorted() in features._canonicalise_suits does.
    keys = (signatures.astype(np.int64) << np.arange(48, -1, -8)).sum(axis=-1)
    order = np.argsort(-keys, axis=-1, kind="stable")
    return np.take_along_axis(channels, order[:, None, :, None], axis=2).reshape(-1, 208)


class PublicFeatureCache:
    """Bounded per-encoder board cache; returned arrays belong to the caller."""

    def __init__(self, encoder, max_boards=16):
        if encoder.encoder_id != ENCODER_ID:
            raise ValueError("Public reuse requires the unchanged v5 policy encoder")
        if type(max_boards) is not int or max_boards < 1:
            raise ValueError("max_boards must be a positive integer")
        self.encoder, self.max_boards = encoder, max_boards
        self._boards = OrderedDict()

    def _board_features(self, pbs):
        # Flop deal order does not affect v5 inputs; turn and river identity do.
        key = tuple(sorted(pbs.board[:3])) + tuple(pbs.board[3:])
        if key not in self._boards:
            ids = np.flatnonzero(pbs.valid_hands)
            cards = _canonical_cards(HAND_ARRAY[ids], key)
            strategic = np.stack([self.encoder.card_module.card_features(HANDS[i], tuple(sorted(key)))
                                  for i in ids]).astype(np.float32)
            for array in (ids, cards, strategic):
                array.flags.writeable = False
            self._boards[key] = ids, cards, strategic
            while len(self._boards) > self.max_boards:
                self._boards.popitem(last=False)
        self._boards.move_to_end(key)
        return self._boards[key]

    def features(self, pbs):
        if pbs.phase != "decision":
            raise ValueError("Encode public decision states only")
        # One dummy-hand reconstruction validates public metadata and obtains
        # the exact native history bits used by the existing v5 encoder.
        native = pbs.public_state()._native
        raw = self.encoder._raw(native, pbs.actor)
        context = self.encoder._context(native, raw, len(pbs.board))
        rounds = public_rounds(native)
        ids, cards, strategic = self._board_features(pbs)
        economics = np.stack([betting_features(rounds, pbs.actor, row, actor=pbs.actor)
                              for row in strategic])
        features = np.concatenate((cards, strategic,
            np.broadcast_to(context[:-3], (len(ids), len(context)-3)), economics,
            np.broadcast_to(context[-3:], (len(ids), 3))), axis=1).astype(np.float32, copy=False)
        if features.shape != (len(ids), self.encoder.policy_size):
            raise ValueError("Public features differ from the versioned v5 layout")
        return ids.copy(), features


# Values contain arrays only, never an encoder reference; idle encoders and
# their board caches can be reclaimed together. Explicit instances can choose
# another bound independently of this convenience API.
_ENCODER_BOARDS = WeakKeyDictionary()


def all_hand_features(encoder, pbs):
    """Return ascending global hand ids and exact float32 v5 feature rows."""
    cache = PublicFeatureCache(encoder)
    cache._boards = _ENCODER_BOARDS.setdefault(encoder, OrderedDict())
    return cache.features(pbs)
