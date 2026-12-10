"""Range-aware ReBeL average-policy inference without online search.

Beliefs use the learned self-play model for both seats. Opponent action
likelihoods are a model assumption, not a safety or exploitability guarantee.
Only the acting player's information is read from the actual game state.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace

import numpy as np

from .rebel_public import PublicBeliefState, HAND_ARRAY, HAND_INDEX
from .search_beliefs import BlueprintOracle, native_from_code
from .search_game import SearchGame, decision_view


def _context(pbs):
    return pbs.actor, pbs.board, pbs.public_history


def _validate(pbs, table):
    table = np.asarray(table, dtype=np.float64)
    if (table.shape != (len(HAND_ARRAY), 3) or not np.isfinite(table).all()
            or np.any(table < 0) or not np.allclose(table[pbs.valid_hands].sum(1), 1.)
            or np.any(table[:, [a for a in range(3) if a not in pbs.legal]])):
        raise ValueError('Invalid complete native-action policy table')
    result = table.copy()
    # Freeze the normalized distribution actually returned to play, including
    # when a float32 softmax has a small row-sum rounding error.
    result[pbs.valid_hands] /= result[pbs.valid_hands].sum(1, keepdims=True)
    result[~pbs.valid_hands] = 0.
    result.flags.writeable = False
    return result


class BaselinePrior:
    """Adapt an existing playable policy to public, all-hand baseline tables."""
    def __init__(self, policy, *, capacity=128):
        if capacity < 1:
            raise ValueError('Positive prior cache capacity required')
        self.oracle = BlueprintOracle(policy, capacity*len(HAND_ARRAY))
        self.capacity = capacity
        self.cache = OrderedDict()

    def __call__(self, pbs):
        if pbs.phase != 'decision':
            raise ValueError('A policy prior requires a public decision')
        key = _context(pbs)
        if key not in self.cache:
            view = pbs.public_state().decision_view()
            indices = np.flatnonzero(pbs.valid_hands)
            views = [replace(view, hole_cards=tuple(map(int, HAND_ARRAY[i]))) for i in indices]
            probabilities = self.oracle.many(views)
            table = np.zeros((len(HAND_ARRAY), 3))
            for index, row in zip(indices, probabilities):
                table[index] = [row.get(action, 0.) for action in range(3)]
            self.cache[key] = _validate(pbs, table)
            while len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]


class ReBeLPolicy:
    """A frozen learned public policy with exact own action-likelihood tracking.

    Public history is replayed from uniform factor reaches. At each past action,
    the same full-hand table used for play updates the acting player's factor.
    Tables never depend on the queried actual hand. A bounded prefix cache is an
    optimization only; with the required frozen model, recomputation is identical.
    No solve or target generation is performed during action selection.
    """
    def __init__(self, learner, prior, *, cache_size=512, game=None):
        if cache_size < 1:
            raise ValueError('Positive policy cache capacity required')
        self.learner, self.prior = learner, prior
        self.game = SearchGame() if game is None else game
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.last_diagnostics = None

    def clear_cache(self):
        self.cache.clear()

    def _table(self, pbs):
        key = _context(pbs)
        cached = self.cache.get(key)
        if cached is None:
            table = _validate(pbs, self.learner.policy(pbs, self.prior(pbs)))
            self.cache[key] = (pbs, table)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        else:
            cached_pbs, table = cached
            if not np.array_equal(cached_pbs.reach, pbs.reach):
                raise ValueError('Public prefix cache has inconsistent action likelihoods')
        self.cache.move_to_end(key)
        return table

    def belief_from_public(self, history, board):
        """Rebuild from public observations only, without exposing future streets."""
        history, board = tuple(history), tuple(board)
        dummy = tuple(c for c in range(52) if c not in board)[:4]
        state = self.game.new_initial_state()
        reach = np.ones((2, len(HAND_ARRAY)), dtype=np.float64)
        cursor = 0
        for code in history:
            if code == 0.:
                card = dummy[cursor] if cursor < 4 else board[cursor-4]
                state.apply_action(int(card))
                if cursor >= 4:
                    reach[:, (HAND_ARRAY == card).any(axis=1)] = 0.
                cursor += 1
                continue
            pbs = PublicBeliefState.from_state(state, reach)
            table = self._table(pbs)
            action = native_from_code(code)
            if action not in pbs.legal:
                raise ValueError('Observed action is outside the native action set')
            reach = pbs.reach.copy()
            reach[pbs.actor] *= table[:, action]
            if reach[pbs.actor].sum() <= 0:
                raise ValueError('Observed action has zero learned-policy likelihood')
            state.apply_action(action)
        if cursor != 4+len(board):
            raise ValueError('Public board and chance history disagree')
        result = PublicBeliefState.from_state(state, reach)
        if result.phase != 'decision':
            raise ValueError('Playable policy requires a public decision')
        return result

    def action_probabilities(self, state, player_id=None):
        # DecisionView reads only information_state_tensor(current_player), and
        # anonymizes private deal events without accessing their card identities.
        view = decision_view(state)
        if player_id is not None and int(player_id) != view.actor:
            raise ValueError('Policy queries must belong to the acting player')
        pbs = self.belief_from_public(view.public_history, view.board_cards)
        if pbs.actor != view.actor or tuple(a in pbs.legal for a in range(3)) != tuple(view.legal_mask):
            raise ValueError('Replayed public state disagrees with the actual decision')
        table = self._table(pbs)
        hand = HAND_INDEX[tuple(sorted(view.hole_cards))]
        probabilities = {action: float(table[hand, action]) for action in pbs.legal}
        self.last_diagnostics = dict(mode='learned_public_policy', online_search=False,
            full_hand_rows=len(HAND_ARRAY), opponent_likelihood_model='learned_selfplay',
            own_likelihood='same_full_hand_policy_used_for_play',
            actual_private_cards_used='acting_hand_lookup_only')
        return probabilities


# Conventional acronym spelling for consumers that prefer it.
RebelPolicy = ReBeLPolicy
