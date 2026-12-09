"""Evaluation-only adapter for the HUNL search engine's public-state interface.

Betting is delegated to the canonical native fixed-limit game. DecisionView
contains only the acting player's cards and public events, never live opponent
cards. Hypothetical states used for range inference are rebuilt from that view.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .game import load_hulhe_game, validate_hulhe_game


@dataclass(frozen=True)
class DecisionView:
    player: int
    actor: int
    street: int
    hole_cards: tuple
    board_cards: tuple
    legal_mask: tuple
    native_actions: tuple
    public_history: tuple
    action_menu: tuple = ("fold", "check_call", "bet_raise")


def decision_view(state):
    if isinstance(state, SearchState):
        state = state._native
    actor = state.current_player()
    if actor not in (0, 1):
        raise ValueError("Search requires a live decision")
    # Read only the acting player's information tensor. Private deal identities
    # are discarded when public history is built; only board cards are retained.
    raw = np.asarray(state.information_state_tensor(actor))
    hole = tuple(map(int, np.flatnonzero(raw[2:54])))
    history, board, dealt = [], [], 0
    for event in state.full_history():
        if event.player == -1:
            dealt += 1
            history.append(0.)
            if dealt > 4:
                board.append(int(event.action))
        else:
            history.append((-1., -.5, 1.)[event.action])
    mask = tuple(state.legal_actions_mask())
    return DecisionView(actor, actor, 0 if not board else len(board)-2,
        hole, tuple(board), mask, tuple(a if mask[a] else None for a in range(3)), tuple(history))


class SearchGame:
    def __init__(self, engine=None):
        self.engine = load_hulhe_game() if engine is None else engine
        validate_hulhe_game(self.engine)

    def new_initial_state(self):
        return SearchState(self, self.engine.new_initial_state())

    def max_game_length(self):
        return self.engine.max_game_length()


class SearchState:
    def __init__(self, game, native):
        self._game, self._native = game, native
        self._cards, self._public_history = (), ()

    def current_player(self): return self._native.current_player()
    def get_game(self): return self._game
    def is_terminal(self): return self._native.is_terminal()
    def is_chance_node(self): return self._native.is_chance_node()
    def legal_actions(self): return self._native.legal_actions()
    def returns(self): return self._native.returns()
    def decision_view(self): return decision_view(self._native)

    def _spent(self):
        observation = self._native.observation_tensor(0)
        if len(observation) != 108:
            raise ValueError("Native observation schema changed")
        return tuple(int(x) for x in observation[106:108])

    def apply_native_action(self, action):
        if self.is_terminal() or action not in self.legal_actions():
            raise ValueError(f"Illegal native action {action}")
        chance = self.is_chance_node()
        self._native.apply_action(action)
        self._public_history += (0. if chance else (-1., -.5, 1.)[action],)
        if chance:
            self._cards += (action,)

    apply_action = apply_native_action

    def child(self, action):
        result = self.clone()
        result.apply_action(action)
        return result

    def clone(self):
        result = SearchState(self._game, self._native.clone())
        result._cards, result._public_history = self._cards, self._public_history
        return result


@lru_cache(maxsize=1)
def _encoding_game():
    return SearchGame()


def state_from_view(view):
    """Construct a native encoder input without the real other player's cards."""
    from .search_beliefs import rebuild_public
    excluded = set(view.hole_cards + view.board_cards)
    other = tuple(c for c in range(52) if c not in excluded)[:2]
    hands = (view.hole_cards, other) if view.player == 0 else (other, view.hole_cards)
    return rebuild_public(_encoding_game(), view.public_history, view.board_cards, hands)
