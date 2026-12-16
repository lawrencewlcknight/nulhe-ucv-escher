"""Public belief states for all-street, unabstracted HULHE ReBeL search.

The two ranges are *factor reaches*. Their product, conditioned on disjoint
cards, defines the joint distribution. Neither factor is a blocker-conditioned
marginal, and neither is conditioned on a currently dealt private hand.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import permutations

import numpy as np

from .search_beliefs import HANDS, HAND_ARRAY, HAND_INDEX, rebuild_public
from .search_game import SearchGame, SearchState

NUM_HANDS = len(HANDS)
HISTORY_SLOTS = 64
PUBLIC_FEATURE_SIZE = 5 * 52 + HISTORY_SLOTS * 4 + 3 + 2 + 4 + 3 + 2
FEATURE_SIZE = 2 * NUM_HANDS + PUBLIC_FEATURE_SIZE


def board_mask(board=()):
    """All private holdings legal on the public board, including zero reach."""
    return _board_mask(tuple(board))


@lru_cache(maxsize=512)
def _board_mask(board):
    result = ~np.isin(HAND_ARRAY, board).any(axis=1)
    result.flags.writeable = False
    return result


def normalise_reach(reach, board=()):
    array = np.array(reach, dtype=np.float64, copy=True)
    if array.shape != (2, NUM_HANDS) or not np.isfinite(array).all() or (array < 0).any():
        raise ValueError('Expected finite nonnegative factor reaches of shape (2, 1326)')
    array[:, ~board_mask(board)] = 0
    # Extended-precision summation makes suit permutations independent of the
    # floating-point order used to accumulate these nonnegative probabilities.
    scale = array.max(axis=1)
    if (scale <= 0).any():
        raise ValueError('Empty board-compatible factor reach')
    array /= scale[:, None]
    totals = array.sum(axis=1, dtype=np.longdouble).astype(np.float64)
    array /= totals[:, None]
    array.flags.writeable = False
    return array


def blocker_mass(weights, board=()):
    """Sum weights of holdings disjoint from each of the 1,326 own hands.

    Inclusion-exclusion is exact up to floating-point arithmetic and costs
    O(1326), rather than materialising the 1326 by 1326 compatibility matrix.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (NUM_HANDS,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Expected finite nonnegative weights for every holding')
    valid = board_mask(board)
    weights = np.where(valid, weights, 0)
    card_mass = np.bincount(HAND_ARRAY.ravel(), weights=np.repeat(weights, 2), minlength=52)
    result = weights.sum() - card_mass[HAND_ARRAY[:, 0]] - card_mass[HAND_ARRAY[:, 1]] + weights
    # Cancellation can invent support or erase a genuinely tiny positive
    # counterfactual mass. Resolve uncertain rows by direct nonnegative sums,
    # rather than interpreting an epsilon threshold as absent support.
    uncertainty = (2 * NUM_HANDS + 8) * np.finfo(np.float64).eps * weights.sum()
    uncertain = np.flatnonzero(valid & (result <= uncertainty))
    positive = np.flatnonzero(weights > 0)
    for start in range(0, len(uncertain), 64):
        selected = uncertain[start:start + 64]
        compatible = ~(HAND_ARRAY[selected, None, :, None] ==
                       HAND_ARRAY[None, positive, None, :]).any(axis=(2, 3))
        result[selected] = (compatible * weights[positive]).sum(axis=1)
    result[~valid] = 0
    return result


@lru_cache(maxsize=1)
def _compatibility():
    result = ((HAND_ARRAY[:, None, 0] != HAND_ARRAY[None, :, 0]) &
              (HAND_ARRAY[:, None, 0] != HAND_ARRAY[None, :, 1]) &
              (HAND_ARRAY[:, None, 1] != HAND_ARRAY[None, :, 0]) &
              (HAND_ARRAY[:, None, 1] != HAND_ARRAY[None, :, 1]))
    result.flags.writeable = False
    return result


@dataclass(frozen=True, eq=False)
class PublicBeliefState:
    public_history: tuple
    board: tuple
    phase: str
    actor: int
    legal: tuple
    contributions: tuple
    reach: np.ndarray

    def __post_init__(self):
        history = tuple(float(x) for x in self.public_history)
        board = tuple(int(x) for x in self.board)
        legal = tuple(int(x) for x in self.legal)
        if len(board) not in (0, 3, 4, 5) or len(set(board)) != len(board) or any(not 0 <= c < 52 for c in board):
            raise ValueError('A public board must contain 0, 3, 4, or 5 distinct cards')
        if len(history) > HISTORY_SLOTS or any(x not in (0., -1., -.5, 1.) for x in history):
            raise ValueError('Invalid or unsupported public event history')
        if history.count(0.) != 4 + len(board):
            raise ValueError('Public history must contain four anonymous private deals and all board deals')
        if self.phase not in ('decision', 'chance', 'terminal'):
            raise ValueError('Unknown public phase')
        if self.phase == 'decision':
            if self.actor not in (0, 1) or not legal or len(set(legal)) != len(legal) or any(a not in (0, 1, 2) for a in legal):
                raise ValueError('Invalid public decision actor/actions')
        elif legal or self.actor in (0, 1):
            raise ValueError('Chance and terminal states do not expose private-card-dependent legal actions')
        contributions = tuple(float(x) for x in self.contributions)
        if len(contributions) != 2 or any(not np.isfinite(x) or x < 0 for x in contributions):
            raise ValueError('Expected two finite public chip contributions')
        object.__setattr__(self, 'public_history', history)
        object.__setattr__(self, 'board', board)
        object.__setattr__(self, 'legal', legal)
        object.__setattr__(self, 'contributions', contributions)
        object.__setattr__(self, 'reach', normalise_reach(self.reach, board))
        if not np.any((self.reach[0] > 0) & (blocker_mass(self.reach[1], board) > 0)):
            raise ValueError('No compatible private-hand pair has positive reach')

    @classmethod
    def from_state(cls, state, reach=None):
        native = state._native if isinstance(state, SearchState) else state
        history, board, deals = [], [], 0
        for event in native.full_history():
            if event.player == -1:
                history.append(0.)
                deals += 1
                # Never access the identities of the four private deal events.
                if deals > 4:
                    board.append(int(event.action))
            else:
                history.append((-1., -.5, 1.)[event.action])
        phase = 'terminal' if native.is_terminal() else 'chance' if native.is_chance_node() else 'decision'
        observation = native.observation_tensor(0)
        if len(observation) != 108:
            raise ValueError('Native public contribution schema changed')
        return cls(tuple(history), tuple(board), phase, native.current_player(),
                   tuple(native.legal_actions()) if phase == 'decision' else (),
                   tuple(observation[106:108]),
                   np.ones((2, NUM_HANDS)) if reach is None else reach)

    @property
    def ranges(self):
        return self.reach

    @property
    def board_cards(self):
        return self.board

    @property
    def public_key(self):
        return self.public_history, self.board, self.phase, self.actor, self.legal, self.contributions

    @property
    def valid_hands(self):
        return board_mask(self.board)

    @property
    def street(self):
        return 0 if not self.board else len(self.board) - 2

    def compatible_mass(self, player):
        if player not in (0, 1):
            raise ValueError('Player must be zero or one')
        return blocker_mass(self.reach[1-player], self.board)

    def joint(self):
        joint = self.reach[0, :, None] * self.reach[1, None, :] * _compatibility()
        total = joint.sum()
        if total < np.finfo(np.float64).tiny:
            # A valid joint may have mass below the product range of float64.
            # Normalize in log space rather than rejecting its positive pairs.
            with np.errstate(divide='ignore'):
                logs = np.log(self.reach[0, :, None]) + np.log(self.reach[1, None, :])
            logs[~_compatibility()] = -np.inf
            joint = np.exp(logs - logs.max())
            total = joint.sum()
        return joint / total

    def with_reach(self, reach):
        return replace(self, reach=reach)

    def public_state(self, game=None):
        return public_state(self, game)

    def after_action(self, action, policy, game=None):
        """Bayes update from a complete strategy, never from an actual hand."""
        if self.phase != 'decision' or action not in self.legal:
            raise ValueError('Expected a legal public decision action')
        policy = np.asarray(policy, dtype=np.float64)
        if policy.shape != (NUM_HANDS, 3) or not np.isfinite(policy).all() or (policy < 0).any():
            raise ValueError('Expected a complete finite nonnegative strategy table')
        if not np.allclose(policy[self.valid_hands].sum(1), 1):
            raise ValueError('Every board-compatible hand needs a normalized strategy')
        if np.any(policy[:, [a for a in range(3) if a not in self.legal]]):
            raise ValueError('Strategy assigns mass to an illegal action')
        reach = self.reach.copy()
        reach[self.actor] *= policy[:, action]
        state = self.public_state(game)
        state.apply_action(int(action))
        return type(self).from_state(state, reach)


def public_state(pbs, game=None):
    """Reconstruct public betting with dummy holes chosen solely from the board."""
    game = SearchGame() if game is None else game
    dummy = tuple(card for card in range(52) if card not in pbs.board)[:4]
    state = rebuild_public(game, pbs.public_history, pbs.board, (dummy[:2], dummy[2:]))
    actual_phase = 'terminal' if state.is_terminal() else 'chance' if state.is_chance_node() else 'decision'
    legal = tuple(state.legal_actions()) if actual_phase == 'decision' else ()
    if (actual_phase, state.current_player(), legal, tuple(state._spent())) != (pbs.phase, pbs.actor, pbs.legal, pbs.contributions):
        raise ValueError('Public metadata disagrees with native betting replay')
    return state


@lru_cache(maxsize=1)
def _suit_mappings():
    result = []
    for suits in permutations(range(4)):
        cards = 4 * (np.arange(52) // 4) + np.asarray(suits)[np.arange(52) % 4]
        mapped = np.sort(cards[HAND_ARRAY], axis=1)
        low, high = mapped.T
        hand_map = (52 * low - low * (low + 1) // 2 + high - low - 1).astype(np.int64)
        result.append((cards, hand_map))
    return tuple(result)


@lru_cache(maxsize=512)
def _board_suit_candidates(board):
    candidates, best_board = [], None
    for cards, hand_map in _suit_mappings():
        mapped_board = tuple(cards[list(board)])
        key = tuple(sorted(mapped_board[:3])) + mapped_board[3:]
        if best_board is None or key < best_board:
            best_board, candidates = key, [hand_map]
        elif key == best_board:
            candidates.append(hand_map)
    return best_board, tuple(candidates)


@dataclass(frozen=True)
class PublicEncoding:
    features: np.ndarray
    to_canonical: np.ndarray
    orbits: np.ndarray

    def canonical(self, values, hand_axis=-1):
        """Map an arbitrary full-hand tensor to the canonical hand ordering."""
        return np.take(values, np.argsort(self.to_canonical), axis=hand_axis)

    def original(self, values, hand_axis=-1):
        return np.take(values, self.to_canonical, axis=hand_axis)


def _public_features(pbs, board_cards, ranges):
    board = np.zeros((5, 52), dtype=np.float32)
    if board_cards:
        board[np.arange(len(board_cards)), list(board_cards)] = 1
    history = np.zeros((HISTORY_SLOTS, 4), dtype=np.float32)
    codes = {0.: 0, -1.: 1, -.5: 2, 1.: 3}
    for index, code in enumerate(pbs.public_history):
        history[index, codes[code]] = 1
    phase = np.eye(3, dtype=np.float32)[('decision', 'chance', 'terminal').index(pbs.phase)]
    actor = np.zeros(2, dtype=np.float32)
    if pbs.actor in (0, 1):
        actor[pbs.actor] = 1
    street = np.eye(4, dtype=np.float32)[pbs.street]
    legal = np.zeros(3, dtype=np.float32)
    legal[list(pbs.legal)] = 1
    contributions = np.asarray(pbs.contributions, dtype=np.float32) / 2400
    features = np.concatenate((ranges.astype(np.float32).ravel(), board.ravel(), history.ravel(),
                               phase, actor, street, legal, contributions))
    assert features.shape == (FEATURE_SIZE,)
    return features


def encode_public(pbs, strategy=None, *, canonicalize=True):
    """Lossless categorical public features and all two-player factor entries.

    With ``canonicalize=False`` every card and hand keeps its original global
    identity. The three flop cards form an unordered public observation; only
    their feature slots are sorted, while turn and river retain their stages.
    This is the production learner setting: no hand abstraction, even by exact
    suit isomorphism. The PBS keeps its native deal order for public replay.

    When enabled, a single joint suit permutation acts on board cards, both ranges, and
    output hand indices. Board slots preserve turn/river identity; the flop
    is unordered. Remaining exact symmetries are recorded as hand orbits so
    the learner can symmetrize its outputs without averaging away card bits.
    """
    if strategy is not None:
        strategy = np.asarray(strategy, dtype=np.float32)
        if strategy.shape != (NUM_HANDS, 3):
            raise ValueError('Canonical strategy must contain every hand/action')
    if not canonicalize:
        identity = np.arange(NUM_HANDS, dtype=np.int64)
        feature_board = tuple(sorted(pbs.board[:3])) + pbs.board[3:]
        return PublicEncoding(_public_features(pbs, feature_board, pbs.reach), identity, identity.copy())
    best_board, candidates = _board_suit_candidates(pbs.board)
    selected, best_range = [], None
    for hand_map in candidates:
        dense = np.empty_like(pbs.reach)
        dense[:, hand_map] = pbs.reach
        key = (dense.tobytes(),)
        if strategy is not None:
            canonical_strategy = np.empty_like(strategy)
            canonical_strategy[hand_map] = strategy
            key += (canonical_strategy.tobytes(),)
        if best_range is None or key < best_range:
            best_range, selected = key, [(hand_map, dense)]
        elif key == best_range:
            selected.append((hand_map, dense))
    hand_map, ranges = selected[0]
    inverse = np.argsort(hand_map)
    orbits = np.min(np.stack([mapping[inverse] for mapping, _ in selected]), axis=0).astype(np.int64)
    return PublicEncoding(_public_features(pbs, best_board, ranges), hand_map.copy(), orbits)
