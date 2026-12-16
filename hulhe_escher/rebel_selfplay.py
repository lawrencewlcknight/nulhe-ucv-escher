"""ReBeL public-belief self-play and unbiased all-hand chance supervision.

Search sees public states and complete factor ranges only. Private holdings are
sampled after a solve to choose a trajectory and discarded before another solve.
Exploration changes visitation, never the Bayesian action likelihoods.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb
import time

import numpy as np

from .rebel_public import PublicBeliefState, HAND_ARRAY, blocker_mass
from .search_beliefs import rebuild_public
from .search_game import SearchGame


@dataclass(frozen=True)
class ValueTarget:
    pbs: PublicBeliefState
    target: np.ndarray


@dataclass(frozen=True)
class PolicyTarget:
    pbs: PublicBeliefState
    target: np.ndarray
    prior: np.ndarray


@dataclass(frozen=True)
class EpisodeResult:
    value_targets: list
    policy_targets: list
    stats: dict


def _check(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('ReBeL episode deadline; incomplete episode labels discarded')


def next_board_count(pbs):
    if pbs.phase != 'chance' or len(pbs.board) not in (0, 3, 4):
        raise ValueError('Expected a complete street-ending public chance state')
    return 3 if not pbs.board else 1


def advance_board(pbs, cards, game=None):
    """Deal a public outcome using dummy holes that cannot block that outcome."""
    cards = tuple(int(c) for c in cards)
    if len(cards) != next_board_count(pbs):
        raise ValueError('Wrong number of public chance cards')
    board = (*pbs.board, *cards)
    if len(set(board)) != len(board) or any(not 0 <= c < 52 for c in board):
        raise ValueError('Public chance cards must be distinct and unseen')
    game = SearchGame() if game is None else game
    dummy = tuple(c for c in range(52) if c not in board)[:4]
    state = rebuild_public(game, pbs.public_history + (0.,)*len(cards), board,
                           (dummy[:2], dummy[2:]))
    child = PublicBeliefState.from_state(state, pbs.reach)
    if child.phase != 'decision':
        raise ValueError('Public chance outcome must begin the next betting round')
    return child


def _compatible_mass(weights, hands, valid, deck_size):
    """Unnormalized compatible mass, also usable on an exhaustive small deck."""
    weights = np.where(valid, weights, 0.)
    by_card = np.bincount(hands.ravel(), weights=np.repeat(weights, 2), minlength=deck_size)
    result = weights.sum() - by_card[hands[:, 0]] - by_card[hands[:, 1]] + weights
    uncertainty = (2 * len(weights) + 8) * np.finfo(np.float64).eps * weights.sum()
    uncertain = np.flatnonzero(valid & (result <= uncertainty))
    positive = np.flatnonzero(weights > 0)
    for start in range(0, len(uncertain), 64):
        selected = uncertain[start:start+64]
        compatible = ~(hands[selected, None, :, None] == hands[None, positive, None, :]).any(axis=(2, 3))
        result[selected] = (compatible * weights[positive]).sum(1)
    result[~valid] = 0.
    return result


def chance_value_estimate(parent_pbs, child_values, new_cards, *, hands=HAND_ARRAY, deck_size=52):
    """Unbiased conditional values for a uniformly sampled public board.

    With M public-unseen cards and k new cards, uniform board sampling has
    importance ratio C(M,k)/C(M-4,k). The mass numerator MUST use the parent's
    opponent factor masked by the sampled board, before renormalization. Using
    the normalized child factor would over-weight unlikely public outcomes.
    Own-hand collisions and rows with no compatible opponent mass contribute 0.
    """
    hands = np.asarray(hands, dtype=np.int64)
    reaches = np.asarray(parent_pbs.reach, dtype=np.float64)
    values = np.asarray(child_values, dtype=np.float64)
    old_board, cards = tuple(parent_pbs.board), tuple(int(c) for c in new_cards)
    if (hands.ndim != 2 or hands.shape[1] != 2 or reaches.shape != (2, len(hands))
            or values.shape != reaches.shape or not np.isfinite(reaches).all()
            or not np.isfinite(values).all() or np.any(reaches < 0)):
        raise ValueError('Expected finite complete hand vectors and nonnegative reaches')
    if (not cards or len(set((*old_board, *cards))) != len(old_board)+len(cards)
            or any(not 0 <= c < deck_size for c in (*old_board, *cards))
            or np.any(hands < 0) or np.any(hands >= deck_size)):
        raise ValueError('Invalid deck or sampled public cards')
    unseen, count = deck_size-len(old_board), len(cards)
    if unseen-4 < count:
        raise ValueError('Insufficient cards for two private hands and the new board')
    valid_parent = ~np.isin(hands, old_board).any(axis=1)
    valid_child = valid_parent & ~np.isin(hands, cards).any(axis=1)
    multiplier = comb(unseen, count)/comb(unseen-4, count)
    result = np.zeros_like(values)
    for player in (0, 1):
        other = reaches[1-player]
        denominator = _compatible_mass(other, hands, valid_parent, deck_size)
        numerator = _compatible_mass(other, hands, valid_child, deck_size)
        ratio = np.divide(numerator, denominator, out=np.zeros(len(hands)),
                          where=valid_child & (denominator > 0))
        result[player] = multiplier * ratio * values[player]
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite public chance value estimate')
    return result


def sample_private_pair(pbs, rng):
    """Draw two compatible holdings from the exact factorized joint posterior."""
    mass = blocker_mass(pbs.reach[1], pbs.board)
    first = pbs.reach[0] * mass
    total = first.sum()
    if total < np.finfo(np.float64).tiny:
        supported = (pbs.reach[0] > 0) & (mass > 0)
        if not supported.any():
            raise ValueError('Empty compatible posterior')
        logs = np.log(pbs.reach[0, supported]) + np.log(mass[supported])
        first = np.zeros_like(first)
        first[supported] = np.exp(logs - logs.max())
        total = first.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError('Empty compatible posterior')
    h0 = int(rng.choice(len(HAND_ARRAY), p=first/total))
    legal = ~np.isin(HAND_ARRAY, HAND_ARRAY[h0]).any(axis=1)
    second = pbs.reach[1] * legal
    h1 = int(rng.choice(len(HAND_ARRAY), p=second/second.sum()))
    return h0, h1


def sample_board(pbs, rng, *, posterior):
    """Return public cards only; the temporary private pair never leaves here."""
    excluded = set(pbs.board)
    if posterior:
        pair = sample_private_pair(pbs, rng)
        excluded.update(int(c) for c in HAND_ARRAY[list(pair)].ravel())
    available = np.asarray([c for c in range(52) if c not in excluded])
    cards = tuple(map(int, rng.choice(available, size=next_board_count(pbs), replace=False)))
    return tuple(sorted(cards)) if len(cards) == 3 else cards


def _context(pbs):
    return pbs.actor, pbs.board, pbs.public_history


def _strategy(pbs, table):
    table = np.asarray(table, dtype=np.float64)
    if (table.shape != (len(HAND_ARRAY), 3) or not np.isfinite(table).all()
            or np.any(table < 0) or not np.allclose(table[pbs.valid_hands].sum(1), 1.)
            or np.any(table[:, [a for a in range(3) if a not in pbs.legal]])):
        raise ValueError('Expected a normalized full-hand native-action strategy')
    return table


def run_episode(learner, prior, config, rng, deadline, *, game=None, solve_fn=None):
    """Return complete episode targets without mutating the frozen learner.

    Each visited street draws one exploration seat for epsilon-uniform actions.
    The selected search iteration's current strategy chooses other actions; its average
    profile alone propagates beliefs. Chance labels and visited next boards use
    independent draws. A deadline or failed solve raises before returning labels.
    """
    from .rebel_search import SearchConfig, solve
    settings = config if isinstance(config, dict) else {}
    search = settings.get('search', {k: v for k, v in settings.items()
                          if k not in ('exploration_epsilon', 'exploration')}) if settings else config
    if isinstance(search, dict):
        search = SearchConfig(**search)
    if search is None:
        search = SearchConfig()
    epsilon = float(settings.get('exploration_epsilon', settings.get('exploration', .25)))
    if not 0 <= epsilon <= 1:
        raise ValueError('Exploration epsilon must be in [0,1]')
    if deadline is not None and not np.isfinite(deadline):
        raise ValueError('Finite episode deadline required')
    game = SearchGame() if game is None else game
    solve_fn = solve if solve_fn is None else solve_fn
    state = game.new_initial_state()
    for card in range(4):
        state.apply_action(card)
    current = PublicBeliefState.from_state(state)
    value_targets, policy_targets = [], []
    stats = dict(status='COMPLETE', exploration_seats_by_street={},
                 exploration_epsilon=epsilon, solves=0, street_roots=0,
                 chance_labels=0, actions=0, exploratory_actions=0,
                 sampled_iterations=[], public_path=[], search_diagnostics=[],
                 search_seconds=0., counterfactual_hand_updates=0,
                 tree_nodes=0, value_queries=0)

    def complete_solve(pbs):
        _check(deadline)
        started = time.monotonic()
        solved = solve_fn(pbs, learner,
                          lambda node: learner.policy(node, prior(node)),
                          search, rng, deadline, game=game)
        _check(deadline)
        duration = time.monotonic()-started
        if not solved.diagnostics.get('complete', False):
            raise ValueError('Incomplete search cannot produce episode labels')
        target = np.asarray(solved.value_target, dtype=np.float64)
        if target.shape != (2, len(HAND_ARRAY)) or not np.isfinite(target).all():
            raise ValueError('Search returned an invalid complete value target')
        value_targets.append(ValueTarget(pbs, target.copy()))
        for row in solved.policy_targets:
            probability = _strategy(row.pbs, row.policy)
            baseline = _strategy(row.pbs, prior(row.pbs))
            policy_targets.append(PolicyTarget(row.pbs, probability.copy(), baseline.copy()))
        stats['solves'] += 1
        stats['sampled_iterations'].append(int(solved.sampled_iteration))
        diagnostics = dict(solved.diagnostics)
        stats['search_diagnostics'].append(dict(street=pbs.street, seconds=duration,
                                               diagnostics=diagnostics))
        stats['search_seconds'] += duration
        for key in ('counterfactual_hand_updates', 'tree_nodes', 'value_queries'):
            stats[key] += int(diagnostics.get(key, 0))
        return solved

    while current.phase != 'terminal':
        _check(deadline)
        if current.phase != 'decision':
            raise ValueError('An episode street must start at a public decision')
        solved = complete_solve(current)
        stats['street_roots'] += 1
        exploration_seat = int(rng.integers(2))
        stats['exploration_seats_by_street'][current.street] = exploration_seat
        # These private indices are used only by the trajectory sampler below.
        private_pair = sample_private_pair(current, rng)
        while current.phase == 'decision':
            _check(deadline)
            key = _context(current)
            sampling = _strategy(current, solved.sampled_profile[key])
            belief = _strategy(current, solved.sampled_belief_profile[key])
            actor, legal = current.actor, list(current.legal)
            probabilities = sampling[private_pair[actor], legal]
            explore = actor == exploration_seat and rng.random() < epsilon
            action = int(rng.choice(legal) if explore else rng.choice(legal, p=probabilities))
            stats['public_path'].append(dict(street=current.street, board=list(current.board), actor=actor, action=action,
                                             history=list(current.public_history), exploratory=bool(explore)))
            stats['actions'] += 1
            stats['exploratory_actions'] += int(explore)
            current = current.after_action(action, belief, game)
        del private_pair
        if current.phase == 'terminal':
            break
        # A separate uniform board yields an all-hand unbiased boundary label.
        labelled_cards = sample_board(current, rng, posterior=False)
        labelled_child = advance_board(current, labelled_cards, game)
        child_solution = complete_solve(labelled_child)
        target = chance_value_estimate(current, child_solution.value_target, labelled_cards)
        value_targets.append(ValueTarget(current, target))
        stats['chance_labels'] += 1
        # A fresh joint-posterior sample determines visitation, independent of
        # the uniform board used for the value label and its search result.
        next_cards = sample_board(current, rng, posterior=True)
        current = advance_board(current, next_cards, game)
    _check(deadline)
    stats.update(value_targets=len(value_targets), policy_targets=len(policy_targets),
                 labels_complete=True, likelihood_uses_exploration=False,
                 sampled_private_cards_in_search=False)
    return EpisodeResult(value_targets, policy_targets, stats)
