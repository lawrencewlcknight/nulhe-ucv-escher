"""Port of the active late-street HUNL P368 search; see docs/WIDE_P320_ADVANCED_SEARCH.md.
Frozen upstream source hashes are recorded in data/advanced_search_origin.json.
"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import replace
from itertools import combinations
from types import MappingProxyType
import math
import time
import numpy as np
from .search_game import DecisionView, state_from_view

class SearchBudgetExpired(RuntimeError):
    pass

HANDS = tuple(combinations(range(52), 2))
HAND_INDEX = {hand: index for index, hand in enumerate(HANDS)}
HAND_ARRAY = np.asarray(HANDS, dtype=np.int16)

def information_key(view: DecisionView) -> str:
    """Perfect recall within the exact learner action abstraction."""
    return repr((view.actor, tuple(sorted(view.hole_cards)), view.board_cards,
                 view.public_history))

def public_context(view: DecisionView) -> tuple:
    """A betting decision shared by every possible private holding."""
    return view.actor, view.board_cards, view.public_history

def normalise(probabilities):
    result = {int(a): float(p) for a, p in probabilities.items()}
    if not result or any(not math.isfinite(p) or p < 0 for p in result.values()):
        raise ValueError("Invalid action probabilities")
    mass = math.fsum(result.values())
    if mass <= 0:
        raise ValueError("Empty action probability mass")
    return {a: p / mass for a, p in result.items()}

def rebuild_public(game, history, board, hands):
    """Replay ONLY public actions, supplying independent hypothetical cards."""
    state = game.new_initial_state()
    cards = (*hands[0], *hands[1], *board)
    cursor = 0
    for code in history:
        if code == 0:
            if cursor >= len(cards):
                raise ValueError("Missing observed board cards")
            state.apply_native_action(int(cards[cursor]))
            cursor += 1
        else:
            state.apply_native_action(native_from_code(code))
    if cursor < 4:
        raise ValueError("Search starts after private dealing")
    return state

class BlueprintOracle:
    """Batched range queries and bounded per-hand inference cache."""
    def __init__(self, blueprint, capacity):
        self.blueprint = blueprint
        self.capacity = capacity
        self.cache = OrderedDict()
        self.rows = 0
        self.deadline = None

    def check_budget(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise SearchBudgetExpired()

    def probabilities(self, view):
        return self.many([view])[0]

    def many(self, views):
        keys = [information_key(v) for v in views]
        missing = {key: view for key, view in zip(keys, views) if key not in self.cache}
        found = {}
        items = list(missing.items())
        for offset in range(0, len(items), 256):
            self.check_budget()
            batch = items[offset:offset + 256]
            if hasattr(self.blueprint, "feature_encoder") and hasattr(self.blueprint, "model"):
                torch = self.blueprint._torch
                features = np.stack([self.blueprint.feature_encoder.information_state(state_from_view(v)._native, v.player) for _, v in batch])
                masks = np.asarray([v.legal_mask for _, v in batch], dtype=bool)
                with torch.inference_mode():
                    logits = self.blueprint.model(torch.as_tensor(features, dtype=torch.float32))
                    mask = torch.as_tensor(masks, dtype=torch.bool)
                    values = torch.softmax(logits.masked_fill(~mask, -1e21), dim=-1).cpu().numpy()
                policies = [normalise({a: float(row[a]) for a, legal in enumerate(v.legal_mask) if legal})
                            for row, (_, v) in zip(values, batch)]
            else:
                policies = [normalise(self.blueprint.action_probabilities(state_from_view(v)._native)) for _, v in batch]
            self.rows += len(batch)
            found.update((key, p) for (key, _), p in zip(batch, policies))
        # Collect before eviction; a single range batch may exceed capacity.
        result = [self.cache[key] if key in self.cache else found[key] for key in keys]
        for key, value in found.items():
            self.cache[key] = value
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return result

class PublicBeliefs:
    """Factorised private-hand reach, with exact card-blocker conditioning.

    Each player's reach is a function of that player's hand and public history.
    The joint root distribution multiplies these two reaches and chance/card
    compatibility. A floor mixes each observed action likelihood toward a
    uniform legal policy; it prevents impossible posteriors after unseen play.

    Solver policies at hypothetical nodes are speculative. A returned decision
    commits a separate all-hand model (blueprint for unsupported holdings).
    Once an action is observed, its model is frozen, even if its likelihood
    has not yet been evaluated. Neural blueprint rows are evaluated lazily;
    the blueprint is fixed throughout the hand.
    """
    def __init__(self, game, oracle, floor):
        self.game, self.oracle, self.floor = game, oracle, floor
        self.likelihood_cache = {}
        self.speculative_policies = {}
        self.committed_policies = {}
        self.observed_policies = {}
        self.off_menu_actions = 0

    def remember(self, solver):
        """Retain hypothetical policies without rewriting played decisions."""
        for key, node in solver.nodes.items():
            if node.average_updates and not key.startswith("('continuation'"):
                self.speculative_policies[key] = dict(solver.strategy(key, node.legal_actions))
        self.likelihood_cache = {
            key: value for key, value in self.likelihood_cache.items()
            if key[0] in self.observed_policies or key[0] in self.committed_policies
        }

    @staticmethod
    def _freeze(policies):
        return MappingProxyType({hand: MappingProxyType(dict(policy))
                                 for hand, policy in policies.items()})

    def _speculative_at(self, view):
        policies = {}
        if not self.speculative_policies:
            return self._freeze(policies)
        for hand in HANDS:
            policy = self.speculative_policies.get(information_key(replace(view, hole_cards=hand)))
            if policy is not None:
                policies[hand] = policy
        return self._freeze(policies)

    def commit(self, view, probabilities, solver=None):
        """Commit this decision, including fallback, before returning to play.

        Only this accepted solver supplies counterfactual rows. Earlier
        hypothetical solves must not fill missing rows. With no accepted solve,
        every holding uses the blueprint; the actual returned row is explicit.
        Repeated queries may replace a decision until its action is observed.
        """
        context = public_context(view)
        if context in self.observed_policies:
            raise ValueError("Cannot change a decision after its action was observed")
        policies = {}
        if solver is not None:
            # The solver exposes nodes by copy; materialise that snapshot once.
            nodes = solver.nodes
            for hand in HANDS:
                key = information_key(replace(view, hole_cards=hand))
                node = nodes.get(key)
                if node is not None and node.average_updates:
                    policies[hand] = solver.strategy(key, node.legal_actions)
        policies[tuple(sorted(view.hole_cards))] = probabilities
        self.committed_policies[context] = self._freeze(policies)
        self.likelihood_cache = {key: value for key, value in self.likelihood_cache.items()
                                 if key[0] != context}

    def observe(self, view):
        """Freeze every past action before a new solve can change its model.

        This includes actions omitted from a subsequent root range because
        they lie inside the new local game. No neural inference is needed,
        so bookkeeping can finish even when the search budget has elapsed.
        """
        dummy = tuple(c for c in range(52) if c not in view.board_cards)[:4]
        state = self.game.new_initial_state()
        cursor = 0
        for code in view.public_history:
            if code == 0:
                card = dummy[cursor] if cursor < 4 else view.board_cards[cursor - 4]
                state.apply_native_action(int(card))
                cursor += 1
            else:
                acting_view = state.decision_view()
                context = public_context(acting_view)
                if context not in self.observed_policies:
                    snapshot = self.committed_policies.get(context)
                    if snapshot is None:
                        snapshot = self._speculative_at(acting_view)
                    self.observed_policies[context] = snapshot
                state.apply_native_action(native_from_code(code))

    def likelihood(self, view, native):
        context = public_context(view)
        cache_key = (context, native)
        if cache_key in self.likelihood_cache:
            return self.likelihood_cache[cache_key]
        valid = ~np.isin(HAND_ARRAY, view.board_cards).any(axis=1)
        indices = np.flatnonzero(valid)
        try:
            action = view.native_actions.index(native)
        except ValueError:
            # All current internal opponents use this same exact menu. Fail
            # closed for off-menu remote opponents; no silent action rounding.
            self.off_menu_actions += 1
            raise ValueError("Off-menu public action: expand the search abstraction before live API use")
        snapshot = self.observed_policies.get(context)
        if snapshot is None:
            snapshot = self.committed_policies.get(context)
        if snapshot is None:
            snapshot = self._speculative_at(view)
        # Evaluate only unsupported holdings. Committing/freezing a model does
        # not require precomputing 1,326 neural rows at the decision deadline.
        missing = [i for i in indices if HANDS[i] not in snapshot]
        policies = self.oracle.many([replace(view, hole_cards=HANDS[i]) for i in missing])
        fallbacks = dict(zip(missing, policies))
        values = np.zeros(len(HANDS))
        uniform = 1 / sum(view.legal_mask)
        for index in indices:
            policy = snapshot.get(HANDS[index])
            if policy is None:
                policy = fallbacks[index]
            values[index] = (1 - self.floor) * policy.get(action, 0.0) + self.floor * uniform
        values.flags.writeable = False
        self.likelihood_cache[cache_key] = values
        return values

    def at(self, view, stop=None):
        self.observe(view)
        history = view.public_history if stop is None else view.public_history[:stop]
        dummy = tuple(c for c in range(52) if c not in view.board_cards)[:4]
        state = self.game.new_initial_state()
        reach = np.ones((2, len(HANDS)), dtype=np.float64)
        cursor = 0
        for code in history:
            self.oracle.check_budget()
            if code == 0:
                card = dummy[cursor] if cursor < 4 else view.board_cards[cursor - 4]
                state.apply_native_action(int(card))
                if cursor >= 4:
                    reach[:, (HAND_ARRAY == card).any(axis=1)] = 0
                cursor += 1
            else:
                acting = state.current_player()
                native = native_from_code(code)
                reach[acting] *= self.likelihood(state.decision_view(), native)
                mass = reach[acting].sum()
                if mass <= 0 or not math.isfinite(mass):
                    raise ValueError("Inconsistent public belief distribution")
                reach[acting] /= mass
                state.apply_native_action(native)
        return state, reach

def native_from_code(code):
    return {-1.: 0, -.5: 1, 1.: 2}[code]
