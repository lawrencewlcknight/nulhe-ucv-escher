"""Search-conditioned opponent likelihoods and discounted full turn sweeps."""
from __future__ import annotations

from dataclasses import replace
import time

import numpy as np

from .advanced_search import CommittedBeliefs
from .combined_range_search import CombinedRangeSearch, _NativeOwner
from .combined_search import CombinedSearchPolicy
from .range_dcfr_native import _library
from .range_public import PBS
from .search_beliefs import HANDS, HAND_ARRAY, public_context


class DiscountedTurn(CombinedRangeSearch):
    """Use the archived Range/DCFR engine with Limit's existing full-sweep driver."""

    def __init__(self, *args, **kwargs):
        library = _library()
        super().__init__(*args, **kwargs)
        try:
            # The benchmark driver is hash-pinned, including its constructor.
            # Exchange only the empty native instance before any registration.
            if self.street != 2 or self.batch_size != 48 or self._native_tables or self._native_plans:
                raise ValueError("DCFR requires a fresh full turn solve")
            self._native_owner.close()
            valid = np.ascontiguousarray(self.kernels[self.board].valid, dtype=np.float64)
            handle = library.hunl_combined_create(self.threads, len(HANDS), self.street,
                self.average_delay, valid.ctypes.data, self.reach.ctypes.data)
            if not handle:
                raise RuntimeError("Unable to initialise discounted turn solver")
            self.native_library = library
            self._native_owner = _NativeOwner(library, handle)
            if library.hunl_combined_set_dcfr(handle):
                raise RuntimeError("Native DCFR rejected full turn solve")
            self._refresh_native()
            self._admit(0)
        except BaseException:
            self.close()
            raise

    def diagnostics(self):
        return dict(super().diagnostics(), solver="full48_dcfr_1.5_0_2")


def blueprint_matrix(view, oracle):
    """Complete conditional rows, including a valid placeholder on blocked hands."""
    valid = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(1))
    legal = np.asarray(view.legal_mask, dtype=bool)
    result = np.tile(legal / legal.sum(), (len(HANDS), 1))
    rows = oracle.full_range(view, valid)
    if rows is None:
        policies = oracle.many([replace(view, hole_cards=HANDS[i]) for i in valid])
        rows = [[p.get(a, 0.) for a in range(3)] for p in policies]
    result[valid] = rows
    if (not np.isfinite(result).all() or result.min() < 0 or result[:, ~legal].any()
            or not np.allclose(result.sum(1), 1., atol=1e-6)):
        raise ValueError("Invalid blueprint action distribution")
    return result


class LearnedBeliefs(CommittedBeliefs):
    """The predictor sees the public prefix strictly BEFORE the observed action."""

    def __init__(self, game, oracle, floor, predictor):
        super().__init__(game, oracle, floor)
        self.predictor = predictor
        self.updates = []

    def likelihood(self, view, native):
        context = public_context(view)
        if (view.street < 2 or context in self.own_contexts or native not in view.native_actions):
            return super().likelihood(view, native)
        key = context, native
        if key not in self.likelihood_cache:
            # at(prefix) replays only earlier actions, whose likelihoods are
            # already frozen. Never condition this prediction on future cards.
            state, reach = self.at(view)
            pbs = PBS.from_state(state, reach)
            prior = blueprint_matrix(view, self.oracle)
            rows, weight = self.predictor.predict(pbs, prior)
            self.oracle.check_budget()
            index = view.native_actions.index(native)
            values = ((1 - self.floor) * rows[:, index] + self.floor / sum(view.legal_mask))
            values[~pbs.valid] = 0.
            values.flags.writeable = False
            self.likelihood_cache[key] = values
            self.updates.append((context, index, weight, sum(view.legal_mask), prior[:, index].copy(),
                                 reach[view.actor].copy(), values))
        return self.likelihood_cache[key]


class RangeDCFRPolicy(CombinedSearchPolicy):
    def __init__(self, game, blueprint, config, predictor):
        self.predictor = predictor
        super().__init__(game, blueprint, config)

    def reset_hand(self):
        super().reset_hand()
        self.beliefs = LearnedBeliefs(self.game, self.oracle, self.config.range_floor,
                                      self.predictor)

    def _make_range_search(self, street, *args, **kwargs):
        if street == 2:
            kwargs["batch_size"] = 48
            return DiscountedTurn(*args, **kwargs)
        return super()._make_range_search(street, *args, **kwargs)


def turn_certificate(solver, deadline):
    """Exact restricted-game NashConv in bb, using the average strategy.

    Before the chance node, choose a best action only AFTER integrating
    future boards. After chance both players can respond to the public river.
    Each legal pair of holdings leaves 44 equally probable river cards.
    """
    if solver.street != 2 or not solver.iterations or len(solver.board_counts) != 48:
        raise ValueError("Expected a completed full turn solve")

    def walk(node, seat, other):
        if time.monotonic() >= deadline:
            raise TimeoutError("Turn best response exceeded audit budget")
        if node.kind == "terminal":
            kernel = solver.kernels[node.board]
            if node.folder is None:
                return kernel.showdown(other, player=seat, spent=node.spent)
            payoff = -node.spent[seat] if node.folder == seat else node.spent[1-seat]
            return (payoff / 100) * kernel.compatible_mass(other)
        result = np.zeros(len(HANDS))
        if node.kind == "chance":
            if node.children.keys() != solver.board_counts.keys():
                raise ValueError("Incomplete chance expansion")
            for child in node.children.values():
                valid = solver.kernels[child.board].valid
                result += valid * walk(child, seat, other * valid)
            return result / 44.
        if node.player == seat:
            # One maximum per private holding, never per joint deal.
            return np.maximum.reduce([walk(node.children[a], seat, other) for a in node.actions])
        policy = solver._average(node)
        for j, action in enumerate(node.actions):
            result += walk(node.children[action], seat, other * policy[:, j])
        return result

    values = [float(solver.reach[i] @ walk(solver.root, i, solver.reach[1-i])
                    / solver.joint_mass) for i in (0, 1)]
    if not np.isfinite(values).all() or sum(values) < -1e-7:
        raise ArithmeticError("Invalid turn best responses")
    return dict(best_response_bb=values, nashconv_bb=max(0., sum(values)))
