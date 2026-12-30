"""Frozen offline preflop table, Wide P320 flop and Range/DCFR v2 late search."""
import math
import time

import numpy as np

from .range_v2_model import RangeV2Policy
from .search_beliefs import HAND_INDEX


class OfflineRangeV2Policy(RangeV2Policy):
    def __init__(self, game, blueprint, config, predictor, tree, profile):
        self.tree = tree
        self.profile = np.array(profile, dtype=np.float64, copy=True)
        tree.validate(self.profile)
        self.profile.flags.writeable = False
        super().__init__(game, blueprint, config, predictor)

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        if view.street:
            return super().action_probabilities_from_view(view, decision_deadline=decision_deadline)
        start = time.monotonic()
        if view.actor != view.player or (decision_deadline is not None and not math.isfinite(decision_deadline)):
            raise ValueError("Invalid preflop observation or deadline")
        hand = tuple(sorted(view.hole_cards))
        if self.hero is not None and (self.hero != view.actor or self.hand != hand or
                view.public_history[:len(self.last_history)] != self.last_history):
            self.reset_hand()
        self.last_solve_diagnostics = {}
        self.hero, self.hand = view.actor, hand
        self.beliefs.observe(view)
        rows = self.tree.rows(view, self.profile)
        self._stats["offline_exact"] += 1
        chosen = rows[HAND_INDEX[hand]]
        self.beliefs.commit_rows(view, rows, chosen)
        self.last_rows, self.last_history = rows, view.public_history
        self._stats["street_0_decisions"] += 1
        self._stats["decisions"] += 1
        self._stats["decision_seconds"] += time.monotonic()-start
        return chosen
