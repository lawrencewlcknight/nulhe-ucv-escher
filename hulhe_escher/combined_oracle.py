"""Exact Wide P320 range inference with reuse of the two card-only branches."""
from dataclasses import replace

import numpy as np

from .betting_features import betting_features, public_rounds
from .features import HULHEFeatureEncoder, StructuredHULHEMLP
from .search_beliefs import (BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX,
                             information_key, normalise, public_context)
from .search_game import state_from_view


class CombinedOracle(BlueprintOracle):
    def __init__(self, blueprint, capacity):
        super().__init__(blueprint, capacity)
        self.boards = {}
        self.contexts = {}
        self.branch_hits = 0

    def full_range(self, view, indices):
        """Return a complete range in canonical HANDS order for one public context."""
        model = getattr(self.blueprint, 'model', None)
        encoder = getattr(self.blueprint, 'feature_encoder', None)
        if type(encoder) is not HULHEFeatureEncoder or type(model) is not StructuredHULHEMLP:
            return None
        self.check_budget()
        key = public_context(view)
        if key in self.contexts:
            return self.contexts[key]
        board = tuple(view.board_cards)
        if not np.array_equal(indices, np.flatnonzero(~np.isin(HAND_ARRAY, board).any(axis=1))):
            raise ValueError('Expected the full board-compatible range')
        torch = self.blueprint._torch
        split = model.layout.card_size
        stop = split + model.layout.strategic_size
        native = state_from_view(view)._native
        rounds = public_rounds(native)
        public = encoder._context(native, encoder._raw(native, view.player), len(board))
        results = []
        with torch.inference_mode():
            if board not in self.boards:
                branches = []
                for offset in range(0, len(indices), 256):
                    self.check_budget()
                    features = np.stack([encoder.information_state(
                        state_from_view(replace(view, hole_cards=HANDS[i]))._native, view.player)
                        for i in indices[offset:offset+256]])
                    strategic = features[:, split:stop].copy()
                    branches.append((strategic, model.card_encoder(torch.as_tensor(features[:, :split])),
                                     model.strategic_encoder(torch.as_tensor(strategic))))
                self.boards[board] = branches
            else:
                self.branch_hits += 1
            for strategic, cards, strength in self.boards[board]:
                self.check_budget()
                # Recompute all six hand-dependent betting interactions at the
                # current price. Only cards and strategic features are invariant.
                economics = np.stack([betting_features(rounds, view.player, row, actor=view.actor)
                                      for row in strategic])
                context = np.concatenate((np.tile(public[:-3], (len(cards), 1)), economics,
                                          np.tile(public[-3:], (len(cards), 1))), axis=1)
                branch = model.context_encoder(torch.as_tensor(context))
                logits = model.output(model.trunk(torch.cat((cards, branch, strength), dim=-1)))
                mask = torch.as_tensor(view.legal_mask, dtype=torch.bool)
                results.append(torch.softmax(logits.masked_fill(~mask, -1e21), dim=-1).numpy())
        values = np.concatenate(results).astype(np.float64)
        if not np.isfinite(values).all() or np.any(values.sum(axis=1) <= 0):
            raise ValueError('Invalid Wide P320 range inference')
        values /= values.sum(axis=1, keepdims=True)
        self.contexts[key] = values
        self.rows += len(values)
        return values

    def many(self, views):
        if len(views) >= 256 and all(public_context(v) == public_context(views[0]) for v in views):
            indices = np.flatnonzero(~np.isin(HAND_ARRAY, views[0].board_cards).any(axis=1))
            values = self.full_range(views[0], indices)
            if values is not None:
                positions = {int(i): j for j, i in enumerate(indices)}
                for v in views:
                    j = positions[HAND_INDEX[tuple(sorted(v.hole_cards))]]
                    self.cache[information_key(v)] = normalise({
                        a: float(values[j, a]) for a, legal in enumerate(v.legal_mask) if legal})
        return super().many(views)
