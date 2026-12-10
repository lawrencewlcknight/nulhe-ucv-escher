"""Frozen, all-hand UCV regret strategy used as a ReBeL policy prior.

The base regret learner is not trained on equilibrium values as if they were
instantaneous regret increments. Its current strategy instead conditions the
public-belief policy network. Each search generation sees immutable base models.
"""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import replace

import numpy as np
import torch

from .features import FeatureLayout, StructuredHULHEMLP, encoder_from_metadata
from .search_beliefs import HANDS
from .search_game import state_from_view


class FrozenUCVPrior:
    def __init__(self, models, encoder, *, capacity=512):
        self.models = tuple(models)
        self.feature_encoder = encoder
        self.capacity = int(capacity)
        self.cache = OrderedDict()
        self.rows = 0
        for model in self.models:
            model.eval()
            model.requires_grad_(False)

    @classmethod
    def from_solver(cls, solver):
        return cls([deepcopy(t.model).cpu() for t in solver.regret_trainers],
                   deepcopy(solver.feature_encoder))

    def __call__(self, pbs):
        if pbs.phase != 'decision':
            raise ValueError('A UCV prior is defined only at a decision')
        key = (pbs.public_history, pbs.board, pbs.actor)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key].copy()
        view = pbs.public_state().decision_view()
        indices = np.flatnonzero(pbs.valid_hands)
        result = np.zeros((len(HANDS), 3), np.float64)
        legal = np.zeros(3, bool)
        legal[list(pbs.legal)] = True
        for start in range(0, len(indices), 256):
            ids = indices[start:start+256]
            features = np.stack([
                self.feature_encoder.information_state(
                    state_from_view(replace(view, hole_cards=HANDS[i]))._native, pbs.actor)
                for i in ids])
            with torch.inference_mode():
                predictions = self.models[pbs.actor](torch.as_tensor(features, dtype=torch.float32))
                positive = predictions.clamp_min(0).cpu().numpy().astype(np.float64)
            positive[:, ~legal] = 0
            mass = positive.sum(1, keepdims=True)
            result[ids] = np.divide(positive, mass, out=np.broadcast_to(
                legal / legal.sum(), positive.shape).copy(), where=mass > 0)
        self.rows += len(indices)
        self.cache[key] = result.copy()
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return result

    def state_dict(self):
        return dict(encoder=self.feature_encoder.metadata(),
                    metadata=[m.checkpoint_metadata() for m in self.models],
                    models=[{k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                            for m in self.models])

    @classmethod
    def from_state_dict(cls, state):
        encoder = encoder_from_metadata(state['encoder'])
        models = []
        for metadata, weights in zip(state['metadata'], state['models'], strict=True):
            if metadata['type'] not in ('structured_hulhe_mlp_v1', 'structured_hulhe_mlp_v2'):
                raise ValueError('This experiment requires the established wide MLP baseline')
            model = StructuredHULHEMLP(encoder.policy_layout, metadata['hidden_layers'],
                                      metadata['output_size'], branch_width=metadata['branch_width'])
            if model.checkpoint_metadata() != metadata:
                raise ValueError('UCV prior architecture mismatch')
            model.load_state_dict(weights)
            models.append(model)
        if len(models) != 2:
            raise ValueError('Both player regret models are required')
        return cls(models, encoder)
