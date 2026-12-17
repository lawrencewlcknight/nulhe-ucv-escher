"""Independent full-range value and policy learners for HULHE ReBeL.

The policy is an explicit UCV/ReBeL hybrid: a frozen, complete UCV strategy
is both an input and a log-probability reference. A small legal-action uniform
mixture gives the reference finite support, so probability-MSE can revive
zero-prior actions. A zero-initialized residual starts at the smoothed strategy;
the mixture is not a floor on learned predictions. The value
network has no UCV-prior input. Replay samples public roots, never own-reach
sampled hands; every root produces all 1,326 private-hand outputs.
"""
from __future__ import annotations

from collections import deque
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .rebel_public import FEATURE_SIZE, NUM_HANDS, encode_public

SCHEMA = 'hulhe_rebel_full_range_v3'


def _mlp(input_size, output_size, width, depth, zero_output):
    if width < 1 or depth < 1:
        raise ValueError('Network width and depth must be positive')
    layers = []
    for _ in range(depth):
        layers.extend((nn.Linear(input_size, width), nn.GELU(), nn.LayerNorm(width)))
        input_size = width
    head = nn.Linear(width, output_size)
    if zero_output:
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


class RangeValueNetwork(nn.Module):
    def __init__(self, width=1536, depth=6, zero_output=True):
        super().__init__()
        self.net = _mlp(FEATURE_SIZE, 2 * NUM_HANDS, width, depth, zero_output)

    def forward(self, features):
        return self.net(features).reshape(*features.shape[:-1], 2, NUM_HANDS)


class RangePolicyNetwork(nn.Module):
    def __init__(self, width=1536, depth=6):
        super().__init__()
        self.net = _mlp(FEATURE_SIZE + NUM_HANDS * 3, NUM_HANDS * 3, width, depth, True)

    def forward(self, features, prior):
        joined = torch.cat((features, prior.flatten(start_dim=features.ndim - 1)), dim=-1)
        return self.net(joined).reshape(*features.shape[:-1], NUM_HANDS, 3)


def _orbit_average(values, orbits, hand_axis):
    """Tie-equivalent suit outputs share one prediction, retaining every row."""
    values = values.movedim(hand_axis, 1)
    # Shapes are batch x hands x output_channels, with 2 values or 3 actions.
    index = orbits.unsqueeze(-1).expand_as(values)
    summed = torch.zeros_like(values).scatter_add_(1, index, values)
    counts = torch.zeros_like(orbits, dtype=values.dtype).scatter_add_(
        1, orbits, torch.ones_like(orbits, dtype=values.dtype))
    averaged = summed / counts.clamp_min(1).unsqueeze(-1)
    return averaged.gather(1, index).movedim(1, hand_axis)


def _policy_probabilities(residual, prior, legal, prior_uniform_mix):
    # Smooth the finite log reference, not the final policy. The original UCV
    # prior still conditions the network and is retained verbatim in replay.
    # A 1e-12 clamp alone makes probability-MSE gradients numerically unusable
    # when search supervision tries to revive a zero-prior legal action.
    uniform = legal.to(prior.dtype) / legal.sum(dim=-1, keepdim=True)
    reference = (1-prior_uniform_mix)*prior + prior_uniform_mix*uniform[:, None, :]
    logits = torch.log(reference.clamp_min(torch.finfo(prior.dtype).tiny)) + residual
    return torch.softmax(logits.masked_fill(~legal[:, None, :], -torch.inf), dim=-1)


def _validated_strategy(pbs, strategy):
    array = np.array(strategy, dtype=np.float32, copy=True)
    if pbs.phase != 'decision':
        raise ValueError('Policy inference and targets require a public decision')
    if array.shape != (NUM_HANDS, 3) or not np.isfinite(array).all() or (array < 0).any():
        raise ValueError('Expected finite nonnegative full-hand strategy probabilities')
    illegal = [a for a in range(3) if a not in pbs.legal]
    if np.any(array[:, illegal]):
        raise ValueError('Strategy assigns positive probability to illegal actions')
    sums = array.sum(1)
    if not np.allclose(sums[pbs.valid_hands], 1, atol=1e-5):
        raise ValueError('Every board-compatible hand needs a normalized strategy')
    # Blocked hands are represented explicitly but never used as supervision.
    array[~pbs.valid_hands] = 0
    array[~pbs.valid_hands, pbs.legal[0]] = 1
    array /= array.sum(1, keepdims=True)
    return array


class PublicRootReplay:
    """Bounded FIFO of independent, fixed-shape float32 public-root arrays."""
    def __init__(self, capacity):
        if int(capacity) != capacity or capacity < 1:
            raise ValueError('Replay capacity must be a positive integer')
        self.capacity = int(capacity)
        self.records = deque(maxlen=self.capacity)
        self.total_added = 0
        self.shapes = None

    def __len__(self):
        return len(self.records)

    def append(self, record):
        record = {name: np.array(value, dtype=np.float32, copy=True) for name, value in record.items()}
        shapes = {name: value.shape for name, value in record.items()}
        if self.shapes is not None and shapes != self.shapes:
            raise ValueError('Replay records must have the same named, fixed-shape arrays')
        if any(not value.size or not np.isfinite(value).all() for value in record.values()):
            raise ValueError('Replay arrays must be finite and nonempty')
        self.shapes = shapes
        for value in record.values():
            value.flags.writeable = False
        self.records.append(record)
        self.total_added += 1

    def sample(self, batch_size, rng):
        if batch_size < 1 or not self.records:
            raise ValueError('Need a positive minibatch size and nonempty replay')
        indices = rng.choice(len(self.records), size=min(int(batch_size), len(self.records)), replace=False)
        rows = [self.records[int(index)] for index in indices]
        return {key: torch.from_numpy(np.stack([row[key] for row in rows])) for key in rows[0]}

    def state_dict(self):
        return dict(capacity=self.capacity, total_added=self.total_added,
                    records=[{key: torch.from_numpy(value.copy()) for key, value in row.items()}
                             for row in self.records])

    def readonly_state_dict(self):
        """Borrow immutable arrays for synchronous serialization while paused.

        Containers are independent; replay payload is shared and must never be
        written by the caller. Use state_dict for an independent snapshot.
        """
        return dict(capacity=self.capacity, total_added=self.total_added,
                    records=[dict(row) for row in self.records])

    def load_state_dict(self, state):
        if int(state['capacity']) != self.capacity:
            raise ValueError('Replay capacity differs from checkpoint')
        self.records.clear()
        self.shapes = None
        self.total_added = 0
        if len(state['records']) > self.capacity:
            raise ValueError('Checkpoint replay exceeds capacity')
        for row in state['records']:
            self.append({key: value.detach().cpu().numpy() if torch.is_tensor(value) else value
                         for key, value in row.items()})
        if state['total_added'] < len(self.records):
            raise ValueError('Invalid replay insertion counter')
        self.total_added = int(state['total_added'])


class FrozenRebelModels:
    """Read-only model snapshot for a complete self-play collection round."""
    def __init__(self, value_model, policy_model, copy_models=True, *, canonicalize=False,
                 prior_uniform_mix=.01):
        if not 0 < prior_uniform_mix <= 1:
            raise ValueError('The prior uniform mixture must be positive and at most one')
        self.canonicalize = bool(canonicalize)
        self.prior_uniform_mix = float(prior_uniform_mix)
        self.value_model = copy.deepcopy(value_model) if copy_models else value_model
        self.policy_model = copy.deepcopy(policy_model) if copy_models else policy_model
        if copy_models:
            for model in (self.value_model, self.policy_model):
                model.eval()
                model.requires_grad_(False)

    def state_dict(self):
        return copy.deepcopy(dict(schema=SCHEMA + '_frozen',
                                  width=self.value_model.net[0].out_features,
                                  depth=sum(isinstance(layer, nn.GELU) for layer in self.value_model.net),
                                  canonicalize=self.canonicalize,
                                  prior_uniform_mix=self.prior_uniform_mix,
                                  value_model=self.value_model.state_dict(),
                                  policy_model=self.policy_model.state_dict()))

    @classmethod
    def from_state_dict(cls, state):
        if state.get('schema') != SCHEMA + '_frozen':
            raise ValueError('Frozen model schema differs from checkpoint')
        with torch.random.fork_rng(devices=[]):
            value = RangeValueNetwork(state['width'], state['depth'])
            policy = RangePolicyNetwork(state['width'], state['depth'])
        value.load_state_dict(state['value_model'])
        policy.load_state_dict(state['policy_model'])
        return cls(value, policy, canonicalize=state['canonicalize'],
                   prior_uniform_mix=state['prior_uniform_mix'])

    def values(self, pbs):
        return self.many_values([pbs])[0]

    def many_values(self, pbss):
        """Evaluate public roots in one dense forward pass, preserving all hands."""
        pbss = list(pbss)
        if not pbss:
            return np.zeros((0, 2, NUM_HANDS), dtype=np.float64)
        encodings = [encode_public(pbs, canonicalize=self.canonicalize) for pbs in pbss]
        with torch.inference_mode():
            features = torch.from_numpy(np.stack([encoding.features for encoding in encodings]))
            orbits = torch.from_numpy(np.stack([encoding.orbits for encoding in encodings]))
            values = self.value_model(features)
            if self.canonicalize:
                values = _orbit_average(values, orbits, 2)
            values = values.numpy()
        result = np.stack([encoding.original(value) for encoding, value in zip(encodings, values)]).astype(np.float64)
        for row, pbs in zip(result, pbss):
            row[:, ~pbs.valid_hands] = 0
        return result

    def policy(self, pbs, prior):
        prior = _validated_strategy(pbs, prior)
        encoding = encode_public(pbs, strategy=prior, canonicalize=self.canonicalize)
        canonical_prior = encoding.canonical(prior, hand_axis=0)
        legal = np.zeros(3, dtype=bool)
        legal[list(pbs.legal)] = True
        with torch.inference_mode():
            features = torch.from_numpy(encoding.features).unsqueeze(0)
            priors = torch.from_numpy(canonical_prior).unsqueeze(0)
            orbits = torch.from_numpy(encoding.orbits).unsqueeze(0)
            residual = self.policy_model(features, priors)
            if self.canonicalize:
                residual = _orbit_average(residual, orbits, 1)
            policies = _policy_probabilities(residual, priors, torch.from_numpy(legal).unsqueeze(0),
                                              self.prior_uniform_mix)[0].numpy()
        result = encoding.original(policies, hand_axis=0).astype(np.float64)
        result[:, [a for a in range(3) if a not in pbs.legal]] = 0
        result /= result.sum(1, keepdims=True)
        result[~pbs.valid_hands] = 0
        return result


class RebelLearner(FrozenRebelModels):
    def __init__(self, width=1536, depth=6, *, value_replay_capacity=2048,
                 policy_replay_capacity=8192, replay_capacity=None, learning_rate=1e-3,
                 seed=0, zero_value_output=True, huber_delta=1.0, gradient_clip=10.0,
                 canonicalize=False, prior_uniform_mix=.01):
        if replay_capacity is not None:
            value_replay_capacity = policy_replay_capacity = replay_capacity
        if learning_rate <= 0 or huber_delta <= 0 or gradient_clip <= 0:
            raise ValueError('Learning rate, Huber delta, and gradient clip must be positive')
        self.config = dict(width=int(width), depth=int(depth), value_replay_capacity=int(value_replay_capacity),
                           policy_replay_capacity=int(policy_replay_capacity), learning_rate=float(learning_rate),
                           seed=int(seed), zero_value_output=bool(zero_value_output),
                           canonicalize=bool(canonicalize),
                           prior_uniform_mix=float(prior_uniform_mix),
                           huber_delta=float(huber_delta), gradient_clip=float(gradient_clip))
        # Model initialization is reproducible without perturbing a caller's RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            value_model = RangeValueNetwork(width, depth, zero_value_output)
            policy_model = RangePolicyNetwork(width, depth)
        super().__init__(value_model, policy_model, copy_models=False, canonicalize=canonicalize,
                         prior_uniform_mix=prior_uniform_mix)
        self.value_optimizer = torch.optim.Adam(self.value_model.parameters(), lr=learning_rate)
        self.policy_optimizer = torch.optim.Adam(self.policy_model.parameters(), lr=learning_rate)
        self.value_replay = PublicRootReplay(value_replay_capacity)
        self.policy_replay = PublicRootReplay(policy_replay_capacity)
        self.rng = np.random.default_rng(seed)
        self.value_steps = 0
        self.policy_steps = 0

    def frozen_models(self):
        return FrozenRebelModels(self.value_model, self.policy_model, canonicalize=self.canonicalize,
                                 prior_uniform_mix=self.prior_uniform_mix)

    def add_value(self, pbs, target):
        target = np.asarray(target, dtype=np.float32)
        if target.shape != (2, NUM_HANDS) or not np.isfinite(target).all():
            raise ValueError('Value target must contain two finite full-hand vectors')
        encoding = encode_public(pbs, canonicalize=self.canonicalize)
        weights = np.stack([pbs.compatible_mass(player) for player in (0, 1)]).astype(np.float32)
        self.value_replay.append(dict(features=encoding.features, orbits=encoding.orbits,
                                     target=encoding.canonical(target), weights=encoding.canonical(weights)))

    def add_policy(self, pbs, target, prior):
        target = _validated_strategy(pbs, target)
        prior = _validated_strategy(pbs, prior)
        encoding = encode_public(pbs, strategy=prior, canonicalize=self.canonicalize)
        legal = np.zeros(3, dtype=np.float32)
        legal[list(pbs.legal)] = 1
        self.policy_replay.append(dict(features=encoding.features, orbits=encoding.orbits,
                                      target=encoding.canonical(target, hand_axis=0),
                                      prior=encoding.canonical(prior, hand_axis=0), legal=legal,
                                      weights=encoding.canonical(pbs.compatible_mass(pbs.actor))))

    def train_values(self, batch_size=32):
        batch = self.value_replay.sample(batch_size, self.rng)
        self.value_model.train()
        prediction = self.value_model(batch['features'])
        if self.canonicalize:
            prediction = _orbit_average(prediction, batch['orbits'].long(), 2)
        errors = F.huber_loss(prediction, batch['target'], reduction='none', delta=self.config['huber_delta'])
        # Per-root normalization keeps root sampling independent of its reach
        # concentration. Own reach never appears in these counterfactual weights.
        denominator = batch['weights'].sum(dim=(1, 2)).clamp_min(1e-20)
        loss = ((errors * batch['weights']).sum(dim=(1, 2)) / denominator).mean()
        self.value_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.value_model.parameters(), self.config['gradient_clip'])
        self.value_optimizer.step()
        self.value_steps += 1
        return float(loss.detach())

    def train_policy(self, batch_size=32):
        batch = self.policy_replay.sample(batch_size, self.rng)
        self.policy_model.train()
        residual = self.policy_model(batch['features'], batch['prior'])
        if self.canonicalize:
            residual = _orbit_average(residual, batch['orbits'].long(), 1)
        probability = _policy_probabilities(residual, batch['prior'], batch['legal'].bool(), self.prior_uniform_mix)
        errors = (probability - batch['target']).square().mean(dim=-1)
        denominator = batch['weights'].sum(dim=1).clamp_min(1e-20)
        loss = ((errors * batch['weights']).sum(dim=1) / denominator).mean()
        self.policy_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_model.parameters(), self.config['gradient_clip'])
        self.policy_optimizer.step()
        self.policy_steps += 1
        return float(loss.detach())

    def state_dict(self):
        # Snapshot semantics matter: optimizer steps after this call must not
        # mutate an in-memory checkpoint used for exact-resume verification.
        return copy.deepcopy(dict(schema=SCHEMA, config=self.config,
                                  value_model=self.value_model.state_dict(),
                                  policy_model=self.policy_model.state_dict(),
                                  value_optimizer=self.value_optimizer.state_dict(),
                                  policy_optimizer=self.policy_optimizer.state_dict(),
                                  value_replay=self.value_replay.state_dict(),
                                  policy_replay=self.policy_replay.state_dict(),
                                  value_steps=self.value_steps, policy_steps=self.policy_steps,
                                  rng=self.rng.bit_generator.state, torch_rng=torch.get_rng_state()))

    def load_state_dict(self, state):
        if state.get('schema') != SCHEMA or state.get('config') != self.config:
            raise ValueError('Learner schema/configuration differs from checkpoint')
        self.value_model.load_state_dict(state['value_model'])
        self.policy_model.load_state_dict(state['policy_model'])
        self.value_optimizer.load_state_dict(copy.deepcopy(state['value_optimizer']))
        self.policy_optimizer.load_state_dict(copy.deepcopy(state['policy_optimizer']))
        self.value_replay.load_state_dict(state['value_replay'])
        self.policy_replay.load_state_dict(state['policy_replay'])
        self.value_steps, self.policy_steps = int(state['value_steps']), int(state['policy_steps'])
        self.rng.bit_generator.state = copy.deepcopy(state['rng'])
        torch.set_rng_state(state['torch_rng'])

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        torch.save(self.state_dict(), temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        result = cls(**state['config'])
        result.load_state_dict(state)
        return result
