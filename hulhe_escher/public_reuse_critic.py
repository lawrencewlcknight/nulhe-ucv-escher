"""Frozen, public-range-conditioned current-strategy action control variates.

The two output seats contain child counterfactual sums, including the acting
opponent's action probability when that opponent acts. They are *not* search
or equilibrium values. Learning divides those sums by compatible opponent
factor mass and utility scale; inference restores both. No own-hand reach
enters the regression mask, and no actually dealt private cards are inputs.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from .rebel_public import FEATURE_SIZE, NUM_HANDS, PublicBeliefState, blocker_mass, encode_public


SCHEMA = 'hulhe_public_reuse_action_critic_v1'
RECORD_SCHEMA = SCHEMA + '_root'
INPUT_SIZE = FEATURE_SIZE + NUM_HANDS * 3
OUTPUT_SHAPE = (2, NUM_HANDS, 3)


def _generation(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError('Generation must be a nonnegative integer')
    return int(value)


def _inputs(pbs, policy, factor_reach, scale_bb):
    if pbs.phase != 'decision':
        raise ValueError('Action critic requires a public decision')
    scale_bb = float(scale_bb)
    if not np.isfinite(scale_bb) or scale_bb <= 0:
        raise ValueError('Utility scale must be positive and finite')
    factors = np.array(factor_reach, dtype=np.float64, copy=True)
    if (factors.shape != (2, NUM_HANDS) or not np.isfinite(factors).all()
            or np.any(factors < 0) or np.any(factors[:, ~pbs.valid_hands])):
        raise ValueError('Expected finite nonnegative board-compatible (2,1326) factors')
    policy = np.array(policy, dtype=np.float64, copy=True)
    if (policy.shape != (NUM_HANDS, 3) or not np.isfinite(policy).all()
            or np.any(policy < 0)):
        raise ValueError('Expected a finite nonnegative (1326,3) policy')
    illegal = [a for a in range(3) if a not in pbs.legal]
    if np.any(policy[:, illegal]):
        raise ValueError('Policy assigns probability to illegal actions')
    if not np.allclose(policy[pbs.valid_hands].sum(1), 1., atol=1e-7, rtol=1e-6):
        raise ValueError('Policy must normalize every compatible hand')
    policy[~pbs.valid_hands] = 0.

    # Usually this is a genuine PBS constructed with the actual raw factors,
    # rather than the caller's potentially stale normalized metadata ranges.
    metadata = {name: getattr(pbs, name) for name in (
        'public_history', 'board', 'phase', 'actor', 'legal', 'contributions')}
    try:
        actual = PublicBeliefState(**metadata, reach=factors)
        public_features = encode_public(actual, canonicalize=False).features
    except ValueError:
        # Counterfactual queries remain meaningful at zero joint reach, even
        # though PublicBeliefState intentionally rejects such distributions.
        # Use full support only for empty seats. Keep every nonempty factor's
        # independently normalized range, including incompatible point masses.
        normalized = factors.copy()
        for player in (0, 1):
            maximum = normalized[player].max()
            if maximum == 0:
                normalized[player] = pbs.valid_hands
            else:
                normalized[player] /= maximum
            normalized[player] /= normalized[player].sum(dtype=np.longdouble)
        fallback = PublicBeliefState(**metadata, reach=np.ones((2, NUM_HANDS)))
        public_features = encode_public(fallback, canonicalize=False).features
        public_features[:2 * NUM_HANDS] = normalized.ravel()
    features = np.concatenate((public_features, policy.astype(np.float32).ravel()))
    masses = np.stack([blocker_mass(factors[1-p], pbs.board) for p in (0, 1)])
    if not np.isfinite(features).all() or not np.isfinite(masses).all() or np.any(masses < 0):
        raise FloatingPointError('Nonfinite public features or compatible factor mass')
    masks = np.zeros(OUTPUT_SHAPE, dtype=bool)
    masks[:, :, list(pbs.legal)] = (masses > 0)[:, :, None]
    return features, masses, masks, scale_bb


def make_record(pbs, policy, factor_reach, raw_action_values, scale_bb,
                generation, root_id, exact):
    """Create one full public root in original HANDS order.

    ``raw_action_values[p, h, a]`` is the child counterfactual sum. In the
    nonacting seat it already includes the acting opponent's action reach;
    this routine never divides out that action probability.
    """
    features, masses, masks, scale_bb = _inputs(pbs, policy, factor_reach, scale_bb)
    raw = np.asarray(raw_action_values, dtype=np.float64)
    if raw.shape != OUTPUT_SHAPE or not np.isfinite(raw).all():
        raise ValueError('Expected finite (2,1326,3) child counterfactual sums')
    conditional = np.divide(raw, masses[:, :, None], out=np.zeros_like(raw),
                            where=masks) / scale_bb
    with np.errstate(over='ignore', invalid='ignore'):
        targets = conditional.astype(np.float32)
    if not np.isfinite(targets).all():
        raise FloatingPointError('Conditional action targets exceed finite float32 range')
    hash(root_id)
    return dict(schema=RECORD_SCHEMA, features=features, targets=targets, masks=masks,
                generation=_generation(generation), root_id=deepcopy(root_id),
                source='exact' if exact else 'sampled', street=int(pbs.street))


class _RangeActionNetwork(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        layers, inputs = [], INPUT_SIZE
        for _ in range(depth):
            layers.extend((nn.Linear(inputs, width), nn.GELU(), nn.LayerNorm(width)))
            inputs = width
        head = nn.Linear(width, int(np.prod(OUTPUT_SHAPE)))
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        self.net = nn.Sequential(*layers, head)

    def forward(self, features):
        return self.net(features).reshape(*features.shape[:-1], *OUTPUT_SHAPE)


def _record_copy(record):
    if record.get('schema') != RECORD_SCHEMA:
        raise ValueError('Action critic replay schema mismatch')
    result = deepcopy(record)
    for name, shape, dtype in (('features', (INPUT_SIZE,), np.float32),
                               ('targets', OUTPUT_SHAPE, np.float32),
                               ('masks', OUTPUT_SHAPE, bool)):
        value = np.asarray(record[name])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f'Invalid action critic replay {name}')
        if name == 'masks' and not np.isin(value, (0, 1)).all():
            raise ValueError('Action critic masks must be boolean')
        with np.errstate(over='ignore', invalid='ignore'):
            value = np.array(value, dtype=dtype, copy=True)
        if not np.isfinite(value).all():
            raise ValueError(f'Nonfinite action critic replay {name}')
        value.flags.writeable = False
        result[name] = value
    result['generation'] = _generation(record['generation'])
    if record['street'] not in (0, 1, 2, 3) or record['source'] not in ('exact', 'sampled'):
        raise ValueError('Invalid action critic replay metadata')
    hash(record['root_id'])
    return result


class RangeActionCritic:
    """Independent learner with a frozen inference snapshot and recent-root FIFO.

    Repeated ``root_id`` entries replace their earlier policy targets. Sampling
    allocates equal minibatch quotas to represented streets and samples roots
    uniformly within each street. The target snapshot changes only after a
    complete successful fit, or an explicit snapshot/checkpoint load.
    ``inference_only=True`` omits the train model, optimizer and replay.
    """
    def __init__(self, *, seed=0, width=256, depth=3, capacity=8192, batch_size=32,
                 train_steps=256, learning_rate=.0003, max_age=16, inference_only=False):
        if any(type(v) is not int or v < 1 for v in (width, depth, capacity, batch_size, train_steps)):
            raise ValueError('Critic sizes and training steps must be positive integers')
        if type(max_age) is not int or max_age < 0 or type(seed) is not int or seed < 0:
            raise ValueError('Critic seed and replay max age must be nonnegative integers')
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError('Critic learning rate must be positive and finite')
        self.config = dict(seed=seed, width=width, depth=depth, capacity=capacity,
                           batch_size=batch_size, train_steps=train_steps,
                           learning_rate=float(learning_rate), max_age=max_age)
        self.inference_only = bool(inference_only)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            network = _RangeActionNetwork(width, depth)
        self.target_model = network.eval().requires_grad_(False)
        self.model = None if self.inference_only else deepcopy(network).train().requires_grad_(True)
        self.optimizer = (None if self.inference_only else
                          torch.optim.Adam(self.model.parameters(), lr=learning_rate))
        self.replay = None if self.inference_only else OrderedDict()
        self.rng = np.random.default_rng(seed)
        self.steps = self.version = self.total_added = self.total_pruned = 0
        self.generation = None

    def raw_values(self, pbs, policy, factor_reach, scale_bb):
        features, masses, masks, scale_bb = _inputs(pbs, policy, factor_reach, scale_bb)
        with torch.inference_mode():
            predictions = self.target_model(torch.from_numpy(features)).numpy().astype(np.float64)
        if not np.isfinite(predictions).all():
            raise FloatingPointError('Nonfinite frozen action critic prediction')
        raw = np.where(masks, predictions, 0.) * masses[:, :, None] * scale_bb
        if not np.isfinite(raw).all():
            raise FloatingPointError('Nonfinite reconstructed counterfactual values')
        return raw

    def add_records(self, records):
        if self.inference_only:
            raise RuntimeError('Inference-only critic has no replay')
        records = [_record_copy(record) for record in records]
        for record in records:
            root_id = record['root_id']
            # A delayed older task must not overwrite a newer strategy target.
            if root_id in self.replay and self.replay[root_id]['generation'] > record['generation']:
                continue
            self.replay.pop(root_id, None)
            self.replay[root_id] = record
            self.total_added += 1
            if len(self.replay) > self.config['capacity']:
                self.replay.popitem(last=False)
        return len(self.replay)

    def _sample(self, groups):
        streets = sorted(groups)
        quota, remainder = divmod(self.config['batch_size'], len(streets))
        extras = set(self.rng.permutation(streets)[:remainder])
        records = []
        for street in streets:
            count = quota + int(street in extras)
            indices = self.rng.choice(len(groups[street]), count, replace=count > len(groups[street]))
            records.extend(groups[street][int(index)] for index in indices)
        return {name: torch.from_numpy(np.stack([row[name] for row in records]))
                for name in ('features', 'targets', 'masks')}

    def train_model(self, generation):
        if self.inference_only:
            raise RuntimeError('Inference-only critic cannot train')
        generation = _generation(generation)
        if any(record['generation'] > generation for record in self.replay.values()):
            raise ValueError('Cannot fit replay from a future strategy generation')
        obsolete = [key for key, row in self.replay.items()
                    if generation - row['generation'] > self.config['max_age']]
        for key in obsolete:
            del self.replay[key]
        self.total_pruned += len(obsolete)
        groups = {}
        for row in self.replay.values():
            if row['masks'].any():
                groups.setdefault(row['street'], []).append(row)
        diagnostics = dict(version=self.version, generation=generation,
            replay_roots=len(self.replay), pruned_roots=len(obsolete),
            street_roots={street: len(rows) for street, rows in groups.items()},
            optimizer_steps=0, loss=None)
        if not groups:
            return diagnostics
        losses = []
        for _ in range(self.config['train_steps']):
            batch = self._sample(groups)
            self.optimizer.zero_grad(set_to_none=True)
            prediction = self.model(batch['features'])
            squared = (prediction - batch['targets']).square()
            masks = batch['masks']
            loss = ((squared * masks).flatten(1).sum(1) /
                    masks.flatten(1).sum(1).clamp_min(1)).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite action critic regression loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10., error_if_nonfinite=True)
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite action critic gradient')
            self.optimizer.step()
            if any(not torch.isfinite(parameter).all() for parameter in self.model.parameters()):
                raise FloatingPointError('Nonfinite action critic fit parameters')
            self.steps += 1
            losses.append(float(loss.detach()))
        self.target_model.load_state_dict(self.model.state_dict(), strict=True)
        self.version += 1
        self.generation = generation
        diagnostics.update(version=self.version, optimizer_steps=len(losses), loss=float(np.mean(losses)))
        return diagnostics

    def inference_state(self):
        """An independent CPU snapshot with no optimizer or replay payload."""
        return deepcopy(dict(schema=SCHEMA, width=self.config['width'], depth=self.config['depth'],
                             version=self.version, generation=self.generation,
                             model=self.target_model.state_dict()))

    def load_inference_state(self, state):
        if (state.get('schema') != SCHEMA or state.get('width') != self.config['width']
                or state.get('depth') != self.config['depth']):
            raise ValueError('Action critic inference schema or architecture mismatch')
        if any(not torch.isfinite(tensor).all() for tensor in state['model'].values()):
            raise ValueError('Nonfinite action critic inference snapshot')
        self.target_model.load_state_dict(state['model'], strict=True)
        self.version, self.generation = int(state['version']), state['generation']

    def state_dict(self):
        return deepcopy(dict(schema=SCHEMA, config=self.config, inference_only=self.inference_only,
            inference=self.inference_state(), model=None if self.model is None else self.model.state_dict(),
            optimizer=None if self.optimizer is None else self.optimizer.state_dict(),
            replay=None if self.replay is None else list(self.replay.values()),
            rng=self.rng.bit_generator.state, steps=self.steps,
            total_added=self.total_added, total_pruned=self.total_pruned))

    def load_state_dict(self, state):
        if (state.get('schema') != SCHEMA or state.get('config') != self.config
                or state.get('inference_only') != self.inference_only):
            raise ValueError('Action critic training schema or configuration mismatch')
        self.load_inference_state(state['inference'])
        if not self.inference_only:
            self.model.load_state_dict(state['model'], strict=True)
            self.optimizer.load_state_dict(deepcopy(state['optimizer']))
            records = [_record_copy(record) for record in state['replay']]
            self.replay = OrderedDict((row['root_id'], row) for row in records)
            if len(self.replay) != len(records) or len(records) > self.config['capacity']:
                raise ValueError('Invalid action critic checkpoint replay')
        self.rng.bit_generator.state = deepcopy(state['rng'])
        self.steps = int(state['steps'])
        self.total_added = int(state['total_added'])
        self.total_pruned = int(state['total_pruned'])
