"""Read-only snapshot inference, prefix correction and experimental replay.

Only earlier TRAVERSER actions enter b/q. Opponent strategy reach is already
present in sampling. The current recorded action and all suffixes are excluded.
No production traversal, regret targets or training configuration are changed.
"""
from copy import deepcopy
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from unbiased_escher.estimator import residual_adaptive_sampling_policy
from unbiased_escher.replay_grouping import exact_group_indices, IndexedFeatureRows
from unbiased_escher.solver import ResidualCalibrationTrainer
from vr_deep_cfr.solver import RegretTrainer

from .checkpointing import LoadedHULHEPolicy, sha256_file
from .features import StructuredHULHEMLP, FeatureLayout
from .game import load_hulhe_game, serialisable_game_definition
from .policy_replay_artifacts import read_metadata
from .policy_sampling_experiment import model_hash


def prefix_step(log_ratio, reference, proposal):
    if not (0 < reference <= 1 and 0 < proposal <= 1):
        raise ValueError('Prefix correction requires positive probabilities')
    value = log_ratio + math.log(reference) - math.log(proposal)
    if not math.isfinite(value):
        raise FloatingPointError('Nonfinite log prefix ratio')
    return value


def ratio_value(log_ratio):
    value = math.exp(log_ratio)
    if not math.isfinite(value) or value <= 0:
        raise FloatingPointError('Prefix weight overflow/underflow; weights are never clipped')
    return value


class FrozenSnapshot:
    """Restore neural metadata only. No historical replay or optimizer allocation."""
    def __init__(self, state, policy):
        self.game = load_hulhe_game()
        loaded = LoadedHULHEPolicy(self.game, policy)
        _, metadata = read_metadata(state)
        config, payload = metadata['config'], loaded.checkpoint
        if (metadata['game'] != serialisable_game_definition()
                or metadata['encoder'] != payload['feature_encoder']
                or config != payload['training_config']
                or metadata['solver']['num_iteration'] != payload['outer_iteration']):
            raise ValueError('Snapshot policy and recovery identities differ')
        restored = deepcopy(loaded.model)
        restored.load_state_dict(metadata['average_policy_trainer']['model'])
        if model_hash(restored) != model_hash(loaded.model):
            raise ValueError('Snapshot average-policy weights differ')
        if (config.get('regret_policy_architecture', 'plain') != 'plain'
                or config['q_ensemble_size'] != 2 or config['use_instantaneous_predictor']
                or not config['use_residual_calibration']
                or not config['average_policy_reset_each_fit']):
            raise ValueError('Protocol requires plain networks, two cross-fit critics, frozen calibration and no predictor')
        self.config, self.encoder = config, loaded.feature_encoder
        self.iteration = metadata['solver']['num_iteration']
        self.regrets = []
        for record in metadata['regret_trainers']:
            model = StructuredHULHEMLP(self.encoder.policy_layout,
                [config['num_hiddens']]*config['num_layers'], 3,
                branch_width=config['structured_branch_width'])
            model.load_state_dict(record['model']); model.eval(); model.requires_grad_(False)
            self.regrets.append(model)
        if len(self.regrets) != 2:
            raise ValueError('Two regret networks required')
        # With exactly two leave-one-fold-out critics, one prediction remains:
        # np.var(single_prediction) == 0. Proposal ignores Q, beta and means.
        self.calibration = object.__new__(ResidualCalibrationTrainer)
        c = self.calibration
        c.infostate_size, c.action_size = self.encoder.policy_size, 3
        c.feature_size, c.device = c.infostate_size+6, 'cpu'
        c.minimum_variance = config['calibration_minimum_variance']
        layout = FeatureLayout('residual_calibration', c.feature_size,
            self.encoder.policy_layout.card_size, self.encoder.policy_layout.strategic_size)
        c.target_model = StructuredHULHEMLP(layout, config['calibration_network_layers'], 2,
            branch_width=config['calibration_branch_width'])
        c.target_model.load_state_dict(metadata['calibration']['target_model'])
        c.target_model.eval(); c.target_model.requires_grad_(False)
        self.matcher = SimpleNamespace(use_regret_matching_argmax=config['use_regret_matching_argmax'],
                                      uniform_regret_ties=config['uniform_regret_ties'])
        self.identity = dict(iteration=self.iteration, policy_sha256=sha256_file(policy),
            state_manifest_sha256=sha256_file(Path(state)/'manifest.json'),
            regrets=[model_hash(m) for m in self.regrets], calibration=model_hash(c.target_model))

    def policy(self, state, features=None):
        actor = state.current_player()
        if features is None:
            features = self.encoder.information_state(state, actor)
        with torch.no_grad():
            scores = self.regrets[actor](torch.as_tensor(features)).numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError('Nonfinite frozen regret prediction')
        return RegretTrainer.regret_matching(self.matcher, scores, state.legal_actions())

    def proposal(self, state, traverser, features=None):
        if state.current_player() != traverser:
            raise ValueError('Proposal requested for a nontraverser decision')
        if features is None:
            features = self.encoder.information_state(state, traverser)
        _, variances, _ = self.calibration.predict_all(features, self.iteration, np.zeros(3), traverser)
        return residual_adaptive_sampling_policy(variances, state.legal_actions_mask(),
            uniform_floor_mass=self.config['sampling_uniform_floor_mass'],
            minimum_variance=self.config['calibration_minimum_variance'])


def trajectory(snapshot, traverser, rng, *, fixed=False):
    """Yield copied rows before drawing the recorded player's action."""
    state, log_ratio = snapshot.game.new_initial_state(), 0.
    while not state.is_terminal():
        if state.is_chance_node():
            actions, probabilities = zip(*state.chance_outcomes())
            state.apply_action(int(rng.choice(actions, p=probabilities)))
            continue
        actor = state.current_player()
        mask = np.asarray(state.legal_actions_mask(), dtype=np.float32)
        features = snapshot.encoder.information_state(state, actor)
        if actor == traverser:
            reference = mask.astype(float)/mask.sum()
            proposal = reference if fixed else snapshot.proposal(state, traverser, features)
        else:
            proposal = snapshot.policy(state, features)
            yield (features.copy(), proposal.astype(np.float32), mask,
                   float(snapshot.iteration), ratio_value(log_ratio))
        action = int(rng.choice(len(mask), p=proposal))
        if actor == traverser:
            log_ratio = prefix_step(log_ratio, reference[action], proposal[action])
        state.apply_action(action)


class PairedReservoir:
    """One Algorithm-R selection for both adaptive targets; correction stays aligned.

    Disk-backed arrays keep the collector/merger memory bounded. Sampling is
    uniform over rows, NEVER over correction weights, checkpoints or streets.
    """
    def __init__(self, path, capacity, width, seed):
        self.path = Path(path); self.path.mkdir(parents=True, exist_ok=False)
        self.capacity, self.seen = capacity, 0
        self.rng = np.random.default_rng(seed)
        shapes = dict(features=(capacity,width), targets=(capacity,3), masks=(capacity,3),
                      iteration=(capacity,), ratio=(capacity,))
        self.arrays = {k:np.lib.format.open_memmap(self.path/(k+'.npy'), mode='w+', shape=shape,
            dtype=np.float64 if k in ('iteration','ratio') else np.float32) for k,shape in shapes.items()}

    def add(self, row):
        slot = self.seen if self.seen < self.capacity else int(self.rng.integers(self.seen+1))
        self.seen += 1
        if slot < self.capacity:
            for array,value in zip(self.arrays.values(), row):
                array[slot] = value

    def finish(self):
        for array in self.arrays.values(): array.flush()
        return dict(path=str(self.path.resolve()), seen=self.seen, retained=min(self.seen,self.capacity),
                    capacity=self.capacity)


def load_rows(receipt):
    return {key:np.load(Path(receipt['path'])/(key+'.npy'), mmap_mode='r')[:receipt['retained']]
            for key in ('features','targets','masks','iteration','ratio')}


def grouped(rows, *, corrected, final_iteration, gamma=2., indexes=None):
    """Correction enters BOTH target numerators and masses, once, in float64."""
    x, y, mask = rows['features'], rows['targets'], rows['masks']
    first, inv = exact_group_indices(x) if indexes is None else indexes
    mass = np.zeros(len(first)); numer = np.zeros((len(first), 3))
    weights = (2*rows['iteration']/final_iteration)**gamma
    if corrected: weights = weights * rows['ratio']
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError('Invalid untruncated replay weights')
    for start in range(0,len(x),4096):
        sl = slice(start,start+4096); ids = inv[sl]
        if not np.array_equal(mask[sl],mask[first[ids]]):
            raise ValueError('Masks differ within an information set')
        np.add.at(mass,ids,weights[sl]); np.add.at(numer,ids,y[sl]*weights[sl,None])
    targets = numer/mass[:,None]
    if not np.allclose(targets.sum(1),1,atol=1e-6) or not np.isfinite(targets).all():
        raise ValueError('Invalid grouped targets')
    # A single global normalization removes arbitrary objective scale, not
    # temporal/street mass. Identical normalization protocol in all three arms.
    normalized = mass/mass.mean()
    if np.any(normalized.astype(np.float32) <= 0):
        raise FloatingPointError('Grouped mass underflows float32')
    data = (IndexedFeatureRows(x,first,'cpu'),torch.tensor(targets,dtype=torch.float32),
            torch.tensor(mask[first]),torch.tensor(normalized,dtype=torch.float32))
    return data, dict(rows=len(x), groups=len(first), unnormalized_mass=float(mass.sum()),
        row_effective_sample_size=float(weights.sum()**2/(weights@weights)),
        mean_group_mass_before_normalization=float(mass.mean())), np.bincount(inv)


def exact_mixture(policies, own_reach, iterations, gamma=2.):
    weights = (np.asarray(iterations, dtype=float)/max(iterations))**gamma * own_reach
    if weights.sum() == 0:
        return None, 0.
    return (weights[:,None]*policies).sum(0)/weights.sum(), float(weights.sum())
