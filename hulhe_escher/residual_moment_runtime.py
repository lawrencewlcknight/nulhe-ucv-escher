"""Isolated sampler ablation. Production traversal and replay are untouched."""
import numpy as np
import torch

from unbiased_escher.estimator import control_variate_advantage, residual_adaptive_sampling_policy
from .checkpointing import load_checkpoint_payload, sha256_file
from .policy_replay_artifacts import read_metadata
from .policy_reach_core import prefix_step, ratio_value
from .residual_moment_protocol import PIN, ARMS
from .supervision_runtime import FrozenRuntime


def proposal(means, variances, mask, arm, *, floor=.2, minimum=1e-5):
    """Same support/floor/normalisation as production, changing only the score."""
    if arm not in ARMS:
        raise ValueError('Unknown sampler: '+str(arm))
    means, variances, mask = map(lambda x:np.asarray(x, dtype=float), (means,variances,mask))
    legal = mask.astype(bool)
    if not legal.any() or not np.all(np.isfinite(means[legal])) or not np.all(np.isfinite(variances[legal])):
        raise ValueError('Nonfinite calibration or empty legal mask')
    if arm == 'uniform':
        return legal.astype(float)/legal.sum()
    score = variances.copy()
    if arm == 'second_moment':
        score = np.maximum(score, minimum) + means**2
    if not np.all(np.isfinite(score[legal])):
        raise ValueError('Residual second moment overflow')
    return residual_adaptive_sampling_policy(score, mask, uniform_floor_mass=floor, minimum_variance=minimum)


class MomentRuntime(FrozenRuntime):
    def __init__(self, metadata):
        super().__init__(metadata)
        if self.solver.fixed_control_variate_beta != 1.:
            raise ValueError('Residual G-Q moments require fixed beta=1 in this experiment')
        if self.solver.calibration_trainer is None:
            raise ValueError('Frozen calibration is required')
        if (self.solver.sampling_uniform_floor_mass != .2
                or self.solver.calibration_minimum_variance != 1e-5):
            raise ValueError('Frozen sampling floor differs from the protocol')

    def details(self, state, hero, fold, arm='current'):
        solver = self.solver
        solver.q_value_trainer.active_fold = fold
        q, disagreement = solver.q_value_trainer.get_baseline_and_disagreement(state,hero)
        means, variances, _ = solver.calibration_trainer.predict_all(
            solver.get_infostate_tensor(state,hero),solver.num_iteration,disagreement,hero)
        policy = self.policy(state)
        mask = np.asarray(state.legal_actions_mask(),float)
        sample = proposal(means,variances,mask,arm, floor=solver.sampling_uniform_floor_mass,
                          minimum=solver.calibration_minimum_variance)
        return q, sample, policy, mask, means, variances

    def estimate(self, state, hero, fold, rng, *, arm='current', check=lambda:None,
                 trace=None, log_ratio=0., root=True):
        """Change the proposal at EVERY traverser node, retaining the native estimator.

        Optional trace records the prefix BEFORE the current action, exactly where
        production writes an average-policy row. No replay is written here.
        """
        check()
        self.chance(state,rng)
        if state.is_terminal():
            return float(state.returns()[hero]/self.solver.max_utility),None
        actor = state.current_player()
        q,sample,policy,mask,_,_ = self.details(state,hero,fold,arm)
        if actor != hero:
            sample = np.where(mask,policy,0.)
            sample /= sample.sum()
        if trace is not None:
            trace(state,actor==hero,ratio_value(log_ratio))
        action = int(rng.choice(3,p=sample))
        prefix = log_ratio
        if actor == hero and trace is not None:
            prefix = prefix_step(prefix,1./mask.sum(),sample[action])
        child, downstream = self.estimate(state.child(action),hero,fold,rng,arm=arm,check=check,
            trace=trace,log_ratio=prefix,root=False)
        result = control_variate_advantage(q,beta=np.ones(3),sampled_action=action,
            sample_probability=float(sample[action]),sampled_return=child,policy=policy,legal_actions_mask=mask)
        return result.policy_value,dict(advantage=result.advantages, q=result.q_values,
            correction=result.importance_correction,sample_probability=float(sample[action]),
            nodes=1+(downstream['nodes'] if downstream else 0))


def load_runtime(state, policy, *, smoke=False):
    _,metadata = read_metadata(state)
    saved = load_checkpoint_payload(policy)
    if (saved['game'] != metadata['game'] or saved['feature_encoder'] != metadata['encoder']
            or saved['training_config'] != metadata['config']
            or saved['outer_iteration'] != metadata['solver']['num_iteration']
            or saved['policy_state_dict'].keys() != metadata['average_policy_trainer']['model'].keys()
            or any(not torch.equal(v,saved['policy_state_dict'][k])
                   for k,v in metadata['average_policy_trainer']['model'].items())):
        raise ValueError('Source metadata and policy do not match')
    if not smoke and (sha256_file(policy) != PIN['policy_sha256']
            or sha256_file(state/'manifest.json') != PIN['state_manifest_sha256']
            or metadata['solver']['num_iteration'] != PIN['iteration']
            or metadata['repository_commit'] != PIN['source_fingerprint']):
        raise ValueError('Production audit requires pinned P128 metadata')
    return MomentRuntime(metadata)
