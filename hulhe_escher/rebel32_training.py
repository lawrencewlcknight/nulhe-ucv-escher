"""One resumable stage of joint Wide Precision and ReBeL training."""
import argparse
from copy import deepcopy
import json
import multiprocessing as mp
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .checkpointing import save_policy_checkpoint, sha256_file, LoadedHULHEPolicy
from .config import make_solver
from .game import load_hulhe_game, serialisable_game_definition
from .rebel32_config import specification, CHECKPOINT_HOURS
from .rebel_networks import RebelLearner, FrozenRebelModels
from .rebel_prior import FrozenUCVPrior
from .rebel_public import PublicBeliefState
from .search_game import SearchGame
from .train import write_json, source_fingerprint, learner_metrics
from .training_state import (build_training_state, restore_training_state,
                             save_training_state, read_training_state)

STATE_TYPE = 'hulhe_wide_precision_rebel32_full_state_v1'
POLICY_TYPE = 'hulhe_rebel_public_policy_v1'
_WORKER = None


def make_learner(config, seed):
    names = ('width', 'depth', 'learning_rate', 'value_replay_capacity', 'policy_replay_capacity',
             'canonicalize', 'zero_value_output', 'prior_uniform_mix')
    return RebelLearner(**{name: config[name] for name in names}, seed=seed + 82001)


def search_config(config):
    return dict(search=dict(iterations=config['search_iterations'],
                            warm_start_iterations=config['warm_start_iterations'],
                            algorithm=config['search_algorithm'], max_nodes=config['max_search_nodes']),
                exploration_epsilon=config['exploration_probability'])


def _initialise_collector(models, prior, config):
    global _WORKER
    torch.set_num_threads(1)
    _WORKER = models, prior, config


def _episode(task):
    from .rebel_selfplay import run_episode
    seed, seconds = task
    models, prior, config = _WORKER
    return run_episode(models, prior, config, np.random.default_rng(seed),
                       time.monotonic() + seconds)


def collect_cycle(models, prior, config, rng):
    # Assign streams before dispatch; merge in assignment order. Scheduling
    # cannot change either episode streams or replay insertion order.
    seeds = rng.integers(0, 2**63-1, size=config['episodes_per_cycle']).tolist()
    tasks = [(seed, config['cycle_guard_seconds']) for seed in seeds]
    frozen_config = search_config(config)
    workers = config['search_workers']
    if workers == 1:
        previous_threads = torch.get_num_threads()
        try:
            _initialise_collector(models, prior, frozen_config)
            return [_episode(task) for task in tasks]
        finally:
            torch.set_num_threads(previous_threads)
    # Multiprocessing Pool's context terminates unfinished children on a stage
    # failure. The outer runner additionally guards the entire process group.
    with mp.get_context('spawn').Pool(workers, initializer=_initialise_collector,
                                      initargs=(models, prior, frozen_config)) as pool:
        pending = pool.imap(_episode, tasks)
        deadline = time.monotonic() + config['cycle_guard_seconds']
        return [pending.next(timeout=max(.001, deadline-time.monotonic())) for _ in tasks]


def run_cycle(solver, learner, rng, config):
    started = time.perf_counter()
    solver.iteration()
    ucv_seconds = time.perf_counter() - started
    # Public learning owns independent sampling streams and must not consume
    # UCV's continuation RNG. There is no stochastic dropout in these networks.
    base_rng = solver._capture_rng_state()
    try:
        models, prior = learner.frozen_models(), FrozenUCVPrior.from_solver(solver)
        collecting = time.perf_counter()
        episodes = collect_cycle(models, prior, config, rng)
        collection_seconds = time.perf_counter() - collecting
        for episode in episodes:
            for row in episode.value_targets:
                learner.add_value(row.pbs, row.target)
            for row in episode.policy_targets:
                learner.add_policy(row.pbs, row.target, row.prior)
        fitting = time.perf_counter()
        values = [learner.train_values(config['public_batch_size']) for _ in range(config['value_updates'])]
        policies = [learner.train_policy(config['public_batch_size']) for _ in range(config['policy_updates'])]
        fit_seconds = time.perf_counter()-fitting
    finally:
        solver._restore_rng_state(base_rng)
    elapsed = time.perf_counter()-started
    solver._resume_training_elapsed_seconds += ucv_seconds
    return dict(iteration=solver.num_iteration, ucv_seconds=ucv_seconds,
                public_collection_seconds=collection_seconds, public_fit_seconds=fit_seconds,
                active_seconds=elapsed, episodes=[episode.stats for episode in episodes],
                value_loss=float(np.mean(values)), policy_probability_mse=float(np.mean(policies)),
                value_replay_roots=len(learner.value_replay), policy_replay_roots=len(learner.policy_replay),
                value_updates=learner.value_steps, policy_updates=learner.policy_steps,
                ucv_nodes=solver.nodes_touched, ucv_trajectories=solver.episode,
                ucv=learner_metrics(solver, ucv_seconds))


def contract(smoke, workers, threads):
    from importlib.metadata import version
    return dict(design=specification(smoke=smoke), smoke=smoke, workers=workers, threads=threads,
                source_fingerprint=source_fingerprint(), game=serialisable_game_definition(),
                runtime=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                             open_spiel=version('open_spiel'), ray=version('ray') if workers > 1 else None))


def restore_bundle(root, manifest):
    pointer = json.loads((root/'latest.json').read_text())
    if sha256_file(root/pointer['state']/'manifest.json') != pointer['recovery_manifest_sha256']:
        raise ValueError('Recovery manifest differs from the published pointer')
    payload = read_training_state(root/pointer['state'])
    if payload.get('type') != STATE_TYPE or payload['contract'] != manifest:
        raise ValueError('Exact source, runtime and complete joint-training contract required for resume')
    solver = make_solver(manifest['design']['baseline'], seed=manifest['design']['seed'], workers=manifest['workers'])
    learner = make_learner(manifest['design']['rebel'], manifest['design']['seed'])
    learner.load_state_dict(payload['public_learner'])
    restore_training_state(solver, payload['ucv'], seed=manifest['design']['seed'],
                           repository_commit=manifest['source_fingerprint'], config=manifest['design']['baseline'])
    rng = np.random.default_rng()
    rng.bit_generator.state = deepcopy(payload['collector_rng'])
    return solver, learner, rng, float(payload['active_seconds']), list(payload['completed_labels'])


def initial_pbs():
    state = SearchGame().new_initial_state()
    for card in (0, 1, 2, 3):
        state.apply_native_action(card)
    return PublicBeliefState.from_state(state)


def save_playable(solver, learner, destination, metadata):
    payload = dict(type=POLICY_TYPE, game=serialisable_game_definition(), metadata=metadata,
                   models=learner.frozen_models().state_dict(), prior=FrozenUCVPrior.from_solver(solver).state_dict())
    temporary = Path(destination).with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(destination)


def load_playable(path, game=None):
    from .rebel_policy import ReBeLPolicy
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload.get('type') != POLICY_TYPE or payload.get('game') != serialisable_game_definition():
        raise ValueError('Not a compatible ReBeL HULHE policy')
    models = FrozenRebelModels.from_state_dict(payload['models'])
    prior = FrozenUCVPrior.from_state_dict(payload['prior'])
    return ReBeLPolicy(models, prior)


def stage(root, label, *, workers=8, threads=8, smoke=False):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if label not in [f'P{h}' for h in CHECKPOINT_HOURS]:
        raise ValueError('Unknown checkpoint label')
    manifest = contract(smoke, workers, threads)
    torch.set_num_threads(threads)
    manifest_path = root/'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('Training manifest differs from the exact continuation contract')
        solver, learner, rng, active, completed = restore_bundle(root, manifest)
    else:
        if any(root.iterdir()):
            raise ValueError('Fresh joint training requires an empty directory')
        write_json(manifest_path, manifest)
        solver = make_solver(manifest['design']['baseline'], seed=manifest['design']['seed'], workers=workers)
        learner = make_learner(manifest['design']['rebel'], manifest['design']['seed'])
        rng = np.random.default_rng(manifest['design']['seed'] + 92001)
        active, completed = 0., []
    labels = [f'P{h}' for h in CHECKPOINT_HOURS]
    try:
        if completed != labels[:labels.index(label)]:
            raise ValueError('Stages must resume in checkpoint order without relabelling or skipping')
        target = active + .001 if smoke else int(label[1:])*3600.
        if target <= active:
            raise ValueError('Previous cycle crossed the next checkpoint; do not relabel identical weights')
        while active < target:
            metrics = run_cycle(solver, learner, rng, manifest['design']['rebel'])
            active += metrics['active_seconds']
            metrics['total_active_seconds'] = active
            write_json(root/f'cycle_{solver.num_iteration:06d}.json', metrics)
            print(json.dumps(metrics), flush=True)
        # Ordinary average-policy extraction stays on its corrected objective.
        rng_state = solver._capture_rng_state()
        started = time.perf_counter()
        try:
            solver.train_average_policy()
        finally:
            solver._restore_rng_state(rng_state)
        diagnostics = solver.ave_policy_trainer.last_fit_diagnostics
        if diagnostics.get('group_sampling') != 'objective_mass':
            raise ValueError('Native UCV export lost corrected policy grouping')
        record = dict(label=label, smoke=smoke, active_seconds=active, target_active_seconds=target,
                      ucv_active_seconds=solver._training_elapsed_seconds(), iteration=solver.num_iteration,
                      ucv_nodes=solver.nodes_touched, ucv_trajectories=solver.episode,
                      export_seconds=time.perf_counter()-started, policy_validation=diagnostics,
                      value_updates=learner.value_steps, public_policy_updates=learner.policy_steps)
        save_policy_checkpoint(solver, root/f'{label}.ucv.pkl', seed=manifest['design']['seed'],
                               config=manifest['design']['baseline'],
                               checkpoint_row=dict(training_elapsed_seconds=active))
        save_playable(solver, learner, root/f'{label}.rebel.pt', record)
        completed.append(label)
        payload = dict(type=STATE_TYPE, contract=manifest, active_seconds=active, completed_labels=completed,
                       collector_rng=deepcopy(rng.bit_generator.state), public_learner=learner.state_dict(),
                       ucv=build_training_state(solver, seed=manifest['design']['seed'], checkpoint_id=label,
                           repository_commit=manifest['source_fingerprint'], config=manifest['design']['baseline'],
                           captured_checkpoints=[]))
        state = 'recovery/'+label
        save_training_state(root/state, payload)
        record.update(rebel_sha256=sha256_file(root/f'{label}.rebel.pt'),
                      ucv_sha256=sha256_file(root/f'{label}.ucv.pkl'),
                      recovery_manifest_sha256=sha256_file(root/state/'manifest.json'))
        write_json(root/f'{label}.json', record)
        write_json(root/'latest.json', dict(state=state, label=label, active_seconds=active,
                                          recovery_manifest_sha256=record['recovery_manifest_sha256']))
        return record
    finally:
        if hasattr(solver, 'close'):
            solver.close()


def verify(root, label, *, workers=8, threads=8, smoke=False):
    """Fresh-process restoration of every base/public optimizer, replay and RNG."""
    root = Path(root).resolve()
    manifest = contract(smoke, workers, threads)
    torch.set_num_threads(threads)
    solver, learner, rng, active, completed = restore_bundle(root, manifest)
    try:
        record = json.loads((root/f'{label}.json').read_text())
        if completed[-1] != label or active != record['active_seconds']:
            raise ValueError('Restored checkpoint progress differs')
        for suffix, key in [('rebel.pt', 'rebel_sha256'), ('ucv.pkl', 'ucv_sha256')]:
            if sha256_file(root/f'{label}.{suffix}') != record[key]:
                raise ValueError('Playable checkpoint checksum mismatch')
        exported = torch.load(root/f'{label}.rebel.pt', map_location='cpu', weights_only=False)
        restored = learner.frozen_models().state_dict()
        for name in ('value_model', 'policy_model'):
            for key, value in restored[name].items():
                torch.testing.assert_close(value, exported['models'][name][key], rtol=0, atol=0)
        prior = FrozenUCVPrior.from_solver(solver)
        for a, b in zip(prior.state_dict()['models'], exported['prior']['models'], strict=True):
            for key, value in a.items():
                torch.testing.assert_close(value, b[key], rtol=0, atol=0)
        native = LoadedHULHEPolicy(load_hulhe_game(), root/f'{label}.ucv.pkl')
        for key, value in solver.ave_policy_trainer.model.state_dict().items():
            torch.testing.assert_close(value, native.model.state_dict()[key], rtol=0, atol=0)
        pbs = initial_pbs()
        expected = learner.policy(pbs, prior(pbs))
        actual = FrozenRebelModels.from_state_dict(exported['models']).policy(
            pbs, FrozenUCVPrior.from_state_dict(exported['prior'])(pbs))
        np.testing.assert_array_equal(expected, actual)
        report = dict(verified=True, label=label, full_joint_state=True,
                      all_shard_hashes_verified=True, all_export_weights_exact=True,
                      policy_predictions_exact=True, value_replay_roots=len(learner.value_replay),
                      policy_replay_roots=len(learner.policy_replay), active_seconds=active)
        write_json(root/f'verify-{label}.json', report)
        return report
    finally:
        if hasattr(solver, 'close'):
            solver.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--verify', action='store_true')
    args = vars(p.parse_args())
    checking = args.pop('verify')
    if min(args['workers'], args['threads']) < 1:
        p.error('Positive workers and threads required')
    (verify if checking else stage)(**args)


if __name__ == '__main__':
    main()
