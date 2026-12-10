"""Bounded full-search integration and public-learner capacity check."""
import argparse
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from .config import make_solver
from .precision56_config import configuration, SEED
from .rebel32_config import rebel_config
from .rebel32_training import make_learner, collect_cycle, search_config, initial_pbs
from .rebel_prior import FrozenUCVPrior
from .rebel_search import solve, SearchConfig
from .rebel_selfplay import advance_board
from .train import write_json


def run(output, *, smoke=False, threads=8):
    torch.set_num_threads(threads)
    solver = make_solver(configuration(True, network='wide'), seed=SEED, workers=1)
    try:
        cfg = rebel_config(smoke=smoke)
        learner = make_learner(cfg, SEED)
        frozen, prior = learner.frozen_models(), FrozenUCVPrior.from_solver(solver)
        rng = np.random.default_rng(771019)
        started = time.monotonic()
        episodes = collect_cycle(frozen, prior, cfg, rng)
        for episode in episodes:
            for row in episode.value_targets:
                learner.add_value(row.pbs, row.target)
            for row in episode.policy_targets:
                learner.add_policy(row.pbs, row.target, row.prior)
        # Mandatory complete searches on every street even if sampled hands fold.
        pbs, diagnostics = initial_pbs(), []
        search = SearchConfig(**search_config(cfg)['search'])
        for cards in (None, (10, 20, 30), (40,), (50,)):
            if cards is not None:
                while pbs.phase == 'decision':
                    table = np.zeros((1326, 3)); table[:, 1] = 1
                    pbs = pbs.after_action(1, table)
                pbs = advance_board(pbs, cards)
            solved = solve(pbs, frozen, lambda node: frozen.policy(node, prior(node)), search, rng,
                           time.monotonic()+cfg['cycle_guard_seconds'])
            diagnostics.append(dict(street=pbs.street, **solved.diagnostics))
        # Touch the entire bounded public replay and exercise full serialization.
        for replay in (learner.value_replay, learner.policy_replay):
            first = replay.records[0]
            while len(replay) < replay.capacity:
                replay.append(first)
        value_loss = learner.train_values(cfg['public_batch_size'])
        policy_loss = learner.train_policy(cfg['public_batch_size'])
        with tempfile.TemporaryDirectory(prefix='public-recovery-probe-', dir=Path(output).parent) as temp:
            path = Path(temp)/'public.pt'
            learner.save(path)
            restored = type(learner).load(path)
            if len(restored.value_replay) != len(learner.value_replay):
                raise ValueError('Public replay recovery failed')
            np.testing.assert_array_equal(learner.values(pbs), restored.values(pbs))
        replay_bytes = sum(value.nbytes for replay in (learner.value_replay, learner.policy_replay)
                           for row in replay.records for value in row.values())
        result = dict(passed=True, smoke=smoke, full_search_budget=search.iterations,
                      all_streets=diagnostics, public_replay_bytes=replay_bytes,
                      value_loss=value_loss, policy_probability_mse=policy_loss,
                      public_recovery_verified=True, episodes=[e.stats for e in episodes],
                      seconds=time.monotonic()-started,
                      note='Integration/capacity only; synthetic repeated replay never enters training')
        write_json(Path(output), result)
        return result
    finally:
        if hasattr(solver, 'close'):
            solver.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--threads', type=int, default=8)
    run(**vars(p.parse_args()))
