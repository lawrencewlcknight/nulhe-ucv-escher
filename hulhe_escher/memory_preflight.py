"""Synthetic full-replay grouping and recovery probe; never supplies training data."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import torch

from .config import baseline_config, smoke_config, make_solver, validate_config
from .training_state import build_training_state, save_training_state, read_training_state, restore_training_state
from .train import write_json
from unbiased_escher.replay_grouping import learner_replay_allocation


def _range_critic_replay_bytes(critic):
    return sum(value.nbytes for row in critic.replay.values()
               for value in row.values() if isinstance(value, np.ndarray))


def _fill_range_critic_replay(critic):
    """Touch full root capacity through independent copies of one real root.

    This is a memory-only fixture. Synthetic root ids prevent FIFO replacement;
    no additional public traversal or model fit is needed to fill capacity.
    add_records() validates and copies every array, writing each allocated page.
    """
    collected = len(critic.replay)
    if not collected:
        raise RuntimeError("Memory preflight collected no public range-critic roots")
    template = next(iter(critic.replay.values()))
    critic.replay.clear()
    for index in range(critic.config['capacity']):
        critic.add_records([dict(template, root_id=('synthetic-memory-probe', index))])
    return dict(collected_roots=collected, capacity=critic.config['capacity'],
                filled_roots=len(critic.replay), replay_bytes=_range_critic_replay_bytes(critic),
                fill='independent_copies_of_one_collected_root', synthetic_roots_fitted=False)


def probe(output, *, small=False, config=None, workers=1, threads=4):
    import psutil
    if not small and psutil.virtual_memory().total < 48*1024**3:
        raise RuntimeError("Full memory preflight requires a VM with at least 48 GiB RAM")
    config = dict(baseline_config() if config is None else config)
    validate_config(config)
    if small:
        tiny = smoke_config()
        for key in ("num_traversals", "advantage_network_train_steps", "baseline_network_train_steps",
                    "calibration_train_steps", "critic_min_train_steps", "calibration_min_train_steps",
                    "advantage_batch_size", "baseline_batch_size", "calibration_batch_size"):
            config[key] = tiny[key]
        for key in ("advantage_buffer_size", "ave_policy_buffer_size", "baseline_buffer_size", "calibration_buffer_size"):
            config[key] = 64
        config["ave_policy_batch_size"] = 8
        if config.get("regret_target_estimator") in ("public_all_hands_v1", "public_reuse_v2"):
            # One public trajectory evaluates many hands and betting branches;
            # the ordinary 16-private-trajectory smoke budget is inappropriate.
            config["num_traversals"] = 1
        if config.get("regret_target_estimator") == "public_reuse_v2":
            # Keep production network widths, while exercising optimizer and
            # recovery plumbing with a few complete public-root examples.
            config["public_range_critic_capacity"] = 8
            config["public_range_critic_batch_size"] = 2
            config["public_range_critic_train_steps"] = 1
    config["average_policy_train_steps"] = 2 if small else 500
    config["policy_validation_steps"] = [1, 2] if small else [250, 500]
    torch.set_num_threads(threads)
    solver = make_solver(config, seed=771, workers=workers)
    try:
        # Exercise real collection and critic/regret fits before filling replay.
        # Synthetic rows are then used only for the isolated capacity check.
        solver.iteration()
        range_critic = (_fill_range_critic_replay(solver.range_critic)
                        if config.get('regret_target_estimator') == 'public_reuse_v2' else None)
        buffers = [solver.ave_policy_trainer.buffer, *[t.buffer for t in solver.regret_trainers],
                   *[m.buffer for m in solver.q_value_trainer.members]]
        if solver.calibration_trainer is not None:
            buffers.append(solver.calibration_trainer.buffer)
        # Touch every allocated page, not just virtual allocations or occupied early replay.
        for buffer in buffers:
            for value in vars(buffer).values():
                if isinstance(value, np.ndarray):
                    value.fill(0)
            if hasattr(buffer, "sample_weight_buf"):
                # Synthetic rows must carry positive mass for weighted replay.
                buffer.sample_weight_buf.fill(1)
        for trainer in [solver.ave_policy_trainer, *solver.regret_trainers]:
            buffer = trainer.buffer
            n = buffer.buffer_size
            for start in range(0, n, 4096):
                end = min(n, start+4096)
                ids = np.arange(start, end)
                buffer.infostate_buf[start:end, 0] = ids / n
                p, s = solver.feature_encoder.replay_context_columns()
                buffer.infostate_buf[start:end, p] = np.eye(2)[ids % 2]
                buffer.infostate_buf[start:end, s] = np.eye(4)[ids % 4]
            buffer.q_value_buf[:] = 1/3
            buffer.q_value_mask_buf[:] = 1
            buffer.iteration_buf[:] = 1
            buffer.cur_id = n
        for member in solver.q_value_trainer.members:
            member.buffer.size = member.buffer.buffer_size
        if solver.calibration_trainer is not None:
            solver.calibration_trainer.buffer.size = solver.calibration_trainer.buffer.capacity
        solver.num_iteration = 1
        solver.train_average_policy()
        kwargs = dict(seed=771, repository_commit="synthetic-memory-probe", config=config)
        output = Path(output)
        with tempfile.TemporaryDirectory(prefix="memory-probe-", dir=output.parent) as directory:
            path = Path(directory) / "state"
            payload = build_training_state(solver, **kwargs, checkpoint_id="probe", captured_checkpoints=[])
            save_training_state(path, payload)
            del payload
            restored = read_training_state(path)
            restore_training_state(solver, restored, **kwargs)
            del restored
        allocation = learner_replay_allocation(solver)
        if range_critic is not None:
            range_critic.update(restored_roots=len(solver.range_critic.replay),
                restored_replay_bytes=_range_critic_replay_bytes(solver.range_critic))
            if (range_critic['restored_roots'] != range_critic['filled_roots']
                    or range_critic['restored_replay_bytes'] != range_critic['replay_bytes']):
                raise RuntimeError('Public range-critic capacity did not survive checkpoint restore')
            allocation = dict(allocation, range_critic=range_critic['replay_bytes'],
                              total=allocation['total'] + range_critic['replay_bytes'])
        result = dict(dense_replay_bytes=allocation,
                      full_capacity=not small, grouping_and_policy_fit=True, checkpoint_roundtrip=True,
                      workers=workers, threads=threads,
                      policy_group_sampling=solver.ave_policy_trainer.last_fit_diagnostics['group_sampling'],
                      limitations="Real collection followed by synthetic full replay; not a proof of every future collection/cache peak")
        if range_critic is not None:
            result['range_critic_replay'] = range_critic
        write_json(output, result)
        return result
    finally:
        if hasattr(solver, "close"):
            solver.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--small", action="store_true", help="Offline plumbing test only")
    p.add_argument("--config", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)
    import json
    probe(args.output, small=args.small, workers=args.workers, threads=args.threads,
          config=json.loads(args.config.read_text()) if args.config else None)


if __name__ == "__main__":
    main()
