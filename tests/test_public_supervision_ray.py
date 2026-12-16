"""Opt-in real two-process Wide collection and full checkpoint recovery."""
import os
from copy import deepcopy

import numpy as np
import pytest
import torch

from hulhe_escher.config import make_solver
from hulhe_escher.public_supervision_config import configuration
from hulhe_escher.training_state import (build_training_state, restore_training_state,
    save_training_state, read_training_state)


def _same(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _same(a, b)
    elif torch.is_tensor(left):
        torch.testing.assert_close(left, right, rtol=0., atol=0., equal_nan=True)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, float) and np.isnan(left):
        assert np.isnan(right)
    else:
        assert left == right


@pytest.mark.ray
@pytest.mark.skipif(os.getenv("RUN_RAY_TESTS") != "1", reason="Set RUN_RAY_TESTS=1 for real actor tests")
def test_real_public_two_worker_collection_and_full_restore_are_exact(tmp_path):
    torch.set_num_threads(1)
    config = configuration(smoke=True)
    config["num_traversals"] = 2
    kwargs = dict(seed=53, repository_commit="public-ray-integration-test", config=config)
    source = make_solver(config, seed=53, workers=2)
    try:
        assert len(source._workers) == 2
        assert source._parallel_ray_object_store_memory == 2 * 1024**3
        assert source.regret_trainers[0].model.hidden_layers == [512, 512, 512]
        source.iteration()
        assert source.episode == 4
        assert source._architecture_stats["public_trajectories"] == 4
        # More rows than the original per-trajectory decision buffer can hold
        # have crossed the actual Ray actor/driver boundary. Only the driver's
        # explicitly configured reservoir may subsequently subsample them.
        assert source._architecture_stats["public_regret_rows"] > 1000
        assert source.ave_policy_trainer.buffer.cur_id > 256
        payload = build_training_state(source, **kwargs, checkpoint_id="1", captured_checkpoints=[])
        assert len(payload["actors"]) == 2
        assert payload["actors"][0]["seed"] != payload["actors"][1]["seed"]
        weights = payload["average_policy_trainer"]["buffer"]["sample_weight"]
        assert np.isfinite(weights).all() and np.all(weights > 0)
        save_training_state(tmp_path / "state", payload)
        source.iteration()
        expected = deepcopy(build_training_state(source, **kwargs, checkpoint_id="2", captured_checkpoints=[]))
    finally:
        source.close()

    restored = make_solver(config, seed=53, workers=2)
    try:
        saved = read_training_state(tmp_path / "state")
        restore_training_state(restored, saved, **kwargs)
        actors = restored._ray.get([worker.continuation_state.remote() for worker in restored._workers])
        _same(actors, saved["actors"])
        restored.iteration()
        actual = build_training_state(restored, **kwargs, checkpoint_id="2", captured_checkpoints=[])
        for key in ("regret_trainers", "average_policy_trainer", "q_ensemble", "calibration",
                    "gate_controller", "rng", "replay_rng", "actors", "parallel_contract"):
            _same(expected[key], actual[key])
        for key in ("num_iteration", "episode", "nodes_touched", "minimum_sample_probability"):
            _same(expected["solver"][key], actual["solver"][key])
        for key, value in expected["solver"]["architecture_stats"].items():
            if not key.endswith("seconds"):
                _same(value, actual["solver"]["architecture_stats"][key])
        assert actual["solver"]["episode"] == 8
    finally:
        restored.close()
