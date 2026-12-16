"""Own-reach objective mass survives ingestion, grouping and recovery."""
from copy import deepcopy
from pathlib import Path
import shutil

import numpy as np
import pytest

from unbiased_escher.efficient_replay import CompactReservoirBuffer
from unbiased_escher.replay_grouping import grouped_policy_data
from unbiased_escher.policy_sampling import PolicyGroupSampler
from hulhe_escher.state_storage import (
    STATE_TYPE, _load_reservoir_state, _reservoir_state, save_sharded_training_state,
)
from hulhe_escher import policy_replay_artifacts as artifacts


def payload(count=97, *, weighted=True):
    row = np.arange(count)
    result = dict(
        infostates=np.column_stack((row, row + 0.25)).astype(np.float32),
        values=np.column_stack((row, -row, row / 7)).astype(np.float32),
        legal_masks=np.tile([1, 1, 0], (count, 1)).astype(np.float32),
        iterations=(1 + row % 5).astype(np.float32)[:, None],
    )
    if weighted:
        result["sample_weights"] = (0.01 + row / 101).astype(np.float64)
    return result


def add_scalar(buffer, data):
    for j in range(len(data["iterations"])):
        buffer.add(data["infostates"][j], data["values"][j], data["legal_masks"][j],
                   data["iterations"][j], sample_weight=data.get("sample_weights", np.ones(len(data["iterations"])))[j])


def assert_equal(a, b):
    assert a.cur_id == b.cur_id
    n = min(a.cur_id, a.buffer_size)
    for name in ("infostate_buf", "q_value_buf", "q_value_mask_buf", "iteration_buf"):
        np.testing.assert_array_equal(getattr(a, name)[:n], getattr(b, name)[:n])
    if hasattr(a, "sample_weight_buf"):
        np.testing.assert_array_equal(a.sample_weight_buf[:n], b.sample_weight_buf[:n])
    assert a.rng.bit_generator.state == b.rng.bit_generator.state


def test_weighted_scalar_and_chunked_algorithm_r_are_identical():
    data = payload()
    scalar = CompactReservoirBuffer(11, 2, 3, seed=96, sample_weights=True)
    batched = CompactReservoirBuffer(11, 2, 3, seed=96, sample_weights=True)
    add_scalar(scalar, data)
    for start, stop in [(0, 3), (3, 19), (19, 71), (71, 97)]:
        batched.add_batch({key: value[start:stop] for key, value in data.items()})
    assert_equal(scalar, batched)
    ids = scalar.infostate_buf[:, 0].astype(int)
    np.testing.assert_array_equal(scalar.sample_weight_buf, data["sample_weights"][ids])
    assert scalar.sample_weight_buf.dtype == np.float64


@pytest.mark.parametrize("bad", [0, -1, np.inf, -np.inf, np.nan])
def test_invalid_weight_rejected_before_reservoir_changes(bad):
    buffer = CompactReservoirBuffer(7, 2, 3, seed=97, sample_weights=True)
    original_rng = deepcopy(buffer.rng.bit_generator.state)
    with pytest.raises(ValueError):
        buffer.add([1, 2], [1, 0, 0], [1, 1, 1], 1, sample_weight=bad)
    data = payload(2)
    data["sample_weights"][1] = bad
    with pytest.raises(ValueError):
        buffer.add_batch(data)
    assert buffer.cur_id == 0
    assert buffer.rng.bit_generator.state == original_rng


def test_weighted_contract_cannot_be_silently_discarded_or_invented():
    weighted = CompactReservoirBuffer(7, 2, 3, sample_weights=True)
    unweighted = CompactReservoirBuffer(7, 2, 3)
    with pytest.raises(ValueError):
        weighted.add_batch(payload(2, weighted=False))
    with pytest.raises(ValueError):
        unweighted.add_batch(payload(2))
    with pytest.raises(ValueError):
        unweighted.add([1, 2], [1, 0, 0], [1, 1, 1], 1, sample_weight=0.7)
    malformed = payload(2)
    malformed["sample_weights"] = np.ones((2, 1))
    with pytest.raises(ValueError):
        weighted.add_batch(malformed)
    with pytest.raises(ValueError, match="discard own-reach"):
        weighted.sample()


def test_grouping_uses_own_reach_and_iteration_weight_for_26_74_target():
    buffer = CompactReservoirBuffer(10, 2, 3, sample_weights=True)
    # Two generations, one infoset, unequal iteration weights. The unweighted
    # mean of 90/10 and 10/90 is 50/50; correct masses 1 and 4 give 26/74.
    buffer.add([2, 3], [.9, .1, 0], [1, 1, 0], 1, sample_weight=.2)
    buffer.add([2, 3], [.1, .9, 0], [1, 1, 0], 4, sample_weight=.05)
    # At gamma=2, iteration masses are .25 and 4; reach multiplication gives
    # .05 and .20, retaining the intended 1:4 mixture.
    data, summary = grouped_policy_data(buffer, 4, 2, "cpu")
    features, targets, masks, weights = data
    np.testing.assert_allclose(targets.numpy(), [[.26, .74, 0]], rtol=1e-7)
    np.testing.assert_array_equal(masks.numpy(), [[1, 1, 0]])
    np.testing.assert_array_equal(features.full_batch().numpy(), [[2, 3]])
    np.testing.assert_allclose(weights.numpy(), [.125])
    assert summary["row_weighting"] == "iteration_power_times_own_realization_reach"
    # Collector omits zero-own-reach policy rows; buffer enforces this contract.
    with pytest.raises(ValueError):
        buffer.add([2, 3], [0, 1, 0], [1, 1, 0], 5, sample_weight=0)


def test_legacy_replay_and_unit_weighted_grouping_are_identical():
    unweighted = CompactReservoirBuffer(12, 2, 3, seed=5)
    weighted = CompactReservoirBuffer(12, 2, 3, seed=5, sample_weights=True)
    for i in range(31):
        args = ([i % 4, 0], [.2, .3, .5], [1, 1, 1], i % 5 + 1)
        unweighted.add(*args)
        weighted.add(*args, sample_weight=1)
    assert unweighted.rng.bit_generator.state == weighted.rng.bit_generator.state
    left, left_summary = grouped_policy_data(unweighted, 5, 2, "cpu")
    right, _ = grouped_policy_data(weighted, 5, 2, "cpu")
    np.testing.assert_array_equal(left[0].full_batch(), right[0].full_batch())
    for a, b in zip(left[1:3], right[1:3]):
        np.testing.assert_array_equal(a, b)
    assert left[-1].numpy().dtype == np.float32
    assert right[-1].numpy().dtype == np.float64
    np.testing.assert_array_equal(left[-1], right[-1].numpy().astype(np.float32))
    assert "row_weighting" not in left_summary
    assert len(unweighted.sample()) == 4


def test_tiny_positive_reach_survives_grouping_and_objective_mass_sampler():
    buffer = CompactReservoirBuffer(4, 2, 3, sample_weights=True)
    buffer.add([0, 0], [.2, .3, .5], [1, 1, 1], 1, sample_weight=1e-100)
    buffer.add([1, 0], [.4, .1, .5], [1, 1, 1], 1, sample_weight=1e-120)
    data, _ = grouped_policy_data(buffer, 1, 2, "cpu")
    weights = data[-1]
    assert weights.numpy().dtype == np.float64
    assert np.all(weights.numpy() > 0)
    sampler = PolicyGroupSampler(np.arange(2), weights, 1, mode="objective_mass")
    indices, factor = sampler.sample()
    assert len(indices) == 1 and float(factor) > 0
    assert np.isfinite(float(factor))


def test_saved_reservoir_preserves_weights_and_rejects_contract_mismatch():
    original = CompactReservoirBuffer(11, 2, 3, sample_weights=True, seed=33)
    original.add_batch(payload())
    state = deepcopy(_reservoir_state(original))
    restored = CompactReservoirBuffer(11, 2, 3, sample_weights=True, seed=99)
    _load_reservoir_state(restored, state)
    restored.rng.bit_generator.state = deepcopy(original.rng.bit_generator.state)
    assert_equal(original, restored)
    extra = payload(37)
    original.add_batch(extra)
    restored.add_batch(extra)
    assert_equal(original, restored)
    legacy = CompactReservoirBuffer(11, 2, 3)
    with pytest.raises(ValueError):
        _load_reservoir_state(legacy, state)
    with pytest.raises(ValueError):
        _load_reservoir_state(restored, _reservoir_state(legacy))


def make_sharded_replay(path, *, weighted=True, invalid_weight=None):
    buffer = CompactReservoirBuffer(11, 2, 3, sample_weights=weighted)
    data = payload(7, weighted=weighted)
    buffer.add_batch(data)
    state = _reservoir_state(buffer)
    if invalid_weight is not None:
        state["sample_weight"][0] = invalid_weight
    metadata = dict(type=STATE_TYPE, schema_version=1,
                    solver=dict(num_iteration=5),
                    average_policy_trainer=dict(buffer=state),
                    unrelated_critic=np.ones((20, 5), dtype=np.float32))
    save_sharded_training_state(path, metadata)
    return buffer


@pytest.mark.parametrize("weighted", [False, True])
def test_selective_sharded_loading_keeps_optional_weights(tmp_path, weighted):
    original = make_sharded_replay(tmp_path / "checkpoint", weighted=weighted)
    replay, metadata, manifest = artifacts.load_policy_replay(tmp_path / "checkpoint")
    records = artifacts.policy_records(manifest, metadata)
    assert len(records) == (5 if weighted else 4)
    assert hasattr(replay, "sample_weight_buf") is weighted
    if weighted:
        assert isinstance(replay.sample_weight_buf, np.memmap)
        assert replay.sample_weight_buf.dtype == np.float64
        np.testing.assert_array_equal(replay.sample_weight_buf, original.sample_weight_buf[:7])
    original_data, _ = grouped_policy_data(original, 5, 2, "cpu")
    restored_data, _ = grouped_policy_data(replay, 5, 2, "cpu")
    for a, b in zip(original_data[1:], restored_data[1:]):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("bad", [0, -1, np.inf, np.nan])
def test_selective_loader_rejects_invalid_saved_weights(tmp_path, bad):
    make_sharded_replay(tmp_path / "checkpoint", invalid_weight=bad)
    with pytest.raises(ValueError, match="own-reach"):
        artifacts.load_policy_replay(tmp_path / "checkpoint")


def test_prepare_fetches_weight_shard_and_never_critic_replay(tmp_path, monkeypatch):
    source = tmp_path / "source"
    make_sharded_replay(source)
    calls = []

    def transfer(command, **kwargs):
        relative = command[3].removeprefix("gs://test/checkpoint/")
        calls.append(relative)
        shutil.copyfile(source / relative, Path(command[4]))

    monkeypatch.setattr(artifacts, "run_transfer", transfer)
    target = tmp_path / "subset"
    plan = artifacts.prepare("gs://test/checkpoint", target)
    assert len(plan["files"]) == 5
    assert plan["row_weighting"] == "iteration_power_times_own_realization_reach"
    assert set(calls) == {"manifest.json", "metadata.pt", *plan["files"]}
    replay, metadata, manifest = artifacts.load_policy_replay(target)
    assert hasattr(replay, "sample_weight_buf")
    selected = {r["path"] for r in artifacts.policy_records(manifest, metadata).values()}
    unrelated = {r["path"] for r in manifest["array_shards"]} - selected
    assert unrelated
    assert all(not (target / name).exists() for name in unrelated)
