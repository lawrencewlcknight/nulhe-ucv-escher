"""Public-root isolation, deterministic scheduling and bounded cancellation."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import time
import math

import numpy as np
import pytest

from hulhe_escher.belief_value_training import (OrderedWorkerPool, FamilyPartition,
    task_seed, atomic_pickle, add_training_examples, value_metrics, model_gate,
    _AnchoredReplay)
from hulhe_escher.belief_value_preflight import fixtures
from hulhe_escher.belief_value_protocol import specification
from hulhe_escher.belief_value_experiment import new_learner, state_digest, rollback_generation
from hulhe_escher.rebel_networks import PublicRootReplay


def test_seed_and_consumption_order_do_not_depend_on_worker_completion():
    def finish(row):
        time.sleep(row[1])
        return row[0]
    pool = OrderedWorkerPool('unused', {'workers': 2}, executor=ThreadPoolExecutor(2))
    with pool:
        assert list(pool.map([(0, .03), (1, 0), (2, 0)], finish)) == [0, 1, 2]
    assert task_seed(5, 3, 9, 'river') == task_seed(5, 3, 9, 'river')
    assert len({task_seed(5, 3, i, 'river') for i in range(100)}) == 100
    assert task_seed(5, 3, 9, 'river') != task_seed(5, 3, 9, 'boundary')


def test_ordered_pool_does_not_wait_forever_for_a_stalled_task():
    pool = OrderedWorkerPool('unused', {'workers': 1}, executor=ThreadPoolExecutor(1))
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        list(pool.map([.3], time.sleep, deadline=started+.02))
    assert time.monotonic()-started < .2
    assert pool.closed


def test_infinite_pool_deadline_uses_unbounded_wait_and_retains_submission_order(monkeypatch):
    import hulhe_escher.belief_value_training as training
    waits = []
    original_wait = training.wait
    def checked_wait(futures, timeout=None):
        waits.append(timeout)
        assert timeout is None
        return original_wait(futures, timeout=timeout)
    monkeypatch.setattr(training, 'wait', checked_wait)
    def finish(row):
        time.sleep(row[1])
        return row[0]
    with OrderedWorkerPool('unused', {'workers': 2}, executor=ThreadPoolExecutor(2)) as pool:
        assert list(pool.map([(0, .02), (1, 0)], finish, deadline=math.inf)) == [0, 1]
    assert waits == [None, None]


@pytest.mark.parametrize('deadline', [None, math.inf, 'finite'])
def test_worker_timeout_exception_is_not_relabelled_as_coordinator_wait_timeout(deadline):
    failure = TimeoutError('specific worker failure')
    def fail(_):
        raise failure
    if deadline == 'finite':
        deadline = time.monotonic()+5
    with OrderedWorkerPool('unused', {'workers': 1}, executor=ThreadPoolExecutor(1)) as pool:
        with pytest.raises(TimeoutError, match='specific worker failure') as caught:
            list(pool.map([0], fail, deadline=deadline))
    assert caught.value is failure


def test_completion_task_deadline_ignores_old_allowances_and_accepts_none(monkeypatch):
    import hulhe_escher.belief_value_training as training
    monkeypatch.setitem(training._WORKER, 'design',
        dict(completion_driven=True, data=dict(max_root_seconds=None)))
    for task in ({}, dict(max_seconds=None, expires_at=None),
                 dict(max_seconds=300, expires_at=-100), dict(max_seconds=0)):
        assert training._deadline(task) == math.inf


def test_original_task_deadline_keeps_finite_limits_and_supports_explicit_unbounded_values(monkeypatch):
    import hulhe_escher.belief_value_training as training
    monkeypatch.setitem(training._WORKER, 'design', dict(data=dict(max_root_seconds=30)))
    monkeypatch.setattr(training.time, 'monotonic', lambda: 100.)
    assert training._deadline({}) == 130.
    assert training._deadline(dict(max_seconds=10, expires_at=105)) == 105.
    assert training._deadline(dict(max_seconds=None, expires_at=None)) == math.inf
    assert training._deadline(dict(max_seconds=None, expires_at=123)) == 123.
    with pytest.raises(TimeoutError, match='No task time remains'):
        training._deadline(dict(max_seconds=0))


def test_split_remains_locked_when_fresh_ranges_reuse_a_flop_family():
    river, _, _ = fixtures()
    partition = FamilyPartition(412)
    first = partition.accept(river, generation=0)
    assert first is not None
    reach = river.reach.copy()
    reach[0, river.valid_hands] *= np.linspace(.1, 2., river.valid_hands.sum())
    refreshed = river.with_reach(reach)
    second = partition.accept(refreshed, generation=1, fresh_family=True)
    assert second is not None and first['family'] == second['family']
    assert first['split'] == second['split']
    assert partition.accept(refreshed, generation=2) is None
    restored = FamilyPartition.from_state_dict(partition.state_dict())
    assert restored.split(river.board) == partition.split(river.board)


def test_value_validation_keeps_zero_own_reach_hands():
    river, _, _ = fixtures()
    reach = river.reach.copy()
    own = np.flatnonzero(river.valid_hands)[0]
    reach[0, own] = 0
    river = river.with_reach(reach)
    prediction = np.zeros((2, 1326))
    prediction[0, own] = 1
    class Model:
        def values(self, _): return prediction
    metric = value_metrics(Model(), [(river, np.zeros_like(prediction))])
    assert metric['value_mse_bb2'] > 0
    gate = model_gate(metric, dict(max_normalized_rmse=0., max_root_normalized_rmse_p95=0., require_better_than_zero=True))
    assert not gate['passed']


def test_training_rejects_heldout_root_before_reading_file():
    with pytest.raises(ValueError, match='Held-out'):
        add_training_examples(None, [dict(split='audit')])


def test_actual_anchor_minibatch_fraction_not_just_insertion(tmp_path):
    river, _, _ = fixtures()
    def record(name, value):
        target = np.full((2, 1326), value, dtype=np.float32)
        target[:, ~river.valid_hands] = 0
        return dict(atomic_pickle(tmp_path/name, dict(pbs=river, target=target)), split='train')
    fresh, anchors = [record('fresh.pkl', 2)], [record('anchor.pkl', 1)]
    replay = _AnchoredReplay(PublicRootReplay(5), fresh, anchors, .25)
    batch = replay.sample(64, np.random.default_rng(9))
    values = batch['target'][:, 0, np.flatnonzero(river.valid_hands)[0]].numpy()
    assert np.count_nonzero(values == 1) == 16
    assert np.count_nonzero(values == 2) == 48


def test_incomplete_refresh_restores_weights_optimizer_replay_rng_and_versions():
    import torch
    torch.set_num_threads(1)
    design = specification(True)
    learners = {kind: new_learner(design, kind) for kind in ('river', 'turn_boundary')}
    river, boundary, _ = fixtures()
    for kind, pbs in (('river', river), ('turn_boundary', boundary)):
        learners[kind].add(pbs, np.zeros((2, 1326)))
        learners[kind].fit(2, 1)
    before = {kind: learner.state_dict() for kind, learner in learners.items()}
    from hulhe_escher.belief_value_training import capture_rng
    state = dict(stage='refresh', generation=0, next_task_id=10, model_versions={'river': 'old', 'turn_boundary': 'old'})
    expected = deepcopy(state)
    state['transaction'] = dict(state=deepcopy(state), rng=capture_rng(), learners=deepcopy(before))
    state.update(generation=1, next_task_id=99, model_versions={'river': 'new', 'turn_boundary': 'old'})
    for learner in learners.values():
        learner.fit(2, 1)
    assert rollback_generation(state, learners)
    assert state == expected
    for kind, learner in learners.items():
        assert state_digest(learner.state_dict()) == state_digest(before[kind])


def test_refresh_rollback_preserves_publication_labels_and_elapsed_clock():
    from hulhe_escher.belief_value_training import capture_rng
    previous = dict(stage='refresh', active_seconds=100., checkpoint_labels=[])
    state = dict(stage='refresh_river_fit', active_seconds=14500., checkpoint_labels=['P4'],
        transaction=dict(state=previous, rng=capture_rng(), learners={}))
    assert rollback_generation(state, {})
    assert state['stage'] == 'refresh'
    assert state['active_seconds'] == 14500.
    assert state['checkpoint_labels'] == ['P4']


def test_refresh_recomputes_all_48_values_against_immutable_reference(tmp_path, monkeypatch):
    import hulhe_escher.belief_value_training as training
    _, boundary, _ = fixtures()
    target = np.ones((2, 1326))
    target[:, ~boundary.valid_hands] = 0
    reference = atomic_pickle(tmp_path/'reference.pkl', dict(pbs=boundary, target=target))
    class FrozenRiver:
        calls = 0
        def values(self, pbs):
            self.calls += 1
            return np.zeros((2, 1326))
    river = FrozenRiver()
    monkeypatch.setattr(training, '_frozen_model', lambda **kwargs: river)
    monkeypatch.setitem(training._WORKER, 'design', specification(True))
    result = training.execute_task(dict(id=17, seed=123, kind='boundary_recheck',
        pbs=boundary, reference=reference, model=dict(path='frozen', sha256='identity'),
        max_seconds=30, expires_at=time.monotonic()+30))
    assert river.calls == 48
    np.testing.assert_array_equal(result['target'], target)
    np.testing.assert_array_equal(result['predicted'], 0)
    assert result['diagnostics']['reused_independent_reference_sha256'] == reference['sha256']


def test_river_task_budget_override_preserves_seed_root_and_reference(tmp_path, monkeypatch):
    import hulhe_escher.belief_value_training as training
    import hulhe_escher.river_learning_data as river_learning
    from hulhe_escher.checkpointing import sha256_file
    import pickle
    river, _, _ = fixtures()
    design = specification(True)
    design['completion_driven'] = True
    monkeypatch.setitem(training._WORKER, 'design', design)
    original = training.execute_task(dict(id=12, seed=39, kind='river', pbs=river,
        teacher_iterations=4, reference_iterations=4, output=str(tmp_path/'original.pkl')))
    before = sha256_file(original['path'])
    monkeypatch.setattr(river_learning, 'solve_teacher',
        lambda *args, **kwargs: pytest.fail('Refinement reran the saved independent reference'))
    task = dict(id=99, seed=39, kind='river', pbs=river,
        teacher_iterations=8, reference_iterations=4, refinement_source=original)
    result = training.execute_task(task)
    assert result['task_id'] == 99 and result['seed'] == 39
    assert result['diagnostics']['iterations'] == 8
    assert result['diagnostics']['refinement']['source_task_id'] == 12
    assert result['diagnostics']['reference']['reused_source_sha256'] == before
    assert sha256_file(original['path']) == before
    changed_reach = river.reach.copy()
    changed_reach[0] *= np.linspace(.1, 2., 1326)
    for change in (dict(seed=40), dict(pbs=river.with_reach(changed_reach)),
                   dict(teacher_iterations=4), dict(output=original['path'])):
        with pytest.raises(ValueError):
            training.execute_task(dict(task, **change))
    with open(original['path'], 'rb') as handle:
        saved = pickle.load(handle)
    saved.pop('reference_values')
    legacy = atomic_pickle(tmp_path/'legacy.pkl', saved)
    result = training.execute_task(dict(task, refinement_source=legacy))
    assert 'target_vs_reference_profile' not in result['diagnostics']['reference']
    assert result['reference_values'] is None


def test_river_task_can_recompute_an_inadequate_reference(tmp_path, monkeypatch):
    import hulhe_escher.belief_value_training as training
    river, _, _ = fixtures()
    design = specification(True)
    design['completion_driven'] = True
    monkeypatch.setitem(training._WORKER, 'design', design)
    original = training.execute_task(dict(id=12, seed=39, kind='river', pbs=river,
        teacher_iterations=4, reference_iterations=4, output=str(tmp_path/'original.pkl')))
    result = training.execute_task(dict(id=99, seed=39, kind='river', pbs=river,
        teacher_iterations=8, reference_iterations=16, refinement_source=original,
        reuse_reference=False))
    assert result['diagnostics']['reference']['two_player_rounds'] == 16
    assert not result['diagnostics']['reference'].get('reused')


@pytest.mark.parametrize('errors,expected_updates,selected', [
    ({1: 4., 2: 2., 4: .1, 8: .01}, 4, 4),
    ({1: 4., 2: 2., 4: 3., 8: 5.}, 8, 2),
    ({1: .1, 2: .2, 4: .01, 8: .001}, 2, 1),
])
def test_value_fit_extends_only_unmet_goal_and_keeps_best_validation_model(
        monkeypatch, errors, expected_updates, selected):
    import hulhe_escher.belief_value_training as training
    added = []
    class Learner:
        def __init__(self):
            self.replay = object()
            self.steps = 0
        def fit(self, batch_size, steps): self.steps += steps
        def freeze(self): return self.steps
        def state_dict(self): return dict(steps=self.steps)
        def load_state_dict(self, state): self.steps = state['steps']
    monkeypatch.setattr(training, 'add_training_examples', lambda learner, rows: added.extend(rows))
    monkeypatch.setattr(training, 'load_example', lambda row: ('pbs', 'target'))
    monkeypatch.setattr(training, 'value_metrics', lambda step, examples: dict(
        value_mse_bb2=errors[step], normalized_rmse=errors[step],
        root_normalized_rmse_p95=errors[step], zero_value_mse_bb2=100.))
    learner = Learner()
    records = [dict(split='train', id=1)]
    result = training.fit_value(learner, records, [dict(split='validation')],
        dict(fit_steps=[1, 2], batch_size=2), deadline=math.inf,
        quality_gate=dict(max_normalized_rmse=.5, max_root_normalized_rmse_p95=.5,
                          require_better_than_zero=True), fallback_steps=(4, 8))
    assert result['total_updates'] == expected_updates
    assert result['selected_steps'] == learner.steps == selected
    assert result['extra_budget_used'] == (expected_updates > 2)
    assert result['extra_updates'] == max(0, expected_updates-2)
    assert added == records
    assert not result['audit_opened']


def test_value_fit_nonfinite_validation_is_not_a_soft_quality_miss(monkeypatch):
    import hulhe_escher.belief_value_training as training
    class Learner:
        replay = object()
        def fit(self, **kwargs): pass
        def freeze(self): return self
    monkeypatch.setattr(training, 'add_training_examples', lambda *args: None)
    monkeypatch.setattr(training, 'load_example', lambda row: ('pbs', 'target'))
    monkeypatch.setattr(training, 'value_metrics', lambda *args: dict(value_mse_bb2=float('nan')))
    with pytest.raises(FloatingPointError, match='Nonfinite'):
        training.fit_value(Learner(), [], [dict(split='validation')],
            dict(fit_steps=[1], batch_size=2), deadline=math.inf)


@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), -1.])
def test_model_gate_rejects_invalid_metrics_instead_of_finite_quality_warning(invalid):
    metrics = dict(normalized_rmse=invalid, root_normalized_rmse_p95=.1,
                   value_mse_bb2=.1, zero_value_mse_bb2=1.)
    with pytest.raises(FloatingPointError, match='validation metrics'):
        model_gate(metrics, dict(max_normalized_rmse=.5,
            max_root_normalized_rmse_p95=.5, require_better_than_zero=True))
