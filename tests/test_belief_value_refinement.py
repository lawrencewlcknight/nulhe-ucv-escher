"""Recover completed labels, refine hard roots and report finite quality misses."""
from copy import deepcopy
import math
from pathlib import Path
import pickle

import numpy as np
import pytest

import hulhe_escher.belief_value_experiment as experiment
from hulhe_escher.belief_value_preflight import fixtures
from hulhe_escher.belief_value_protocol import refinement_specification
from hulhe_escher.belief_value_training import atomic_pickle
from hulhe_escher.checkpointing import sha256_file


def _design():
    design = refinement_specification(True)
    design['data']['teacher_nash_conv_tolerance_bb'] = .001
    return design


def _record(tmp_path, task_id, split='train', error=.0001, *, pbs=None,
            kind='river', model_sha=None, reference_error=.0001):
    pbs = fixtures()[0] if pbs is None else pbs
    diagnostics = dict(iterations=4, teacher=dict(nash_conv_bb=error),
        reference=dict(algorithm='independent_CFR_plus', two_player_rounds=8,
            profile=dict(nash_conv_bb=reference_error)))
    if model_sha is not None:
        diagnostics['frozen_model_sha256'] = model_sha
    saved = dict(pbs=pbs, target=np.zeros((2, 1326)), task_id=task_id,
        seed=1000+task_id, kind=kind, seconds=1., diagnostics=diagnostics)
    artifact = atomic_pickle(tmp_path/'targets'/f'initial-{task_id}.pkl', saved)
    metadata = dict(split=split, family=tuple(pbs.board[:3]), root_key=f'root-{task_id}')
    record = dict(**artifact, task_id=task_id, kind=kind, seconds=1.,
        diagnostics=diagnostics, **metadata)
    panel = dict(pbs=pbs, **metadata)
    return record, panel


def _state(tmp_path, records, *, key='river_anchors'):
    (tmp_path/'generations').mkdir(exist_ok=True)
    return dict(output=str(tmp_path), generation=0, next_task_id=100,
        completed_tasks=len(records), records={key: records}, work=None)


class _UnusedPool:
    workers = 2

    def map(self, *args, **kwargs):
        pytest.fail('Already completed successful targets must not be recomputed')


def test_finite_teacher_quality_miss_is_reported_without_rejecting_run():
    row = dict(task_id=10, diagnostics=dict(teacher=dict(nash_conv_bb=.02),
        reference=dict(profile=dict(nash_conv_bb=.0001))))
    evidence = experiment.teacher_gate([row], _design())
    assert not evidence['passed']
    assert evidence['failures'][0]['task_id'] == 10
    assert evidence['replaced_roots'] is False


@pytest.mark.parametrize('metric', ['teacher', 'reference'])
@pytest.mark.parametrize('value', [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize('enforce', [True, False])
def test_nonfinite_teacher_diagnostics_still_fail(metric, value, enforce):
    diagnostic = dict(teacher=dict(nash_conv_bb=.0001),
        reference=dict(profile=dict(nash_conv_bb=.0001)))
    if metric == 'teacher':
        diagnostic['teacher']['nash_conv_bb'] = value
    else:
        diagnostic['reference']['profile']['nash_conv_bb'] = value
    with pytest.raises((ValueError, ArithmeticError)):
        experiment.teacher_gate([dict(task_id=11, diagnostics=diagnostic)],
            _design(), enforce=enforce)


def test_complete_cached_river_labels_reuse_immutable_artifacts(tmp_path):
    rows_and_panel = [_record(tmp_path, i, split) for i, split in
        enumerate(('train', 'validation', 'audit'))]
    records, panel = map(list, zip(*rows_and_panel))
    state = _state(tmp_path, records)
    before = experiment.state_digest(state)
    result = experiment.cached_targets(_UnusedPool(), state, _design(), panel,
        'river', key='river_anchors', deadline=math.inf)
    assert experiment.state_digest(result) == experiment.state_digest(records)
    assert experiment.state_digest(state) == before
    assert all(sha256_file(row['path']) == row['sha256'] for row in result)


def test_corrupt_cached_artifact_is_not_silently_recomputed(tmp_path):
    record, panel = _record(tmp_path, 0)
    state = _state(tmp_path, [record])
    Path(record['path']).write_bytes(b'corrupted completed target')
    with pytest.raises(ValueError, match='checksum|digest|artifact|target'):
        experiment.cached_targets(_UnusedPool(), state, _design(), [panel],
            'river', key='river_anchors', deadline=math.inf)


def test_changed_root_panel_collects_fresh_labels(tmp_path, monkeypatch):
    record, panel = _record(tmp_path, 0)
    state = _state(tmp_path, [record])
    new_panel = dict(panel, root_key='new-generation-root')
    replacement = dict(record, root_key=new_panel['root_key'])
    calls = []
    def generate(pool, current, design, supplied_panel, kind, **kwargs):
        calls.append((current, supplied_panel, kind))
        return [replacement]
    monkeypatch.setattr(experiment, 'generate_targets', generate)
    result = experiment.cached_targets(_UnusedPool(), state, _design(), [new_panel],
        'river', key='river_anchors', deadline=math.inf)
    assert len(calls) == 1 and calls[0][0] is state
    assert calls[0][1] == [new_panel] and calls[0][2] == 'river'
    assert result == [replacement]


def test_changed_river_model_invalidates_cached_boundary_labels(tmp_path, monkeypatch):
    record, panel = _record(tmp_path, 0, kind='boundary',
        pbs=fixtures()[1], model_sha='old-river-model')
    state = _state(tmp_path, [record], key='boundary_anchors')
    calls = []
    replacement = dict(record, diagnostics={'frozen_model_sha256': 'new-river-model'})
    def generate(pool, current, design, supplied_panel, kind, **kwargs):
        calls.append(kwargs['model']['sha256'])
        return [replacement]
    monkeypatch.setattr(experiment, 'generate_targets', generate)
    result = experiment.cached_targets(_UnusedPool(), state, _design(), [panel],
        'boundary', key='boundary_anchors', deadline=math.inf,
        model=dict(path='new-river.pt', sha256='new-river-model'))
    assert calls == ['new-river-model']
    assert result == [replacement]


def test_successful_labels_and_unopened_audit_need_no_refinement(tmp_path):
    success, _ = _record(tmp_path, 0)
    audit, _ = _record(tmp_path, 1, 'audit', error=.2)
    records = [success, audit]
    state = _state(tmp_path, records)
    original = experiment.state_digest(records)
    result, _ = experiment.refine_teacher_targets(_UnusedPool(), state,
        _design(), records, key='river_anchors', deadline=math.inf)
    assert experiment.state_digest(result) == original
    assert state['completed_tasks'] == 2 and state['next_task_id'] == 100
    assert all(sha256_file(row['path']) == row['sha256'] for row in records)


class _RefinementPool:
    workers = 2

    def __init__(self, *, errors=None, fail_after=None):
        self.errors = errors or {}
        self.fail_after = fail_after
        self.calls = []

    def map(self, tasks, *, deadline):
        assert deadline == math.inf
        self.calls.append(deepcopy(tasks))
        for index, task in enumerate(tasks):
            if index == self.fail_after:
                raise RuntimeError('refinement worker interrupted')
            assert task['max_seconds'] is None and task['expires_at'] == math.inf
            source = task['refinement_source']
            assert sha256_file(source['path']) == source['sha256']
            with Path(source['path']).open('rb') as handle:
                original = pickle.load(handle)
            assert task['seed'] == original['seed']
            assert experiment.state_digest(task['pbs']) == experiment.state_digest(original['pbs'])
            diagnostics = deepcopy(original['diagnostics'])
            diagnostics['iterations'] = task['teacher_iterations']
            diagnostics['teacher']['nash_conv_bb'] = self.errors.get(task['teacher_iterations'], .0001)
            if task['reuse_reference']:
                assert task['reference_iterations'] == diagnostics['reference']['two_player_rounds']
            else:
                diagnostics['reference'].update(two_player_rounds=task['reference_iterations'],
                    profile=dict(nash_conv_bb=.0001))
            saved = dict(original, task_id=task['id'], seed=task['seed'],
                target=np.full_like(original['target'], .0), diagnostics=diagnostics)
            artifact = atomic_pickle(task['output'], saved)
            yield dict(**artifact, task_id=task['id'], kind='river', seconds=1.,
                diagnostics=diagnostics)


def test_only_failed_training_and_validation_roots_receive_more_computation(tmp_path):
    records = [_record(tmp_path, i, split, error=error)[0] for i, split, error in (
        (0, 'train', .0001), (1, 'train', .02), (2, 'validation', .03), (3, 'audit', .04))]
    originals = deepcopy(records)
    state = _state(tmp_path, records)
    pool = _RefinementPool()
    result, evidence = experiment.refine_teacher_targets(pool, state,
        _design(), records, key='river_anchors')
    assert result is records and state['records']['river_anchors'] is records
    assert len(pool.calls) == 1
    assert [task['seed'] for task in pool.calls[0]] == [1001, 1002]
    assert [task['teacher_iterations'] for task in pool.calls[0]] == [8, 8]
    assert all(task['reuse_reference'] for task in pool.calls[0])
    assert records[0] == originals[0] and records[3] == originals[3]
    for index in (1, 2):
        assert records[index]['path'] != originals[index]['path']
        assert records[index]['refinement']['original_task_id'] == index
        assert records[index]['refinement']['original_seed'] == 1000+index
        for field in ('root_key', 'family', 'split'):
            assert records[index][field] == originals[index][field]
    assert all(sha256_file(row['path']) == row['sha256'] for row in originals)
    assert state['completed_tasks'] == 6 and state['next_task_id'] == 102
    assert state['refinement_work'] is None
    assert evidence['passed'] and evidence['refined_roots'] == 2
    assert evidence['audit_roots_untouched'] == 1


def test_exhausted_finite_refinement_budgets_warn_and_retain_result(tmp_path):
    record, _ = _record(tmp_path, 1, error=.2)
    records = [record]
    state = _state(tmp_path, records)
    pool = _RefinementPool(errors={8: .02, 16: .002})
    result, evidence = experiment.refine_teacher_targets(pool, state,
        _design(), records, key='river_anchors')
    assert [call[0]['teacher_iterations'] for call in pool.calls] == [8, 16]
    assert [call[0]['seed'] for call in pool.calls] == [1001, 1001]
    assert result[0]['diagnostics']['iterations'] == 16
    assert len(result[0]['refinement']['attempts']) == 2
    assert not evidence['passed'] and evidence['warning']
    assert evidence['action'] == 'report_and_continue'
    assert state['refinement_work'] is None


def test_later_retry_reuses_actual_increased_reference_budget(tmp_path):
    record, _ = _record(tmp_path, 1, error=.2, reference_error=.1)
    records = [record]
    state = _state(tmp_path, records)
    design = _design()
    design['quality_refinement']['teacher_budgets'] = [16, 32]
    pool = _RefinementPool(errors={16: .02})
    result, evidence = experiment.refine_teacher_targets(pool, state, design,
        records, key='river_anchors')
    first, second = [call[0] for call in pool.calls]
    assert first['reuse_reference'] is False
    assert first['reference_iterations'] == 16
    assert second['reuse_reference'] is True
    assert second['reference_iterations'] == 16
    assert evidence['passed'] and result[0]['diagnostics']['iterations'] == 32


def test_interrupted_refinement_batch_does_not_partially_replace_targets(tmp_path):
    records = [_record(tmp_path, i, error=.02)[0] for i in (0, 1)]
    originals = deepcopy(records)
    state = _state(tmp_path, records)
    pool = _RefinementPool(fail_after=1)
    with pytest.raises(RuntimeError, match='worker interrupted'):
        experiment.refine_teacher_targets(pool, state, _design(), records,
            key='river_anchors')
    assert records == originals
    assert state['completed_tasks'] == 2
    assert state['refinement_work']['cursor'] == 0
    assert state['next_task_id'] == 102
    pending_dependencies = list(experiment._artifact_records(state['refinement_work']))
    assert {row['sha256'] for row in pending_dependencies} == {row['sha256'] for row in originals}
    pool.fail_after = None
    result, evidence = experiment.refine_teacher_targets(pool, state, _design(),
        records, key='river_anchors')
    assert [(task['id'], task['seed']) for task in pool.calls[0]] == [
        (task['id'], task['seed']) for task in pool.calls[1]]
    assert state['completed_tasks'] == 4 and state['next_task_id'] == 102
    assert evidence['passed'] and result is records


def test_refinement_skips_completed_round_when_recovering_later_budget(tmp_path):
    record, _ = _record(tmp_path, 1, error=.2)
    records = [record]
    state = _state(tmp_path, records)
    pool = _RefinementPool(errors={8: .02}, fail_after=None)
    def interrupt_second_budget():
        if records[0]['diagnostics']['iterations'] == 8:
            pool.fail_after = 0
    with pytest.raises(RuntimeError, match='worker interrupted'):
        experiment.refine_teacher_targets(pool, state, _design(), records,
            key='river_anchors', progress=interrupt_second_budget)
    assert state['refinement_work']['budget'] == 16
    assert state['completed_tasks'] == 2
    pool.fail_after = None
    result, evidence = experiment.refine_teacher_targets(pool, state, _design(),
        records, key='river_anchors')
    assert [call[0]['teacher_iterations'] for call in pool.calls] == [8, 16, 16]
    assert evidence['passed'] and result[0]['diagnostics']['iterations'] == 16


def test_finite_model_quality_failure_keeps_best_fit_and_reports_warning(tmp_path, monkeypatch):
    records = [_record(tmp_path, i, split)[0] for i, split in
        enumerate(('train', 'validation', 'audit'))]
    calls = []
    def fit(learner, training, validation, settings, **kwargs):
        calls.append(kwargs)
        assert [row['split'] for row in training] == ['train']
        assert [row['split'] for row in validation] == ['validation']
        return dict(status='COMPLETE', selected_steps=4)
    monkeypatch.setattr(experiment, 'fit_value', fit)
    monkeypatch.setattr(experiment, 'value_metrics', lambda model, examples:
        dict(normalized_rmse=.5, root_normalized_rmse_p95=.75,
             value_mse_bb2=2., zero_value_mse_bb2=1.))
    class Learner:
        kind = 'river'
        def freeze(self):
            return object()
    design = _design()
    design['model_gate'].update(max_normalized_rmse=.1,
        max_root_normalized_rmse_p95=.25, require_better_than_zero=True)
    result = experiment.checked_fit(Learner(), records, design, deadline=math.inf)
    assert calls[0]['fallback_steps'] == [4, 8]
    assert calls[0]['quality_gate'] == design['model_gate']
    assert result['selected_steps'] == 4
    assert not result['gate']['passed'] and result['warning']
    assert result['action'] == 'report_and_continue'


def test_independent_reference_miss_is_retained_as_quality_evidence():
    state = dict(generation=1)
    evidence = {'river': {'passed': False, 'metrics': {'normalized_rmse': .4}}}
    result = experiment.record_quality_check(state, _design(), 'independent_boundary_reference', evidence)
    assert result['stage'] == 'independent_boundary_reference'
    assert result['evidence'] == evidence
    assert result['action'] == 'report_and_continue'
    assert state['quality_warnings'] == [result]


def test_nonfinite_independent_reference_metric_is_not_only_a_warning():
    state = dict(generation=1)
    with pytest.raises(ArithmeticError, match='Nonfinite'):
        experiment.record_quality_check(state, _design(), 'independent_boundary_reference',
            {'river': {'passed': False, 'metrics': {'normalized_rmse': math.inf}}})
    assert not state.get('quality_warnings')
