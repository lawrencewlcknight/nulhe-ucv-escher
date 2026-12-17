"""Recovery and reporting must preserve the experimental stopping decisions."""
from copy import deepcopy
import time

import numpy as np
import pytest

import hulhe_escher.belief_value_experiment as experiment
from hulhe_escher.belief_value_protocol import specification
from hulhe_escher.belief_value_preflight import fixtures
from hulhe_escher.belief_value_training import atomic_pickle
from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.train import source_fingerprint


def test_checkpoint_container_view_preserves_aliases_and_borrows_numeric_storage():
    import torch
    tensor = torch.arange(12).reshape(3, 4)
    array = np.arange(10)
    shared = dict(path='/unchanged/model', sha256='identity', array=array)
    source = dict(model=shared, tasks=[dict(model=shared)],
        transaction={'learners': {'river': {'replay': {'records': [{'target': tensor}]}}}})
    view = experiment._checkpoint_container_view(source)
    experiment._borrow_replay_arrays(view)
    assert view is not source and view['model'] is not shared
    assert view['model'] is view['tasks'][0]['model']
    assert view['model']['array'] is array
    view['model']['path'] = 'relative/model'
    assert shared['path'] == '/unchanged/model'
    borrowed = view['transaction']['learners']['river']['replay']['records'][0]['target']
    assert isinstance(borrowed, np.ndarray)
    assert borrowed.__array_interface__['data'][0] == tensor.data_ptr()
    assert source['transaction']['learners']['river']['replay']['records'][0]['target'] is tensor
    assert experiment.state_digest(tensor) == experiment.state_digest(borrowed)


def test_failed_teacher_is_reported_without_replacing_selected_root():
    design = specification(True)
    design['data']['teacher_nash_conv_tolerance_bb'] = .001
    record = dict(task_id=42, diagnostics=dict(teacher=dict(nash_conv_bb=.02),
        reference=dict(profile=dict(nash_conv_bb=.0001))))
    with pytest.raises(experiment.ValidationRejected) as rejected:
        experiment.teacher_gate([record], design)
    assert rejected.value.evidence['failures'][0]['task_id'] == 42
    assert rejected.value.evidence['replaced_roots'] is False


def test_mid_target_recovery_embeds_shared_model_and_restores_pending_task_paths(tmp_path):
    import torch
    torch.set_num_threads(1)
    root = tmp_path/'original'
    root.mkdir()
    design = specification(True)
    learners = {kind: experiment.new_learner(design, kind) for kind in ('river', 'turn_boundary')}
    river, _, _ = fixtures()
    model = atomic_pickle(root/'models'/'frozen.pkl', dict(immutable='model bytes'))
    target = atomic_pickle(root/'targets'/'finished.pkl', dict(pbs=river, target=np.zeros((2, 1326))))
    state = dict(output=str(root), source_fingerprint=source_fingerprint(),
        policy_sha256='fixed', active_seconds=1., stage='refresh_boundary_labels',
        model_versions={'river': model}, records={'finished': [target]},
        work=dict(type='targets', cursor=1, tasks=[dict(model=model), dict(model=model)]))
    assert len(list(experiment._artifact_records(state))) == 2
    manifest = experiment.save_checkpoint(root, 'MID_TARGET', state, learners, design)
    assert manifest['verified']
    for record in (model, target):
        from pathlib import Path
        Path(record['path']).unlink()
    restored, _ = experiment.restore_checkpoint(root/'recovery/MID_TARGET', tmp_path/'restored', design, 'fixed')
    assert restored['work']['cursor'] == 1
    for record in experiment._artifact_records(restored):
        assert sha256_file(record['path']) == record['sha256']
        assert str(tmp_path/'restored') in record['path']
    assert restored['work']['tasks'][0]['model']['path'] == restored['model_versions']['river']['path']


def test_pending_target_cursor_resumes_exact_task_ids_in_order(tmp_path):
    design = specification(True)
    panel = [dict(split='train', root_key=str(i)) for i in range(4)]
    work = dict(type='targets', kind='river', cursor=2,
        records=[dict(task_id=i, split='train', root_key=str(i)) for i in range(2)],
        tasks=[dict(id=i, kind='river') for i in range(4)],
        metadata={i: panel[i] for i in range(4)})
    state = dict(output=str(tmp_path), next_task_id=4, completed_tasks=2, work=work)
    class Pool:
        workers = 2
        seen = []
        def map(self, tasks, *, deadline):
            self.seen.extend(task['id'] for task in tasks)
            assert all(task['expires_at'] == deadline for task in tasks)
            yield from (dict(task_id=task['id']) for task in tasks)
    pool = Pool()
    rows = experiment.generate_targets(pool, state, design, panel, 'river', deadline=time.monotonic()+10)
    assert pool.seen == [2, 3]
    assert [row['task_id'] for row in rows] == [0, 1, 2, 3]
    assert state['next_task_id'] == state['completed_tasks'] == 4
    assert state['work'] is None


@pytest.mark.parametrize('summary,status', [
    ({'error': None, 'within_total_budget': True}, 'COMPLETE'),
    ({'error': 'worker initialization failed', 'within_total_budget': True}, 'FAILED'),
    ({'error': None, 'within_total_budget': False}, 'FAILED')])
def test_completed_training_resume_skips_training_and_never_hides_evaluation_error(tmp_path, monkeypatch, summary, status):
    import hulhe_escher.belief_value_preflight as preflight
    import hulhe_escher.belief_value_evaluate as evaluation
    policy = tmp_path/'fixed-policy'
    policy.write_bytes(b'frozen')
    design = specification(True)
    state = dict(stage='training_complete', active_seconds=design['training_seconds']+5.,
        checkpoint_labels=['FINAL'], generation=2, completed_tasks=99,
        turn_targets_retained=10, model_versions={'river': {'path': 'river', 'sha256': 'fixed'}},
        final_audit={'selection_frozen': True})
    monkeypatch.setattr(experiment, 'restore_checkpoint', lambda *args: (deepcopy(state), {'turn_boundary': object()}))
    monkeypatch.setattr(preflight, 'run', lambda *args, **kwargs: pytest.fail('Completed training must not rerun preflight'))
    monkeypatch.setattr(experiment, 'save_checkpoint', lambda *args, **kwargs: {'verified': True})
    monkeypatch.setattr(experiment, '_export', lambda *args: {'path': 'boundary', 'sha256': 'frozen'})
    monkeypatch.setattr(evaluation, 'run', lambda *args, **kwargs: summary)
    result = experiment.run_experiment(policy, tmp_path/'resumed', smoke=True, resume='unused', design=design)
    assert result['resumed_completed_training'] is True
    assert result['status'] == status
    assert result['evaluation'] == summary
