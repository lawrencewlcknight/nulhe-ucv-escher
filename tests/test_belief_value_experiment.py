"""Recovery and reporting must preserve the experimental stopping decisions."""
from copy import deepcopy
import json
import math
import time

import numpy as np
import pytest

import hulhe_escher.belief_value_experiment as experiment
from hulhe_escher.belief_value_protocol import (specification, resume_specification, refinement_specification,
    protocol_digest, RESUME_MIGRATION, RESUME_STATE_SHA256, RESUME_SOURCE_FINGERPRINT,
    REFINEMENT_MIGRATION, REFINEMENT_STATE_SHA256, REFINEMENT_SOURCE_FINGERPRINT)
from hulhe_escher.belief_value_preflight import fixtures
from hulhe_escher.belief_value_training import atomic_pickle, FamilyPartition, capture_rng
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


def test_collection_failure_does_not_consume_tasks_roots_or_partition(tmp_path):
    design = resume_specification(True)
    river, _, _ = fixtures()
    state = dict(output=str(tmp_path), next_task_id=0, completed_tasks=0, generation=0,
        turn_targets_retained=0, work=None, partition=FamilyPartition(1, (1, 0, 0)).state_dict())
    original_partition = deepcopy(state['partition'])
    class Pool:
        workers = 2
        fail = True
        seen = []
        def map(self, tasks, *, deadline):
            assert deadline == math.inf
            assert all(task['max_seconds'] is None for task in tasks)
            self.seen.append([(task['id'], task['seed']) for task in tasks])
            for i, task in enumerate(tasks):
                if i == 1 and self.fail:
                    raise RuntimeError('worker failure after first completed result')
                yield dict(task_id=task['id'], status='COMPLETE', river_roots=[river],
                    boundaries=[], turn_roots=[], turn_targets=[])
    pool = Pool()
    quotas = {'river': {'train': 1}}
    with pytest.raises(RuntimeError, match='worker failure'):
        experiment.collect_panel(pool, state, design, quotas, deadline=math.inf)
    assert state['next_task_id'] == state['completed_tasks'] == 0
    assert state['partition'] == original_partition
    assert state['work']['trials'] == 0
    assert state['work']['counts'] == {'river': {'train': 0}}
    assert state['work']['panels'] == {'river': []}
    pool.fail = False
    panels, _ = experiment.collect_panel(pool, state, design, quotas, deadline=math.inf)
    assert pool.seen[0] == pool.seen[1]
    assert len(panels['river']) == 1
    assert state['next_task_id'] == state['completed_tasks'] == 2


def test_target_failure_preserves_last_complete_batch_and_retry_ids(tmp_path):
    design = resume_specification(True)
    panel = [dict(split='train', root_key=str(i)) for i in range(4)]
    work = dict(type='targets', kind='river', cursor=2,
        records=[dict(task_id=i, **panel[i]) for i in range(2)],
        tasks=[dict(id=i, kind='river', expires_at=0.) for i in range(4)],
        metadata={i: panel[i] for i in range(4)})
    state = dict(output=str(tmp_path), next_task_id=4, completed_tasks=2, work=work)
    before = experiment.state_digest(state)
    class Pool:
        workers = 2
        fail = True
        seen = []
        def map(self, tasks, *, deadline):
            self.seen.append([task['id'] for task in tasks])
            assert all(task['expires_at'] == math.inf for task in tasks)
            yield dict(task_id=tasks[0]['id'])
            if self.fail:
                raise RuntimeError('incomplete batch')
            yield dict(task_id=tasks[1]['id'])
    pool = Pool()
    with pytest.raises(RuntimeError, match='incomplete batch'):
        experiment.generate_targets(pool, state, design, panel, 'river', deadline=math.inf)
    assert experiment.state_digest(state) == before
    pool.fail = False
    rows = experiment.generate_targets(pool, state, design, panel, 'river', deadline=math.inf)
    assert pool.seen == [[2, 3], [2, 3]]
    assert [row['task_id'] for row in rows] == list(range(4))
    assert state['work'] is None and state['completed_tasks'] == 4


def _migration_fixture():
    design = specification(False)
    payload = dict(design=design, design_sha256=protocol_digest(design),
        source_fingerprint=RESUME_SOURCE_FINGERPRINT,
        state=dict(output='/original', source_fingerprint=RESUME_SOURCE_FINGERPRINT,
            active_seconds=28830., stage='river_collect', generation=0,
            next_task_id=4192, partition={'families': {(1, 2, 3): 'train'}},
            work=dict(trials=4192, panels={'river': ['retained root']})),
        learner_digests={'river': 'unchanged', 'turn_boundary': 'unchanged'}, rng=capture_rng())
    manifest = dict(verified=True, label='P8', sha256=RESUME_STATE_SHA256,
        actual_active_seconds=28835.871987509)
    return manifest, payload


def test_pinned_migration_lists_only_approved_changes_and_retains_state():
    manifest, payload = _migration_fixture()
    audit = experiment.validate_resume_migration(manifest, payload, resume_specification(False), RESUME_MIGRATION)
    assert audit['retained_actual_active_seconds'] == manifest['actual_active_seconds']
    assert audit['retained_state_sha256'] == experiment._migration_state_digest(payload['state'])
    assert audit['retained_learner_digests'] == payload['learner_digests']
    assert audit['retained_global_rng_sha256'] == experiment.state_digest(payload['rng'])
    assert audit['roots_seeds_partitions_learners_rng_counters_preserved']
    changed = {row['path'] for row in audit['changes']}
    assert 'stages.river_seconds' in changed and 'completion_driven' in changed
    assert not any(path.startswith('network.') for path in changed)
    assert not any(path.startswith('model_gate.') for path in changed)


@pytest.mark.parametrize('change', ['state_checksum', 'source', 'elapsed', 'old_science', 'new_science', 'stage'])
def test_migration_rejects_unapproved_source_protocol_or_checkpoint(change):
    manifest, payload = _migration_fixture()
    design = resume_specification(False)
    if change == 'state_checksum':
        manifest['sha256'] = 'wrong checkpoint'
    elif change == 'source':
        payload['source_fingerprint'] = 'unapproved source'
    elif change == 'elapsed':
        manifest['actual_active_seconds'] += 1
    elif change == 'old_science':
        payload['design']['data']['train_roots'] -= 1
    elif change == 'new_science':
        design['model_gate']['max_normalized_rmse'] = 100.
    else:
        payload['state']['stage'] = 'river_fit'
    with pytest.raises(ValueError):
        experiment.validate_resume_migration(manifest, payload, design, RESUME_MIGRATION)


def test_migration_digest_allows_only_clock_source_and_output_relocation():
    _, payload = _migration_fixture()
    state = payload['state']
    state['records'] = {'model': {'path': 'models/river.pt', 'sha256': 'fixed'}}
    changed = experiment._relocate(state, '/original', '/new')
    changed['records']['model']['path'] = '/new/models/river.pt'
    changed['active_seconds'] += 3.
    changed['source_fingerprint'] = 'new implementation'
    assert experiment._migration_state_digest(changed) == experiment._migration_state_digest(state)
    changed['next_task_id'] += 1
    assert experiment._migration_state_digest(changed) != experiment._migration_state_digest(state)


@pytest.mark.parametrize('invalid', ['manifest', 'state', 'migration_name'])
def test_migration_checks_pinned_bytes_before_loading_pickle(tmp_path, monkeypatch, invalid):
    directory = tmp_path/'P8'
    directory.mkdir()
    (directory/'manifest.json').write_text(json.dumps(dict(verified=True, sha256='wrong-state')))
    (directory/'state.pkl').write_bytes(b'not a trusted pickle')
    monkeypatch.setattr(experiment.pickle, 'load', lambda *args: pytest.fail('Unpinned pickle was loaded'))
    if invalid == 'state':
        monkeypatch.setattr(experiment, 'sha256_file', lambda path:
            experiment.RESUME_MANIFEST_SHA256 if path.name == 'manifest.json' else 'wrong-state')
    migration = 'unknown-migration' if invalid == 'migration_name' else RESUME_MIGRATION
    with pytest.raises(ValueError, match='pinned P8'):
        experiment.restore_checkpoint(directory, tmp_path/'restored', resume_specification(False),
            'fixed policy', migration=migration)


def test_soft_training_target_finishes_mandatory_and_started_refresh_generations():
    design = resume_specification(False)
    options = dict(now=100., soft_deadline=50., hard_deadline=math.inf)
    assert experiment.continue_refresh({'stage': 'refresh', 'generation': 0}, design, **options)
    assert experiment.continue_refresh({'stage': 'refresh_boundary_fit', 'generation': 1}, design, **options)
    assert not experiment.continue_refresh({'stage': 'refresh', 'generation': 1}, design, **options)
    options['soft_deadline'] = 200.
    assert experiment.continue_refresh({'stage': 'refresh', 'generation': 1}, design, **options)


@pytest.mark.parametrize('refinement', [False, True])
def test_completion_resume_finishes_all_stages_past_target_and_caps_evaluation(tmp_path, monkeypatch, refinement):
    import hulhe_escher.belief_value_preflight as preflight
    import hulhe_escher.belief_value_evaluate as evaluation
    policy = tmp_path/'policy'
    policy.write_bytes(b'fixed')
    design = refinement_specification(False) if refinement else resume_specification(False)
    clock = [1.]
    monkeypatch.setattr(experiment.time, 'monotonic', lambda: clock[0])
    state = dict(output='/old', stage='river_collect', active_seconds=design['training_seconds']+10.,
        checkpoint_labels=['P4', 'P8'], generation=0, completed_tasks=0, next_task_id=0,
        turn_targets_retained=0, model_versions={}, panels={}, records={}, work=None,
        policy_sha256=sha256_file(policy), source_fingerprint=source_fingerprint(),
        partition=FamilyPartition(1).state_dict(), river_deadline_active=43200.)
    class Learner:
        steps = 0
        def state_dict(self):
            return {'steps': self.steps}
        def freeze(self):
            return self
    learners = {kind: Learner() for kind in ('river', 'turn_boundary')}
    for kind, learner in learners.items():
        learner.kind = kind
    monkeypatch.setattr(experiment, 'restore_checkpoint', lambda *args: (deepcopy(state), learners))
    def checked_preflight(*args, **kwargs):
        assert kwargs['deadline'] == math.inf
        return dict(passed=True, selected_threads=1, selected_workers=2)
    monkeypatch.setattr(preflight, 'run', checked_preflight)
    class Pool:
        def __init__(self, *args, **kwargs):
            self.workers = kwargs['workers']
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
    monkeypatch.setattr(experiment, 'OrderedWorkerPool', Pool)
    calls, recoveries = [], []
    def collect(pool, state, design, quotas, *, deadline, **kwargs):
        assert deadline == math.inf
        calls.append(('collect', state['generation']))
        clock[0] += 3601.
        kwargs['progress']()
        panels = {kind: [dict(split=split, pbs=0, family=[1, 2, 3], root_key=kind+split)
                        for split in wanted] for kind, wanted in quotas.items()}
        return panels, {'completed': True}
    def targets(pool, state, design, panel, kind, *, deadline, **kwargs):
        assert deadline == math.inf
        calls.append((kind, state['generation']))
        return [dict(task_id=i, split=row['split'], family=row['family'],
            root_key=row['root_key'], sha256='target', diagnostics={}) for i, row in enumerate(panel)]
    def fit(learner, *args, **kwargs):
        assert kwargs['deadline'] == math.inf
        learner.steps += 1
        return dict(passed=not refinement, warning=refinement,
                    gate=dict(passed=not refinement, metrics={'value_mse_bb2': 1.}))
    def save(root, label, state, learners, design, **kwargs):
        assert kwargs['verification_seconds'] is None
        assert state['last_recovery_active_seconds'] == state['active_seconds']
        recoveries.append((label, deepcopy(state)))
        return {'verified': True}
    monkeypatch.setattr(experiment, 'collect_panel', collect)
    monkeypatch.setattr(experiment, 'generate_targets', targets)
    def cached(pool, state, design, panel, kind, *, key, **kwargs):
        rows = targets(pool, state, design, panel, kind, **kwargs)
        state['records'][key] = rows
        return rows
    monkeypatch.setattr(experiment, 'cached_targets', cached)
    monkeypatch.setattr(experiment, 'refine_teacher_targets', lambda pool, state, design, rows, **kwargs:
        (rows, {'passed': False, 'failures': [{'teacher_nash_conv_bb': .002}]}))
    monkeypatch.setattr(experiment, 'checked_fit', fit)
    monkeypatch.setattr(experiment, 'save_checkpoint', save)
    monkeypatch.setattr(experiment, '_export', lambda learner, root, kind, generation, state:
        dict(path=str(root/f'{kind}.pt'), sha256=kind+str(generation)))
    monkeypatch.setattr(experiment, 'teacher_gate', lambda *args, **kwargs: {'passed': True})
    monkeypatch.setattr(experiment, 'reference_metrics', lambda *args: {'reference': {}})
    monkeypatch.setattr(experiment, 'model_gate', lambda *args: {'passed': not refinement})
    monkeypatch.setattr(experiment, 'value_metrics', lambda *args: {'roots': 1})
    monkeypatch.setattr(experiment, 'load_example', lambda *args: (0, 0))
    monkeypatch.setattr(experiment, 'partition_audit', lambda *args: {'passed': True})
    def evaluate(*args, **kwargs):
        assert kwargs['max_seconds'] == 36000
        assert kwargs['groups_per_comparison'] == 256
        return dict(error=None, within_total_budget=True, sample_complete=False)
    monkeypatch.setattr(evaluation, 'run', evaluate)
    result = experiment.run_experiment(policy, tmp_path/'continued', smoke=True,
        resume='P8', design=design)
    assert result['status'] == 'COMPLETE'
    assert result['completed_generations'] == 1
    assert result['quality_goals_met'] is (not refinement)
    if refinement:
        assert len(result['quality_warnings']) == 8
        assert result['evaluation']['sample_complete'] is False
    assert result['actual_active_seconds'] > design['training_seconds']
    assert calls.count(('collect', 0)) == calls.count(('collect', 1)) == 1
    assert learners['river'].steps == learners['turn_boundary'].steps == 2
    labels = [label for label, state in recoveries]
    assert sum(label.startswith('R') and label != 'RESUMED' for label in labels) == 2
    for label in ('RESUMED', 'STAGE_g00000_river_labels', 'STAGE_g00000_river_fit',
                  'STAGE_g00000_boundary_fit', 'STAGE_g00001_refresh_river_labels',
                  'STAGE_g00001_refresh_river_fit', 'STAGE_g00001_refresh_boundary_fit',
                  'STAGE_g00001_refresh', 'PRE_AUDIT', 'FINAL'):
        assert label in labels
    assert recoveries[-1][1]['stage'] == 'training_complete'
    assert recoveries[-1][1]['recovery_sequence'] == len(recoveries)


def _refinement_migration_fixture():
    old = resume_specification(False)
    state = dict(output='/old', source_fingerprint=REFINEMENT_SOURCE_FINGERPRINT,
        active_seconds=46169., stage='river_labels', generation=0, work=None,
        next_task_id=8192, completed_tasks=8192, resume_migration={'migration': RESUME_MIGRATION},
        records={'river_anchors': [dict(root_key=str(i)) for i in range(2560)]})
    payload = dict(design=old, design_sha256=protocol_digest(old),
        source_fingerprint=REFINEMENT_SOURCE_FINGERPRINT, state=state,
        learner_digests={'river': 'unchanged', 'turn_boundary': 'unchanged'}, rng=capture_rng())
    manifest = dict(verified=True, label='DIAGNOSTIC', sha256=REFINEMENT_STATE_SHA256,
                    actual_active_seconds=46173.99636487001)
    return manifest, payload


def test_refinement_migration_preserves_completed_work_and_lists_quality_changes_only():
    manifest, payload = _refinement_migration_fixture()
    before = experiment.state_digest(payload)
    audit = experiment.validate_resume_migration(manifest, payload, refinement_specification(False),
                                                 REFINEMENT_MIGRATION)
    assert experiment.state_digest(payload) == before
    assert audit['source_checkpoint'] == 'DIAGNOSTIC'
    assert audit['retained_actual_active_seconds'] == manifest['actual_active_seconds']
    assert audit['roots_seeds_partitions_learners_rng_counters_preserved']
    assert all(row['path'] == 'protocol' or row['path'].startswith('quality_refinement')
               for row in audit['changes'])


@pytest.mark.parametrize('invalid', ['state', 'source', 'stage', 'elapsed', 'targets', 'work', 'old_design', 'new_design'])
def test_refinement_migration_rejects_unapproved_or_incomplete_state(invalid):
    manifest, payload = _refinement_migration_fixture()
    design = refinement_specification(False)
    if invalid == 'state': manifest['sha256'] = 'wrong'
    elif invalid == 'source': payload['source_fingerprint'] = 'wrong'
    elif invalid == 'stage': payload['state']['stage'] = 'river_fit'
    elif invalid == 'elapsed': manifest['actual_active_seconds'] += 1
    elif invalid == 'targets': payload['state']['records']['river_anchors'].pop()
    elif invalid == 'work': payload['state']['work'] = {'cursor': 1}
    elif invalid == 'old_design': payload['design']['data']['teacher_iterations'] *= 2
    else: design['quality_refinement']['teacher_budgets'] = [8]
    with pytest.raises(ValueError):
        experiment.validate_resume_migration(manifest, payload, design, REFINEMENT_MIGRATION)


@pytest.mark.parametrize('failure_stage', ['river_labels', 'river_fit'])
def test_completion_error_saves_only_committed_work_and_never_partial_fit(tmp_path, monkeypatch, failure_stage):
    import hulhe_escher.belief_value_preflight as preflight
    policy = tmp_path/'policy'
    policy.write_bytes(b'fixed')
    design = resume_specification(True)
    state = dict(stage=failure_stage, active_seconds=1000., checkpoint_labels=[], generation=0,
        completed_tasks=2, next_task_id=4, turn_targets_retained=0,
        records={'river_anchors': []}, panels={'river': []}, work=None)
    class Learner:
        partial_update = False
    learner = Learner()
    monkeypatch.setattr(experiment, 'restore_checkpoint', lambda *args: (deepcopy(state), {'river': learner}))
    monkeypatch.setattr(preflight, 'run', lambda *args, **kwargs:
        dict(passed=True, selected_threads=1, selected_workers=2))
    class Pool:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
    monkeypatch.setattr(experiment, 'OrderedWorkerPool', Pool)
    saved = []
    monkeypatch.setattr(experiment, 'save_checkpoint', lambda root, label, state, learners, design, **kwargs:
        saved.append((label, deepcopy(state), learner.partial_update)))
    def fail_targets(pool, state, *args, **kwargs):
        state['work'] = {'type': 'targets', 'cursor': 2, 'records': ['committed', 'committed']}
        raise RuntimeError('label worker failed')
    def fail_fit(*args, **kwargs):
        learner.partial_update = True
        raise RuntimeError('optimizer failed')
    monkeypatch.setattr(experiment, 'generate_targets', fail_targets)
    monkeypatch.setattr(experiment, 'checked_fit', fail_fit)
    with pytest.raises(RuntimeError):
        experiment.run_experiment(policy, tmp_path/'continued', smoke=True, resume='P8', design=design)
    if failure_stage == 'river_labels':
        assert [row[0] for row in saved] == ['RESUMED', 'ERROR']
        assert saved[-1][1]['work']['cursor'] == 2
        assert saved[-1][1]['completed_tasks'] == 2
    else:
        assert [row[0] for row in saved] == ['RESUMED']
        assert saved[0][2] is False and learner.partial_update is True


@pytest.mark.parametrize('completion', [False, True])
@pytest.mark.parametrize('summary,status', [
    ({'error': None, 'within_total_budget': True}, 'COMPLETE'),
    ({'error': 'worker initialization failed', 'within_total_budget': True}, 'FAILED'),
    ({'error': None, 'within_total_budget': False}, 'FAILED')])
def test_completed_training_resume_skips_training_and_never_hides_evaluation_error(tmp_path, monkeypatch, summary, status, completion):
    import hulhe_escher.belief_value_preflight as preflight
    import hulhe_escher.belief_value_evaluate as evaluation
    policy = tmp_path/'fixed-policy'
    policy.write_bytes(b'frozen')
    design = resume_specification(True) if completion else specification(True)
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
    if completion and not summary.get('error'):
        status = 'COMPLETE'
    assert result['resumed_completed_training'] is True
    assert result['status'] == status
    assert result['evaluation'] == summary
