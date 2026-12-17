"""Real native value curriculum, recovery and bounded spawned-worker checks."""
import json
import time

import numpy as np
import pytest
import torch

from hulhe_escher.belief_value_core import boundary_target, river_teacher, solve_turn
from hulhe_escher.belief_value_experiment import (new_learner, save_checkpoint,
    restore_checkpoint, state_digest)
from hulhe_escher.belief_value_preflight import fixtures
from hulhe_escher.belief_value_protocol import specification, resume_specification
from hulhe_escher.belief_value_training import atomic_pickle, fit_value
from hulhe_escher.train import source_fingerprint


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def frozen_blueprint(tmp_path):
    """Disposable untrained Wide checkpoint; never the production policy."""
    from hulhe_escher.checkpointing import save_policy_checkpoint
    from hulhe_escher.config import make_solver, smoke_config
    config = smoke_config()
    solver = make_solver(config, seed=243)
    try:
        return save_policy_checkpoint(solver, tmp_path/'fixture-policy.pkl',
            seed=243, config=config, checkpoint_row={'checkpoint_kind': 'test_fixture'})
    finally:
        if hasattr(solver, 'close'):
            solver.close()


def test_native_curriculum_checkpoint_restores_exact_next_optimizer_updates(tmp_path):
    design = specification(True)
    root = tmp_path/'original'
    root.mkdir()
    (root/'checkpoints').mkdir()
    river, boundary, turn = fixtures()
    teachers = river_teacher(river, iterations=4, audit_iterations=8)
    learners = {kind: new_learner(design, kind) for kind in ('river', 'turn_boundary')}
    records = {}
    for kind, pbs in (('river', river), ('turn_boundary', boundary)):
        target = (teachers.target if kind == 'river' else
                  boundary_target(boundary, learners['river'].freeze()))
        rows = []
        for split in ('train', 'validation'):
            row = atomic_pickle(root/'targets'/f'{kind}-{split}.pkl', dict(pbs=pbs, target=target))
            rows.append(dict(row, split=split))
        records[kind] = rows
        result = fit_value(learners[kind], rows[:1], rows[1:], design['training'],
                           deadline=time.monotonic()+30)
        assert result['status'] == 'COMPLETE'
        assert learners[kind].config['gradient_clip'] == 1.
    turn_result = solve_turn(turn, learners['turn_boundary'].freeze(), iterations=4)
    assert turn_result.diagnostics['training_labels_eligible']
    assert np.isfinite(turn_result.value_target).all()
    assert turn_result.sampled_profile and turn_result.sampled_belief_profile
    state = dict(output=str(root), source_fingerprint=source_fingerprint(),
        policy_sha256='fixture-blueprint', active_seconds=1.25, records=records,
        generation=1, next_task_id=19, completed_tasks=19,
        stage='refresh', checkpoint_labels=['TEST'])
    # Verification launches the actual fresh Python recovery CLI and checks all
    # optimizer/replay/global RNG content before publishing the manifest.
    manifest = save_checkpoint(root, 'TEST', state, learners, design)
    assert manifest['verified']
    assert manifest['verification']['model_optimizer_replay_rng_exact']
    assert manifest['verification']['target_dependencies_self_contained']
    for rows in records.values():
        for row in rows:
            from pathlib import Path
            Path(row['path']).unlink()
    resumed = tmp_path/'resumed'
    resumed.mkdir()
    restored_state, restored = restore_checkpoint(root/'recovery/TEST', resumed,
                                                  design, 'fixture-blueprint')
    assert restored_state['next_task_id'] == 19
    for kind in learners:
        assert state_digest(learners[kind].state_dict()) == state_digest(restored[kind].state_dict())
        learners[kind].fit(batch_size=2, steps=1)
        restored[kind].fit(batch_size=2, steps=1)
        assert state_digest(learners[kind].state_dict()) == state_digest(restored[kind].state_dict())
        for record in restored_state['records'][kind]:
            from hulhe_escher.belief_value_training import load_example
            assert np.isfinite(load_example(record)[1]).all()


@pytest.mark.parametrize('completion_driven', [False, True])
def test_spawned_preflight_smoke_exercises_both_workers_and_full_hand_shapes(tmp_path, frozen_blueprint, completion_driven):
    from hulhe_escher.belief_value_preflight import run
    design = resume_specification(True) if completion_driven else specification(True)
    report = run(frozen_blueprint, tmp_path/'preflight', design=design,
                 deadline=time.monotonic()+(-1 if completion_driven else 70))
    assert report['passed'], report
    assert report['full_concurrency'] == report['distinct_workers'] == 2
    assert report['full_replay_capacity_per_learner'] == 64
    assert report['checkpoint_copy_and_serialization_exercised']
    assert report['checkpoint_actual_writer_and_fresh_verifier']
    assert report['checkpoint_rollback_learner_states'] and report['optimizer_states_initialized']
    assert report['checkpoint_verification']['model_optimizer_replay_rng_exact']
    for phase in ('rollback_snapshot', 'production_workers', 'checkpoint_prepare',
                  'checkpoint_serialize', 'checkpoint_verify', 'checkpoint_publish'):
        assert report['memory']['phases'][phase]['samples'] > 0
    assert report['native_oracle']['zero_own_reach_preserved']
    assert report['selected_workers'] in (1, 2)
    assert not report['production_memory_certified']
    recorded = json.loads((tmp_path/'preflight/report.json').read_text())
    assert recorded['passed']
