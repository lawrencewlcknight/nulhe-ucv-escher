"""Frozen-P320, value-only river-to-turn curriculum with resumable generations."""
from __future__ import annotations

import argparse
from copy import copy, deepcopy
import gc
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys
import time

import numpy as np

from .belief_value_protocol import (specification, resume_specification, refinement_specification,
    protocol_digest, RESUME_MIGRATION, RESUME_STATE_SHA256, RESUME_MANIFEST_SHA256,
    RESUME_SOURCE_FINGERPRINT, REFINEMENT_MIGRATION, REFINEMENT_STATE_SHA256,
    REFINEMENT_MANIFEST_SHA256, REFINEMENT_SOURCE_FINGERPRINT)
from .belief_value_training import (OrderedWorkerPool, FamilyPartition, atomic_pickle,
    task_seed, fit_value, load_example, value_metrics, model_gate, capture_rng, restore_rng)
from .checkpointing import sha256_file
from .train import source_fingerprint, write_json


class ValidationRejected(RuntimeError):
    def __init__(self, stage, evidence):
        super().__init__('Value-model validation rejected '+stage)
        self.stage, self.evidence = stage, evidence


def _migration_state_digest(state):
    normalized = _relocate(state, state['output'], '<OUTPUT>')
    # Saved artifacts are relative; restored artifacts are absolute. Relocation
    # is allowed, but their identity and every other retained value must match.
    for record in _artifact_records(normalized):
        path = record['path']
        if not path.startswith('<OUTPUT>/'):
            record['path'] = '<OUTPUT>/'+path
    for key in ('source_fingerprint', 'active_seconds', 'resume_migration'):
        normalized.pop(key, None)
    return state_digest(normalized)


def _design_changes(old, new, path=''):
    if isinstance(old, dict) and isinstance(new, dict):
        result = []
        for key in sorted(set(old) | set(new)):
            result.extend(_design_changes(old.get(key), new.get(key), path+'.'+key if path else key))
        return result
    return [] if old == new else [dict(path=path, before=old, after=new)]


def validate_resume_migration(manifest, payload, design, migration):
    """Only explicitly pinned recoveries may cross source/protocol identities."""
    if migration == REFINEMENT_MIGRATION:
        label, expected_state, fingerprint = ('DIAGNOSTIC', REFINEMENT_STATE_SHA256,
                                              REFINEMENT_SOURCE_FINGERPRINT)
        old, new = resume_specification(False), refinement_specification(False)
        elapsed, stage = 46173.99636487001, 'river_labels'
    elif migration == RESUME_MIGRATION:
        label, expected_state, fingerprint = 'P8', RESUME_STATE_SHA256, RESUME_SOURCE_FINGERPRINT
        old, new = specification(False), resume_specification(False)
        elapsed, stage = 28835.871987509, 'river_collect'
    else:
        raise ValueError('Migration requires an explicitly pinned P8 or DIAGNOSTIC recovery')
    if manifest.get('sha256') != expected_state:
        raise ValueError('Migration requires the explicitly pinned '+label+' recovery')
    if (not manifest.get('verified') or manifest.get('label') != label
            or payload.get('source_fingerprint') != fingerprint
            or payload['state'].get('source_fingerprint') != fingerprint):
        raise ValueError('Migration source identity or verified checkpoint differs')
    if payload['design'] != old or design != new:
        raise ValueError('Migration permits only the exact pinned source and destination specifications')
    if payload.get('design_sha256') != protocol_digest(payload['design']):
        raise ValueError('Migration original protocol checksum differs')
    if not math.isclose(float(manifest['actual_active_seconds']), elapsed, rel_tol=0, abs_tol=1e-6):
        raise ValueError('Pinned '+label+' elapsed time differs')
    if payload['state']['stage'] != stage or payload['state']['generation'] != 0:
        raise ValueError('Pinned '+label+' curriculum stage differs')
    if migration == REFINEMENT_MIGRATION:
        records = payload['state'].get('records', {}).get('river_anchors', [])
        expected = sum(old['data'][key] for key in ('train_roots', 'validation_roots', 'audit_roots'))
        if len(records) != expected or payload['state'].get('work') is not None:
            raise ValueError('Pinned DIAGNOSTIC requires the complete retained river targets')
    return dict(migration=migration, source_checkpoint=label, source_state_sha256=manifest['sha256'],
        source_fingerprint=payload['source_fingerprint'], destination_source_fingerprint=source_fingerprint(),
        source_protocol_sha256=protocol_digest(payload['design']), destination_protocol_sha256=protocol_digest(design),
        changes=_design_changes(payload['design'], design),
        retained_state_sha256=_migration_state_digest(payload['state']),
        retained_learner_digests=payload['learner_digests'],
        retained_global_rng_sha256=state_digest(payload['rng']),
        retained_actual_active_seconds=float(manifest['actual_active_seconds']),
        roots_seeds_partitions_learners_rng_counters_preserved=True)


def _artifact_records(value, visited=None):
    visited = set() if visited is None else visited
    if isinstance(value, (dict, tuple, list)):
        if id(value) in visited:
            return
        visited.add(id(value))
    if isinstance(value, dict):
        if isinstance(value.get('path'), str) and 'sha256' in value:
            yield value
        for child in value.values():
            yield from _artifact_records(child, visited)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _artifact_records(child, visited)


def _relocate(value, old, new):
    if isinstance(value, dict):
        return {key: _relocate(child, old, new) for key, child in value.items()}
    if isinstance(value, list):
        return [_relocate(child, old, new) for child in value]
    if isinstance(value, tuple):
        return tuple(_relocate(child, old, new) for child in value)
    if isinstance(value, str) and (value == old or value.startswith(old+'/')):
        return new+value[len(old):]
    return value


def _checkpoint_container_view(value, memo=None):
    """Copy writable metadata while borrowing paused array/tensor storage.

    Only the local containers are changed when artifact paths are relativized.
    Public beliefs and numeric payloads remain read-only for the entire
    synchronous save. Preserving aliases avoids duplicating shared task models.
    """
    memo = {} if memo is None else memo
    identity = id(value)
    if identity in memo:
        return memo[identity]
    if isinstance(value, dict):
        result = copy(value)
        memo[identity] = result
        for key, child in value.items():
            result[key] = _checkpoint_container_view(child, memo)
        return result
    if isinstance(value, list):
        result = []
        memo[identity] = result
        result.extend(_checkpoint_container_view(child, memo) for child in value)
        return result
    if isinstance(value, tuple):
        result = tuple(_checkpoint_container_view(child, memo) for child in value)
        memo[identity] = result
        return result
    if isinstance(value, set):
        result = set(value)
        memo[identity] = result
        return result
    return value


def _borrow_replay_arrays(value, visited=None):
    """Stream owned rollback replay tensors as zero-copy protocol-5 arrays.

    Ordinary pickle of each torch tensor materializes a storage byte string.
    NumPy's protocol-5 buffer path writes the same replay bytes directly. This
    transforms only copied containers, never the rollback snapshot itself.
    """
    import torch
    visited = set() if visited is None else visited
    if not isinstance(value, (dict, list, tuple)) or id(value) in visited:
        return
    visited.add(id(value))
    if isinstance(value, dict):
        replay = value.get('replay')
        if isinstance(replay, dict) and isinstance(replay.get('records'), list):
            for row in replay['records']:
                for key, array in row.items():
                    if torch.is_tensor(array):
                        if array.device.type != 'cpu':
                            raise ValueError('Checkpoint replay must reside on CPU')
                        row[key] = array.detach().numpy()
        children = value.values()
    else:
        children = value
    for child in children:
        _borrow_replay_arrays(child, visited)


def new_learner(design, kind):
    from .belief_value_core import ValueLearner
    network = design['network']
    return ValueLearner(width=network['width'], depth=network['depth'],
        seed=design['seed']+(0 if kind == 'river' else 1),
        learning_rate=network['learning_rate'], capacity=network['capacity'], kind=kind,
        gradient_clip=network['gradient_clip'])


def state_digest(value):
    """Content hash independent of pickle storage IDs and process addresses."""
    import torch
    digest = hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            item = item.detach().cpu().numpy()
        if isinstance(item, np.ndarray):
            digest.update(b'array'); digest.update(str(item.dtype).encode())
            digest.update(repr(item.shape).encode())
            # Hash contiguous payloads through their buffer without allocating
            # another bytes object for a replay row or full optimizer tensor.
            digest.update(memoryview(item).cast('B') if item.flags.c_contiguous else item.tobytes())
        elif isinstance(item, dict):
            digest.update(b'dict')
            for key in sorted(item, key=repr):
                visit(key); visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode())
            for child in item:
                visit(child)
        elif hasattr(item, 'public_history') and hasattr(item, 'reach'):
            visit(vars(item))
        elif isinstance(item, set):
            visit(sorted(item, key=repr))
        elif isinstance(item, (str, int, float, bool, type(None), np.generic)):
            digest.update(repr(item).encode())
        else:
            raise TypeError('Unsupported checkpoint content: '+type(item).__name__)
    visit(value)
    return digest.hexdigest()


def save_checkpoint(root, label, state, learners, design, *, verify=True, verification_seconds=600,
                    phase_callback=None):
    """Self-contained state; completion manifest is published only after verify."""
    from .experiment_runtime import run_child
    phase = phase_callback or (lambda _: None)
    phase('checkpoint_prepare')
    started = time.monotonic()
    root = Path(root)
    (root/'checkpoints').mkdir(parents=True, exist_ok=True)
    destination = root/'recovery'/label
    destination.mkdir(parents=True, exist_ok=False)
    state = _checkpoint_container_view(state)
    _borrow_replay_arrays(state)
    # Inputs needed by the next generation are embedded so a recovery does not
    # depend on the original VM's target paths. Historical journals are not RNG
    # state and are deliberately excluded from the recoverable working set.
    embedded = {}
    for record in _artifact_records(state):
        path = Path(record['path'])
        if not path.is_absolute():
            path = root/path
        relative = str(path.relative_to(root))
        if relative not in embedded:
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != record['sha256']:
                raise ValueError('Cannot checkpoint a changed target/model artifact')
            embedded[relative] = data
        elif hashlib.sha256(embedded[relative]).hexdigest() != record['sha256']:
            raise ValueError('Conflicting target/model identity in checkpoint')
        record['path'] = relative
    payload = dict(schema='hulhe_belief_value_recovery_v1', design=deepcopy(design),
        design_sha256=protocol_digest(design), source_fingerprint=state['source_fingerprint'],
        state=state, learners={kind: learner.readonly_state_dict() for kind, learner in learners.items()},
        rng=capture_rng(), embedded_targets=embedded)
    payload['learner_digests'] = {kind: state_digest(saved) for kind, saved in payload['learners'].items()}
    phase('checkpoint_serialize')
    record = atomic_pickle(destination/'state.pkl', payload)
    write_json(destination/'pending.json', dict(schema=payload['schema'], label=label,
        sha256=record['sha256'], actual_active_seconds=state['active_seconds'],
        self_contained=True, source_fingerprint=payload['source_fingerprint']))
    # No serialization-only containers or embedded artifact bytes need remain
    # resident alongside the independent verifier. Live learners and rollback
    # snapshots still belong to the caller and are unaffected.
    del payload, state, embedded
    if 'data' in locals():
        del data
    gc.collect()
    phase('checkpoint_verify')
    if verify:
        result = run_child([sys.executable, '-m', 'hulhe_escher.belief_value_experiment',
            '--verify-checkpoint', str(destination)], destination/'verify.log', timeout=verification_seconds)
        if result['returncode'] or result['timed_out']:
            raise RuntimeError('Fresh-process complete-state verification failed: '+label)
    else:
        verify_checkpoint(destination)
    verified = json.loads((destination/'verification.json').read_text())
    if not verified['verified']:
        raise RuntimeError('Recovery verifier did not establish exact restoration')
    phase('checkpoint_publish')
    manifest = dict(json.loads((destination/'pending.json').read_text()), verified=True,
        bytes=record['bytes'], dependencies=[], verification=verified)
    manifest['checkpoint_wall_seconds'] = time.monotonic()-started
    manifest['actual_active_seconds'] += manifest['checkpoint_wall_seconds']
    write_json(destination/'manifest.json', manifest)
    write_json(root/'checkpoints'/f'{label}.json', manifest)
    write_json(root/'latest.json', dict(label=label, path=f'recovery/{label}',
        sha256=record['sha256'], verified=True))
    return manifest


def verify_checkpoint(directory):
    import torch
    torch.set_num_threads(1)
    directory = Path(directory)
    manifest_path = directory/'manifest.json'
    manifest = json.loads((manifest_path if manifest_path.exists() else directory/'pending.json').read_text())
    if sha256_file(directory/'state.pkl') != manifest['sha256']:
        raise ValueError('Recovery file checksum differs')
    with (directory/'state.pkl').open('rb') as handle:
        payload = pickle.load(handle)
    if protocol_digest(payload['design']) != payload['design_sha256']:
        raise ValueError('Recovery protocol digest differs')
    for record in _artifact_records(payload['state']):
        data = payload['embedded_targets'][record['path']]
        if hashlib.sha256(data).hexdigest() != record['sha256']:
            raise ValueError('Embedded target/model checksum differs')
    # The file checksum covers the complete state, including the independent
    # rollback snapshots. After checking its artifact references, that state
    # and the artifact bytes need not coexist with restored current learners.
    del payload['state'], payload['embedded_targets']
    if 'data' in locals():
        del data
    gc.collect()
    kinds = sorted(payload['learners'])
    for kind in kinds:
        saved = payload['learners'].pop(kind)
        learner = new_learner(payload['design'], kind)
        learner.load_state_dict(saved)
        del saved
        if state_digest(learner.readonly_state_dict()) != payload['learner_digests'][kind]:
            raise AssertionError('Restored model/optimizer/replay/RNG differ: '+kind)
        del learner
        gc.collect()
    # Both global stochastic state and every task counter are part of payload;
    # executing restoration must not consume the saved streams.
    restore_rng(payload['rng'])
    if state_digest(capture_rng()) != state_digest(payload['rng']):
        raise AssertionError('Global RNG restoration differs')
    result = dict(verified=True, full_resumable_state=True, model_optimizer_replay_rng_exact=True,
        global_rng_exact=True, target_dependencies_self_contained=True,
        learners=kinds, source_fingerprint=payload['source_fingerprint'])
    write_json(directory/'verification.json', result)
    return result


def restore_checkpoint(directory, output, design, policy_sha256, *, migration=None):
    directory, output = Path(directory), Path(output)
    pinned = {RESUME_MIGRATION: (RESUME_MANIFEST_SHA256, RESUME_STATE_SHA256),
              REFINEMENT_MIGRATION: (REFINEMENT_MANIFEST_SHA256, REFINEMENT_STATE_SHA256)}
    if migration and (migration not in pinned
            or sha256_file(directory/'manifest.json') != pinned[migration][0]):
        raise ValueError('Migration requires the pinned P8 or DIAGNOSTIC manifest bytes and migration name')
    manifest = json.loads((directory/'manifest.json').read_text())
    state_sha256 = sha256_file(directory/'state.pkl')
    if not manifest.get('verified') or state_sha256 != manifest['sha256']:
        raise ValueError('Resume requires a verified complete checkpoint')
    if migration and state_sha256 != pinned[migration][1]:
        raise ValueError('Migration requires the pinned P8 or DIAGNOSTIC state bytes')
    with (directory/'state.pkl').open('rb') as handle:
        payload = pickle.load(handle)
    audit = None
    if migration:
        audit = validate_resume_migration(manifest, payload, design, migration)
    elif payload['design'] != design or payload['source_fingerprint'] != source_fingerprint():
        raise ValueError('Resume source or protocol differs')
    original_state = payload.pop('state')
    state = _relocate(original_state, original_state['output'], str(output))
    del original_state
    state['active_seconds'] = float(manifest['actual_active_seconds'])
    if state['policy_sha256'] != policy_sha256:
        raise ValueError('Frozen P320 identity changed on resume')
    output.mkdir(parents=True, exist_ok=True)
    for relative in list(payload['embedded_targets']):
        data = payload['embedded_targets'].pop(relative)
        path = output/relative
        if not path.resolve().is_relative_to(output.resolve()):
            raise ValueError('Noncanonical embedded target path')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        del data
    for record in _artifact_records(state):
        record['path'] = str(output/record['path'])
    learners = {}
    for kind in sorted(payload['learners']):
        saved = payload['learners'].pop(kind)
        learner = new_learner(design, kind)
        learner.load_state_dict(saved)
        del saved
        if state_digest(learner.readonly_state_dict()) != payload['learner_digests'][kind]:
            raise ValueError('Incomplete learner restoration')
        learners[kind] = learner
    restore_rng(payload['rng'])
    if state_digest(capture_rng()) != state_digest(payload['rng']):
        raise ValueError('Incomplete global RNG restoration')
    if audit:
        if _migration_state_digest(state) != audit['retained_state_sha256']:
            raise ValueError('Migration changed retained experimental state')
        state['source_fingerprint'] = source_fingerprint()
        state['resume_migration'] = audit
        write_json(output/'migration.json', audit)
    return state, learners


def _task(state, design, kind, **kwargs):
    index = state['next_task_id']
    state['next_task_id'] += 1
    return dict(id=index, kind=kind, seed=task_seed(design['seed'], state['generation'], index, kind), **kwargs)


def collect_panel(pool, state, design, quotas, *, deadline, model=None, fresh=False, progress=lambda: None):
    """Commit complete ordered batches; interrupted batches consume no task IDs."""
    if not state.get('work'):
        state['work'] = dict(type='collect', quotas=quotas,
            panels={kind: [] for kind in quotas},
            counts={kind: {split: 0 for split in wanted} for kind, wanted in quotas.items()},
            discarded={}, trials=0)
    while True:
        work = state['work']
        if work['type'] != 'collect' or work['quotas'] != quotas:
            raise ValueError('Resume collection work contract differs')
        if all(work['counts'][kind] == quotas[kind] for kind in quotas):
            state['work'] = None
            return work['panels'], dict(counts=work['counts'], episodes_by_status=work['discarded'],
                acceptance='fixed_trial_order_before_teacher_outcomes', private_cards_saved=False)
        if work['trials'] >= design['data']['max_trials']:
            raise RuntimeError('Public panel quota unmet: '+repr(work['counts']))
        if time.monotonic() >= deadline:
            raise TimeoutError('Complete public-panel collection exceeded stage budget')
        planning = dict(next_task_id=state['next_task_id'], generation=state['generation'])
        root_cap = design['data']['max_root_seconds']
        maximum = None if root_cap is None else min(root_cap, deadline-time.monotonic())
        tasks = [_task(planning, design, 'collect', model=model, expires_at=deadline, max_seconds=maximum)
            for _ in range(min(pool.workers, design['data']['max_trials']-work['trials']))]
        results = list(pool.map(tasks, deadline=deadline))
        if len(results) != len(tasks):
            raise RuntimeError('Incomplete collection batch cannot be committed')
        next_work = _checkpoint_container_view(work)
        partition = FamilyPartition.from_state_dict(state['partition'])
        retained = 0
        for task, result in zip(tasks, results):
            if result['task_id'] != task['id']:
                raise ValueError('Collection task order differs')
            status = result['status']
            discarded = next_work['discarded']
            discarded[status] = discarded.get(status, 0)+1
            for kind in quotas:
                key = {'river': 'river_roots', 'boundary': 'boundaries', 'decision': 'turn_roots'}[kind]
                for pbs in result[key]:
                    _, split = partition.split(pbs.board)
                    counts = next_work['counts']
                    if split not in counts[kind] or counts[kind][split] >= quotas[kind][split]:
                        continue
                    record = partition.accept(pbs, generation=state['generation'],
                        fresh_family=fresh, allowed=quotas[kind])
                    if record is None:
                        continue
                    next_work['panels'][kind].append(dict(record, pbs=pbs, trial=result['task_id']))
                    counts[kind][split] += 1
            for index, (pbs, target) in enumerate(result['turn_targets']):
                destination = Path(state['output'])/'turn_targets'/f'{result["task_id"]:09d}-{index}.pkl'
                atomic_pickle(destination, dict(pbs=pbs, target=target,
                    generation=state['generation'], boundary_sha256=None if model is None else model['sha256']))
                retained += 1
        # Until this point failures leave the coordinator at the previous full
        # batch. Orphan files may be replaced by the identical seeded retry.
        next_work['trials'] += len(tasks)
        state.update(work=next_work, partition=partition.state_dict(),
            next_task_id=planning['next_task_id'], completed_tasks=state['completed_tasks']+len(tasks),
            turn_targets_retained=state['turn_targets_retained']+retained)
        progress()


def generate_targets(pool, state, design, panel, kind, *, deadline, model=None, progress=lambda: None):
    root = Path(state['output'])
    if not state.get('work'):
        tasks, metadata = [], {}
        planning = dict(next_task_id=state['next_task_id'], generation=state['generation'])
        root_cap = design['data']['max_root_seconds']
        maximum = None if root_cap is None else root_cap*(48 if kind == 'boundary_reference' else 1)
        for row in panel:
            task = _task(planning, design, kind, pbs=row['pbs'], model=model, max_seconds=maximum)
            if kind == 'boundary_recheck':
                task['reference'] = row['reference']
            task['output'] = str(root/'targets'/f'g{state["generation"]:05d}'/f'{kind}-{task["id"]:09d}.pkl')
            tasks.append(task)
            metadata[task['id']] = {k: v for k, v in row.items() if k != 'pbs'}
        state['work'] = dict(type='targets', kind=kind, tasks=tasks, metadata=metadata, records=[], cursor=0)
        state['next_task_id'] = planning['next_task_id']
    work = state['work']
    if work['type'] != 'targets' or work['kind'] != kind:
        raise ValueError('Resume target generation work contract differs')
    records = work['records']
    while work['cursor'] < len(work['tasks']):
        tasks = [dict(task, expires_at=deadline) for task in work['tasks'][work['cursor']:work['cursor']+pool.workers]]
        results = list(pool.map(tasks, deadline=deadline))
        if len(results) != len(tasks) or any(result['task_id'] != task['id'] for task, result in zip(tasks, results)):
            raise RuntimeError('Incomplete or reordered target batch cannot be committed')
        pending = [dict(result, **work['metadata'][result['task_id']]) for result in results]
        records.extend(pending)
        state['completed_tasks'] += len(tasks)
        work['cursor'] += len(tasks)
        progress()
    if len(records) != len(panel):
        raise RuntimeError('Incomplete target generation cannot enter fitting')
    state['work'] = None
    return records


def _split(records, name):
    return [row for row in records if row['split'] == name]


def cached_targets(pool, state, design, panel, kind, *, key, deadline,
                   model=None, progress=lambda: None):
    """Reuse a completed, matching target set, including a rejected-stage resume."""
    records = state['records'].get(key)
    identity = ('root_key', 'family', 'split', 'generation', 'trial')
    matches = records is not None and len(records) == len(panel) and all(
        all(row.get(field) == position.get(field) for field in identity)
        for row, position in zip(records, panel))
    if matches and model is not None:
        matches = all(row.get('diagnostics', {}).get('frozen_model_sha256') == model['sha256']
                      for row in records)
    if matches:
        if state.get('work'):
            raise ValueError('Completed target cache conflicts with pending target work')
        for row in records:
            if sha256_file(row['path']) != row['sha256']:
                raise ValueError('Retained target artifact checksum mismatch')
        return records
    records = generate_targets(pool, state, design, panel, kind, deadline=deadline,
                               model=model, progress=progress)
    state['records'][key] = records
    return records


def refine_teacher_targets(pool, state, design, records, *, key,
                           deadline=math.inf, progress=lambda: None):
    """Retry difficult non-audit roots without changing roots, seeds or passed labels.

    The coordinator commits complete ordered batches. Pending work and original
    target dependencies enter normal self-contained recovery checkpoints. Solver
    budgets are finite work allocations, not wall-clock abort deadlines.
    """
    settings = design.get('quality_refinement')
    if not settings:
        return records, teacher_gate([row for row in records if row['split'] != 'audit'], design)
    if state['records'].get(key) is not records:
        raise ValueError('Refinement must update the retained target list in place')
    tolerance = design['data']['teacher_nash_conv_tolerance_bb']
    for budget in settings['teacher_budgets']:
        work = state.get('refinement_work')
        if work is not None and (work['key'] != key or work['generation'] != state['generation']):
            raise ValueError('Refinement recovery target set differs')
        if work is not None and work['budget'] > budget:
            continue  # A recovery is already working on a later refinement round.
        if work is None:
            tasks, indices = [], []
            planning = dict(next_task_id=state['next_task_id'], generation=state['generation'])
            for index, row in enumerate(records):
                if row['split'] == 'audit':
                    continue
                evidence = teacher_gate([row], design, enforce=False)
                iterations = row['diagnostics'].get('iterations', design['data']['teacher_iterations'])
                if evidence['passed'] or iterations >= budget:
                    continue
                if sha256_file(row['path']) != row['sha256']:
                    raise ValueError('Refinement source checksum differs')
                with Path(row['path']).open('rb') as handle:
                    saved = pickle.load(handle)
                task = _task(planning, design, 'river', pbs=saved['pbs'],
                    teacher_iterations=int(budget), max_seconds=None,
                    refinement_source=dict(path=row['path'], sha256=row['sha256']))
                task['seed'] = saved['seed']  # More computation, never a new sampled problem.
                reuse = row['diagnostics']['reference']['profile']['nash_conv_bb'] <= tolerance
                task.update(reuse_reference=reuse, reference_iterations=(
                    row['diagnostics']['reference'].get('two_player_rounds', design['data']['reference_iterations']) if reuse else
                    max(design['data']['reference_iterations'], int(budget))))
                task['output'] = str(Path(state['output'])/'targets'/f'g{state["generation"]:05d}'/
                                    f'river-refined-{task["id"]:09d}-{budget}.pkl')
                tasks.append(task)
                indices.append(index)
            if not tasks:
                continue
            work = dict(key=key, generation=state['generation'], budget=budget,
                        tasks=tasks, indices=indices, cursor=0)
            state['refinement_work'] = work
            state['next_task_id'] = planning['next_task_id']
        if work['budget'] != budget:
            raise ValueError('Refinement recovery budget differs')
        while work['cursor'] < len(work['tasks']):
            start = work['cursor']
            tasks = [dict(task, expires_at=deadline)
                     for task in work['tasks'][start:start+pool.workers]]
            results = list(pool.map(tasks, deadline=deadline))
            if len(results) != len(tasks) or any(row['task_id'] != task['id']
                                                for row, task in zip(results, tasks)):
                raise RuntimeError('Incomplete or reordered refinement batch cannot be committed')
            pending = []
            for result, index in zip(results, work['indices'][start:start+len(tasks)]):
                previous = records[index]
                replacement = dict(previous, **result)
                if sha256_file(replacement['path']) != replacement['sha256']:
                    raise ValueError('Refined target checksum differs')
                load_example(replacement)  # Validate all finite, compatible-hand target values.
                teacher_gate([replacement], design, enforce=False)
                history = list(previous.get('refinement', {}).get('attempts', []))
                history.append(dict(previous_sha256=previous['sha256'],
                    previous_task_id=previous['task_id'], teacher_iterations=budget,
                    task_id=result['task_id'], sha256=result['sha256']))
                replacement['refinement'] = dict(
                    original_task_id=previous.get('refinement', {}).get('original_task_id', previous['task_id']),
                    original_seed=tasks[len(pending)]['seed'], attempts=history)
                pending.append((index, replacement))
            for index, replacement in pending:
                records[index] = replacement
            work['cursor'] += len(tasks)
            state['completed_tasks'] += len(tasks)
            progress()
        state['refinement_work'] = None
    evidence = teacher_gate([row for row in records if row['split'] != 'audit'], design)
    evidence.update(refined_roots=sum('refinement' in row for row in records),
        reused_unmodified_roots=sum('refinement' not in row and row['split'] != 'audit' for row in records),
        audit_roots_untouched=sum(row['split'] == 'audit' for row in records),
        budgets=list(settings['teacher_budgets']), root_and_seed_preserved=True)
    state.setdefault('teacher_refinement_reports', {})[f'g{state["generation"]:05d}-{key}'] = evidence
    write_json(Path(state['output'])/'generations'/f'g{state["generation"]:05d}-{key}-refinement.json', evidence)
    return records, evidence


def _export(learner, root, kind, generation, state):
    path = Path(root)/'models'/f'{kind}-g{generation:05d}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    record = learner.save(path, dict(source_sha256=state['policy_sha256'],
        dataset_sha256=state_digest({key: [(row['task_id'], row['sha256']) for row in rows]
            for key, rows in state['records'].items()}),
        generation=generation, source_fingerprint=state['source_fingerprint'],
        kind=kind, value_only=True))
    return dict(path=str(path), sha256=sha256_file(path))


def teacher_gate(records, design, *, enforce=True):
    tolerance = design['data']['teacher_nash_conv_tolerance_bb']
    failures = []
    for row in records:
        diagnostic = row['diagnostics']
        teacher = diagnostic['teacher']['nash_conv_bb']
        reference = diagnostic['reference']['profile']['nash_conv_bb']
        if not np.isfinite([teacher, reference]).all() or min(teacher, reference) < 0:
            raise ArithmeticError('Invalid nonfinite or negative river convergence diagnostic')
        if max(teacher, reference) > tolerance:
            failures.append(dict(task_id=row['task_id'], teacher_nash_conv_bb=teacher,
                                 reference_nash_conv_bb=reference))
    evidence = dict(passed=not failures, roots=len(records), tolerance_bb=tolerance,
        failures=failures, replaced_roots=False,
        target='CFR-D iteration means; convergence assessed independently on average strategy')
    if failures and enforce:
        if design.get('quality_refinement'):
            evidence.update(warning=True, action='report_and_continue',
                interpretation='Finite convergence goal missed; not a measured value-target error or match result')
        else:
            raise ValidationRejected('river_teacher', evidence)
    return evidence


def partition_audit(state):
    """Check every retained record against its permanent public-family split."""
    assigned = FamilyPartition.from_state_dict(state['partition']).families
    checked = 0
    def visit(value):
        nonlocal checked
        if isinstance(value, dict):
            if 'family' in value and 'split' in value:
                family = tuple(value['family'])
                if assigned.get(family) != value['split']:
                    raise ValueError('A public flop family crossed data partitions')
                checked += 1
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
    visit(state['panels'])
    visit(state['records'])
    return dict(passed=True, checked_records=checked, split_unit='suit_canonical_flop_family',
        families_by_split={split: sum(value == split for value in assigned.values())
                           for split in ('train', 'validation', 'audit')})


def checked_fit(learner, records, design, *, deadline, anchors=(), refresh=False):
    refinement = design.get('quality_refinement')
    extra = (dict(quality_gate=design['model_gate'], fallback_steps=refinement['extra_fit_steps'])
             if refinement else {})
    result = fit_value(learner, _split(records, 'train'), _split(records, 'validation'),
        design['training'], deadline=deadline, anchors=anchors, refresh=refresh,
        anchor_fraction=design['data']['anchor_fraction'], **extra)
    metrics = value_metrics(learner.freeze(), [load_example(row) for row in _split(records, 'validation')])
    result['gate'] = model_gate(metrics, design['model_gate'])
    if not result['gate']['passed']:
        if refinement:
            result.update(warning=True, action='report_and_continue',
                interpretation='Best validation-selected finite model retained; quality goal not met')
        else:
            raise ValidationRejected(learner.kind, result)
    return result


def record_quality_check(state, design, stage, evidence):
    """Keep failed finite engineering goals visible without aborting v3 research."""
    if not design.get('quality_refinement'):
        raise ValidationRejected(stage, evidence)
    def finite(value):
        if isinstance(value, dict):
            return all(finite(child) for child in value.values())
        if isinstance(value, (list, tuple)):
            return all(finite(child) for child in value)
        return not isinstance(value, (float, np.floating)) or bool(np.isfinite(value))
    if not finite(evidence):
        raise ArithmeticError('Nonfinite value-quality evidence: '+stage)
    warning = dict(stage=stage, generation=state['generation'], action='report_and_continue', evidence=evidence)
    state.setdefault('quality_warnings', []).append(warning)
    return warning


def reference_metrics(boundary_model, records):
    examples, predictions = [], {}
    for row in records:
        if sha256_file(row['path']) != row['sha256']:
            raise ValueError('Boundary reference checksum differs')
        with Path(row['path']).open('rb') as handle:
            saved = pickle.load(handle)
        examples.append((saved['pbs'], saved['target']))
        predictions[state_digest(saved['pbs'])] = saved['predicted']
    class PredictedRiverContraction:
        def values(self, pbs):
            return predictions[state_digest(pbs)]
    contracted = PredictedRiverContraction()
    return dict(river_model_vs_independent_reference=value_metrics(contracted, examples),
        boundary_model_vs_independent_reference=value_metrics(boundary_model, examples),
        boundary_distillation_error=value_metrics(boundary_model,
            [(pbs, contracted.values(pbs)) for pbs, _ in examples]))


def rollback_generation(state, learners):
    transaction = state.get('transaction')
    if transaction is None:
        return False
    for kind, saved in transaction['learners'].items():
        learners[kind].load_state_dict(saved)
    restore_rng(transaction['rng'])
    published_labels = list(state.get('checkpoint_labels', ()))
    elapsed = state.get('active_seconds')
    recovery_clock = state.get('last_recovery_active_seconds')
    recovery_sequence = state.get('recovery_sequence')
    previous = transaction['state']
    state.clear()
    state.update(previous)
    # Publication and elapsed wall time cannot be undone with model state.
    # Keeping already-published labels also prevents a later audit checkpoint
    # from attempting to overwrite the same timed recovery directory.
    if published_labels:
        state['checkpoint_labels'] = list(dict.fromkeys(state.get('checkpoint_labels', [])+published_labels))
    if elapsed is not None:
        state['active_seconds'] = max(float(state.get('active_seconds', 0)), float(elapsed))
    if recovery_clock is not None:
        state['last_recovery_active_seconds'] = recovery_clock
    if recovery_sequence is not None:
        state['recovery_sequence'] = recovery_sequence
    return True


def continue_refresh(state, design, *, now, soft_deadline, hard_deadline):
    if not state['stage'].startswith('refresh'):
        return False
    if design.get('completion_driven'):
        if state['stage'] != 'refresh':
            return True  # Finish an already-started generation at any elapsed time.
        minimum = design['completion']['minimum_refresh_generations']
        return state['generation'] < minimum or (not design['smoke'] and now < soft_deadline)
    return now < hard_deadline and not (design['smoke'] and state['stage'] == 'refresh' and state['generation'] >= 1)


def run_experiment(policy, output, *, assets=None, smoke=False, resume=None,
                   skip_evaluation=False, design=None, completion_driven=False, resume_migration=None,
                   refine_quality=False):
    """Run the pinned curriculum, with explicit completion-driven continuation."""
    import torch
    from .belief_value_preflight import run as preflight
    from .belief_value_core import load_value_model
    factory = (refinement_specification if refine_quality or resume_migration == REFINEMENT_MIGRATION
               else resume_specification if completion_driven else specification)
    design = factory(smoke) if design is None else deepcopy(design)
    completion_driven = bool(design.get('completion_driven'))
    if resume_migration and (not completion_driven or not resume):
        raise ValueError('An explicit migration requires --completion-driven and --resume')
    root, policy = Path(output).resolve(), Path(policy).resolve()
    root.mkdir(parents=True, exist_ok=False)
    for directory in ('checkpoints', 'generations'):
        (root/directory).mkdir()
    digest = sha256_file(policy)
    if not smoke and digest != design['policy_sha256']:
        raise ValueError('Production requires the pinned frozen Wide P320')
    write_json(root/'specification.json', design)
    started = time.monotonic()
    if resume:
        if resume_migration:
            state, learners = restore_checkpoint(resume, root, design, digest, migration=resume_migration)
        else:
            state, learners = restore_checkpoint(resume, root, design, digest)
        state['output'] = str(root)
    else:
        state = dict(output=str(root), policy_sha256=digest, source_fingerprint=source_fingerprint(),
            stage='river_collect', generation=0, next_task_id=0, completed_tasks=0,
            active_seconds=0., checkpoint_labels=[], turn_targets_retained=0,
            partition=FamilyPartition(design['seed'], tuple(design['data'][name]
                for name in ('train_roots', 'validation_roots', 'audit_roots'))).state_dict(),
            records={}, panels={}, model_versions={}, work=None,
            river_deadline_active=None if completion_driven else float(design['stages']['river_seconds']))
        learners = {kind: new_learner(design, kind) for kind in ('river', 'turn_boundary')}
    previous_seconds = float(state['active_seconds'])
    soft_deadline = started+max(0., design['training_seconds']-previous_seconds)
    deadline = math.inf if completion_driven else soft_deadline
    refresh_deadline = math.inf if completion_driven else deadline-design['stages'].get('final_audit_seconds', 120 if smoke else 3600)
    report = dict(status='RUNNING', smoke=smoke, source_preserved=True,
                  value_only=True, base_retrained=False, generations=[], completion_driven=completion_driven,
                  quality_refinement=design.get('quality_refinement'))
    fitting = False
    def fit_stage(*args, **kwargs):
        nonlocal fitting
        # A forced recovery immediately before fitting is the clean fallback
        # if an optimizer step fails; never serialize an unfinished fit as a
        # resumable stage entry or add another full replay backup in memory.
        fitting = True
        result = checked_fit(*args, **kwargs)
        fitting = False
        if result.get('warning'):
            record_quality_check(state, design, args[0].kind+'_fit', result)
        return result
    def update_clock():
        state['active_seconds'] = previous_seconds+time.monotonic()-started
    def checkpoint(force=None):
        update_clock()
        due = [f'P{hour}' for hour in design['checkpoint_hours']
            if state['active_seconds'] >= hour*3600 and f'P{hour}' not in state['checkpoint_labels']]
        if completion_driven and state['active_seconds']-state.get('last_recovery_active_seconds', previous_seconds) >= design['completion']['recovery_interval_seconds']:
            due.append(f'R{state.get("recovery_sequence", 0)+1:06d}')
        if force:
            due.append(force)
        # A single actual state can cross more than one timing boundary. Publish
        # one honest checkpoint with all crossed targets rather than pretending
        # that distinct earlier states were captured.
        if due:
            label = due[-1]
            previous_labels = list(state['checkpoint_labels'])
            previous_recovery = {key: state.get(key) for key in
                ('last_recovery_active_seconds', 'recovery_sequence')}
            state['checkpoint_labels'] = list(dict.fromkeys(previous_labels+due))
            state['last_recovery_active_seconds'] = state['active_seconds']
            state['recovery_sequence'] = state.get('recovery_sequence', 0)+1
            try:
                save_checkpoint(root, label, state, learners, design,
                    verification_seconds=None if completion_driven else 600)
            except BaseException:
                state['checkpoint_labels'] = previous_labels
                for key, value in previous_recovery.items():
                    if value is None:
                        state.pop(key, None)
                    else:
                        state[key] = value
                raise
            update_clock()
            state['last_recovery_active_seconds'] = state['active_seconds']
            write_json(root/'training.json', dict(actual_active_seconds=state['active_seconds'],
                stage=state['stage'], generation=state['generation'],
                completed_tasks=state['completed_tasks'], crossed_checkpoint_targets=due))
    def stage_checkpoint():
        checkpoint(f'STAGE_g{state["generation"]:05d}_{state["stage"]}' if completion_driven else None)
    try:
        if resume_migration:
            checkpoint('MIGRATED_DIAGNOSTIC' if resume_migration == REFINEMENT_MIGRATION else 'MIGRATED_P8')
        elif completion_driven and resume:
            checkpoint('RESUMED')
        if state['stage'] != 'training_complete':
            gate = preflight(policy, root/'preflight', design=design, deadline=deadline)
            if not gate['passed']:
                report['preflight_failure'] = dict(report_path=str(root/'preflight'/'report.json'),
                    memory=gate.get('memory'), memory_limit_bytes=gate.get('memory_limit_bytes'))
                measured = gate.get('memory', {})
                raise RuntimeError('Full-shape correctness/resource preflight did not pass: '
                    f'process-tree RSS={measured.get("peak_process_tree_rss_bytes")} bytes, '
                    f'host unavailable={measured.get("peak_host_unavailable_bytes")} bytes, '
                    f'limit={gate.get("memory_limit_bytes")} bytes; report: {root/"preflight"/"report.json"}')
            torch.set_num_threads(int(gate['selected_threads']))
            workers = int(gate['selected_workers'])
            with OrderedWorkerPool(policy, design, workers=workers) as pool:
                data = design['data']
                stage_deadline = math.inf if completion_driven else min(refresh_deadline, started+state['river_deadline_active']-previous_seconds)
                if state['stage'] == 'river_collect':
                    quotas = dict(river=dict(train=data['train_roots'], validation=data['validation_roots'], audit=data['audit_roots']),
                        boundary=dict(train=data['boundary_train_roots'], validation=data['boundary_validation_roots'], audit=data['boundary_audit_roots']),
                        decision=dict(validation=design['model_gate']['decision_reference_roots']))
                    state['panels'], state['initial_collection'] = collect_panel(pool, state, design, quotas,
                        deadline=stage_deadline, progress=checkpoint)
                    state['stage'] = 'river_labels'
                    stage_checkpoint()
                if state['stage'] == 'river_labels':
                    if design.get('quality_refinement'):
                        records = cached_targets(pool, state, design, state['panels']['river'], 'river',
                            key='river_anchors', deadline=stage_deadline, progress=checkpoint)
                        _, state['teacher_gate'] = refine_teacher_targets(pool, state, design, records,
                            key='river_anchors', deadline=stage_deadline, progress=checkpoint)
                    else:
                        state['records']['river_anchors'] = generate_targets(pool, state, design,
                            state['panels']['river'], 'river', deadline=stage_deadline, progress=checkpoint)
                        state['teacher_gate'] = teacher_gate([row for row in state['records']['river_anchors'] if row['split'] != 'audit'], design)
                    if not state['teacher_gate']['passed']:
                        record_quality_check(state, design, 'river_teacher', state['teacher_gate'])
                    state['stage'] = 'river_fit'
                    stage_checkpoint()
                if state['stage'] == 'river_fit':
                    fit = fit_stage(learners['river'], state['records']['river_anchors'], design, deadline=stage_deadline)
                    state['model_versions']['river'] = _export(learners['river'], root, 'river', 0, state)
                    update_clock()
                    state['boundary_deadline_active'] = None if completion_driven else state['active_seconds']+design['stages']['boundary_seconds']
                    state['stage'] = 'boundary_labels'
                    write_json(root/'generations'/'g00000-river.json', dict(collection=state['initial_collection'],
                        teacher_gate=state['teacher_gate'], fitting=fit))
                    checkpoint('INITIAL_RIVER')
                if state['stage'].startswith('boundary_'):
                    stage_deadline = math.inf if completion_driven else min(refresh_deadline, started+state['boundary_deadline_active']-previous_seconds)
                    river = state['model_versions']['river']
                    if state['stage'] == 'boundary_labels':
                        panel = [row for row in state['panels']['boundary'] if row['split'] != 'audit']
                        state['records']['boundary_anchors'] = generate_targets(pool, state, design, panel,
                            'boundary', deadline=stage_deadline, model=river, progress=checkpoint)
                        state['stage'] = 'boundary_fit'
                        stage_checkpoint()
                    if state['stage'] == 'boundary_fit':
                        state['boundary_fit'] = fit_stage(learners['turn_boundary'], state['records']['boundary_anchors'],
                            design, deadline=stage_deadline)
                        state['model_versions']['turn_boundary'] = _export(learners['turn_boundary'], root, 'turn_boundary', 0, state)
                        state['stage'] = 'boundary_reference'
                        stage_checkpoint()
                    if state['stage'] == 'boundary_reference':
                        panel = [row for row in state['panels']['boundary'] if row['split'] == 'validation'][:data['boundary_reference_validation_roots']]
                        reference = generate_targets(pool, state, design, panel, 'boundary_reference',
                            deadline=stage_deadline, model=river, progress=checkpoint)
                        state['records']['boundary_reference_validation'] = reference
                        validation = reference_metrics(learners['turn_boundary'].freeze(), reference)
                        checks = {name: model_gate(metrics, design['model_gate']) for name, metrics in validation.items()}
                        if not all(value['passed'] for value in checks.values()):
                            record_quality_check(state, design, 'independent_boundary_reference', checks)
                        state['reference_validation'] = validation
                        state['stage'] = 'boundary_decisions'
                        stage_checkpoint()
                    if state['stage'] == 'boundary_decisions':
                        decisions = generate_targets(pool, state, design, state['panels']['decision'], 'decision_reference',
                            deadline=stage_deadline, model=state['model_versions']['turn_boundary'], progress=checkpoint)
                        state['records']['decision_reference_validation'] = decisions
                        write_json(root/'generations'/'g00000-boundary.json', dict(fitting=state['boundary_fit'],
                            independent_reference=state['reference_validation'],
                            decision_reference=[row['diagnostics'] for row in decisions]))
                        state['stage'] = 'refresh'
                        checkpoint('INITIAL_BOUNDARY')
                from .search_beliefs import SearchBudgetExpired
                while continue_refresh(state, design, now=time.monotonic(), soft_deadline=soft_deadline, hard_deadline=refresh_deadline):
                    if state['stage'] == 'refresh':
                        # Transaction contains every learnable and stochastic value;
                        # a partial generation can be resumed, but never deployed.
                        transaction = dict(state=deepcopy(state), rng=capture_rng(),
                            learners={kind: learner.state_dict() for kind, learner in learners.items()})
                        state['transaction'] = transaction
                        state['generation'] += 1
                        state['refresh_summary'] = dict(generation=state['generation'],
                            frozen_collection_boundary=state['model_versions']['turn_boundary']['sha256'])
                        state['stage'] = 'refresh_collect'
                    try:
                        if state['stage'] == 'refresh_collect':
                            counts = dict(train=data['refresh_train_roots'], validation=data['refresh_validation_roots'])
                            panels, collection = collect_panel(pool, state, design, dict(river=counts, boundary=counts),
                                deadline=refresh_deadline, model=state['model_versions']['turn_boundary'], fresh=True, progress=checkpoint)
                            state['panels']['refresh'] = panels
                            state['refresh_summary']['collection'] = collection
                            state['stage'] = 'refresh_river_labels'
                            stage_checkpoint()
                        if state['stage'] == 'refresh_river_labels':
                            if design.get('quality_refinement'):
                                rivers = cached_targets(pool, state, design, state['panels']['refresh']['river'], 'river',
                                    key='latest_river', deadline=refresh_deadline, progress=checkpoint)
                                _, quality = refine_teacher_targets(pool, state, design, rivers,
                                    key='latest_river', deadline=refresh_deadline, progress=checkpoint)
                            else:
                                rivers = generate_targets(pool, state, design, state['panels']['refresh']['river'], 'river',
                                    deadline=refresh_deadline, progress=checkpoint)
                                state['records']['latest_river'] = rivers
                                quality = teacher_gate(rivers, design)
                            if not quality['passed']:
                                record_quality_check(state, design, 'refreshed_river_teacher', quality)
                            state['refresh_summary']['teacher_quality'] = quality
                            state['stage'] = 'refresh_river_fit'
                            stage_checkpoint()
                        if state['stage'] == 'refresh_river_fit':
                            state['refresh_summary']['river_fitting'] = fit_stage(learners['river'], state['records']['latest_river'],
                                design, deadline=refresh_deadline, anchors=_split(state['records']['river_anchors'], 'train'), refresh=True)
                            state['pending_river'] = _export(learners['river'], root, 'river', state['generation'], state)
                            state['stage'] = 'refresh_boundary_labels'
                            stage_checkpoint()
                        if state['stage'] == 'refresh_boundary_labels':
                            # Old boundary labels are never mixed with the refreshed
                            # river model: re-label the fixed anchor positions too.
                            panel = list(state['panels']['refresh']['boundary'])
                            panel += [row for row in state['panels']['boundary'] if row['split'] == 'train']
                            boundaries = generate_targets(pool, state, design, panel, 'boundary', deadline=refresh_deadline,
                                model=state['pending_river'], progress=checkpoint)
                            fresh_count = len(state['panels']['refresh']['boundary'])
                            state['records']['latest_boundary'] = boundaries[:fresh_count]
                            state['records']['refreshed_boundary_anchors'] = boundaries[fresh_count:]
                            state['stage'] = 'refresh_boundary_fit'
                            stage_checkpoint()
                        if state['stage'] == 'refresh_boundary_fit':
                            state['refresh_summary']['boundary_fitting'] = fit_stage(learners['turn_boundary'],
                                state['records']['latest_boundary'], design, deadline=refresh_deadline,
                                anchors=state['records']['refreshed_boundary_anchors'], refresh=True)
                            state['stage'] = 'refresh_reference'
                            stage_checkpoint()
                        if state['stage'] == 'refresh_reference':
                            panel = []
                            for row in state['records']['boundary_reference_validation']:
                                pbs, _ = load_example(row)
                                panel.append(dict(pbs=pbs, reference=row, split=row['split'],
                                    family=row['family'], root_key=row['root_key']))
                            rechecked = generate_targets(pool, state, design, panel, 'boundary_recheck',
                                deadline=refresh_deadline, model=state['pending_river'], progress=checkpoint)
                            validation = reference_metrics(learners['turn_boundary'].freeze(), rechecked)
                            checks = {name: model_gate(metrics, design['model_gate']) for name, metrics in validation.items()}
                            if not all(value['passed'] for value in checks.values()):
                                record_quality_check(state, design, 'refreshed_independent_boundary_reference', checks)
                            state['records']['latest_boundary_reference_validation'] = rechecked
                            state['refresh_summary']['independent_reference'] = validation
                            state['model_versions']['river'] = state.pop('pending_river')
                            state['model_versions']['turn_boundary'] = _export(learners['turn_boundary'], root, 'turn_boundary', state['generation'], state)
                            state['refresh_summary']['frozen_label_river'] = state['model_versions']['river']['sha256']
                            summary = state.pop('refresh_summary')
                            del state['transaction']
                            state['stage'] = 'refresh'
                            report['generations'].append(summary)
                            write_json(root/'generations'/f'g{state["generation"]:05d}.json', summary)
                            stage_checkpoint()
                    except (TimeoutError, SearchBudgetExpired):
                        if completion_driven:
                            raise
                        report['incomplete_generation'] = state['generation']
                        rollback_generation(state, learners)
                        break
                    except Exception:
                        if not completion_driven:
                            rollback_generation(state, learners)
                        raise
                if state.get('transaction'):
                    report['incomplete_generation'] = state['generation']
                    rollback_generation(state, learners)
                state['stage'] = 'final_audit'
                checkpoint('PRE_AUDIT')
            # Final audit uses a fresh pool. Timed runs reserve this work inside
            # their clock; completion-driven runs finish the entire audit.
            with OrderedWorkerPool(policy, design, workers=workers) as audit_pool:
                river_audit = value_metrics(learners['river'].freeze(), [load_example(row)
                    for row in _split(state['records']['river_anchors'], 'audit')])
                reference = generate_targets(audit_pool, state, design,
                    [row for row in state['panels']['boundary'] if row['split'] == 'audit'],
                    'boundary_reference', deadline=deadline, model=state['model_versions']['river'], progress=checkpoint)
                boundary_audit = reference_metrics(learners['turn_boundary'].freeze(), reference)
                state['final_audit'] = dict(river=river_audit, boundary=boundary_audit,
                    teacher_quality=teacher_gate(_split(state['records']['river_anchors'], 'audit'), design, enforce=False),
                    partition_integrity=partition_audit(state),
                    selection_frozen=True, audit_used_for_training=False)
                write_json(root/'final_audit.json', state['final_audit'])
                state['records']['boundary_audit'] = reference
                state['stage'] = 'training_complete'
                checkpoint('FINAL')
        else:
            write_json(root/'final_audit.json', state['final_audit'])
            report['resumed_completed_training'] = True
            checkpoint('FINAL')
        candidate = _export(learners['turn_boundary'], root, 'turn_boundary', state['generation'], state)
        write_json(root/'selected.json', dict(candidate=candidate,
            river=state['model_versions']['river'], selection='validation_only', base_policy_sha256=digest,
            quality_goals_met=not state.get('quality_warnings'),
            quality_warnings=state.get('quality_warnings', []),
            deployment_interpretation='Exploratory evaluation of the selected candidate; no full-game safety guarantee'))
        write_json(root/'resume.json', dict(latest='latest.json', self_contained=True,
            instruction='Resume the verified recovery directory with this exact source and protocol.'))
        if not skip_evaluation:
            from .belief_value_evaluate import run as evaluate
            report['evaluation'] = evaluate(policy, candidate['path'], root/'evaluation', assets=assets,
                workers=design['evaluation']['workers'], max_seconds=design['evaluation']['max_seconds'],
                smoke=smoke, seed=design['evaluation']['seed'],
                candidate_config={'turn_iterations': design['data']['turn_iterations']},
                **({'groups_per_comparison': design['evaluation']['groups_per_comparison']} if completion_driven else {}))
        evaluation = report.get('evaluation', {})
        # Completion mode stops deal collection at its cap, then finishes
        # aggregation. Reporting overhead beyond that cap is not a failed run.
        evaluation_failed = bool(evaluation.get('error')) or (
            not completion_driven and evaluation.get('within_total_budget') is False)
        report.update(status='FAILED' if evaluation_failed else 'COMPLETE', actual_active_seconds=state['active_seconds'],
            completed_generations=state['generation'], turn_targets_retained=state['turn_targets_retained'],
            quality_goals_met=not state.get('quality_warnings'),
            quality_warnings=state.get('quality_warnings', []),
            teacher_refinement=state.get('teacher_refinement_reports', {}))
        write_json(root/'report.json', report)
        return report
    except ValidationRejected as error:
        rollback_generation(state, learners)
        update_clock()
        report.update(status='VALIDATION_REJECTED', rejected_stage=error.stage,
            validation=error.evidence, candidate_deployed=False,
            actual_active_seconds=state['active_seconds'])
        checkpoint('DIAGNOSTIC')
        write_json(root/'report.json', report)
        return report
    except Exception as error:
        unfinished_fit = fitting or state['stage'] in (
            'river_fit', 'boundary_fit', 'refresh_river_fit', 'refresh_boundary_fit')
        if completion_driven and not unfinished_fit:
            try:
                checkpoint('ERROR')
                report['error_recovery'] = dict(path='latest.json', state='last_complete_batch')
            except Exception as recovery_error:
                report['error_recovery'] = dict(path='latest.json', recovery_error=str(recovery_error))
        elif completion_driven:
            report['error_recovery'] = dict(path='latest.json', state='verified_stage_before_unfinished_fit')
        report.update(status='FAILED', error_type=type(error).__name__, reason=str(error))
        write_json(root/'report.json', report)
        raise
    finally:
        if sha256_file(policy) != digest:
            raise AssertionError('Frozen source policy changed')


run = run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy')
    parser.add_argument('--output')
    parser.add_argument('--assets')
    parser.add_argument('--resume')
    parser.add_argument('--completion-driven', action='store_true')
    parser.add_argument('--refine-quality', action='store_true')
    parser.add_argument('--resume-migration', choices=[RESUME_MIGRATION, REFINEMENT_MIGRATION])
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--skip-evaluation', action='store_true')
    parser.add_argument('--verify-checkpoint')
    args = vars(parser.parse_args())
    verify = args.pop('verify_checkpoint')
    if verify:
        verify_checkpoint(verify)
    else:
        if not args['policy'] or not args['output']:
            parser.error('--policy and --output are required')
        run_experiment(**args)


if __name__ == '__main__':
    main()
