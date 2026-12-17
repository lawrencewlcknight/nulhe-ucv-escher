"""Measured native-game, concurrency, replay and checkpoint-memory gates.

Calibration data and RNGs are disposable and never enter experimental replay.
Production probes use the full model/replay shape and all production workers;
smoke is explicitly a smaller plumbing check and cannot certify VM headroom.
"""
from __future__ import annotations

import os
import math
from pathlib import Path
import threading
import time

import numpy as np

from .belief_value_training import OrderedWorkerPool, task_seed, capture_rng
from .train import source_fingerprint, write_json


class ResourceProbe:
    def __init__(self):
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.started = time.monotonic()
        self.current_phase = 'resident_learners'
        self.phases = {}
        self.peak_rss = self.peak_host = 0
        self.available = True
        self.errors = []

    def sample(self):
        import psutil
        try:
            process = psutil.Process()
            parent_rss = process.memory_info().rss
            children = [child for child in process.children(recursive=True) if child.is_running()]
            child_rss = sum(child.memory_info().rss for child in children)
            memory = psutil.virtual_memory()
            tree_rss, host = parent_rss+child_rss, memory.total-memory.available
            elapsed = time.monotonic()-self.started
            with self.lock:
                self.peak_rss = max(self.peak_rss, tree_rss)
                self.peak_host = max(self.peak_host, host)
                phase = self.phases.setdefault(self.current_phase, dict(samples=0,
                    first_sample_seconds=elapsed, last_sample_seconds=elapsed,
                    peak_process_tree_rss_bytes=0, peak_parent_rss_bytes=0,
                    peak_children_rss_bytes=0, peak_host_unavailable_bytes=0,
                    maximum_child_processes=0))
                phase['samples'] += 1
                phase['last_sample_seconds'] = elapsed
                for name, value in (('process_tree_rss_bytes', tree_rss),
                        ('parent_rss_bytes', parent_rss), ('children_rss_bytes', child_rss),
                        ('host_unavailable_bytes', host)):
                    phase['peak_'+name] = max(phase['peak_'+name], value)
                phase['maximum_child_processes'] = max(phase['maximum_child_processes'], len(children))
        except (psutil.NoSuchProcess, ProcessLookupError):
            pass
        except (psutil.AccessDenied, PermissionError) as error:
            self.available = False
            message = str(error)
            if message not in self.errors and len(self.errors) < 8:
                self.errors.append(message)

    def phase(self, name):
        """Mark a synchronous workload boundary, sampling both sides."""
        self.sample()
        with self.lock:
            self.current_phase = str(name)
        self.sample()

    def __enter__(self):
        def run():
            while not self.stop.wait(.1):
                self.sample()
        self.sample()
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.sample()
        self.stop.set()
        self.thread.join(timeout=1)

    def report(self):
        return dict(peak_process_tree_rss_bytes=self.peak_rss,
            peak_host_unavailable_bytes=self.peak_host, monitoring_available=self.available,
            errors=list(self.errors), phases={name: dict(row) for name, row in self.phases.items()},
            note='Summed process RSS conservatively double-counts shared pages; phase peaks are measured, not additive')


def fixtures():
    """Full native betting trees, all board-compatible private hands."""
    from .belief_value_core import pbs_from_public
    river = pbs_from_public(dict(board=[0, 5, 10, 15, 20], actions=[[1, 1], [1, 1], [1, 1], []]))
    boundary = pbs_from_public(dict(board=[0, 5, 10, 15], actions=[[1, 1], [1, 1], [1, 1]]))
    turn = pbs_from_public(dict(board=[0, 5, 10, 15], actions=[[1, 1], [1, 1], []]))
    return river, boundary, turn


def _probe_worker(task):
    """Warm per-worker caches, exact teachers, boundary inference and turn solve."""
    from .belief_value_training import _WORKER, _frozen_model
    from .belief_value_core import river_teacher, boundary_target, solve_turn
    from .belief_value_policy import BeliefValueSearchPolicy, BeliefValueSearchConfig
    from .search_game import SearchGame
    import psutil
    deadline = task['expires_at']
    if task.get('barrier'):
        barrier = Path(task['barrier'])
        (barrier/str(os.getpid())).touch()
        while len(list(barrier.iterdir())) < task['workers']:
            if time.monotonic() >= deadline:
                raise TimeoutError('Production workers could not rendezvous before preflight deadline')
            time.sleep(.02)
    river, boundary, turn = fixtures()
    vr = _frozen_model(**task['river_model'])
    bt = _frozen_model(**task['boundary_model'])
    start, cpu_start = time.monotonic(), time.process_time()
    teacher = river_teacher(river, iterations=task['teacher_iterations'],
        audit_iterations=task['reference_iterations'], seed=task['seed'], deadline=deadline)
    boundary_target(boundary, vr, deadline=deadline)
    solve_turn(turn, bt, iterations=task['turn_iterations'], seed=task['seed'], deadline=deadline)
    # Exercise the same batched P320 feature and bounded strategy caches used
    # by collection; early streets fill thousands of hypothetical-hand rows.
    config = BeliefValueSearchConfig(**_WORKER['design']['search'])
    policy = BeliefValueSearchPolicy(SearchGame(), _WORKER['policy'], bt, config)
    from .belief_value_core import pbs_from_public
    early = pbs_from_public(dict(board=[], actions=[[]]))
    policy.public_strategy(early, deadline=deadline)
    return dict(pid=os.getpid(), seconds=time.monotonic()-start,
        cpu_seconds=time.process_time()-cpu_start,
        rss_bytes=psutil.Process().memory_info().rss,
        teacher_nash_conv_bb=teacher.diagnostics['teacher']['nash_conv_bb'],
        complete=True, full_hand_rows=1326)


def run(policy, output, *, design, deadline):
    import torch
    from .belief_value_experiment import new_learner, save_checkpoint
    from .public_supervision_preflight import native_oracle
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    completion_driven = bool(design.get('completion_driven'))
    allowance = design['preflight']['max_seconds']
    stop = (math.inf if completion_driven else min(
        math.inf if deadline is None else deadline,
        math.inf if allowance is None else started+allowance))
    torch.set_num_threads(1)
    oracle = native_oracle()
    write_json(output/'native_oracle.json', oracle)
    river, boundary, _ = fixtures()
    learners = {kind: new_learner(design, kind) for kind in ('river', 'turn_boundary')}
    zeros = np.zeros((2, 1326), dtype=np.float32)
    # Full FIFO allocation is real, rather than multiplying one sample's RSS
    # by a nominal capacity. Each stored row owns independent feature arrays.
    capacity = design['network']['capacity']
    for kind, pbs in (('river', river), ('turn_boundary', boundary)):
        learner = learners[kind]
        learner.add(pbs, zeros)
        template = learner.replay.records[0]
        for _ in range(capacity-1):
            if time.monotonic() >= stop:
                raise TimeoutError('Full replay allocation exceeded preflight deadline')
            learner.replay.append(template)
        # Adam's two moment tensors, optimizer counters, gradients and real
        # update allocations must exist in the measured checkpoint workload.
        learner.fit(batch_size=design['training']['batch_size'], steps=1, deadline=stop)
    models = {}
    for kind, learner in learners.items():
        path = output/f'{kind}.pt'
        from .checkpointing import sha256_file
        from .belief_value_experiment import state_digest
        record = learner.save(path, dict(preflight=True, source_sha256=sha256_file(policy),
            dataset_sha256=state_digest(dict(river=river, boundary=boundary, target=zeros))))
        models[kind] = dict(path=str(path), sha256=record['sha256'])
    concurrency = design['workers'] if design['smoke'] else design['preflight']['production_concurrency']
    barrier = output/'rendezvous'
    barrier.mkdir()
    thread_measurements = []
    worker_measurements = []
    with ResourceProbe() as resources:
        # Exercise the actual worst-case writer: live learners, rollback
        # learner snapshots, writer copies and a fresh verifier all coexist
        # with the resident worker pool. No extrapolated bytes-per-row gate.
        resources.phase('rollback_snapshot')
        checkpoint_state = dict(output=str(output), source_fingerprint=source_fingerprint(),
            policy_sha256=sha256_file(policy), active_seconds=time.monotonic()-started,
            stage='preflight', generation=0, records={}, model_versions=models,
            transaction=dict(state={}, rng=capture_rng(),
                learners={kind: learner.state_dict() for kind, learner in learners.items()}))
        tasks = [dict(seed=task_seed(design['seed']+991, 0, index, 'memory'),
            expires_at=stop, barrier=str(barrier), workers=concurrency,
            river_model=models['river'], boundary_model=models['turn_boundary'],
            teacher_iterations=design['data']['teacher_iterations'],
            reference_iterations=design['data']['reference_iterations'],
            turn_iterations=design['data']['turn_iterations']) for index in range(concurrency)]
        resources.phase('production_workers')
        with OrderedWorkerPool(policy, design, workers=concurrency) as pool:
            full = list(pool.map(tasks, _probe_worker, deadline=stop))
            remaining = stop-time.monotonic()
            if remaining <= 0:
                raise TimeoutError('No time remains for full recovery verification')
            checkpoint = save_checkpoint(output, 'PREFLIGHT', checkpoint_state, learners, design,
                verification_seconds=None if completion_driven or remaining == math.inf else min(600., remaining),
                phase_callback=resources.phase)
            if time.monotonic() >= stop:
                raise TimeoutError('Actual recovery verification exceeded preflight allowance')
            resources.phase('workers_shutdown')
        distinct_workers = len({row['pid'] for row in full})
        if distinct_workers != concurrency:
            raise RuntimeError('Memory preflight did not exercise every production worker concurrently')
        del checkpoint_state
        resources.phase('fit_calibration')
        for threads in design['preflight']['thread_candidates']:
            if time.monotonic() >= stop:
                raise TimeoutError('Fixed-work thread calibration exceeded preflight allowance')
            torch.set_num_threads(threads)
            trial = new_learner(design, 'river')
            for _ in range(max(design['training']['batch_size'], 2)):
                trial.add(river, zeros)
            steps = 2 if design['smoke'] else 16
            begin, cpu_begin = time.monotonic(), time.process_time()
            trial.fit(design['training']['batch_size'], steps, deadline=stop)
            elapsed, cpu_elapsed = time.monotonic()-begin, time.process_time()-cpu_begin
            thread_measurements.append(dict(threads=threads, steps=steps,
                seconds=elapsed, cpu_seconds=cpu_elapsed, steps_per_second=steps/elapsed,
                average_cpu_cores=cpu_elapsed/elapsed,
                work='identical initialization, targets and optimizer steps'))
            del trial
        torch.set_num_threads(1)
        fixed_tasks = max(design['preflight']['worker_candidates'])
        for workers in design['preflight']['worker_candidates']:
            resources.phase(f'worker_calibration_{workers}')
            if time.monotonic() >= stop:
                raise TimeoutError('Fixed-work worker calibration exceeded preflight allowance')
            tasks = [dict(seed=task_seed(design['seed']+992, 0, index, 'calibration'),
                expires_at=stop, river_model=models['river'], boundary_model=models['turn_boundary'],
                teacher_iterations=4 if design['smoke'] else 128,
                reference_iterations=0, turn_iterations=4 if design['smoke'] else 128)
                for index in range(fixed_tasks)]
            startup = time.monotonic()
            warm_barrier = output/f'calibration-rendezvous-{workers}'
            warm_barrier.mkdir()
            warm_tasks = [dict(seed=task_seed(design['seed']+993, 0, index, 'warmup'),
                expires_at=stop, barrier=str(warm_barrier), workers=workers,
                river_model=models['river'], boundary_model=models['turn_boundary'],
                teacher_iterations=4, reference_iterations=0, turn_iterations=4)
                for index in range(workers)]
            with OrderedWorkerPool(policy, design, workers=workers) as pool:
                warmed = list(pool.map(warm_tasks, _probe_worker, deadline=stop))
                if len({row['pid'] for row in warmed}) != workers:
                    raise RuntimeError('Throughput calibration did not warm every worker')
                startup_seconds = time.monotonic()-startup
                begin = time.monotonic()
                completed = list(pool.map(tasks, _probe_worker, deadline=stop))
                elapsed = time.monotonic()-begin
            cpu_seconds = sum(row['cpu_seconds'] for row in completed)
            worker_measurements.append(dict(workers=workers, tasks=len(completed),
                seconds=elapsed, startup_and_warmup_seconds=startup_seconds,
                tasks_per_second=len(completed)/elapsed, cpu_seconds=cpu_seconds,
                average_cpu_cores=cpu_seconds/elapsed,
                allocated_cpu_fraction=cpu_seconds/(elapsed*workers),
                reduced_search_updates=4 if design['smoke'] else 128,
                timing_includes_spawn=False))
    resource = resources.report()
    limit = design['preflight']['memory_limit_gib']*1024**3
    passed = (oracle['passed'] and resource['monitoring_available'] and
              max(resource['peak_process_tree_rss_bytes'], resource['peak_host_unavailable_bytes']) <= limit)
    selected_workers = min(worker_measurements, key=lambda row: row['seconds'])['workers']
    selected_threads = min(thread_measurements, key=lambda row: row['seconds'])['threads']
    report = dict(passed=bool(passed), smoke=design['smoke'], completion_driven=completion_driven,
        native_oracle=oracle,
        memory=resource, memory_limit_bytes=limit, full_concurrency=concurrency,
        distinct_workers=distinct_workers, full_replay_capacity_per_learner=capacity,
        checkpoint_copy_and_serialization_exercised=True,
        checkpoint_serialization_workers_resident=True,
        checkpoint_actual_writer_and_fresh_verifier=True,
        checkpoint_rollback_learner_states=True, optimizer_states_initialized=True,
        checkpoint_verification=checkpoint['verification'],
        selected_workers=selected_workers, selected_threads=selected_threads,
        thread_calibration=thread_measurements, worker_calibration=worker_measurements,
        calibration_separate_from_training=True, seconds=time.monotonic()-started,
        production_memory_certified=bool(passed and not design['smoke']))
    write_json(output/'report.json', report)
    return report
