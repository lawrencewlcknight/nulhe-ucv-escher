"""Deterministic public-root work, bounded workers and value-only fitting.

The pool owns no training RNG: every task has a stable index and seed. Results
are consumed in submission order and only completed batches enter a checkpoint.
All target files contain public beliefs, never the private pair sampled to move
a trajectory. Held-out flop families cannot enter either value replay.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, wait
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import random
import time

import numpy as np

from .checkpointing import sha256_file
from .strategic_audit.library import canonical_board, digest


SCHEMA = 'hulhe_belief_value_training_v1'
_WORKER = {}


def atomic_pickle(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.partial')
    with temporary.open('wb') as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return dict(path=str(path), sha256=sha256_file(path), bytes=path.stat().st_size)


def task_seed(seed, generation, index, kind):
    """Stable across worker counts, process restarts and completion order."""
    encoded = json.dumps([int(seed), int(generation), int(index), str(kind)],
                         separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], 'big')


def _initialize_worker(policy_path, design):
    # Spawned workers import torch only after these resource limits are set.
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    import torch
    from .checkpointing import LoadedHULHEPolicy
    from .game import load_hulhe_game
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _WORKER.clear()
    _WORKER.update(policy=LoadedHULHEPolicy(load_hulhe_game(), policy_path),
                   design=deepcopy(design), models=OrderedDict())


class OrderedWorkerPool:
    """Persistent single-thread workers; at most 2×workers tasks in flight."""
    def __init__(self, policy_path, design, workers=None, *, executor=None):
        self.workers = int(workers or design['workers'])
        if self.workers < 1:
            raise ValueError('At least one worker required')
        for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            os.environ[variable] = '1'
        self.executor = executor or ProcessPoolExecutor(max_workers=self.workers,
            mp_context=mp.get_context('spawn'), initializer=_initialize_worker,
            initargs=(str(policy_path), design))
        self.closed = False

    def map(self, tasks, function=None, *, deadline=None):
        if self.closed:
            raise RuntimeError('Worker pool is closed')
        function = execute_task if function is None else function
        iterator = iter(tasks)
        queue = []
        exhausted = False
        try:
            while queue or not exhausted:
                while not exhausted and len(queue) < 2*self.workers:
                    try:
                        task = next(iterator)
                    except StopIteration:
                        exhausted = True
                    else:
                        queue.append(self.executor.submit(function, task))
                if queue:
                    # Waiting for the first task rather than the first finished
                    # future makes replay ordering independent of scheduling.
                    remaining = (None if deadline is None or deadline == math.inf
                                 else deadline-time.monotonic())
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError('Public worker stage deadline exceeded')
                    future = queue.pop(0)
                    # concurrent.futures.TimeoutError aliases the worker's
                    # built-in TimeoutError. Wait separately so an actual
                    # worker failure retains its identity and original cause.
                    completed, _ = wait((future,), timeout=remaining)
                    if not completed:
                        raise TimeoutError('Public worker task exceeded stage deadline')
                    yield future.result()
        except BaseException:
            for future in queue:
                future.cancel()
            self.close(force=True)
            raise

    def close(self, force=False):
        if not self.closed:
            processes = list((getattr(self.executor, '_processes', None) or {}).values())
            self.executor.shutdown(wait=False, cancel_futures=True)
            limit = time.monotonic()+5.
            if force:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
            for process in processes:
                process.join(max(0., limit-time.monotonic()))
            for process in processes:
                if process.is_alive():
                    process.kill()
            for process in processes:
                process.join(.1)
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _frozen_model(path, sha256):
    from .belief_value_core import load_value_model
    key = (str(path), str(sha256))
    cache = _WORKER['models']
    if key not in cache:
        cache[key] = load_value_model(path, expected_sha256=sha256)
    cache.move_to_end(key)
    while len(cache) > 2:
        cache.popitem(last=False)
    return cache[key]


@dataclass
class FamilyPartition:
    """One permanent partition for every suit-canonical flop and full board."""
    seed: int
    counts: tuple = (2048, 256, 256)
    families: dict = field(default_factory=dict)
    boards: dict = field(default_factory=dict)
    seen: set = field(default_factory=set)

    def split(self, board):
        if len(board) < 3:
            raise ValueError('A flop family needs at least three public cards')
        family = tuple(canonical_board(board[:3]))
        if family not in self.families:
            number = int(digest([self.seed, 'flop-family-split', family])[:16], 16)/2**64
            cuts = np.cumsum(self.counts)/sum(self.counts)
            self.families[family] = ('train', 'validation', 'audit')[min(
                int(np.searchsorted(cuts, number, side='right')), 2)]
        return family, self.families[family]

    def accept(self, pbs, *, generation, fresh_family=False, allowed=None):
        family, split = self.split(pbs.board)
        if allowed is not None and split not in allowed:
            return None
        board_key = tuple(canonical_board(pbs.board))
        if board_key in self.boards and self.boards[board_key] != family:
            return None  # Full-board transpositions must not bridge splits.
        identity = digest([pbs.public_history, pbs.board, np.asarray(pbs.reach).tolist()])
        if identity in self.seen:
            return None
        # Refreshes require new root identities, not unused flop orbits: only
        # 1,755 suit-canonical flops exist. Their split remains fixed forever.
        self.boards[board_key] = family
        self.seen.add(identity)
        self.seen.add((family, int(generation)))
        return dict(family=list(family), split=split, root_key=identity,
                    generation=int(generation))

    def state_dict(self):
        return deepcopy(asdict(self))

    @classmethod
    def from_state_dict(cls, state):
        return cls(**deepcopy(state))


def check_target(pbs, target):
    target = np.asarray(target, dtype=np.float64)
    if target.shape != (2, 1326) or not np.isfinite(target).all():
        raise ValueError('Expected a finite two-player complete-hand value vector')
    if np.any(target[:, ~pbs.valid_hands] != 0):
        raise ValueError('Public-board-colliding hands must have zero value targets')
    return target


def value_metrics(model, examples):
    """Root-balanced error; weights depend on opponent mass, never own reach."""
    errors, absolute, normalized, zero, maximum = [], [], [], [], 0.
    for pbs, target in examples:
        target = check_target(pbs, target)
        predicted = np.asarray(model.values(pbs), dtype=np.float64)
        if predicted.shape != target.shape or not np.isfinite(predicted).all():
            raise ValueError('Nonfinite or incomplete value prediction')
        weights = np.stack([pbs.compatible_mass(player) for player in (0, 1)])
        weights[:, ~pbs.valid_hands] = 0
        denominator = weights.sum()
        if denominator <= 0:
            raise ValueError('No compatible value supervision')
        difference = predicted-target
        error = float(np.sum(weights*difference**2)/denominator)
        errors.append(error)
        pot = max(1., sum(pbs.contributions)/100.)
        normalized.append(error/pot**2)
        zero.append(float(np.sum(weights*target**2)/denominator))
        absolute.append(float(np.sum(weights*np.abs(difference))/denominator))
        maximum = max(maximum, float(np.max(np.abs(difference[weights > 0]))))
    if not errors:
        raise ValueError('Validation requires held-out public roots')
    report = dict(roots=len(errors), value_mse_bb2=float(np.mean(errors)),
                value_rmse_bb=float(np.sqrt(np.mean(errors))),
                value_mae_bb=float(np.mean(absolute)), maximum_absolute_error_bb=maximum,
                normalized_rmse=float(np.sqrt(np.mean(normalized))),
                root_normalized_rmse_p95=float(np.quantile(np.sqrt(normalized), .95)),
                zero_value_mse_bb2=float(np.mean(zero)))
    _validate_value_metrics(report)
    return report


def _validate_value_metrics(metrics):
    if any(not np.isfinite(value) or value < 0 for value in metrics.values()):
        raise FloatingPointError('Nonfinite or negative value-fit validation metrics')


def model_gate(metrics, settings):
    _validate_value_metrics(metrics)
    checks = dict(normalized_rmse=metrics['normalized_rmse'] <= settings['max_normalized_rmse'],
        root_p95=metrics['root_normalized_rmse_p95'] <= settings['max_root_normalized_rmse_p95'],
        better_than_zero=(not settings['require_better_than_zero'] or
                         metrics['value_mse_bb2'] < metrics['zero_value_mse_bb2']))
    return dict(passed=all(checks.values()), checks=checks, metrics=metrics,
        interpretation='Engineering value accuracy gate; no playing-strength guarantee')


def load_example(record):
    path = Path(record['path'])
    if sha256_file(path) != record['sha256']:
        raise ValueError('Target artifact checksum mismatch: '+str(path))
    with path.open('rb') as handle:
        row = pickle.load(handle)
    return row['pbs'], check_target(row['pbs'], row['target'])


def add_training_examples(learner, records):
    for record in records:
        if record['split'] != 'train':
            raise ValueError('Held-out public roots cannot enter value replay')
        learner.add(*load_example(record))


def fit_value(learner, training_records, validation_records, settings, *, deadline,
              anchors=(), refresh=False, anchor_fraction=.25, quality_gate=None,
              fallback_steps=()):
    """Select completed optimizer budget by validation, keeping audit sealed."""
    if any(row['split'] != 'validation' for row in validation_records):
        raise ValueError('Model selection requires validation-only records')
    add_training_examples(learner, training_records)
    original_replay = learner.replay
    if anchors:
        learner.replay = _AnchoredReplay(original_replay, training_records, anchors, anchor_fraction)
    validation = [load_example(row) for row in validation_records]
    budgets = [int(settings['refresh_steps'])] if refresh else list(settings['fit_steps'])
    if not budgets or any(type(value) is not int or value < 1 for value in budgets):
        raise ValueError('Fit budgets must be positive integers')
    fallbacks = list(fallback_steps)
    if (any(type(value) is not int or value < 1 for value in fallbacks)
            or any(a >= b for a, b in zip(budgets + fallbacks, (budgets + fallbacks)[1:]))):
        raise ValueError('Fit and fallback budgets must increase')
    if fallbacks and quality_gate is None:
        raise ValueError('Additional fit budgets require a validation quality goal')
    base_budget = budgets[-1]
    history, selected, selected_error, finished = [], None, float('inf'), 0
    selected_metrics = None
    try:
        for budget in budgets + fallbacks:
            if budget > base_budget and model_gate(selected_metrics, quality_gate)['passed']:
                break
            if budget <= finished:
                raise ValueError('Fit budgets must increase')
            while finished < budget:
                if time.monotonic() >= deadline:
                    if selected is None:
                        raise TimeoutError('No complete validation budget before stage deadline')
                    learner.load_state_dict(selected)
                    return dict(status='TIME_LIMIT', history=history, selected_steps=history[-1]['selected_steps'],
                                total_updates=finished, extra_budget_used=finished > base_budget,
                                extra_updates=max(0, finished-base_budget))
                learner.fit(batch_size=int(settings['batch_size']), steps=1)
                finished += 1
            metrics = value_metrics(learner.freeze(), validation)
            _validate_value_metrics(metrics)
            if metrics['value_mse_bb2'] < selected_error:
                selected, selected_error = learner.state_dict(), metrics['value_mse_bb2']
                selected_steps = finished
                selected_metrics = metrics
            history.append(dict(steps=finished, selected_steps=selected_steps, **metrics))
        learner.load_state_dict(selected)
        return dict(status='COMPLETE', history=history, selected_steps=selected_steps,
                    selection='validation_value_mse_only', audit_opened=False,
                    total_updates=finished, extra_budget_used=finished > base_budget,
                    extra_updates=max(0, finished-base_budget),
                    anchor_sampling_fraction=anchor_fraction if anchors else 0.)
    finally:
        learner.replay = original_replay


class _AnchoredReplay:
    """Exact minibatch mixture while retaining the complete ordinary FIFO state."""
    def __init__(self, retained, fresh, anchors, fraction):
        from .belief_value_core import value_weights
        from .rebel_public import encode_public
        from .rebel_networks import PublicRootReplay
        if not 0 < fraction < 1:
            raise ValueError('Anchor fraction must lie strictly between zero and one')
        self.retained, self.fraction = retained, float(fraction)
        self.fresh, self.anchors = PublicRootReplay(len(fresh)), PublicRootReplay(len(anchors))
        for destination, rows in ((self.fresh, fresh), (self.anchors, anchors)):
            for row in rows:
                if row['split'] != 'train':
                    raise ValueError('Held-out anchors cannot enter training')
                pbs, target = load_example(row)
                destination.append(dict(features=encode_public(pbs, canonicalize=False).features,
                                        target=target, weights=value_weights(pbs)))

    def __len__(self):
        return len(self.retained)

    def sample(self, batch_size, rng):
        import torch
        count = int(batch_size)
        anchor_count = int(np.floor(count*self.fraction))
        anchor_count += int(rng.random() < count*self.fraction-anchor_count)
        rows = []
        for replay, number in ((self.anchors, anchor_count), (self.fresh, count-anchor_count)):
            # Sampling with replacement keeps the declared mixture even for a
            # tiny smoke panel or a requested batch larger than the panel.
            indices = rng.integers(len(replay.records), size=number)
            rows.extend(replay.records[int(index)] for index in indices)
        rng.shuffle(rows)
        return {key: torch.from_numpy(np.stack([row[key] for row in rows])) for key in rows[0]}

    def state_dict(self):
        return self.retained.state_dict()

    def readonly_state_dict(self):
        return self.retained.readonly_state_dict()

    def load_state_dict(self, state):
        self.retained.load_state_dict(state)


def _deadline(task):
    design = _WORKER['design']
    if design.get('completion_driven'):
        # Pending tasks recovered from the former time-limited run may still
        # carry its absolute deadline or per-root allowance. Neither applies
        # to a completion-driven continuation.
        return math.inf
    allowance = task.get('max_seconds', design['data']['max_root_seconds'])
    remaining = math.inf if allowance is None else float(allowance)
    expires = task.get('expires_at')
    expires = math.inf if expires is None else float(expires)
    if math.isnan(remaining) or math.isnan(expires):
        raise ValueError('Task time bounds cannot be NaN')
    if remaining <= 0:
        raise TimeoutError('No task time remains')
    return min(time.monotonic()+remaining, expires)


def execute_task(task):
    """Worker entry point; public inputs and immutable frozen-model versions."""
    from .belief_value_core import river_teacher, boundary_target
    started = time.monotonic()
    deadline = _deadline(task)
    kind = task['kind']
    settings = _WORKER['design']['data']
    if kind == 'collect':
        model = None if not task.get('model') else _frozen_model(**task['model'])
        result = collect_episode(_WORKER['policy'], model, _WORKER['design'],
                                 seed=task['seed'], deadline=deadline)
    elif kind == 'river':
        teacher_iterations = task.get('teacher_iterations', settings['teacher_iterations'])
        reference_iterations = task.get('reference_iterations', settings['reference_iterations'])
        reference_audit = None
        refinement = task.get('refinement_source')
        previous = None
        if refinement is not None:
            if sha256_file(refinement['path']) != refinement['sha256']:
                raise ValueError('Immutable river refinement source changed')
            if task.get('output') and Path(task['output']).resolve() == Path(refinement['path']).resolve():
                raise ValueError('River refinement must not overwrite its immutable source')
            with Path(refinement['path']).open('rb') as handle:
                previous = pickle.load(handle)
            if (previous.get('kind') != 'river' or previous.get('seed') != task['seed']
                    or previous['pbs'].public_key != task['pbs'].public_key
                    or not np.array_equal(previous['pbs'].reach, task['pbs'].reach)):
                raise ValueError('River refinement must preserve its public belief and original seed')
            if teacher_iterations <= previous['diagnostics']['iterations']:
                raise ValueError('River refinement must increase the teaching budget')
            if task.get('reuse_reference', True) and previous['diagnostics'].get('reference') is not None:
                reference_audit = dict(diagnostics=previous['diagnostics']['reference'],
                    values=previous.get('reference_values'), source_sha256=refinement['sha256'])
        solved = river_teacher(task['pbs'], iterations=teacher_iterations,
            audit_iterations=reference_iterations, seed=task['seed'], deadline=deadline,
            reference_audit=reference_audit)
        target = check_target(task['pbs'], solved.target)
        result = dict(pbs=task['pbs'], target=target, diagnostics=solved.diagnostics,
                      reference_values=solved.reference_values)
        if previous is not None:
            result['diagnostics']['refinement'] = dict(source_sha256=refinement['sha256'],
                source_task_id=previous['task_id'], previous_iterations=previous['diagnostics']['iterations'],
                previous_nash_conv_bb=previous['diagnostics']['teacher']['nash_conv_bb'],
                same_public_belief=True, same_seed=True)
    elif kind == 'decision_reference':
        result = decision_reference(task['pbs'], _frozen_model(**task['model']),
                                    _WORKER['policy'], _WORKER['design'], deadline=deadline)
    elif kind in ('boundary', 'boundary_reference', 'boundary_recheck'):
        model = _frozen_model(**task['model'])
        if kind == 'boundary':
            target = boundary_target(task['pbs'], model, deadline=deadline)
            result = dict(pbs=task['pbs'], target=check_target(task['pbs'], target),
                diagnostics=dict(chance_cards=48, frozen_model_sha256=task['model']['sha256']))
        elif kind == 'boundary_reference':
            result = boundary_reference(task['pbs'], model, settings,
                                        seed=task['seed'], deadline=deadline)
        else:
            reference = task['reference']
            if sha256_file(reference['path']) != reference['sha256']:
                raise ValueError('Immutable boundary validation reference changed')
            with Path(reference['path']).open('rb') as handle:
                saved = pickle.load(handle)
            result = dict(pbs=task['pbs'], target=check_target(task['pbs'], saved['target']),
                predicted=boundary_target(task['pbs'], model, deadline=deadline),
                diagnostics=dict(reused_independent_reference_sha256=reference['sha256'],
                    chance_cards=48, frozen_model_sha256=task['model']['sha256']))
    else:
        raise ValueError('Unknown public target task: '+kind)
    result.update(task_id=task['id'], seed=task['seed'], kind=kind,
                  seconds=time.monotonic()-started)
    if task.get('output'):
        artifact = atomic_pickle(task['output'], result)
        return dict(**artifact, task_id=task['id'], kind=kind,
                    seconds=result['seconds'], diagnostics=result.get('diagnostics', {}))
    return result


def collect_episode(blueprint, boundary_model, design, *, seed, deadline):
    """Collect off-policy positions under explicitly recorded committed beliefs.

    Exploration changes visitation only. A zero-support exploratory branch is
    rejected before panel admission and reported, rather than assigned invented
    belief mass. A turn-refresh trajectory follows one sampled complete CFR-D
    iteration throughout that street; its root target is retained for future
    flop work. No flop search or policy training is performed.
    """
    from .belief_value_core import solve_turn
    from .belief_value_policy import BeliefValueSearchPolicy, BeliefValueSearchConfig
    from .rebel_public import PublicBeliefState
    from .rebel_search import context
    from .rebel_selfplay import sample_private_pair, sample_board, advance_board
    from .search_game import SearchGame
    from .advanced_search import AdvancedSearchConfig
    rng = np.random.default_rng(seed)
    game = SearchGame()
    state = game.new_initial_state()
    for card in range(4):
        state.apply_action(card)
    current = PublicBeliefState.from_state(state)
    config_values = dict(design['search'])
    config_values['policy_cache_size'] = min(config_values['policy_cache_size'], 8192)
    if design['smoke']:
        config_values.update(late_iterations=4, late_min_iterations=2,
            turn_min_iterations=2, late_average_delay=0, late_prior_iterations=2,
            late_min_board_samples=1, turn_min_updates_per_board=1,
            river_certificate_tolerance_bb=1e6)
    wrapper = BeliefValueSearchPolicy(game, blueprint, boundary_model=boundary_model,
        config=BeliefValueSearchConfig(**config_values, turn_iterations=design['data']['turn_iterations']))
    exploration_player = int(rng.integers(2))
    exploratory = bool(rng.random() < design['data']['exploration_probability'])
    epsilon = design['data']['exploration_epsilon'] if exploratory else 0.
    stats = dict(exploration_player=exploration_player, exploratory=exploratory,
        likelihood_uses_exploration=False, exploration_changes_visitation_only=True,
        sampled_private_cards_in_search=False, zero_support_discards=0,
        actions=0, turn_searches=0, sampled_iterations=[])
    boundaries, river_roots, turn_targets, turn_roots = [], [], [], []
    while current.phase != 'terminal':
        if time.monotonic() >= deadline:
            raise TimeoutError('Public collection exceeded its complete-episode budget')
        if current.phase == 'chance':
            if len(current.board) == 4:
                boundaries.append(current)
            current = advance_board(current, sample_board(current, rng, posterior=True), game)
            continue
        if len(current.board) == 5:
            river_roots.append(current)
            break
        if len(current.board) == 4:
            turn_roots.append(current)
        solved = None
        if len(current.board) == 4 and boundary_model is not None:
            solved = solve_turn(current, boundary_model,
                iterations=design['data']['turn_iterations'],
                seed=int(rng.integers(2**63)), deadline=deadline)
            turn_targets.append((current, check_target(current, solved.value_target)))
            stats['turn_searches'] += 1
            stats['sampled_iterations'].append(solved.sampled_iteration)
        # A compatible private pair selects actions only after the complete
        # public strategy exists. It is discarded on the next public street.
        private_pair = sample_private_pair(current, rng)
        while current.phase == 'decision':
            if time.monotonic() >= deadline:
                raise TimeoutError('Public collection exceeded its complete-episode budget')
            if solved is None:
                belief = sampling = wrapper.public_strategy(current, deadline=deadline)
            else:
                sampling = solved.sampled_profile[context(current)]
                belief = solved.sampled_belief_profile[context(current)]
            probabilities = np.asarray(sampling[private_pair[current.actor], list(current.legal)], float)
            probabilities /= probabilities.sum()
            explore = current.actor == exploration_player and rng.random() < epsilon
            action = int(rng.choice(current.legal) if explore else rng.choice(current.legal, p=probabilities))
            stats['actions'] += 1
            try:
                current = current.after_action(action, belief, game)
            except ValueError as error:
                if 'reach' not in str(error).lower() and 'compatible' not in str(error).lower():
                    raise
                stats['zero_support_discards'] += 1
                return dict(river_roots=[], boundaries=[], turn_targets=[], turn_roots=[], stats=stats,
                    status='UNSUPPORTED_EXPLORATION' if explore else 'UNSUPPORTED_BRANCH',
                    discard_reason=str(error))
        del private_pair
    return dict(river_roots=river_roots, boundaries=boundaries, turn_roots=turn_roots,
                turn_targets=turn_targets, stats=stats, status='COMPLETE')


def boundary_reference(pbs, model, settings, *, seed, deadline):
    """Independent stronger river solves on every possible public river card."""
    from .belief_value_core import boundary_target, river_teacher
    counter = 0
    def exact(child):
        nonlocal counter
        result = river_teacher(child, iterations=int(settings['teacher_iterations']),
            audit_iterations=int(settings['reference_iterations']),
            seed=task_seed(seed, 0, counter, 'reference'), deadline=deadline)
        counter += 1
        return result.reference_values
    reference = boundary_target(pbs, exact, deadline=deadline)
    predicted = boundary_target(pbs, model, deadline=deadline)
    check_target(pbs, reference)
    return dict(pbs=pbs, target=reference, predicted=predicted,
                diagnostics=dict(independent_river_solves=counter,
                    reference_iterations=int(settings['reference_iterations']),
                    reference='independent_stronger_river_solves_all_48_public_cards'))


def decision_reference(pbs, boundary_model, blueprint, design, *, deadline):
    from .belief_value_policy import BeliefValueSearchPolicy, BeliefValueSearchConfig
    from .search_game import SearchGame
    base = dict(design['search'])
    if design['smoke']:
        base.update(late_iterations=4, late_min_iterations=2, turn_min_iterations=2,
            late_average_delay=0, late_prior_iterations=2, late_min_board_samples=1,
            turn_min_updates_per_board=1)
    candidate = BeliefValueSearchPolicy(SearchGame(), blueprint, boundary_model,
        BeliefValueSearchConfig(**base, turn_iterations=design['data']['turn_iterations']))
    control = BeliefValueSearchPolicy(SearchGame(), blueprint, config=BeliefValueSearchConfig(**base))
    reference_settings = dict(base, max_decision_seconds=design['model_gate']['decision_reference_seconds'],
                              late_iterations=base['late_iterations']*3)
    reference = BeliefValueSearchPolicy(SearchGame(), blueprint,
        config=BeliefValueSearchConfig(**reference_settings))
    rows = {name: policy.public_strategy(pbs, deadline=deadline)
            for name, policy in (('candidate', candidate), ('control', control), ('reference', reference))}
    weights = pbs.compatible_mass(pbs.actor)
    def difference(a, b):
        return float(np.dot(weights, np.abs(rows[a]-rows[b]).sum(1))/weights.sum())
    return dict(pbs=pbs, diagnostics=dict(candidate_reference_action_l1=difference('candidate', 'reference'),
        control_reference_action_l1=difference('control', 'reference'),
        candidate_control_action_l1=difference('candidate', 'control'),
        candidate=candidate.diagnostics(), control=control.diagnostics(), reference=reference.diagnostics(),
        interpretation='Approximate larger-budget existing search; not an exact turn oracle'))


def capture_rng():
    import torch
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())


def restore_rng(state):
    import torch
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
