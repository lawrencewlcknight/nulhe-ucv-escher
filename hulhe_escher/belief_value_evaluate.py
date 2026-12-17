"""Paired exploratory comparisons of frozen belief-value and advanced search.

There is one clock including startup and shutdown. An optional predeclared group
target can finish a run earlier. Interrupted results use only the contiguous
completed prefix, with exact pending identities kept for resume.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import signal
import threading
import time
import traceback

import numpy as np

from .advanced_search_evaluate import _add_counts, _sample_action, _write_json
from .evaluation_stats import estimate

COMPARISONS = ('candidate_vs_advanced', 'paired_fo2')
SEED = 20262217
SCHEMA = 'belief_value_exploratory_evaluation_v1'


def group_streams(seed, comparison, group_id):
    """Stable independent identities, unaffected by scheduling or worker count."""
    if comparison not in COMPARISONS or type(seed) is not int or seed < 0 or type(group_id) is not int or group_id < 0:
        raise ValueError('Invalid random stream identity')
    return np.random.SeedSequence([seed, 117, COMPARISONS.index(comparison), group_id]).spawn(7)


def _key(row):
    comparison, group_id = row['comparison'], row['group_id']
    group_streams(0, comparison, group_id)
    return comparison, group_id


def _empty(comparison, group_id):
    return dict(comparison=comparison, group_id=group_id, complete=False,
                legs=dict(candidate=[], control=[]), diagnostics=dict(candidate={}, control={}),
                decisions=dict(candidate=0, control=0, opponent=0),
                decision_seconds=dict(candidate=0., control=0., opponent=0.),
                adaptations=dict(candidate=0, control=0))


def paired_group(game, blueprint, opponent, candidate_factory, control_factory, *,
                 seed, comparison, group_id, deadline=math.inf,
                 clock=time.monotonic, progress=None):
    """Factories accept (game, blueprint, seed); search receives no opponent data.

    H2H has two seat-swapped hands. FO2 has four: each search system plays
    both seats on the same deal, with common action uniforms between matched
    arms. Each seat's RNG is separate from deal generation and solver RNGs.
    """
    streams = group_streams(seed, comparison, group_id)
    deck = np.random.default_rng(streams[0]).permutation(52)[:9]
    row = _empty(comparison, group_id)
    started = clock()
    factories = dict(candidate=candidate_factory, control=control_factory)
    def publish():
        row['seconds'] = max(0., clock()-started)
        if progress:
            progress(json.loads(json.dumps(row, allow_nan=False)))
    for hero in (0, 1):
        arms = ('candidate', 'control') if comparison == 'paired_fo2' else ('candidate',)
        for arm in arms:
            if clock() >= deadline:
                publish()
                return row
            solver_seed = int(streams[1+hero].generate_state(1, dtype=np.uint64)[0])
            policies = {arm: factories[arm](game, blueprint, solver_seed)}
            if comparison == 'candidate_vs_advanced':
                policies['control'] = control_factory(game, blueprint,
                    int(streams[2-hero].generate_state(1, dtype=np.uint64)[0]))
            for policy in policies.values():
                policy.reset_hand()
            # FO2 matching resets identical streams between candidate/control.
            offset = 3+2*hero if comparison == 'paired_fo2' else 3
            rngs = [np.random.default_rng(streams[offset+seat]) for seat in (0, 1)]
            state, dealt = game.new_initial_state(), 0
            row['partial_leg'] = dict(arm=arm, hero=hero, dealt_cards=0, actions=0)
            for _ in range(game.max_game_length()+16):
                if state.is_terminal():
                    break
                if clock() >= deadline:
                    for name, policy in policies.items():
                        _add_counts(row['diagnostics'][name], policy.diagnostics())
                    publish()
                    return row
                if state.is_chance_node():
                    if dealt >= len(deck):
                        raise RuntimeError('Engine requested more than nine cards')
                    state.apply_action(int(deck[dealt])); dealt += 1
                    row['partial_leg']['dealt_cards'] = dealt
                    continue
                actor = state.current_player()
                acting_arm = arm if actor == hero else ('control' if comparison == 'candidate_vs_advanced' else 'opponent')
                before = clock()
                if acting_arm == 'opponent':
                    if opponent is None:
                        raise ValueError('FO2 comparison requires an opponent')
                    # The bridge has its own bounded read; process-group cleanup
                    # also covers a blocked pipe or native search call.
                    if hasattr(opponent, 'timeout'):
                        opponent.timeout = max(.001, min(60., deadline-before))
                    probabilities = opponent.action_probabilities(state._native)
                    adaptation = getattr(opponent, 'last_diagnostics', None) or {}
                    row['adaptations'][arm] += adaptation.get('legalization') == 'explicit_free_fold_to_check'
                else:
                    probabilities = policies[acting_arm].action_probabilities(state)
                row['decision_seconds'][acting_arm] += max(0., clock()-before)
                row['decisions'][acting_arm] += 1
                state.apply_action(_sample_action(probabilities, state.legal_actions(), rngs[actor]))
                row['partial_leg']['actions'] += 1
                publish()
            if not state.is_terminal():
                raise RuntimeError('Hand exceeded the engine bound')
            returns = state.returns()
            if len(returns) != 2 or not np.isfinite(returns).all() or abs(sum(returns)) > 1e-8:
                raise RuntimeError('Invalid zero-sum settlement')
            row['legs'][arm].append(float(returns[hero])/100.)
            if comparison == 'candidate_vs_advanced':
                row['legs']['control'].append(float(returns[1-hero])/100.)
            for name, policy in policies.items():
                _add_counts(row['diagnostics'][name], policy.diagnostics())
            row.pop('partial_leg', None)
            publish()
    candidate, control = (float(np.mean(row['legs'][a])) for a in ('candidate', 'control'))
    row.update(complete=True, scores=dict(candidate_bb=candidate, control_bb=control,
        delta_bb=candidate-control if comparison == 'paired_fo2' else candidate))
    publish()
    return row


def _validate_complete(row):
    comparison, _ = _key(row)
    if not row.get('complete') or any(len(row['legs'][a]) != 2 for a in ('candidate', 'control')):
        raise ValueError('Only complete paired groups may be scored')
    candidate, control = (float(np.mean(row['legs'][a])) for a in ('candidate', 'control'))
    expected = dict(candidate_bb=candidate, control_bb=control,
        delta_bb=candidate-control if comparison == 'paired_fo2' else candidate)
    if not np.isfinite([*row['legs']['candidate'], *row['legs']['control']]).all():
        raise ValueError('Nonfinite group returns')
    if comparison == 'candidate_vs_advanced' and any(abs(a+b) > 1e-8 for a, b in zip(row['legs']['candidate'], row['legs']['control'])):
        raise ValueError('H2H returns must be zero sum')
    if any(not math.isfinite(row['scores'][k]) or not math.isclose(v, row['scores'][k], abs_tol=1e-12, rel_tol=1e-12) for k, v in expected.items()):
        raise ValueError('Scores differ from paired hand returns')
    return expected


def _validate_group_target(value):
    if type(value) is not int or value < 1:
        raise ValueError('Evaluation requires a positive integer groups_per_comparison')
    return value


def summarize_groups(rows, partial=(), *, seconds=0., groups_per_comparison=None):
    """Descriptive 95% group-clustered intervals, only for complete prefixes."""
    targeted = groups_per_comparison is not None
    if targeted:
        _validate_group_target(groups_per_comparison)
    complete = {}
    for row in rows:
        key = _key(row)
        if targeted and key[1] >= groups_per_comparison:
            raise ValueError('Group lies outside the frozen fixed sample')
        if key in complete:
            raise ValueError('Duplicate complete group identity')
        _validate_complete(row)
        complete[key] = row
    sample_complete = (all((kind, index) in complete for kind in COMPARISONS
                           for index in range(groups_per_comparison)) if targeted else None)
    results = {}
    for comparison in COMPARISONS:
        prefix = []
        while (comparison, len(prefix)) in complete:
            prefix.append(complete[(comparison, len(prefix))])
        all_rows = [row for (kind, _), row in complete.items() if kind == comparison]
        endpoints = ('delta_bb',) if comparison == 'candidate_vs_advanced' else ('candidate_bb', 'control_bb', 'delta_bb')
        estimates = {}
        for endpoint in endpoints:
            if len(prefix) >= 2:
                value = estimate([row['scores'][endpoint] for row in prefix], alpha=.05, complete=False)
                value.update(confirmatory=False, conclusion='descriptive_exploratory',
                    degenerate_observed_variance=value['standard_error_bb100'] == 0.,
                    interval_caveat=('Nominal 95% Student interval for independent paired groups. '
                        'Inference requires the complete predeclared sample; an interrupted prefix can be biased. '
                        'Zero observed variance does not establish zero population uncertainty.' if sample_complete else
                        'Nominal 95% Student interval; time censoring and optional continuation can invalidate coverage. Zero observed variance does not establish zero population uncertainty.'))
            else:
                value = dict(bb_per_100=100*prefix[0]['scores'][endpoint] if prefix else None,
                    interval=None, confidence=.95, observations=[len(prefix)],
                    confirmatory=False, conclusion='insufficient_groups')
            estimates[endpoint] = value
        diagnostics, decisions, timings = dict(candidate={}, control={}), {}, {}
        for row in prefix:
            for arm in diagnostics:
                _add_counts(diagnostics[arm], row.get('diagnostics', {}).get(arm, {}))
            _add_counts(decisions, row.get('decisions', {}))
            _add_counts(timings, row.get('decision_seconds', {}))
        coverage = {}
        for arm, stats in diagnostics.items():
            n = decisions.get(arm, 0)
            coverage[arm] = dict(decisions=n, searched=stats.get('searched_decisions', 0),
                fallback=stats.get('fallback_decisions', 0),
                searched_percent=100*stats.get('searched_decisions', 0)/n if n else None,
                fallback_percent=100*stats.get('fallback_decisions', 0)/n if n else None)
        results[comparison] = dict(endpoints=estimates, prefix_groups=len(prefix),
            completed_groups=len(all_rows), excluded_beyond_prefix=len(all_rows)-len(prefix),
            target_groups=groups_per_comparison,
            target_hands=(groups_per_comparison*(4 if comparison == 'paired_fo2' else 2)
                          if targeted else None),
            next_prefix_group_id=len(prefix), completed_hands=(4 if comparison == 'paired_fo2' else 2)*len(all_rows),
            prefix_hands=(4 if comparison == 'paired_fo2' else 2)*len(prefix),
            diagnostics=diagnostics, coverage=coverage, decision_seconds=timings,
            censored_group_ids=sorted({_key(r)[1] for r in partial if _key(r)[0] == comparison and _key(r) not in complete}),
            completed_groups_per_second=len(all_rows)/seconds if seconds > 0 else None)
    return dict(schema=SCHEMA, exploratory=True, confirmatory=False, comparisons=results,
        evaluation_mode='group_target_with_time_cap' if targeted else 'time_limited',
        fixed_sample=bool(sample_complete),
        groups_per_comparison=groups_per_comparison, sample_complete=sample_complete,
        target_hands=sum(result['target_hands'] for result in results.values()) if targeted else None,
        selection_rule='Contiguous complete prefix from group 0, separately for each comparison; all other completions retained for continuation.',
        inference=('Completed predeclared group target. Positive results do not prove general search improvement. '
            'Any result-selected follow-up needs an independently seeded frozen confirmation.' if sample_complete else
            'Time-censored first-stage exploration. Positive results do not prove general search improvement. Any result-selected follow-up needs an independently seeded frozen confirmation; continued nominal intervals are not sequential significance tests.'))


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class Journal:
    """Append-only hash-chained events, with a recoverable torn final write."""
    def __init__(self, output, identity, *, resume=False):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        self.identity_hash = _hash(identity)
        self.completed, self.partial, self.scheduled = {}, {}, set()
        self.elapsed_seconds = 0.
        self.seq, self.previous = 0, self.identity_hash
        frozen = self.output/'frozen.json'
        self.path = self.output/'events.jsonl'
        if frozen.exists():
            if not resume:
                raise FileExistsError('Existing evaluation requires resume=True')
            if json.loads(frozen.read_text()) != dict(identity=identity, sha256=self.identity_hash):
                raise ValueError('Frozen evaluation identity differs; cannot resume')
            if not self.path.exists():
                raise ValueError('Missing evaluation journal')
            with self.path.open('rb+') as handle:
                while True:
                    position = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    if not line.endswith(b'\n'):
                        handle.truncate(position)
                        break
                    event = json.loads(line)
                    digest = event.pop('sha256')
                    if event.get('seq') != self.seq or event.get('previous') != self.previous or digest != _hash(event):
                        raise ValueError('Invalid evaluation journal hash chain')
                    self._accept(event['event'], event['value'])
                    self.seq += 1; self.previous = digest
        else:
            if resume or self.path.exists():
                raise ValueError('Cannot resume without matching frozen identity')
            _write_json(frozen, dict(identity=identity, sha256=self.identity_hash))
            self.path.touch(exist_ok=False)
        self.handle = self.path.open('a', buffering=1)

    def _accept(self, kind, value):
        if kind == 'stage_end':
            duration = value.get('total_seconds', 0.)
            if not math.isfinite(duration) or duration < 0:
                raise ValueError('Invalid recorded stage duration')
            self.elapsed_seconds += duration
        if kind not in ('scheduled', 'partial', 'complete', 'censored'):
            return
        key = _key(value)
        target = self.identity.get('groups_per_comparison')
        if target is not None and key[1] >= target:
            raise ValueError('Group lies outside the frozen fixed sample')
        if kind == 'complete':
            if key in self.completed:
                raise ValueError('Duplicate complete group in journal')
            _validate_complete(value)
            self.completed[key] = value
            self.partial.pop(key, None)
        elif kind == 'scheduled':
            if key in self.completed:
                raise ValueError('Cannot schedule a completed group')
            self.scheduled.add(key)
            self.partial.setdefault(key, value)
        elif key not in self.completed:
            self.partial[key] = value

    def append(self, kind, value):
        self._accept(kind, value)
        event = dict(seq=self.seq, previous=self.previous, event=kind, value=value)
        digest = _hash(event)
        self.handle.write(json.dumps(dict(event, sha256=digest), allow_nan=False)+'\n')
        self.handle.flush()
        self.seq += 1; self.previous = digest

    def close(self):
        if hasattr(self, 'handle') and not self.handle.closed:
            self.handle.close()


def _initialize_context(policy, candidate, assets, identity):
    import torch
    from .advanced_search import AdvancedSearchConfig, AdvancedSearchPolicy
    from .belief_value_core import load_value_model
    from .belief_value_policy import BeliefValueSearchConfig, BeliefValueSearchPolicy
    from .checkpointing import LoadedHULHEPolicy, sha256_file
    from .fell_omen2 import FellOmen2Policy
    from .search_game import SearchGame
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if sha256_file(policy) != identity['policy_sha256']:
        raise ValueError('Frozen blueprint changed before worker load')
    game = SearchGame()
    blueprint = LoadedHULHEPolicy(game.engine, policy)
    model = load_value_model(candidate, expected_sha256=identity['candidate_sha256'],
                             expected_source_sha256=identity['policy_sha256'])
    if model.metadata.get('kind') != 'turn_boundary':
        raise ValueError('Candidate must be the frozen turn-boundary model')
    opponent = FellOmen2Policy(game.engine, assets, timeout=60, free_fold='check')
    if opponent.build != identity['fo2_build']:
        opponent.close()
        raise ValueError('FO2 build differs from frozen identity')
    def candidate_factory(g, b, seed):
        return BeliefValueSearchPolicy(g, b, model,
            BeliefValueSearchConfig(**dict(identity['candidate_config'], seed=seed)))
    def control_factory(g, b, seed):
        return AdvancedSearchPolicy(g, b,
            AdvancedSearchConfig(**dict(identity['control_config'], seed=seed)))
    return game, blueprint, opponent, candidate_factory, control_factory


def _worker_main(policy, candidate, assets, identity, tasks, results, deadline):
    # Java inherits this session/process group. The coordinator can kill the
    # entire tree even if Python or Java ignores cooperative cancellation.
    os.setsid()
    results.cancel_join_thread()
    opponent = None
    def terminate(*_):
        if opponent is not None:
            opponent.close()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, terminate)
    try:
        context = _initialize_context(policy, candidate, assets, identity)
        opponent = context[2]
        results.put(('ready', dict(pid=os.getpid())))
        while time.monotonic() < deadline:
            try:
                task = tasks.get(timeout=min(.2, max(.001, deadline-time.monotonic())))
            except Empty:
                continue
            if task is None:
                break
            comparison, group_id = task
            row = paired_group(*context, seed=identity['seed'], comparison=comparison,
                group_id=group_id, deadline=deadline,
                progress=lambda row: results.put(('partial', row)))
            results.put(('complete' if row['complete'] else 'censored', row))
    except Exception:
        results.put(('error', dict(pid=os.getpid(), error=traceback.format_exc())))
    finally:
        if opponent is not None:
            opponent.close()


class ProcessGroupRunner:
    """Bounded dispatch and bounded shutdown, including Java grandchildren."""
    def __init__(self, policy, candidate, assets, identity, workers, deadline,
                 *, worker_target=_worker_main):
        if os.name != 'posix':
            raise RuntimeError('Bounded process-tree evaluation requires POSIX')
        context = mp.get_context('spawn')
        self.tasks, self.results = context.Queue(), context.Queue()
        self.processes, self.workers, self.closed = [], workers, False
        self.tasks.cancel_join_thread()
        # Child BLAS pools must be restricted before Python imports numpy/torch.
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            os.environ[name] = '1'
        try:
            for _ in range(workers):
                if time.monotonic() >= deadline:
                    break
                process = context.Process(target=worker_target,
                    args=(str(policy), str(candidate), str(assets), identity,
                          self.tasks, self.results, deadline))
                process.start()
                self.processes.append(process)
        except BaseException:
            self.close(deadline=time.monotonic()+5)
            raise

    def collect(self, journal, deadline, *, max_groups_per_comparison=None):
        if max_groups_per_comparison is not None:
            _validate_group_target(max_groups_per_comparison)
        started = time.monotonic()
        pending, next_ids = {}, {c: 0 for c in COMPARISONS}
        turn, error, ready = 0, None, set()
        startup_seconds = None
        def next_task():
            nonlocal turn
            for _ in COMPARISONS:
                comparison = COMPARISONS[turn % 2]; turn += 1
                index = next_ids[comparison]
                while (comparison, index) in journal.completed or (comparison, index) in pending:
                    index += 1
                next_ids[comparison] = index+1
                if max_groups_per_comparison is None or index < max_groups_per_comparison:
                    return comparison, index
            return None
        while time.monotonic() < deadline:
            while len(pending) < len(self.processes):
                key = next_task()
                if key is None:
                    break
                row = journal.partial.get(key, _empty(*key))
                journal.append('scheduled', row)
                pending[key] = row
                self.tasks.put(key)
            if not pending:
                break
            try:
                kind, value = self.results.get(timeout=min(.1, max(.001, deadline-time.monotonic())))
            except Empty:
                if self.processes and any(p.exitcode is not None for p in self.processes):
                    error = 'Worker exited before completing its assigned group'
                    break
                continue
            if kind == 'ready':
                ready.add(value['pid'])
                if len(ready) == len(self.processes):
                    startup_seconds = time.monotonic()-started
            elif kind == 'error':
                error = value['error']; break
            else:
                key = _key(value)
                if key not in pending:
                    raise ValueError('Worker returned an unscheduled or duplicate identity')
                # Complete progress snapshots are advisory; only the subsequent
                # result message commits completion to the journal.
                if kind == 'partial' and value.get('complete'):
                    continue
                journal.append(kind, value)
                pending[key] = value
                if kind == 'complete':
                    del pending[key]
                elif kind == 'censored':
                    break
        for key, row in pending.items():
            row = dict(row, complete=False, censor_reason='wall_deadline_or_worker_stop')
            journal.append('censored', row)
        return dict(error=error, ready_workers=len(ready), censored_groups=len(pending),
            worker_startup_seconds=startup_seconds, collection_seconds=time.monotonic()-started)

    @staticmethod
    def _signal(process, number):
        try:
            if os.getpgid(process.pid) == process.pid:
                os.killpg(process.pid, number)
            elif process.is_alive():
                os.kill(process.pid, number)
        except ProcessLookupError:
            pass

    def close(self, *, deadline=None):
        if self.closed:
            return
        self.closed = True
        deadline = time.monotonic()+20 if deadline is None else deadline
        grace = min(deadline, time.monotonic()+min(5., max(0., deadline-time.monotonic())/2))
        for process in self.processes:
            self._signal(process, signal.SIGTERM)
        for process in self.processes:
            process.join(timeout=max(0., grace-time.monotonic()))
        # Signal every known group, even if its Python leader already exited.
        for process in self.processes:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if process.is_alive():
                process.kill()
        for process in self.processes:
            process.join(timeout=max(0., deadline-time.monotonic()))
        for queue in (self.tasks, self.results):
            queue.cancel_join_thread(); queue.close()


def _frozen_identity(policy, candidate, assets, candidate_config, control_config, seed, smoke):
    from .advanced_search import AdvancedSearchConfig
    from .advanced_search_protocol import POLICY_SHA256
    from .belief_value_policy import BeliefValueSearchConfig
    from .checkpointing import sha256_file
    from .fo2_setup import asset_manifest, verify_build
    from .train import source_fingerprint
    candidate_config = asdict(BeliefValueSearchConfig(**dict(candidate_config or {})))
    control_config = asdict(AdvancedSearchConfig(**dict(control_config or {})))
    if any(config['max_decision_seconds'] != 60. for config in (candidate_config, control_config)):
        raise ValueError('Both frozen search policies require the locked 60-second decision cap')
    source_hash = sha256_file(policy)
    if source_hash != POLICY_SHA256:
        raise ValueError('Evaluation requires the pinned Wide P320 policy')
    package = Path(__file__).parent
    modules = ('belief_value_evaluate.py', 'belief_value_core.py', 'belief_value_policy.py',
        'advanced_search.py', 'search_beliefs.py', 'search_game.py', 'fell_omen2.py',
        'fo2_setup.py', 'checkpointing.py', 'evaluation_stats.py')
    return dict(schema=SCHEMA, seed=seed, smoke=bool(smoke), policy_sha256=source_hash,
        candidate_sha256=sha256_file(candidate), candidate_config=candidate_config,
        control_config=control_config, fo2_build=verify_build(assets), fo2_manifest=asset_manifest(),
        fo2_free_fold='check', source_hashes={name: sha256_file(package/name) for name in modules},
        full_source_fingerprint=source_fingerprint(),
        comparisons=list(COMPARISONS), threads_per_worker=1, decision_cap_seconds=60.,
        prefix_rule='per_comparison_contiguous_from_zero', stage='exploratory_time_censored',
        rng='SeedSequence([seed,117,comparison_index,group_id]).spawn(7)')


def run(policy, candidate, output, *, assets, workers=32, max_seconds=36000,
        resume=False, smoke=False, candidate_config=None, control_config=None,
        seed=SEED, groups_per_comparison=None):
    """Evaluate only; the caller must finish fitting before calling this API.

    A positive group target stops the run early if both comparisons finish it;
    the total clock still includes startup, cleanup and reporting. Resumes grant
    a new stage budget while retaining the same target and pending identities.
    """
    started = time.monotonic()
    if type(workers) is not int or workers < 1 or workers > 32:
        raise ValueError('Use 1..32 dedicated evaluation workers')
    targeted = groups_per_comparison is not None
    if targeted:
        _validate_group_target(groups_per_comparison)
    if max_seconds is None or not math.isfinite(max_seconds) or not 0 < max_seconds <= 36000:
        raise ValueError('The shared evaluation budget must be in (0,36000] seconds')
    group_streams(seed, COMPARISONS[0], 0)
    if smoke:
        max_seconds = min(max_seconds, 60.)
    total_deadline = started+max_seconds
    reserve = min(10. if smoke else 60., max_seconds*.2)
    work_deadline = total_deadline-reserve
    identity = _frozen_identity(policy, candidate, assets, candidate_config, control_config, seed, smoke)
    identity.update(evaluation_mode='group_target_with_time_cap' if targeted else 'time_limited',
        groups_per_comparison=groups_per_comparison,
        stage='exploratory_time_censored',
        completion_rule='group_target_or_total_clock' if targeted else 'total_clock')
    journal = Journal(output, identity, resume=resume)
    runner, collection, failure = None, {}, None
    prepared = time.monotonic()
    previous_seconds = journal.elapsed_seconds
    previous_count = len(journal.completed)
    journal.append('stage_start', dict(max_seconds=max_seconds, workers=workers,
        evaluation_mode=identity['evaluation_mode'], groups_per_comparison=groups_per_comparison,
        previous_groups=previous_count, resume=bool(resume), started_unix=time.time(),
        teardown_summary_reserve_seconds=reserve))
    previous_handlers = {}
    def interrupt(number, _frame):
        raise InterruptedError(f'Evaluation interrupted by signal {number}')
    if threading.current_thread() is threading.main_thread():
        for number in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[number] = signal.signal(number, interrupt)
    try:
        remaining_work = (not targeted or any((kind, index) not in journal.completed
            for kind in COMPARISONS for index in range(groups_per_comparison)))
        if remaining_work and time.monotonic() < work_deadline:
            runner = ProcessGroupRunner(policy, candidate, assets, identity, workers, work_deadline)
            collection = runner.collect(journal, work_deadline,
                max_groups_per_comparison=groups_per_comparison if targeted else (2 if smoke else None))
    except Exception:
        failure = traceback.format_exc()
    finally:
        shutdown_started = time.monotonic()
        try:
            # A second termination request cannot abort the bounded kill pass.
            for number in previous_handlers:
                signal.signal(number, signal.SIG_IGN)
            if runner is not None:
                runner.close(deadline=min(total_deadline-reserve/2, shutdown_started+30.))
        finally:
            for number, handler in previous_handlers.items():
                signal.signal(number, handler)
    summary = summarize_groups(list(journal.completed.values()), list(journal.partial.values()),
        seconds=previous_seconds+time.monotonic()-started, groups_per_comparison=groups_per_comparison)
    summary.update(identity_sha256=journal.identity_hash, resumed=bool(resume),
        workers=workers, new_completed_groups=len(journal.completed)-previous_count,
        max_seconds=max_seconds, collection=collection, error=failure or collection.get('error'),
        completion_rule=identity['completion_rule'],
        coordinator_startup_seconds=prepared-started,
        shutdown_seconds=time.monotonic()-shutdown_started,
        partial_groups=list(journal.partial.values()),
        continuation='Resume with identical policy/model/config/FO2/source hashes. Pending IDs are retried with original streams; completed IDs are never rerun.')
    summary['status'] = ('FAILED' if summary['error'] else
                         'SAMPLE_COMPLETE' if summary['sample_complete'] else 'STAGE_COMPLETE')
    summary['stopped_reason'] = ('error' if summary['error'] else
        'group_target_reached' if summary['sample_complete'] else 'time_limit_or_stage_end')
    summary['total_seconds'] = time.monotonic()-started
    summary['cumulative_seconds'] = previous_seconds+summary['total_seconds']
    summary['stage_groups_per_second'] = (summary['new_completed_groups']/summary['total_seconds']
                                         if summary['total_seconds'] > 0 else None)
    summary['within_total_budget'] = summary['total_seconds'] <= max_seconds
    _write_json(Path(output)/'summary.json', summary)
    journal.append('stage_end', dict(total_seconds=time.monotonic()-started,
        new_completed_groups=summary['new_completed_groups'], error=summary['error']))
    journal.close()
    return summary
