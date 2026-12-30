"""Fixed-load qualification for Wide P320. No FO2 outcomes enter this module."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import faulthandler
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import resource
from statistics import median
import sys
import time

from .advanced_fo2_protocol import POLICY_SHA256, verify_implementation
from .checkpointing import LoadedHULHEPolicy, sha256_file
from .combined_affinity import allocate_cpu_sets, apply_cpu_set
from .combined_checks import POSITIONS, fixture
from .combined_search import CombinedSearchConfig, CombinedSearchPolicy
from .search_beliefs import public_context
from .search_game import SearchGame

MACHINE = 'c4-standard-48'
CPUS = 48
LAYOUTS = (12, 4, 8, 6)
REPEATS = 2
THRESHOLD = .95
ASSESSMENT = 'wide_p320_combined_threads_v1'
MATCH = 'wide_p320_combined_fo2_v1'
WATCHDOG = 75


def identity():
    root = Path(__file__).parent
    origin = json.loads((root/'data/combined_search_origin.json').read_text())
    files = {name: sha256_file(root/name) for name in (
        'combined_kernel.cpp', 'parallel_kernel.cpp', 'combined_range_search.py',
        'parallel_range_search.py', 'combined_oracle.py', 'combined_search.py',
        'combined_checks.py', 'combined_affinity.py', 'combined_engineering.py', 'combined_fo2_evaluate.py',
        'card_features.py', 'betting_features.py', 'game.py', 'advanced_fo2_evaluate.py')}
    for name in ('combined_kernel.cpp', 'parallel_kernel.cpp'):
        if files[name] != origin['inputs'][name]:
            raise ValueError('Numerical kernel differs from the archived P368 implementation')
    files.update(verify_implementation())
    return dict(machine=MACHINE, vcpus=CPUS, policy_sha256=POLICY_SHA256, iteration=9128,
                implementation=files, upstream=origin['run'], layouts=list(LAYOUTS), repeats=REPEATS,
                fixtures=list(POSITIONS), threshold=THRESHOLD, reference=asdict(CombinedSearchConfig()))


def load_policy(checkpoint, cpus):
    import torch
    apply_cpu_set(cpus)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if sha256_file(checkpoint) != POLICY_SHA256:
        raise ValueError('Unexpected Wide P320 checkpoint')
    game = SearchGame()
    return game, LoadedHULHEPolicy(game.engine, checkpoint)


def measure(policy, state):
    view = state.decision_view()
    start, cpu = time.monotonic(), time.process_time()
    faulthandler.dump_traceback_later(WATCHDOG, exit=True)
    try:
        probs = policy.action_probabilities(state)
    finally:
        faulthandler.cancel_dump_traceback_later()
    seconds, cpu = time.monotonic()-start, time.process_time()-cpu
    if (set(probs) != set(state.legal_actions()) or min(probs.values()) < 0
            or not math.isclose(sum(probs.values()), 1., abs_tol=1e-8)):
        raise RuntimeError('Invalid fixed-limit action distribution')
    key = public_context(view)
    if policy.beliefs.committed_policies[key][tuple(sorted(view.hole_cards))] != probs:
        raise RuntimeError('Returned probabilities differ from the committed snapshot')
    d = policy.last_solve_diagnostics
    stats = policy.diagnostics()
    rounds = d.get('iterations', 0)
    applied = bool(stats.get('searched_decisions', 0))
    if d.get('stopped_reason') == 'nonfinite_update':
        raise RuntimeError('Non-finite native update')
    if rounds and view.street == 2:
        counts = d['turn_board_counts']
        if (len(counts) != 48 or set(counts.values()) != {rounds}
                or d['completed_card_evaluations'] != 48*rounds):
            raise RuntimeError('Incomplete coordinated sweep')
    if applied and (rounds < 64 or (view.street == 3 and not stats.get('river_certificate_count'))):
        raise RuntimeError('Invalid search admission')
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(applied=applied, street=view.street, rounds=rounds, seconds=seconds,
                cpu_seconds=cpu, effective_cores=cpu/seconds, rounds_per_second=rounds/seconds,
                peak_rss_mib=peak/(1024**2 if sys.platform == 'darwin' else 1024),
                cards=d.get('completed_card_evaluations', 0),
                native_seconds=d.get('traversal_seconds', 0.),
                peak_active=d.get('native_peak_active_workers', 0),
                stopped=d.get('stopped_reason', 'preprocessing'),
                rejections={k:v for k,v in stats.items() if 'rejected' in k or 'time_limit' in k})


_barrier = None


def _init(barrier):
    global _barrier
    _barrier = barrier


def _lane(checkpoint, cpus, lane, repeat):
    game, blueprint = load_policy(checkpoint, cpus)
    names = list(POSITIONS)
    if repeat:
        names.reverse()
    records = []
    for name in names:
        state = fixture(game, name)
        policy = CombinedSearchPolicy(game, blueprint, CombinedSearchConfig(solver_threads=len(cpus)))
        # Each worker gets an independent solver with empty per-hand caches.
        _barrier.wait(timeout=180)
        row = measure(policy, state)
        if sorted(os.sched_getaffinity(0)) != cpus:
            raise RuntimeError('Worker CPU allocation changed')
        records.append(dict(row, threads=len(cpus), position=name, repeat=repeat,
                            lane=lane, cpus=cpus))
    return records


def select_layout(records):
    """Compare like positions under saturation, with equal weight per repeat."""
    expected = {(t, r, name, i) for t in LAYOUTS for r in range(REPEATS)
                for name in POSITIONS for i in range(CPUS//t)}
    seen = set()
    allocations = {}
    for row in records:
        t, r, name, i = key = tuple(row[k] for k in ('threads','repeat','position','lane'))
        if key not in expected or key in seen:
            raise ValueError('Unexpected or duplicate assessment observation')
        seen.add(key)
        cpus = tuple(row['cpus'])
        if len(set(cpus)) != t or allocations.setdefault((t,r,i), cpus) != cpus:
            raise ValueError('Inconsistent CPU assignment')
        if (not math.isfinite(row['seconds']) or not 0 < row['seconds'] < WATCHDOG
                or type(row['applied']) is not bool or type(row['rounds']) is not int
                or not math.isfinite(row['effective_cores']) or row['effective_cores'] < 0
                or row['street'] != (2 if name.startswith('turn') else 3)
                or row['cards'] != (48*row['rounds'] if row['street']==2 else 0)
                or row['rounds'] < 0 or row['peak_active'] > t
                or (row['applied'] and row['rounds'] < 64)):
            raise ValueError('Invalid decision measurement')
    if seen != expected:
        raise ValueError('Incomplete assessment')
    for t in LAYOUTS:
        for r in range(REPEATS):
            if len({cpu for i in range(CPUS//t) for cpu in allocations[t,r,i]}) != CPUS:
                raise ValueError('Overlapping CPU allocations')

    summary = {}
    for t in LAYOUTS:
        rows = [x for x in records if x['threads'] == t]
        rates = {}
        for name in POSITIONS:
            rates[name] = median(median(x['rounds']/x['seconds'] for x in rows
                                        if x['position']==name and x['repeat']==r) for r in range(REPEATS))
        summary[str(t)] = dict(workers=CPUS//t, rates=rates, decisions=len(rows),
            fallbacks=sum(not x['applied'] for x in rows),
            median_cores=median(x['effective_cores'] for x in rows),
            peak_rss_mib=max(x['peak_rss_mib'] for x in rows),
            max_seconds=max(x['seconds'] for x in rows))
    reference = summary['12']
    for values in summary.values():
        values['ratios'] = {k: v/reference['rates'][k] if reference['rates'][k] else 0.
                            for k,v in values['rates'].items()}
        values['eligible'] = (not reference['fallbacks'] and not values['fallbacks']
                              and min(values['ratios'].values()) >= THRESHOLD)
    chosen = min((int(t) for t,x in summary.items() if x['eligible']), default=None)
    # Project the candidate only, using actual turn/river counts from the first
    # 20,000-hand Limit Advanced vs FO2 sample. No outcome enters the choice.
    hours = None
    if chosen:
        seconds = sum(count * median(x['seconds'] for x in records
                      if x['threads'] == chosen and x['street'] == street)
                      for street, count in ((2,15315),(3,12472)))
        hours = seconds / (3600 * (CPUS//chosen))
    return dict(selected_threads=chosen, workers=CPUS//chosen if chosen else None,
                projected_match_hours=hours, layouts=summary,
                status='QUALIFIED' if chosen else 'REVIEW_REQUIRED')


def assessment(checkpoint, publish):
    ctx = mp.get_context('spawn')
    records = []
    for repeat in range(REPEATS):
        for threads in (LAYOUTS if repeat == 0 else reversed(LAYOUTS)):
            workers = CPUS//threads
            cpus = allocate_cpu_sets(workers, threads)
            with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init,
                                     initargs=(ctx.Barrier(workers),)) as pool:
                tasks = [pool.submit(_lane, checkpoint, selected, i, repeat)
                         for i, selected in enumerate(cpus)]
                for task in tasks:
                    records.extend(task.result())
            publish(records)
    return dict(protocol=ASSESSMENT, identity=identity(), records=records,
                **select_layout(records))


def qualified_threads(report):
    if report.get('protocol') != ASSESSMENT or report.get('identity') != identity():
        raise ValueError('Wrong or stale engineering assessment')
    actual = select_layout(report['records'])
    if actual['status'] != 'QUALIFIED' or any(report.get(k) != v for k,v in actual.items()):
        raise ValueError('Unqualified or inconsistent engineering selection')
    return actual['selected_threads']
