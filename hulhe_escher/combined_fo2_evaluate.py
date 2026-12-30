"""Play only the new legs of a matched three-policy comparison against FO2."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import faulthandler
import math
import multiprocessing as mp
from multiprocessing.util import Finalize
import os
import time

from .advanced_fo2_evaluate import paired_group
from .advanced_fo2_protocol import GROUPS, REPLICATION_SEED
from .combined_engineering import CPUS, MATCH, WATCHDOG, allocate_cpu_sets, load_policy
from .combined_search import CombinedSearchConfig, CombinedSearchPolicy
from .evaluation_stats import estimate
from .fell_omen2 import FellOmen2Policy

PRIMARY = ('combined_bb', 'combined_minus_advanced_bb')
_context = None


class TimedPolicy(CombinedSearchPolicy):
    def action_probabilities(self, state, player_id=None):
        street = state.decision_view().street
        if street < 2:
            return super().action_probabilities(state, player_id)
        before = self._stats['searched_decisions']
        wall, cpu = time.monotonic(), time.process_time()
        faulthandler.dump_traceback_later(WATCHDOG, exit=True)
        try:
            result = super().action_probabilities(state, player_id)
        finally:
            faulthandler.cancel_dump_traceback_later()
        d = self.last_solve_diagnostics
        rounds = d.get('iterations', 0)
        if d.get('stopped_reason') == 'nonfinite_update':
            raise RuntimeError('Non-finite native update')
        if street == 2 and rounds and (len(d['turn_board_counts']) != 48 or
                set(d['turn_board_counts'].values()) != {rounds}):
            raise RuntimeError('Invalid public river coverage')
        self.events.append(dict(street=street, rounds=rounds, applied=self._stats['searched_decisions'] > before,
            seconds=time.monotonic()-wall, cpu_seconds=time.process_time()-cpu,
            cards=d.get('completed_card_evaluations', 0), stop=d.get('stopped_reason', 'preprocessing')))
        return result


def candidate_group(game, blueprint, opponent, threads, group_id):
    events = []
    def factory(game, blueprint, config, seed):
        policy = TimedPolicy(game, blueprint, CombinedSearchConfig(solver_threads=threads, seed=seed))
        policy.events = events
        return policy
    raw = paired_group(game, blueprint, opponent, factory, {}, seed=REPLICATION_SEED,
                       phase='confirmatory', group_id=group_id, search_only=True)
    d = raw['diagnostics']
    if not raw['complete'] or len(events) != sum(d.get(f'street_{s}_decisions', 0) for s in (2,3)):
        raise RuntimeError('Missing hand or decision record')
    return dict(group_id=group_id, seed=raw['seed'], legs=raw['legs']['search'], decisions=events,
                adaptations=raw['adaptations']['search'], search_decisions=raw['search_decisions'],
                peak_accounted_bytes=d.get('parallel_backend_peak_accounted_memory_bytes', 0),
                rejection_counts={k:v for k,v in d.items() if 'rejected' in k or 'time_limit' in k})


def _init(checkpoint, assets, allocations):
    global _context
    cpus = allocations.get(timeout=60)
    game, blueprint = load_policy(checkpoint, cpus)
    opponent = FellOmen2Policy(game.engine, assets, free_fold='check')
    Finalize(None, opponent.close, exitpriority=10)
    _context = game, blueprint, opponent, len(cpus)


def _task(group_id):
    row = candidate_group(*_context, group_id)
    if len(os.sched_getaffinity(0)) != _context[-1]:
        raise RuntimeError('CPU affinity changed during play')
    return row


def validate_rows(rows, *, complete=False):
    seen = set()
    for row in rows:
        i = row['group_id']
        if (type(i) is not int or not 0 <= i < GROUPS or i in seen or row['seed'] != REPLICATION_SEED
                or len(row['legs']) != 2 or not all(math.isfinite(x) and abs(x) <= 24 for x in row['legs'])):
            raise ValueError('Invalid or duplicate candidate deal')
        seen.add(i)
        for d in row['decisions']:
            if (d['street'] not in (2,3) or type(d['rounds']) is not int or d['rounds'] < 0
                    or (d['applied'] and d['rounds'] < 64) or not 0 < d['seconds'] < WATCHDOG
                    or not math.isfinite(d['cpu_seconds']) or d['cpu_seconds'] < 0
                    or d['cards'] != (48*d['rounds'] if d['street']==2 else 0)):
                raise ValueError('Invalid native solver measurements')
    if complete and len(seen) != GROUPS:
        raise ValueError('Missing candidate deals')
    return seen


def collect(checkpoint, assets, threads, rows, save):
    """Bounded dispatch with one pinned worker per team. Save whole deals only."""
    done = validate_rows(rows)
    missing = iter(i for i in range(GROUPS) if i not in done)
    if len(done) == GROUPS:
        return
    workers = CPUS//threads
    ctx = mp.get_context('spawn')
    allocations = ctx.Queue()
    for cpus in allocate_cpu_sets(workers, threads):
        allocations.put(cpus)
    saved_at, saved_n = time.monotonic(), len(rows)
    try:
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init,
                                 initargs=(checkpoint, assets, allocations)) as pool:
            pending = {}
            while True:
                while len(pending) < workers:
                    group_id = next(missing, None)
                    if group_id is None:
                        break
                    pending[pool.submit(_task, group_id)] = group_id
                if not pending:
                    break
                ready, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                for task in ready:
                    row = task.result()
                    if row['group_id'] != pending.pop(task):
                        raise RuntimeError('Worker returned a different deal')
                    validate_rows([row])
                    rows.append(row)
                if len(rows) > saved_n and (not saved_n or len(rows)-saved_n >= 50
                                           or time.monotonic()-saved_at >= 300):
                    save(rows)
                    saved_n, saved_at = len(rows), time.monotonic()
    finally:
        allocations.close()
        if len(rows) > saved_n:
            save(rows)


def report(rows, controls, threads):
    validate_rows(rows, complete=True)
    ordered = sorted(rows, key=lambda r:r['group_id'])
    candidate = [sum(r['legs'])/2 for r in ordered]
    values = dict(combined_bb=candidate)
    for arm in ('advanced','baseline'):
        old = controls.scores['search_bb' if arm=='advanced' else 'baseline_bb']
        if len(old) != len(candidate):
            raise ValueError('Unmatched controls')
        values[arm+'_bb'] = old
        values['combined_minus_'+arm+'_bb'] = [a-b for a,b in zip(candidate, old)]
    metrics = {}
    for street, name in ((2,'turn'),(3,'river')):
        events = [d for row in ordered for d in row['decisions'] if d['street']==street]
        total = sum(d['seconds'] for d in events)
        accepted = sum(d['applied'] for d in events)
        rounds = sum(d['rounds'] for d in events)
        metrics[name] = dict(decisions=len(events), searched=accepted, fallbacks=len(events)-accepted,
            seconds=total, mean_seconds=total/len(events) if events else None,
            complete_rounds=rounds, rounds_per_second=rounds/total if total else None,
            effective_cores=sum(d['cpu_seconds'] for d in events)/total if total else None,
            public_card_evaluations=sum(d['cards'] for d in events))
    meaningful = all(v['searched'] for v in metrics.values())
    results = {}
    for key, scores in values.items():
        primary = key in PRIMARY
        result = estimate(scores, alpha=.025 if primary else .05, complete=meaningful and primary)
        if not primary or not meaningful:
            result.update(confirmatory=False, conclusion='descriptive')
        results[key] = result
    return dict(protocol=MATCH, status='COMPLETE' if meaningful else 'INSUFFICIENT_SEARCH',
                seed=REPLICATION_SEED, threads=threads, completed_groups=GROUPS,
                hands_per_arm=2*GROUPS, new_hands=2*GROUPS, matched_hands=6*GROUPS,
                primary=list(PRIMARY), results=results, metrics=metrics,
                fo2_adaptations=sum(r['adaptations'] for r in rows),
                peak_solver_bytes=max(r['peak_accounted_bytes'] for r in rows),
                controls=controls.summary, unit='bb/100 (100 chips per big blind)',
                joint_success=all(results[k]['confirmatory'] and results[k]['interval'][0]>0 for k in PRIMARY))
