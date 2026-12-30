"""Frozen advanced search and its blueprint against FO2 on shared duplicate deals.

One observation contains four hands. Search and baseline each play both seats,
and their two-hand averages are paired within the deal. The sample is fixed
before play, with no pilot. Neither FO2's private cards nor its strategy enter search.
"""
import argparse
import atexit
import json
import math
import multiprocessing as mp
from pathlib import Path
from queue import Empty
import signal
import time
import traceback

import numpy as np

from .advanced_search_evaluate import _add_counts, _sample_action, _write_json
from .evaluation_stats import estimate
from .advanced_fo2_protocol import (specification, verify_implementation,
    POLICY_SHA256, EVALUATION_SECONDS, WORKERS, SEED, GROUPS)

PRIMARY = ('search_bb', 'delta_bb')


def paired_group(game, blueprint, opponent, search_factory, config, *, seed,
                 phase, group_id, deadline=math.inf, clock=time.monotonic, progress=None,
                 search_only=False):
    """Four full games, with common seat-action uniforms between matched arms.

    Independent streams: deal, two solver seeds, four action streams (two per
    candidate seat). The latter reset between arms, not between decision ordinals.
    Opponent probabilities are queried only to play FO2, never for search beliefs.
    With archived controls, search_only plays just the two candidate legs.
    Each leg has its own reset streams so omitting a control consumes no candidate RNG.
    """
    if phase not in ('pilot', 'confirmatory') or seed < 0 or group_id < 0:
        raise ValueError('Invalid phase/group random stream')
    streams = np.random.SeedSequence([seed, 0 if phase == 'pilot' else 1, group_id]).spawn(7)
    deck = np.random.default_rng(streams[0]).permutation(52)[:9]
    row = dict(group_id=group_id, phase=phase, seed=seed, complete=False,
        legs=dict(search=[], baseline=[]), diagnostics={}, search_decisions=0,
        baseline_decisions=0, opponent_decisions=0,
        adaptations=dict(search=0, baseline=0))
    for hero in (0, 1):
        for arm in (('search',) if search_only else ('search', 'baseline')):
            if clock() >= deadline:
                return row
            search = None
            if arm == 'search':
                solver_seed = int(streams[1+hero].generate_state(1, dtype=np.uint64)[0])
                search = search_factory(game, blueprint, config, solver_seed)
                search.reset_hand()
            rngs = [np.random.default_rng(streams[3+2*hero+seat]) for seat in (0, 1)]
            state, dealt = game.new_initial_state(), 0
            for _ in range(game.max_game_length()+16):
                if state.is_terminal():
                    break
                if clock() >= deadline:
                    if search is not None:
                        _add_counts(row['diagnostics'], search.diagnostics())
                    row['partial_leg'] = dict(arm=arm, hero=hero, dealt_cards=dealt)
                    return row
                if state.is_chance_node():
                    if dealt >= len(deck):
                        raise RuntimeError('Engine requested more than nine cards')
                    state.apply_action(int(deck[dealt])); dealt += 1
                    continue
                actor = state.current_player()
                if actor == hero:
                    if search is None:
                        probabilities = blueprint.action_probabilities(state._native)
                        row['baseline_decisions'] += 1
                    else:
                        probabilities = search.action_probabilities(state)
                        row['search_decisions'] += 1
                else:
                    probabilities = opponent.action_probabilities(state._native)
                    row['opponent_decisions'] += 1
                    lookup = getattr(opponent, 'last_diagnostics', None) or {}
                    row['adaptations'][arm] += lookup.get('legalization') == 'explicit_free_fold_to_check'
                state.apply_action(_sample_action(probabilities, state.legal_actions(), rngs[actor]))
            if not state.is_terminal():
                raise RuntimeError('Hand exceeded the engine bound')
            returns = state.returns()
            if len(returns) != 2 or not np.isfinite(returns).all() or abs(sum(returns)) > 1e-8:
                raise RuntimeError('Invalid zero-sum hand settlement')
            row['legs'][arm].append(float(returns[hero])/100.)
            if search is not None:
                _add_counts(row['diagnostics'], search.diagnostics())
            if progress:
                progress(json.loads(json.dumps(row)))
    if search_only:
        row.update(complete=True, scores=dict(search_bb=float(np.mean(row['legs']['search']))))
        return row
    search, baseline = (float(np.mean(row['legs'][arm])) for arm in ('search', 'baseline'))
    row.update(complete=True, scores=dict(search_bb=search, baseline_bb=baseline,
                                         delta_bb=search-baseline))
    return row


def _validated_scores(rows):
    if len({r['group_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate group identities')
    if len({r['phase'] for r in rows}) > 1:
        raise ValueError('Pilot and confirmation cannot be pooled')
    scores = {key: [] for key in ('search_bb', 'baseline_bb', 'delta_bb')}
    for row in rows:
        if not row['complete'] or any(len(row['legs'][a]) != 2 for a in ('search', 'baseline')):
            raise ValueError('Only complete four-hand groups may be scored')
        search, baseline = (float(np.mean(row['legs'][a])) for a in ('search', 'baseline'))
        for key, value in dict(search_bb=search, baseline_bb=baseline, delta_bb=search-baseline).items():
            if not math.isfinite(value) or not math.isclose(row['scores'][key], value, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('Group score differs from its four hand returns')
            scores[key].append(value)
    return scores


def summarize_groups(rows, *, alpha=.025, complete=True):
    scores = _validated_scores(rows)
    diagnostics, adaptations = {}, dict(search=0, baseline=0)
    for row in rows:
        _add_counts(diagnostics, row.get('diagnostics', {}))
        _add_counts(adaptations, row.get('adaptations', {}))
    searched = diagnostics.get('searched_decisions', 0)
    fallback = diagnostics.get('fallback_decisions', 0)
    decisions = sum(r.get('search_decisions', 0) for r in rows)
    eligible = sum(diagnostics.get(f'street_{s}_decisions', 0) for s in (2, 3))
    results = {}
    if len(rows) >= 2:
        for key in scores:
            results[key] = estimate(scores[key], alpha=alpha if key in PRIMARY else .05,
                complete=complete and searched > 0 and key in PRIMARY)
            if key == 'baseline_bb':
                results[key].update(confirmatory=False, conclusion='descriptive')
            elif searched <= 0:
                results[key].update(confirmatory=False, conclusion='search_never_applied')
        results['search_bb']['interpretation'] = 'Positive means the search policy beats FO2'
        results['delta_bb']['interpretation'] = 'Positive means search improves the same P320 policy against FO2'
    return dict(results=results, completed_groups=len(rows), completed_hands=4*len(rows),
        completed_hands_per_arm=2*len(rows), search_diagnostics=diagnostics,
        search_decisions=decisions, searched_decisions=searched, fallback_decisions=fallback,
        search_coverage_percent=100*searched/decisions if decisions else None,
        search_fallback_percent=100*fallback/decisions if decisions else None,
        eligible_late_street_decisions=eligible,
        eligible_search_coverage_percent=100*searched/eligible if eligible else None,
        adaptations=adaptations, comparison_meaningful=searched > 0,
        joint_success=bool(results and all(results[k]['confirmatory'] and results[k]['interval'][0] > 0 for k in PRIMARY)))


_context = _initialisation_error = None


def _initialize(checkpoint, assets, config, progress_queue):
    global _context, _initialisation_error
    from multiprocessing.util import Finalize
    import torch
    from .checkpointing import LoadedHULHEPolicy, sha256_file
    from .fell_omen2 import FellOmen2Policy
    from .search_game import SearchGame
    torch.set_num_threads(1)
    # Progress is advisory; complete observations use the Pool result channel.
    # An unread progress pipe must not block a terminated worker's finalizers.
    progress_queue.cancel_join_thread()
    opponent = None
    _context, _initialisation_error = None, None
    def close():
        if opponent is not None:
            opponent.close()
    def terminate(*_):
        close()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, terminate)
    Finalize(None, close, exitpriority=10); atexit.register(close)
    try:
        if sha256_file(checkpoint) != POLICY_SHA256:
            raise ValueError('Wrong Wide P320 policy before unpickling')
        game = SearchGame()
        blueprint = LoadedHULHEPolicy(game.engine, checkpoint)
        opponent = FellOmen2Policy(game.engine, assets, free_fold='check')
        _context = (game, blueprint, opponent, config, progress_queue)
    except Exception:
        _initialisation_error = traceback.format_exc()
        close()


def _task(task):
    if _initialisation_error:
        raise RuntimeError(_initialisation_error)
    from .advanced_search_evaluate import _search_factory
    seed, phase, group_id, deadline = task
    game, blueprint, opponent, config, progress_queue = _context
    return paired_group(game, blueprint, opponent, _search_factory, config,
        seed=seed, phase=phase, group_id=group_id, deadline=deadline,
        progress=lambda row: progress_queue.put(row))


class ProcessGroupRunner:
    """Bounded killable workers; termination also closes their Java bridges."""
    def __init__(self, checkpoint, assets, config, workers, seed):
        context = mp.get_context('spawn')
        self.progress = context.Queue()
        self.pool = context.Pool(workers, initializer=_initialize,
            initargs=(str(checkpoint), str(assets), config, self.progress))
        self.workers, self.seed = workers, seed
        self.progress_callback = None

    def set_progress_callback(self, callback):
        self.progress_callback = callback

    def collect(self, phase, count, deadline):
        started = time.monotonic()
        rows, pending, latest, next_id = [], {}, {}, 0
        def partial_rows(extra=None):
            records = {i: latest.get(i, dict(group_id=i, phase=phase, complete=False,
                legs=dict(search=[], baseline=[]), progress_unavailable=True)) for i in pending}
            if extra is not None: records[extra['group_id']] = extra
            return [records[i] for i in sorted(records)]
        while (next_id < count or pending) and time.monotonic() < deadline:
            while next_id < count and len(pending) < self.workers:
                pending[next_id] = self.pool.apply_async(_task, ((self.seed, phase, next_id, deadline),))
                next_id += 1
            while True:
                try: row = self.progress.get_nowait()
                except Empty: break
                if row['phase'] == phase and row['group_id'] in pending:
                    latest[row['group_id']] = row
                    if self.progress_callback: self.progress_callback('leg_progress', row)
            ready = [i for i, value in pending.items() if value.ready()]
            for group_id in ready:
                try: row = pending[group_id].get()
                except Exception:
                    return dict(rows=rows, partial=partial_rows(), seconds=time.monotonic()-started,
                                error=traceback.format_exc())
                pending.pop(group_id); latest.pop(group_id, None)
                if not row['complete']:
                    return dict(rows=rows, partial=partial_rows(row), seconds=time.monotonic()-started)
                rows.append(row)
                if self.progress_callback: self.progress_callback('group_complete', row)
            if not ready: time.sleep(min(.01, max(0, deadline-time.monotonic())))
        return dict(rows=sorted(rows, key=lambda r: r['group_id']),
                    partial=partial_rows(), seconds=time.monotonic()-started)

    def close(self):
        if getattr(self, 'closed', False): return
        self.closed = True
        self.pool.terminate(); self.pool.join()
        self.progress.close(); self.progress.cancel_join_thread()


def _save_phase(output, phase, collection, alpha):
    rows, partial = collection['rows'], collection.get('partial', [])
    if any(row['phase'] != phase for row in rows+partial):
        raise ValueError('Collection contains rows from the wrong phase')
    identities = [row['group_id'] for row in rows+partial]
    if len(identities) != len(set(identities)):
        raise ValueError('Complete and partial groups must have distinct identities')
    summary = summarize_groups(rows, alpha=alpha, complete=False)
    summary.update(seconds=collection['seconds'], partial_groups=partial,
                   error=collection.get('error'))
    _write_json(output/(phase+'.json'), summary)
    with (output/(phase+'.jsonl')).open('x') as handle:
        for row in rows+partial: handle.write(json.dumps(row, allow_nan=False)+'\n')
    return summary


def render(report, output):
    confidence = 100*(1-report['alpha_per_endpoint'])
    lines = ['# Wide P320 advanced search against Fell Omen 2', '',
        'Status: '+report['status'], '',
        f'Both primary intervals are {confidence:g}%; baseline is descriptive at 95%.',
        'Positive absolute scores mean winning against FO2; positive delta means search improves on baseline. The sample was fixed before play; there is no pilot.', '',
        '| Endpoint | bb/100 | Interval | Conclusion |', '|---|---:|---|---|']
    for key, result in report.get('results', {}).items():
        lo, hi = result['interval']
        lines.append(f'| {key} | {result["bb_per_100"]:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {result["conclusion"]} |')
    lines.extend(['', f'Complete groups: {report["completed_groups"]:,}; hands: {report["completed_hands"]:,}.',
        'Joint success requires both primary lower bounds above zero.',
        'Same frozen policy and search configuration; FO2 is not used as the search range model.',
        'One saved policy. No training-seed uncertainty or full-game safety guarantee.'])
    (Path(output)/'comparison_report.md').write_text('\n'.join(lines)+'\n')


def evaluate_with_runner(runner, output, *, identity, config=None, source_metadata=None,
        seed=SEED, workers=1, groups=GROUPS, max_seconds=EVALUATION_SECONDS,
        alpha=.025, started=None, clock=time.monotonic):
    """One predeclared sample, no pilot, adaptive sizing or outcome stopping."""
    for name, value, minimum in (('groups', groups, 2), ('workers', workers, 1), ('seed', seed, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} must be an integer at least {minimum}')
    if not math.isfinite(max_seconds) or max_seconds <= 0 or not 0 < alpha < .5:
        raise ValueError('Invalid runtime or two-endpoint significance level')
    started = clock() if started is None else started
    deadline = started+max_seconds
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    plan = dict(label='FIXED_SAMPLE_NO_PILOT', selected=groups, planned_groups=groups,
        planned_hands=4*groups, hands_per_arm=2*groups, pilot_groups=0, pilot_excluded=False,
        sampling='fixed_sample_no_pilot', frozen_before_confirmation=True,
        no_significance_stopping=True, adaptive_sample_size=False, power_target=None,
        max_seconds=max_seconds, alpha_per_endpoint=alpha, family_alpha=2*alpha,
        planning='Predeclared sample chosen for the runtime budget using historical throughput; no guaranteed power for small effects')
    design = dict(identity=identity, search_config=config, source_metadata=source_metadata,
        primary=list(PRIMARY), alpha_per_endpoint=alpha, family_alpha=2*alpha,
        confidence=1-alpha, groups=groups, max_seconds=max_seconds,
        seed=seed, workers=workers, pilot_groups=0, pilot_excluded=False,
        sampling='fixed_sample_no_pilot', no_significance_stopping=True,
        observation='Four-hand independent deal group; two seat-swapped hands per arm',
        streams='Independent deal, two solver seeds and four seat-action streams; action uniforms shared across arms only within the same hero seat',
        inference='Fixed saved policy and predeclared sample; no training-seed uncertainty; incomplete samples descriptive only',
        opponent='Fell Omen 2, free-fold-to-check adaptation', opponent_beliefs='Unchanged frozen P320 blueprint')
    _write_json(output/'design.json', design)
    _write_json(output/'plan.json', plan)
    if hasattr(runner, 'set_progress_callback'):
        def progress(event, row):
            record = dict(event=event, elapsed_seconds=clock()-started, **row)
            _write_json(output/'progress.json', record)
            with (output/'progress.jsonl').open('a') as handle:
                handle.write(json.dumps(record, allow_nan=False)+'\n')
        runner.set_progress_callback(progress)
    report = dict(status='INCOMPLETE_TIME_LIMIT', identity=identity, source_metadata=source_metadata, seed=seed,
        search_config=config, plan=plan, planned_groups=groups, pilot_groups=0,
        pilot_excluded=False, sampling='fixed_sample_no_pilot', primary=list(PRIMARY),
        alpha_per_endpoint=alpha, missing_groups=groups)
    main = []
    try:
        confirm = runner.collect('confirmatory', groups, deadline)
        runner.close()
        if any(type(row['group_id']) is not int or not 0 <= row['group_id'] < groups
               for row in confirm['rows']+confirm.get('partial', [])):
            raise ValueError('Group identity outside the predeclared sample')
        report['confirmation'] = _save_phase(output, 'confirmatory', confirm, alpha)
        main = confirm['rows']
        report.update(missing_groups=groups-len(main), partial_groups=confirm.get('partial', []))
        report['status'] = ('EVALUATION_ERROR' if confirm.get('error') else
            'COMPLETE' if len(main) == groups and not confirm.get('partial') else 'INCOMPLETE_TIME_LIMIT')
        if confirm.get('error'): report['error'] = confirm['error']
    except Exception:
        report.update(status='EVALUATION_ERROR', error=traceback.format_exc())
    finally:
        runner.close()
        report.update(summarize_groups(main, alpha=alpha, complete=report['status'] == 'COMPLETE'))
        if report['status'] == 'COMPLETE' and not report['comparison_meaningful']:
            report['status'] = 'SEARCH_NEVER_APPLIED'
        report.update(elapsed_seconds=clock()-started, max_seconds=max_seconds,
            interpretation='Two formal endpoints if the fixed sample completes; no power guarantee or proof of general exploitability or transfer to other opponents')
        _write_json(output/'report.json', report)
        render(report, output)
    return report


def run_evaluation(checkpoint, assets, output, *, config=None, workers=WORKERS,
                   source_metadata=None, max_seconds=EVALUATION_SECONDS, replication=False):
    from .checkpointing import sha256_file
    from .fo2_setup import verify_build
    design = specification(replication=replication)
    verify_implementation()
    if config is None: config = design['search']
    if config != design['search'] or workers != WORKERS:
        raise ValueError('Production requires the unchanged search configuration and declared workers')
    if not math.isfinite(max_seconds) or not 0 < max_seconds <= EVALUATION_SECONDS:
        raise ValueError('Invalid evaluation budget')
    checkpoint = Path(checkpoint).resolve(strict=True)
    if sha256_file(checkpoint) != POLICY_SHA256:
        raise ValueError('Production requires the pinned Wide P320 policy')
    if Path(output).exists(): raise FileExistsError(output)
    build = verify_build(assets)
    started = time.monotonic()
    runner = ProcessGroupRunner(checkpoint, assets, config, workers, design['evaluation']['seed'])
    try:
        settings = {k:v for k,v in design['evaluation'].items() if k != 'max_seconds'}
        report = evaluate_with_runner(runner, output, identity=dict(sha256=POLICY_SHA256,
            checkpoint=str(checkpoint)), config=config, source_metadata=source_metadata,
            workers=workers, started=started, max_seconds=max_seconds, **settings)
    finally:
        runner.close()
    try:
        preserved = sha256_file(checkpoint) == POLICY_SHA256 and verify_build(assets) == build
    except Exception:
        preserved = False
        report['source_verification_error'] = traceback.format_exc()
    report.update(source_preserved=preserved, opponent_build=build)
    if not preserved:
        report.update(status='SOURCE_CHANGED', joint_success=False)
        for result in report.get('results', {}).values():
            result.update(confirmatory=False, conclusion='invalid_source_changed')
    _write_json(Path(output)/'report.json', report); render(report, output)
    if not preserved: raise RuntimeError('Frozen policy or FO2 assets changed')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--source-metadata', type=Path)
    parser.add_argument('--replication', action='store_true')
    parser.add_argument('--workers', type=int, default=WORKERS)
    parser.add_argument('--max-seconds', type=float, default=EVALUATION_SECONDS)
    args = vars(parser.parse_args(argv))
    for key in ('config', 'source_metadata'):
        if args[key] is not None: args[key] = json.loads(args[key].read_text())
    report = run_evaluation(**args)
    print(json.dumps({key:report[key] for key in ('status', 'results', 'completed_groups', 'elapsed_seconds')}, indent=2))
    if report['status'] != 'COMPLETE': raise SystemExit(1)


if __name__ == '__main__':
    main()
