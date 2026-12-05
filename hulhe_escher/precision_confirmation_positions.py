"""Fresh encounter sample, analytical-unit clustering and matched-hand references."""
from collections import defaultdict
import time
import numpy as np

from .strategic_audit.library import digest, canonical_board
from .supervision_runtime import conditional_ranges, exact_river_q
from .precision_confirmation_protocol import SEED, ARMS


def rng_for(*parts):
    return np.random.default_rng(np.random.SeedSequence([SEED, *map(int, parts)]))


def keys(row):
    return (('flop', canonical_board(row['board'][:3])),
            ('board', canonical_board(row['board'])), ('deal', row['trajectory']))


def connect(rows):
    """Cluster the actual analytical units, never via unmeasured encounter rows.

    A discarded encounter is not a replicate or a bridge between independent
    sampled deals. All observed shared flop/full-board suit orbits and complete
    deals are nevertheless kept together, including transitive connections.
    """
    parent = list(range(len(rows)))
    seen = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        for key in keys(row):
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    result = [dict(row) for row in rows]
    for ids in groups.values():
        identity = digest(sorted({k for i in ids for k in keys(rows[i])}, key=str))
        for i in ids:
            result[i]['component'] = identity
    return result


def select_positions(rows, config):
    """Uniform encounter sampling within street/seat; fail closed on coverage.

    No retries to obtain favourable outcomes or group composition. Pilot key
    exclusions define the assessment sampling frame before assessment selection.
    Inverse inclusion weights N/n retain encounter mass within that frame.
    """
    rows = sorted((r for r in rows if len(r['board']) in (4, 5)), key=lambda r: r['id'])
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate encounter IDs')
    selected, shortages, frames = [], {}, {}
    protected = set()
    for part, count in [('pilot', config['pilot_positions']),
                        ('assessment', config['assessment_positions'])]:
        if count % 4:
            raise ValueError('Positions must balance both streets and seats')
        n = count // 4
        # Freeze exclusions once for the whole partition, not seat by seat.
        candidates = [r for r in rows if not protected.intersection(keys(r))]
        for street in (4, 5):
            for hero in (0, 1):
                cell = [r for r in candidates if len(r['board']) == street and r['hero'] == hero]
                cell.sort(key=lambda r: digest([SEED, part, r['id']]))
                label = f'{part}/{street}/{hero}'
                frames[label] = len(cell)
                if len(cell) < n:
                    shortages[label] = dict(wanted=n, available=len(cell))
                for row in cell[:n]:
                    selected.append(dict(row, partition=part,
                        priority=digest([SEED, part, row['id']]),
                        encounter_weight=len(cell)/min(n, len(cell)),
                        stratum_encounters=len(cell)))
        if part == 'pilot':
            protected = {key for row in selected for key in keys(row)}
    selected = connect(selected)
    assessment = [r for r in selected if r['partition'] == 'assessment']
    counts = {'overall': len({r['component'] for r in assessment})}
    counts.update({str(s): len({r['component'] for r in assessment if len(r['board']) == s})
                   for s in (4, 5)})
    coverage = (counts['overall'] >= config['minimum_components'] and
                all(counts[str(s)] >= config['minimum_components_per_street'] for s in (4, 5)))
    partitions = defaultdict(set)
    for row in selected:
        partitions[row['component']].add(row['partition'])
    if any(len(parts) != 1 for parts in partitions.values()):
        raise AssertionError('Pilot and confirmation share a component')
    return dict(status='COMPLETE' if coverage and not shortages else 'INCOMPLETE_COVERAGE',
        positions=selected, components=counts, shortages=shortages, strata=frames,
        observed=len(rows), excluded_pilot_keys=len(protected),
        sampling='Independent bottom-k encounter hashes by street/seat after pilot exclusions; N/n inverse inclusion weights.',
        clustering='Connected flop/full-board suit orbits and whole deals among all selected analytical units.',
        scope='Frozen production encounter distribution conditional on pilot-key exclusions; not uniform poker positions.',
        coverage_checked_before_targets=True, selection_retries=0)


def matched_reference(runtime, roots, ids, weights, position, samples, tag, check):
    """Reference streams are independent of targets, conditional on common hands."""
    started = time.process_time()
    hero = position['hero']
    legal = np.asarray(roots[0].legal_actions_mask(), bool)
    policy = runtime.policy(roots[0])
    transform = np.eye(3)-policy[:, None]
    transform[:, ~legal] = 0
    if len(position['board']) == 5:
        q = exact_river_q(runtime, roots, hero, check)
        reference = q[ids] @ transform
        within = np.zeros_like(reference)
        exact_mean = (weights @ q @ transform).tolist()
        count = 0
    else:
        if samples % len(ids) or samples // len(ids) < 2:
            raise ValueError('Turn reference requires >=2 independent continuations per hidden draw')
        count = samples // len(ids)
        raw = np.zeros((len(ids), count, 3))
        for h, index in enumerate(ids):
            for r in range(count):
                for action in np.flatnonzero(legal):
                    check()
                    raw[h, r, action] = runtime.direct(roots[int(index)].child(int(action)), hero,
                                                      rng_for(30, tag, h, r), check)
        raw = raw @ transform
        reference, within = raw.mean(axis=1), raw.var(axis=1, ddof=1)
        exact_mean = None
    return reference, within, dict(exact=len(position['board']) == 5,
        reference_samples=0 if count == 0 else samples, repeats_per_hidden=count,
        exact_posterior_advantage=exact_mean, cpu_seconds=time.process_time()-started,
        independent_of_target_streams=True,
        scope='Same hidden-hand draw; independent terminal-rollout reference streams on turn, exhaustive betting tree on river.')


def analyse(runtime, position, *, hidden, repeats, reference_samples, check=lambda: None, pilot=False):
    if hidden < 2 or repeats < 2 or repeats % 2:
        raise ValueError('Need >=2 hidden draws and positive even continuation repeats')
    started = time.process_time()
    tag = int(digest([SEED, position['id'], pilot])[:8], 16)
    hero = position['hero']
    _, roots, weights, range_report = conditional_ranges(runtime, position, check)
    range_cpu = time.process_time()-started
    ids = rng_for(20, tag).choice(len(roots), hidden, p=weights[0])
    reference, ref_within, ref_report = matched_reference(
        runtime, roots, ids, weights[0], position, reference_samples, tag, check)
    arrays = dict(hand_ids=ids, reference_by_hand=reference, reference_within=ref_within,
                  range_weights=weights[0])
    for arm in ARMS:
        arrays[arm] = np.zeros((2, hidden, repeats, 3))
        arrays[arm+'_cpu'] = np.zeros((2, hidden, repeats))
    # Both estimators start after an equal, untimed warm-up. Every timed target
    # receives a fresh state clone inside target(), retaining production caching.
    warm_start = time.process_time()
    for fold in (0, 1):
        for arm in ARMS:
            runtime.target(roots[int(ids[0])], hero, fold, rng_for(21, tag, fold), arm, check)
    warm_cpu = time.process_time()-warm_start
    sample_start = time.process_time()
    for fold in (0, 1):
        for h, index in enumerate(ids):
            for r in range(repeats):
                order = ARMS if (fold+h+r) % 2 == 0 else ARMS[::-1]
                for arm in order:
                    check()
                    tick = time.process_time()
                    target = runtime.target(roots[int(index)], hero, fold,
                                            rng_for(22, tag, fold, h, r), arm, check)
                    arrays[arm+'_cpu'][fold, h, r] = time.process_time()-tick
                    arrays[arm][fold, h, r] = target
    report = dict(id=position['id'], position=position, arms=list(ARMS), pilot=pilot,
        hidden=hidden, repeats=repeats, bb_scale=runtime.bb_scale,
        legal_mask=roots[0].legal_actions_mask(), range=range_report, reference=ref_report,
        stage_cpu_seconds=dict(ranges=range_cpu, reference=ref_report['cpu_seconds'],
                               warmup=warm_cpu, sampling=time.process_time()-sample_start),
        total_cpu_seconds=time.process_time()-started,
        timing_order_counts=dict(AB=hidden*repeats, BA=hidden*repeats),
        target='Opponent-strategy-reach posterior under frozen instantaneous policies; not a correction to historical replay reach weights.')
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise FloatingPointError('Nonfinite confirmation measurements')
    return report, arrays
