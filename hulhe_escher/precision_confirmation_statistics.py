"""Paired hidden-block and board/deal-cluster uncertainty for confirmation."""
from collections import defaultdict
from statistics import NormalDist
import numpy as np

from .precision_confirmation_positions import rng_for
from .precision_confirmation_protocol import ARMS

MEAN_Z = NormalDist().inv_cdf(1-.05/(2*18))


def block_statistics(report, arrays):
    """Sufficient statistics avoid rescanning all repeats for every bootstrap."""
    scale = report['bb_scale']
    blocks = {'reference': arrays['reference_by_hand']*scale}
    for arm in ARMS:
        data = arrays[arm]*scale
        blocks[arm] = dict(mean=data.mean(axis=2), within=data.var(axis=2, ddof=1),
                           cpu=arrays[arm+'_cpu'].mean(axis=2))
    return blocks


def measure(blocks, arm, mask, repeats, ids=None):
    b = blocks[arm]
    if ids is None:
        ids = np.arange(b['mean'].shape[1])
    means, within, cost = b['mean'][:, ids], b['within'][:, ids].mean(axis=1), b['cpu'][:, ids]
    between_raw = means.var(axis=1, ddof=1)-within/repeats
    total = within+np.maximum(between_raw, 0)
    score = np.mean(total[:, mask].sum(axis=1)*cost.mean(axis=1))
    mean = means.mean(axis=(0, 1))
    error = (means.mean(axis=0)-blocks['reference'][ids]).mean(axis=0)
    return np.r_[score, mean, error], within.mean(axis=0), between_raw.mean(axis=0), total.mean(axis=0)


def summarise(report, arrays, replicas=512):
    blocks = block_statistics(report, arrays)
    mask = np.asarray(report['legal_mask'], bool)
    hidden, repeats = report['hidden'], report['repeats']
    stats, samples = {}, {arm: [] for arm in ARMS}
    order = (np.indices((2, hidden, repeats)).sum(axis=0) % 2) == 0
    for arm in ARMS:
        point, within, between, total = measure(blocks, arm, mask, repeats)
        error_blocks = blocks[arm]['mean'].mean(axis=0)-blocks['reference']
        first = order if arm == 'current' else ~order
        cpu = arrays[arm+'_cpu']
        stats[arm] = dict(variance_times_cpu_bb2_seconds=float(point[0]),
            mean_bb=point[1:4].tolist(), reference_error_bb=point[4:7].tolist(),
            reference_error_se_bb=(error_blocks.std(axis=0, ddof=1)/np.sqrt(hidden)).tolist(),
            cpu_seconds_per_target=float(cpu.mean()),
            cpu_when_first=float(cpu[first].mean()), cpu_when_second=float(cpu[~first].mean()),
            within_hidden_variance_bb2=within.tolist(), between_hidden_variance_raw_bb2=between.tolist(),
            total_variance_bb2=total.tolist(), legal_variance_bb2=float(total[mask].sum()))
    delta = blocks['combined']['mean'].mean(axis=0)-blocks['current']['mean'].mean(axis=0)
    uncertainty = dict(paired_mean_variance_bb2=(delta.var(axis=0, ddof=1)/hidden).tolist(),
        candidate_reference_mean_variance_bb2=((blocks['combined']['mean'].mean(axis=0)-blocks['reference'])
                                               .var(axis=0, ddof=1)/hidden).tolist())
    rng = rng_for(40, int(report['position']['priority'][:8], 16))
    for _ in range(replicas):
        ids = rng.integers(hidden, size=hidden)
        for arm in ARMS:
            samples[arm].append(measure(blocks, arm, mask, repeats, ids)[0])
    return stats, {arm: np.asarray(values) for arm, values in samples.items()}, uncertainty


def aggregate(reports, replicas, bootstrap=4000):
    if not reports or any(r['position']['partition'] != 'assessment' for r in reports):
        raise ValueError('Only untouched assessment positions may enter confirmation')
    reports = sorted(reports, key=lambda r: r['id'])
    weights = np.array([r['position']['encounter_weight'] for r in reports], float)
    weights /= weights.sum()
    points = np.array([[r['statistics'][arm]['variance_times_cpu_bb2_seconds'] for arm in ARMS] for r in reports])
    means = np.array([np.r_[np.array(r['statistics']['combined']['mean_bb'])-r['statistics']['current']['mean_bb'],
                            r['statistics']['combined']['reference_error_bb']] for r in reports])
    clusters = defaultdict(list)
    for i, r in enumerate(reports):
        clusters[r['position']['component']].append(i)
    keys = sorted(clusters)
    rng = rng_for(41, len(reports))
    draws = []
    for _ in range(bootstrap):
        ids = [i for k in rng.choice(keys, len(keys)) for i in clusters[k]]
        ww = weights[ids]; ww /= ww.sum()
        # Duplicated copies of the same cluster share one hidden-block draw.
        chosen = {i: int(rng.integers(len(replicas[reports[i]['id']]['current']))) for i in set(ids)}
        rows = []
        for i in ids:
            item = replicas[reports[i]['id']]
            a, b = item['current'][chosen[i]], item['combined'][chosen[i]]
            rows.append(np.r_[a[0], b[0], b[1:4]-a[1:4], b[4:7]])
        draws.append(ww @ np.asarray(rows))
    draws = np.asarray(draws)
    score = weights @ points
    valid = draws[:, 0] > 0
    if score[0] <= 0 or not valid.all():
        return dict(estimable=False, components=len(keys), positions=len(reports),
                    reason='Zero baseline variance in point estimate or bootstrap; no ratio conclusion.')
    reduction = 1-draws[:, 1]/draws[:, 0]
    center = weights @ means
    se = draws[:, 2:].std(axis=0, ddof=1)
    intervals = np.stack([center-MEAN_Z*se, center+MEAN_Z*se], axis=1)
    arm_stats = {}
    for arm in ARMS:
        arm_stats[arm] = {key: float(weights @ np.array([r['statistics'][arm][key] for r in reports]))
                         for key in ('legal_variance_bb2', 'cpu_seconds_per_target', 'cpu_when_first', 'cpu_when_second')}
    group_weights = np.array([weights[clusters[k]].sum() for k in keys])
    return dict(estimable=True, positions=len(reports), components=len(keys),
        effective_weighted_components=float(1/(group_weights @ group_weights)),
        reduction=float(1-score[1]/score[0]), interval95=np.quantile(reduction, [.025, .975]).tolist(),
        variance_times_cpu_bb2_seconds=score.tolist(), arms=arm_stats,
        paired_mean_difference_bb=center[:3].tolist(), reference_error_bb=center[3:].tolist(),
        simultaneous_mean_intervals_bb=intervals.tolist(), means_resolved=bool(np.max(np.abs(intervals)) <= .05),
        mean_interval_order=['combined-current/fold', 'combined-current/call', 'combined-current/raise',
                             'combined-reference/fold', 'combined-reference/call', 'combined-reference/raise'],
        uncertainty='Paired board/deal-cluster bootstrap then common hidden blocks, retaining folds and repetitions together; matched independent references included in each block.',
        multiplicity='Bonferroni normal intervals across 18 mean checks: six coordinates for overall/turn/river.',
        caveat='Conditional on frozen P128 and the encounter sampling frame. Cluster plus within-block bootstrap is conservative; CPU microtiming remains machine-dependent.')


def decision(primary, streets, config):
    rules = config['decision']
    checks = dict(production_run=not config['smoke'], estimable=primary['estimable'],
        overall_coverage=primary['components'] >= config['minimum_components'],
        street_coverage=all(s['components'] >= config['minimum_components_per_street'] for s in streets.values()),
        material_reduction=primary.get('reduction', -1) >= rules['minimum_reduction'],
        positive_lower_bound=primary.get('interval95', [-1])[0] > 0,
        overall_mean_equivalence=primary.get('means_resolved', False),
        street_mean_equivalence=all(s.get('means_resolved', False) for s in streets.values()),
        no_material_street_regression=all(s.get('reduction', -1) >= -rules['maximum_street_regression'] for s in streets.values()))
    return dict(eligible_for_strength_followup=all(checks.values()), checks=checks,
        failed_checks=[k for k, v in checks.items() if not v],
        conclusion=('Supports a separate short matched training comparison; does not establish playing strength.'
                    if all(checks.values()) else 'No qualifying confirmation. Unresolved mean intervals are inconclusive, not proof of bias.'))


def forecast(pilots, positions, config, workers):
    """Planning only; no budget or candidate selection from pilot estimates."""
    by_street = {}
    for street in (4, 5):
        estimates = []
        for row in pilots:
            if len(row['position']['board']) != street:
                continue
            times = row['stage_cpu_seconds']
            sample_scale = config['hidden']*config['repeats']/(row['hidden']*row['repeats'])
            ref_scale = 1 if street == 5 else config['reference_samples']/row['reference']['reference_samples']
            estimates.append(times['ranges']+times['warmup']+times['reference']*ref_scale+times['sampling']*sample_scale)
        if not estimates:
            raise ValueError('Pilot must cover both streets')
        by_street[str(street)] = max(estimates)
    cpu = sum(by_street[str(len(p['board']))] for p in positions)
    precision = {}
    for scope in ('overall', '4', '5'):
        cells = [(s, h) for s in (4, 5) for h in (0, 1) if scope == 'overall' or str(s) == scope]
        masses = np.array([sum(p['encounter_weight'] for p in positions if (len(p['board']), p['hero']) == cell) for cell in cells])
        masses /= masses.sum()
        variance = np.zeros(6)
        for mass, cell in zip(masses, cells):
            rows = [r for r in pilots if (len(r['position']['board']), r['position']['hero']) == cell]
            n = sum((len(p['board']), p['hero']) == cell for p in positions)
            # Deliberately do not assume extra repeats remove between-hand variation.
            vv = [np.r_[r['mean_uncertainty']['paired_mean_variance_bb2'],
                        r['mean_uncertainty']['candidate_reference_mean_variance_bb2']]
                  * r['hidden']/config['hidden'] for r in rows]
            variance += mass**2*np.mean(vv, axis=0)/n
        precision[scope] = (MEAN_Z*np.sqrt(variance)).tolist()
    return dict(estimated_cpu_seconds=cpu, conservative_wall_seconds=1.5*cpu/workers+300,
        by_street_cpu_seconds=by_street, approximate_mean_half_widths_bb=precision,
        precision_caveat='Excluded-pilot approximation assumes independent positions, zero true discrepancy and representative variances; not a power guarantee. Final inference clusters positions.',
        sample_reduction_allowed=False, early_success_allowed=False)
