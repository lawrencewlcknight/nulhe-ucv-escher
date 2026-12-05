"""Run the frozen P128 confirmation, with a locked sample and excluded pilot."""
import argparse
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np

from .checkpointing import sha256_file
from .p104_supervision import results
from .target_precision_audit import initialise, check, collect_task
from . import target_precision_audit as worker
from .target_precision_exact import run as exact_run
from .precision_confirmation_protocol import specification
from .precision_confirmation_positions import select_positions, analyse
from .precision_confirmation_statistics import summarise, aggregate, decision, forecast
from .train import write_json


def analyse_task(task):
    position, options, output, replicas = task
    check()
    report, arrays = analyse(worker._RUNTIME, position, check=check, **options)
    path = Path(output)/(position['id']+'.npz')
    # Atomic publication prevents periodic upload of a partial compressed file.
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)
    report['artifact_sha256'] = sha256_file(path)
    report['statistics'], draws, report['mean_uncertainty'] = summarise(report, arrays, replicas)
    write_json(path.with_suffix('.json'), report)
    return report, draws


def render_report(report):
    lines = ['# P128 target-precision confirmation', '', report['status'], '',
             report.get('decision', {}).get('conclusion', report.get('reason', '')), '']
    if report['status'] == 'COMPLETE':
        lines += ['| Scope | Positions / groups | Efficiency gain | 95% interval | Mean equivalence |',
                  '|---|---:|---:|---:|---|']
        for name, row in [('Overall', report['assessment']), ('Turn', report['by_street']['4']), ('River', report['by_street']['5'])]:
            if row['estimable']:
                lo, hi = row['interval95']
                lines.append(f"| {name} | {row['positions']} / {row['components']} | {100*row['reduction']:.1f}% | {100*lo:.1f}% to {100*hi:.1f}% | {row['means_resolved']} |")
            else:
                lines.append(f"| {name} | {row['positions']} / {row['components']} | Not estimable | — | Unresolved |")
        failed = ', '.join(report['decision']['failed_checks']) or 'none'
        lines += ['', 'Failed checks: '+failed+'.', '']
    lines += ['No network fitting, replay changes, policy exports or playing-strength evaluation.',
              'summary.json contains separate variance, CPU, timing-order, mean-equivalence and source-integrity results.']
    return '\n'.join(lines)+'\n'


def run(state, policy, output, workers=8, max_seconds=5.5*3600, smoke=False):
    state, policy, output = map(Path, (state, policy, output))
    if workers < 1 or not np.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('Invalid runtime budget')
    for source in (state.resolve(), policy.resolve()):
        if source == output.resolve() or source in output.resolve().parents or output.resolve() in source.parents:
            raise ValueError('Output overlaps source')
    output.mkdir(parents=True, exist_ok=False)
    for name in ('pilot', 'positions'):
        (output/name).mkdir()
    config = specification(smoke)
    report = dict(status='RUNNING', eligible_for_strength_followup=False, **config)
    write_json(output/'protocol.json', config)
    before = {p: sha256_file(p) for p in state.rglob('*') if p.is_file()}
    before[policy] = sha256_file(policy)
    started = time.monotonic(); deadline = started+max_seconds
    pool, reports, replicas = None, [], {}
    try:
        report['exact'] = exact_run(output/'exact.json', min(300, max_seconds))
        pool = mp.get_context('spawn').Pool(workers, initializer=initialise,
            initargs=(state, policy, smoke, deadline))
        n, start = config['trajectories'], config['trajectory_start']
        rows = []
        tasks = [(start+i, min(64, n-i)) for i in range(0, n, 64)]
        for batch in results(pool, collect_task, tasks, deadline):
            rows.extend(batch)
        panel = select_positions(rows, config)
        write_json(output/'panel.json', panel)
        if panel['status'] != 'COMPLETE':
            raise RuntimeError('Insufficient outcome-blind coverage; targets were not measured')
        pilots = [p for p in panel['positions'] if p['partition'] == 'pilot']
        positions = [p for p in panel['positions'] if p['partition'] == 'assessment']
        options = dict(hidden=config['pilot_hidden'], repeats=config['pilot_repeats'],
                       reference_samples=config['pilot_reference_samples'], pilot=True)
        tasks = [(p, options, output/'pilot', config['bootstrap_replicas']) for p in pilots]
        pilot_reports = [r for r, _ in results(pool, analyse_task, tasks, deadline)]
        projection = forecast(pilot_reports, positions, config, workers)
        write_json(output/'runtime_projection.json', projection)
        write_json(output/'pilot_summary.json', dict(positions=sorted(pilot_reports, key=lambda r: r['id']),
                                                   excluded_from_confirmation=True))
        if not smoke and projection['conservative_wall_seconds'] > deadline-time.monotonic():
            raise TimeoutError('Full locked sample exceeds remaining budget; no sample reduction')
        lock = dict(protocol=config['protocol'], arms=config['arms'],
            sample={k: config[k] for k in ('assessment_positions', 'hidden', 'repeats', 'reference_samples')},
            panel_sha256=sha256_file(output/'panel.json'), protocol_sha256=sha256_file(output/'protocol.json'),
            pilot_excluded=True, adaptive_sample_selection=False, candidate_selection=False,
            projected_seconds=projection['conservative_wall_seconds'])
        write_json(output/'confirmation_lock.json', lock)
        options = {k: config[k] for k in ('hidden', 'repeats', 'reference_samples')}
        tasks = [(p, options, output/'positions', config['bootstrap_replicas']) for p in positions]
        for r, draws in results(pool, analyse_task, tasks, deadline):
            reports.append(r); replicas[r['id']] = draws
            write_json(output/'progress.json', dict(completed=len(reports), total=len(positions), phase='confirmation'))
        reports.sort(key=lambda r: r['id'])
        primary = aggregate(reports, replicas, config['bootstrap'])
        streets = {str(s): aggregate([r for r in reports if len(r['position']['board']) == s], replicas,
                                     config['bootstrap']) for s in (4, 5)}
        verdict = decision(primary, streets, config)
        report.update(status='COMPLETE', assessment=primary, by_street=streets, decision=verdict,
            eligible_for_strength_followup=verdict['eligible_for_strength_followup'],
            runtime_projection=projection, confirmation_lock=lock,
            source_policy_sha256=sha256_file(policy), source_manifest_sha256=sha256_file(state/'manifest.json'))
    except BaseException as exc:
        report.update(status='INCOMPLETE', reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if pool:
            pool.terminate(); pool.join()
        preserved = all(p.exists() and sha256_file(p) == value for p, value in before.items())
        report.update(source_preserved=preserved, elapsed_seconds=time.monotonic()-started,
                      positions=sorted(reports, key=lambda r: r['id']))
        if not preserved:
            report.update(status='FAILED_SOURCE_INTEGRITY', eligible_for_strength_followup=False)
        write_json(output/'summary.json', report)
        (output/'report.md').write_text(render_report(report))
    if not report['source_preserved']:
        raise RuntimeError('Source changed')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('state', 'policy', 'output'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--max-seconds', type=float, default=5.5*3600)
    parser.add_argument('--smoke', action='store_true')
    run(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
