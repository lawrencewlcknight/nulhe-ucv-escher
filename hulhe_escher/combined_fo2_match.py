"""Run the eight-thread Combined agent without waiting for matched control scores.

Keep the assessed search implementation and the modules bound into the active
Range/DCFR preparation unchanged. Only the match allocation and reporting differ.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
import gzip
import json
import multiprocessing as mp
from pathlib import Path
from statistics import median
import time
import traceback

import torch

from . import combined_engineering as eng, combined_fo2_cloud as original
from . import combined_fo2_evaluate as match
from .advanced_fo2_cloud import storage, prepare_source, verify_inputs
from .advanced_fo2_protocol import (DEFAULT_BUCKET, ORIGINAL_EVALUATION, ORIGINAL_URI,
                                    REPLICATION_SEED, source_spec)
from .advanced_fo2_replication import verify_opponent
from .checkpointing import sha256_file
from .combined_checks import preflight
from .combined_search import CombinedSearchConfig
from .evaluation_stats import estimate
from .fo2_setup import prepare as prepare_fo2, verify_build, bridge_fingerprint
from .train import write_json

ASSESSMENT = 'hulhe-p320-combined-threads-20261230-104520'
ASSESSMENT_SHA256 = '4a51fbf2c0f4b3796d7d4004c0a5779c430277b4d2d92a1b1ab393ed2aa457a5'
THREADS = 8
WORKERS = eng.CPUS // THREADS
GROUPS = 2000
MACHINE_MEMORY_MIB = {eng.MACHINE: 180000, 'c4-highcpu-48': 90000}
PREFIX = original.PREFIX


def design(stage, run_name, assessment_run=None, control_run=None, resume_from=None, machine=None):
    machine = eng.MACHINE if machine is None else machine
    if machine not in MACHINE_MEMORY_MIB:
        raise ValueError('Expected a supported 48-vCPU C4 machine')
    if stage == 'assessment':
        if machine != eng.MACHINE:
            raise ValueError('Reproduce the engineering assessment on its original machine')
        return dict(original.design(stage, run_name, assessment_run, control_run, resume_from),
                    machine=machine)
    if stage != 'match':
        raise ValueError('Unknown Combined Search stage')
    assessment_run = ASSESSMENT if assessment_run is None else assessment_run
    if assessment_run != ASSESSMENT:
        raise ValueError('The eight-thread match is bound to '+ASSESSMENT)
    uri = original._run(run_name, PREFIX['match'])
    assessment = original._run(assessment_run, PREFIX['assessment'])
    refs = {'assessment.json': assessment+'/report.json',
            'assessment_status.json': assessment+'/cloud_status.json',
            'opponent.json': ORIGINAL_URI+'/evaluation/report.json'}
    if control_run is not None:
        # Use the original complete four-hand journal checks whenever available.
        paired = original.design(stage, run_name, assessment_run, control_run)
        refs.update(paired['references'])
    if resume_from is not None:
        if resume_from == run_name:
            raise ValueError('Use a new resume prefix')
        refs['resume.json.gz'] = original._run(resume_from, PREFIX['match'])+'/progress.json.gz'
    inputs = {k: dict(uri=ORIGINAL_URI+'/inputs/'+k, sha256=v['sha256'])
              for k, v in source_spec()['files'].items()}
    return dict(stage=stage, run_name=run_name, output_uri=uri, protocol=eng.MATCH,
                identity=eng.identity(), policy_inputs=inputs, training=False,
                assessment_run=assessment_run, assessment_sha256=ASSESSMENT_SHA256,
                control_run=control_run, resume_from=resume_from, references=refs,
                machine=machine, threads=THREADS, workers=WORKERS, engineering_selection=12, thread_override=True,
                search=asdict(CombinedSearchConfig(solver_threads=THREADS)),
                groups=GROUPS, seed=REPLICATION_SEED, scored_hands=2*GROUPS,
                controls_pending=control_run is None, matched_hands=6*GROUPS if control_run else None,
                primary=list(match.PRIMARY), alpha_per_primary=.025,
                stopping='All predeclared deal IDs, no outcome or elapsed time stopping.')


def _json(path):
    return json.loads(path.read_text())


def _allocation(plan, folder):
    path = folder/'assessment.json'
    if (plan['assessment_run'] != ASSESSMENT or sha256_file(path) != ASSESSMENT_SHA256
            or plan['threads'] != THREADS or plan['workers'] != WORKERS or plan['groups'] != GROUPS):
        raise ValueError('Expected the assessed eight-thread Combined Search configuration')
    status = _json(folder/'assessment_status.json')
    report = _json(path)
    selected = eng.qualified_threads(report)
    layout = report['layouts'][str(THREADS)]
    if (status.get('protocol') != eng.ASSESSMENT or status.get('status') != 'COMPLETE'
            or status.get('output_uri') != DEFAULT_BUCKET+'/'+ASSESSMENT
            or status.get('source_preserved') is not True
            or status.get('report_sha256') != ASSESSMENT_SHA256
            or status.get('selected_threads') != selected or selected != plan['engineering_selection']
            or layout['workers'] != WORKERS or layout['fallbacks']):
        raise ValueError('Incomplete or inconsistent eight-thread assessment')
    # Project from the tested layout, not the automatically selected 12-thread arm.
    seconds = sum(count * median(r['seconds'] for r in report['records']
                                 if r['threads'] == THREADS and r['street'] == street)
                  for street, count in ((2, 15315), (3, 12472)))
    return dict(selected_threads=selected, threads=THREADS, workers=WORKERS,
                assessment_machine=eng.MACHINE, machine=plan['machine'],
                threshold=eng.THRESHOLD, measured_ratios=layout['ratios'],
                eligible=layout['eligible'], thread_override=True,
                projected_search_hours=seconds*GROUPS/(3600*WORKERS*10000))


def validate_references(plan, folder):
    allocation = _allocation(plan, folder)
    if sha256_file(folder/'opponent.json') != ORIGINAL_EVALUATION['report.json']:
        raise ValueError('Wrong original FO2 opponent record')
    build = _json(folder/'opponent.json')['opponent_build']
    if build['fingerprint'] != bridge_fingerprint():
        raise ValueError('Unexpected FO2 bridge')
    controls = None
    if plan['control_run'] is not None:
        paired = original.design('match', plan['run_name'], plan['assessment_run'], plan['control_run'])
        _, controls, _ = original.validate_references(paired, folder)
        verify_opponent(build, controls.opponent_build)
    binding = dict(protocol=plan['protocol'], identity=plan['identity'], seed=plan['seed'],
                   groups=plan['groups'], threads=THREADS, workers=WORKERS, allocation=allocation,
                   search=plan['search'], control_run=plan['control_run'],
                   references={k:sha256_file(folder/k) for k in plan['references'] if k!='resume.json.gz'})
    rows = []
    if plan['resume_from']:
        with gzip.open(folder/'resume.json.gz','rt') as stream:
            saved = json.load(stream)
        if saved['binding'] != binding or saved['run_name'] != plan['resume_from']:
            raise ValueError('Resume journal belongs to a different experiment')
        rows = saved['rows']
        validate_sample(rows)
    return binding, controls, rows


def validate_sample(rows, *, complete=False):
    """Retain the archived row checks, but restrict this match to its first 2,000 IDs."""
    seen = match.validate_rows(rows)
    if any(i >= GROUPS for i in seen) or (complete and len(seen) != GROUPS):
        raise ValueError('Combined deals outside the planned sample or incomplete')
    return seen


def collect(checkpoint, assets, rows, save):
    """Schedule only this sample using the assessment-pinned worker and solver."""
    done = validate_sample(rows)
    if len(done) == GROUPS:
        return
    missing = iter(i for i in range(GROUPS) if i not in done)
    ctx = mp.get_context('spawn')
    allocations = ctx.Queue()
    saved_at, saved_n = time.monotonic(), len(rows)
    try:
        for cpus in eng.allocate_cpu_sets(WORKERS, THREADS):
            allocations.put(cpus)
        with ProcessPoolExecutor(WORKERS, mp_context=ctx, initializer=match._init,
                                 initargs=(checkpoint, assets, allocations)) as pool:
            pending = {}
            while True:
                while len(pending) < WORKERS:
                    group = next(missing, None)
                    if group is None:
                        break
                    pending[pool.submit(match._task, group)] = group
                if not pending:
                    break
                ready, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                for task in ready:
                    row = task.result()
                    if row['group_id'] != pending.pop(task):
                        raise RuntimeError('Worker returned a different deal')
                    validate_sample([row])
                    rows.append(row)
                if len(rows) > saved_n and (not saved_n or len(rows)-saved_n >= 50
                                           or time.monotonic()-saved_at >= 300):
                    save(rows)
                    saved_n, saved_at = len(rows), time.monotonic()
    finally:
        allocations.close()
        if len(rows) > saved_n:
            save(rows)


def cgroup_peak_bytes():
    """Best-effort Linux memory high-water mark including the FO2 subprocesses."""
    for path in ('/sys/fs/cgroup/memory.peak', '/sys/fs/cgroup/memory/memory.max_usage_in_bytes'):
        try:
            return int(Path(path).read_text())
        except (OSError, ValueError):
            continue
    return None


def result_for(rows, controls):
    validate_sample(rows, complete=True)
    ordered = sorted(rows, key=lambda r: r['group_id'])
    metrics = {}
    for street, key in ((2, 'turn'), (3, 'river')):
        decisions = [e for row in ordered for e in row['decisions'] if e['street'] == street]
        accepted = sum(e['applied'] for e in decisions)
        seconds = sum(e['seconds'] for e in decisions)
        rounds = sum(e['rounds'] for e in decisions)
        metrics[key] = dict(decisions=len(decisions), searched=accepted, fallbacks=len(decisions)-accepted,
                            complete_rounds=rounds, seconds=seconds,
                            mean_seconds=seconds/len(decisions) if decisions else None,
                            rounds_per_second=rounds/seconds if seconds else None,
                            effective_cores=sum(e['cpu_seconds'] for e in decisions)/seconds if seconds else None,
                            public_card_evaluations=sum(e['cards'] for e in decisions))
    applied = all(m['searched'] for m in metrics.values())
    candidate = [sum(r['legs'])/2 for r in ordered]
    values = {'combined_bb': candidate}
    if controls is not None:
        # load_sample verifies and sorts the full replication by group ID.
        # Pair exactly the same IDs for both raw scores and differences.
        for arm, key in (('advanced', 'search_bb'), ('baseline', 'baseline_bb')):
            source = controls.scores[key]
            if len(source) < GROUPS:
                raise ValueError('Incomplete control sample')
            matched = [source[r['group_id']] for r in ordered]
            values[arm+'_bb'] = matched
            values['combined_minus_'+arm+'_bb'] = [a-b for a,b in zip(candidate, matched, strict=True)]
    results = {}
    for key, data in values.items():
        primary = key in match.PRIMARY
        score = estimate(data, alpha=.025 if primary else .05, complete=applied and primary)
        if not applied or not primary:
            score.update(confirmatory=False, conclusion='descriptive')
        results[key] = score
    joint = None if controls is None else all(
        results[k]['confirmatory'] and results[k]['interval'][0] > 0 for k in match.PRIMARY)
    return dict(protocol=eng.MATCH, status='COMPLETE' if applied else 'INSUFFICIENT_SEARCH',
                seed=REPLICATION_SEED, threads=THREADS, workers=WORKERS, completed_groups=GROUPS,
                hands_per_arm=2*GROUPS, new_hands=2*GROUPS, matched_hands=6*GROUPS if controls else None,
                metrics=metrics, primary=list(match.PRIMARY), results=results,
                fo2_adaptations=sum(r['adaptations'] for r in rows),
                peak_solver_bytes=max(r['peak_accounted_bytes'] for r in rows),
                unit='bb/100 (100 chips per big blind)', controls_pending=controls is None, joint_success=joint)


def render(result):
    lines = ['# Wide P320 Combined Search against Fell Omen 2', '',
             f"{WORKERS} concurrent hands, {THREADS} threads per hand. "
             'The engineering rule selected 12 threads. The eight-thread run prioritises throughput.', '']
    if not result['controls_pending']:
        return '\n'.join(lines)+'\n'+'\n'.join(original.render(result).splitlines()[2:])+'\n'
    score = result['results']['combined_bb']
    lo, hi = score['interval']
    lines += [f"Combined Search played {result['new_hands']:,} hands on {result['completed_groups']:,} "
              f"seat-swapped deals and scored {score['bb_per_100']:+.3f} bb/100 "
              f"with a 97.5% interval of [{lo:+.3f}, {hi:+.3f}].",
              '', 'The paired comparison with Advanced Search awaits the matching replication. '
              'Joint success remains undetermined.']
    if result['status'] != 'COMPLETE':
        lines.append('No search was accepted on at least one required street. The result is descriptive.')
    return '\n'.join(lines)+'\n'


def run_cloud(workspace, stage, run_name, **options):
    if stage != 'match':
        raise ValueError('The eight-thread entry point is only for scored play')
    plan = design(stage, run_name, **options)
    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=False)
    uri, started = plan['output_uri'], time.monotonic()
    status = dict(protocol=eng.MATCH, output_uri=uri, stage=stage, run_name=run_name,
                  machine=plan['machine'], threads=THREADS, workers=WORKERS, planned_hands=2*GROUPS,
                  controls_pending=plan['controls_pending'])

    def upload(name, value=None):
        if value is not None:
            write_json(root/name, value)
        storage('cp', root/name, uri+'/'+name)

    def progress(state, **details):
        status.update(status=state, elapsed_seconds=time.monotonic()-started,
                      cgroup_peak_bytes=cgroup_peak_bytes(), **details)
        upload('cloud_status.json', status)

    def save(records):
        original.save_snapshot(root/'progress.json.gz', run_name, binding, records)
        upload('progress.json.gz')
        progress('PLAYING', completed_groups=len(records))

    try:
        progress('PREPARING')
        folder = root/'inputs'
        checkpoint = prepare_source(folder, uri+'/inputs')
        for name in plan['references']:
            storage('cp', uri+'/inputs/'+name, folder/name)
        binding, controls, rows = validate_references(plan, folder)
        upload('design.json', dict(plan, allocation=binding['allocation']))
        upload('binding.json', binding)
        progress('CHECKING_SOLVER')
        torch.set_num_threads(1)
        game = eng.SearchGame()
        blueprint = eng.LoadedHULHEPolicy(game.engine, checkpoint)
        upload('preflight.json', preflight(game, blueprint, thread_counts=(THREADS,)))
        assets = root/'fo2'
        build = prepare_fo2(assets)
        verify_opponent(_json(folder/'opponent.json')['opponent_build'], build)
        progress('PLAYING', completed_groups=len(rows))
        if rows:
            save(rows)
        collect(checkpoint, assets, rows, save)
        if verify_build(assets) != build:
            raise RuntimeError('FO2 assets changed during play')
        verify_inputs(folder)
        result = result_for(rows, controls)
        result.update(binding=binding, opponent_build=build, machine=plan['machine'],
                      cgroup_peak_bytes=cgroup_peak_bytes())
        upload('report.json', result)
        (root/'summary.md').write_text(render(result))
        upload('summary.md')
        progress('COMPLETE', source_preserved=True, opponent_preserved=True,
                 completed_groups=len(rows), report_sha256=sha256_file(root/'report.json'),
                 journal_sha256=sha256_file(root/'progress.json.gz'), result_status=result['status'])
        return status
    except Exception:
        progress('FAILED', error=traceback.format_exc())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--stage', choices=['match'], required=True)
    parser.add_argument('--machine', choices=MACHINE_MEMORY_MIB)
    parser.add_argument('--run-name', required=True)
    for name in ('assessment-run', 'control-run', 'resume-from'):
        parser.add_argument('--'+name)
    run_cloud(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
