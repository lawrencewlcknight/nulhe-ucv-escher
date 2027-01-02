"""Run the eight-thread Combined agent without waiting for matched control scores.

Keep the assessed search implementation and the modules bound into the active
Range/DCFR preparation unchanged. Only the match allocation and reporting differ.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
import gzip
import json
import math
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
EXTRA_GROUPS = 4000
PRIOR_RUN = 'hulhe-p320-combined-fo2-20261230-132254'
PRIOR_STATUS_SHA256 = 'f67d1d8e6bebc24994d10ff36495a5b0857a65c92584113714002e25361e1199'
EXTENSION_PROTOCOL = 'wide_p320_combined_fo2_plus8k_v1'
EXTENSION_RUN = 'hulhe-p320-combined-fo2-plus8k-20261231-122533'
EXTENSION_STATUS_SHA256 = 'db65223e4b8cd3a8f631473a10761c497bfb50077cfa0581120030048443e763'
EXTENSIONS = {'extension': EXTENSION_PROTOCOL, 'to20k': 'wide_p320_combined_fo2_to20k_v1'}
EXTENSION_MACHINE = 'c4-highcpu-48'
MACHINE_MEMORY_MIB = {eng.MACHINE: 180000, 'c4-highcpu-48': 90000}
PREFIX = dict(original.PREFIX, extension='hulhe-p320-combined-fo2-plus8k-',
              to20k='hulhe-p320-combined-fo2-to20k-')


def match_stage(run):
    # Both extension prefixes also begin with the original match prefix.
    return next((stage for stage in EXTENSIONS if run.startswith(PREFIX[stage])), 'match')


@dataclass(frozen=True)
class _Archive:
    stage: str
    key: str
    run: str
    status_sha256: str


def _archives(stage):
    """Completed samples in order. Each journal contains only its own fresh deals."""
    if stage == 'match':
        return ()
    first = _Archive('match', 'prior', PRIOR_RUN, PRIOR_STATUS_SHA256)
    if stage == 'extension':
        return (first,)
    if stage == 'to20k':
        return (first, _Archive('extension', 'extension', EXTENSION_RUN, EXTENSION_STATUS_SHA256))
    raise ValueError('Unknown Combined Search match stage')


def deal_ids(stage):
    """Absolute IDs drive the deck, seat streams and solver seeds across all arms."""
    if stage == 'match':
        return range(GROUPS)
    start = deal_ids(_archives(stage)[-1].stage).stop
    return range(start, start + EXTRA_GROUPS)


def design(stage, run_name, assessment_run=None, control_run=None, resume_from=None, machine=None):
    if stage in EXTENSIONS:
        if machine not in (None, EXTENSION_MACHINE):
            raise ValueError('The extension must use the original c4-highcpu-48 machine')
        machine = EXTENSION_MACHINE
    machine = eng.MACHINE if machine is None else machine
    if machine not in MACHINE_MEMORY_MIB:
        raise ValueError('Expected a supported 48-vCPU C4 machine')
    if stage == 'assessment':
        if machine != eng.MACHINE:
            raise ValueError('Reproduce the engineering assessment on its original machine')
        return dict(original.design(stage, run_name, assessment_run, control_run, resume_from),
                    machine=machine)
    ids = deal_ids(stage)
    if stage != match_stage(run_name) or (resume_from and stage != match_stage(resume_from)):
        raise ValueError('Run name and recovery journal must belong to the requested stage')
    assessment_run = ASSESSMENT if assessment_run is None else assessment_run
    if assessment_run != ASSESSMENT:
        raise ValueError('The eight-thread match is bound to '+ASSESSMENT)
    uri = original._run(run_name, PREFIX[stage])
    assessment = original._run(assessment_run, PREFIX['assessment'])
    refs = {'assessment.json': assessment+'/report.json',
            'assessment_status.json': assessment+'/cloud_status.json',
            'opponent.json': ORIGINAL_URI+'/evaluation/report.json'}
    if control_run is not None:
        # Use the original complete four-hand journal checks whenever available.
        paired = original.design('match', run_name, assessment_run, control_run)
        refs.update(paired['references'])
    history = _archives(stage)
    for archive in history:
        prior = original._run(archive.run, PREFIX[archive.stage])
        key = archive.key
        refs.update({key+'_status.json': prior+'/cloud_status.json',
                     key+'_report.json': prior+'/report.json',
                     key+'.json.gz': prior+'/progress.json.gz'})
    if resume_from is not None:
        if resume_from == run_name:
            raise ValueError('Use a new resume prefix')
        refs['resume.json.gz'] = original._run(resume_from, PREFIX[stage])+'/progress.json.gz'
    inputs = {k: dict(uri=ORIGINAL_URI+'/inputs/'+k, sha256=v['sha256'])
              for k, v in source_spec()['files'].items()}
    plan = dict(stage=stage, run_name=run_name, output_uri=uri, protocol=eng.MATCH,
                identity=eng.identity(), policy_inputs=inputs, training=False,
                assessment_run=assessment_run, assessment_sha256=ASSESSMENT_SHA256,
                control_run=control_run, resume_from=resume_from, references=refs,
                machine=machine, threads=THREADS, workers=WORKERS, engineering_selection=12, thread_override=True,
                search=asdict(CombinedSearchConfig(solver_threads=THREADS)),
                groups=len(ids), seed=REPLICATION_SEED, scored_hands=2*len(ids),
                controls_pending=control_run is None, matched_hands=6*len(ids) if control_run else None,
                primary=list(match.PRIMARY), alpha_per_primary=.025,
                stopping='All predeclared deal IDs, no outcome or elapsed time stopping.')
    if history:
        plan.update(protocol=EXTENSIONS[stage], prior_run=history[-1].run,
                    prior_status_sha256=history[-1].status_sha256,
                    first_group=ids.start, last_group=ids.stop-1, cumulative_hands=2*ids.stop,
                    inference='Fresh deals only for primary tests. Pooled estimates are descriptive.')
    return plan


def _json(path):
    return json.loads(path.read_text())


def _allocation(plan, folder):
    path = folder/'assessment.json'
    ids = deal_ids(plan['stage'])
    if (plan['assessment_run'] != ASSESSMENT or sha256_file(path) != ASSESSMENT_SHA256
            or plan['threads'] != THREADS or plan['workers'] != WORKERS or plan['groups'] != len(ids)
            or plan.get('first_group', 0) != ids.start or plan.get('last_group', ids.stop-1) != ids.stop-1):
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
                projected_search_hours=seconds*len(ids)/(3600*WORKERS*10000))


def _binding(plan, folder):
    binding = dict(protocol=plan['protocol'], identity=plan['identity'], seed=plan['seed'],
                   groups=plan['groups'], threads=THREADS, workers=WORKERS,
                   allocation=_allocation(plan, folder), search=plan['search'],
                   control_run=plan['control_run'],
                   references={k:sha256_file(folder/k) for k in plan['references'] if k!='resume.json.gz'})
    if plan['stage'] in EXTENSIONS:
        binding.update(first_group=plan['first_group'], last_group=plan['last_group'], prior_run=plan['prior_run'])
    return binding


def _archived_sample(folder, archive, prior):
    """Verify a frozen stage, including any cumulative score it published."""
    stage, key, run = archive.stage, archive.key, archive.run
    status_path = folder/(key+'_status.json')
    report_path = folder/(key+'_report.json')
    journal = folder/(key+'.json.gz')
    if sha256_file(status_path) != archive.status_sha256:
        raise ValueError(f'Unexpected original Combined Search completion record for {run}')
    status = _json(status_path)
    plan = design(stage, run, machine=EXTENSION_MACHINE)
    if (status['status'] != 'COMPLETE' or status['result_status'] != 'COMPLETE'
            or status['run_name'] != run or status['output_uri'] != plan['output_uri']
            or not status['opponent_preserved'] or not status['source_preserved']
            or status['completed_groups'] != plan['groups'] or status['machine'] != EXTENSION_MACHINE
            or status['report_sha256'] != sha256_file(report_path)
            or status['journal_sha256'] != sha256_file(journal)):
        raise ValueError(f'Incomplete or inconsistent original Combined Search artifacts for {run}')
    report = _json(report_path)
    with gzip.open(journal, 'rt') as stream:
        saved = json.load(stream)
    expected = _binding(plan, folder)
    if (saved['run_name'] != run or saved['binding'] != expected
            or report['binding'] != expected or report['status'] != 'COMPLETE'
            or report['completed_groups'] != plan['groups'] or report['new_hands'] != plan['scored_hands']):
        raise ValueError('Original Combined Search settings do not match the archived run')
    verify_opponent(_json(folder/'opponent.json')['opponent_build'], report['opponent_build'])
    rows = saved['rows']
    recomputed = result_for(rows, None, stage=stage, prior=prior)
    samples = [(recomputed, report)]
    if stage in EXTENSIONS:
        if (report['cumulative_hands'] != plan['cumulative_hands']
                or report['pooled']['hands_per_arm'] != plan['cumulative_hands']):
            raise ValueError('Inconsistent archived cumulative hand count')
        samples.append((recomputed['pooled'], report['pooled']))
    for actual, archived in samples:
        score = actual['results']['combined_bb']
        recorded = archived['results']['combined_bb']
        if any(not math.isclose(score[k], recorded[k], abs_tol=1e-10)
               for k in ('bb_per_100', 'standard_error_bb100')):
            raise ValueError('Original Combined Search returns disagree with the published result')
    return rows


def prior_rows(folder, stage='extension'):
    """Read each historical deal once, never a pooled score as a new sample."""
    prior = None
    for archive in _archives(stage):
        rows = _archived_sample(folder, archive, prior)
        prior = rows if prior is None else prior + rows
    return prior


def validate_references(plan, folder):
    binding = _binding(plan, folder)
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
    prior_rows(folder, plan['stage'])
    rows = []
    if plan['resume_from']:
        with gzip.open(folder/'resume.json.gz','rt') as stream:
            saved = json.load(stream)
        if saved['binding'] != binding or saved['run_name'] != plan['resume_from']:
            raise ValueError('Resume journal belongs to a different experiment')
        rows = saved['rows']
        validate_sample(rows, ids=deal_ids(plan['stage']))
    return binding, controls, rows


def validate_sample(rows, *, ids=None, complete=False):
    """Keep the archived row checks and enforce the exact prespecified ID range."""
    if ids is None:
        ids = deal_ids('match')
    seen = match.validate_rows(rows)
    if any(i not in ids for i in seen) or (complete and len(seen) != len(ids)):
        raise ValueError('Combined deals outside the planned sample or incomplete')
    return seen


def collect(checkpoint, assets, rows, save, *, stage='match'):
    """Schedule only this sample using the assessment-pinned worker and solver."""
    ids = deal_ids(stage)
    done = validate_sample(rows, ids=ids)
    if len(done) == len(ids):
        return
    missing = iter(i for i in ids if i not in done)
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
                    validate_sample([row], ids=ids)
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


def _summarize(rows, controls, ids, *, descriptive=False):
    validate_sample(rows, ids=ids, complete=True)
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
            if len(source) < ids.stop:
                raise ValueError('Incomplete control sample')
            matched = [source[r['group_id']] for r in ordered]
            values[arm+'_bb'] = matched
            values['combined_minus_'+arm+'_bb'] = [a-b for a,b in zip(candidate, matched, strict=True)]
    results = {}
    for key, data in values.items():
        primary = key in match.PRIMARY
        score = estimate(data, alpha=.025 if primary else .05, complete=applied and primary and not descriptive)
        if descriptive or not applied or not primary:
            score.update(confirmatory=False, conclusion='descriptive')
        results[key] = score
    joint = None if controls is None or descriptive else all(
        results[k]['confirmatory'] and results[k]['interval'][0] > 0 for k in match.PRIMARY)
    return dict(protocol=eng.MATCH, status='COMPLETE' if applied else 'INSUFFICIENT_SEARCH',
                seed=REPLICATION_SEED, threads=THREADS, workers=WORKERS, completed_groups=len(ids),
                hands_per_arm=2*len(ids), new_hands=2*len(ids), matched_hands=6*len(ids) if controls else None,
                metrics=metrics, primary=list(match.PRIMARY), results=results,
                fo2_adaptations=sum(r['adaptations'] for r in rows),
                peak_solver_bytes=max(r['peak_accounted_bytes'] for r in rows),
                unit='bb/100 (100 chips per big blind)', controls_pending=controls is None, joint_success=joint)


def result_for(rows, controls, *, prior=None, stage=None):
    # Keep the original 4k and 12k callers compatible. Further stages must be explicit.
    if stage is None:
        stage = 'match' if prior is None else 'extension'
    ids = deal_ids(stage)
    if stage == 'match':
        if prior is not None:
            raise ValueError('The initial match has no previous deals')
        return _summarize(rows, controls, ids)
    if prior is None:
        raise ValueError('An extension requires all preceding deals')
    validate_sample(prior, ids=range(ids.start), complete=True)
    fresh = _summarize(rows, controls, ids)
    # Pool raw duplicate-pair means so each independent deal contributes exactly once.
    pooled = _summarize(prior + rows, controls, range(ids.stop), descriptive=True)
    protocol = EXTENSIONS[stage]
    runs = [archive.run for archive in _archives(stage)]
    pooled.update(protocol=protocol, new_hands=fresh['new_hands'], prior_hands=2*len(prior),
                  primary=[], first_group=0, last_group=ids.stop-1, descriptive=True)
    fresh.update(protocol=protocol, prior_run=runs[-1], prior_runs=runs, first_group=ids.start,
                 last_group=ids.stop-1, cumulative_hands=pooled['hands_per_arm'], pooled=pooled)
    return fresh


def render(result):
    lines = ['# Wide P320 Combined Search against Fell Omen 2', '',
             f"{WORKERS} concurrent hands, {THREADS} threads per hand. "
             'The engineering rule selected 12 threads. The eight-thread run prioritises throughput.', '']
    if 'pooled' in result:
        lines += [f"## New sample of {result['new_hands']:,} hands", '',
                  'Only these new deals contribute to the primary tests.', '']
    if not result['controls_pending']:
        lines.extend(original.render(result).splitlines()[2:])
    else:
        score = result['results']['combined_bb']
        lo, hi = score['interval']
        lines += [f"Combined Search played {result['new_hands']:,} hands on {result['completed_groups']:,} "
                  f"seat-swapped deals and scored {score['bb_per_100']:+.3f} bb/100 "
                  f"with a 97.5% interval of [{lo:+.3f}, {hi:+.3f}].",
                  '', 'The paired comparison with Advanced Search awaits the matching replication. '
                  'Joint success remains undetermined.']
    if result['status'] != 'COMPLETE':
        lines.append('No search was accepted on at least one required street. The result is descriptive.')
    if 'pooled' in result:
        pooled = result['pooled']
        prior_runs = ', '.join(f"`{run}`" for run in result.get('prior_runs', [result['prior_run']]))
        lines += ['', f"## Cumulative results across {pooled['hands_per_arm']:,} hands per policy", '',
                  f"The first {pooled['prior_hands']:,} hands from {prior_runs} were reviewed "
                  'before this extension. The pooled intervals are descriptive.', '']
        for key, score in pooled['results'].items():
            low, high = score['interval']
            lines.append(f"- {key} averaged {score['bb_per_100']:+.3f} bb/100 "
                         f"with a {score['confidence']:.1%} interval of [{low:+.3f}, {high:+.3f}].")
    return '\n'.join(lines)+'\n'


def run_cloud(workspace, stage, run_name, **options):
    if stage not in ('match', *EXTENSIONS):
        raise ValueError('The eight-thread entry point is only for scored play')
    plan = design(stage, run_name, **options)
    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=False)
    uri, started = plan['output_uri'], time.monotonic()
    status = dict(protocol=plan['protocol'], output_uri=uri, stage=stage, run_name=run_name,
                  machine=plan['machine'], threads=THREADS, workers=WORKERS, planned_hands=plan['scored_hands'],
                  controls_pending=plan['controls_pending'])
    if stage in EXTENSIONS:
        status.update(prior_run=plan['prior_run'], first_group=plan['first_group'], last_group=plan['last_group'],
                      planned_cumulative_hands=plan['cumulative_hands'])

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
        collect(checkpoint, assets, rows, save, stage=stage)
        if verify_build(assets) != build:
            raise RuntimeError('FO2 assets changed during play')
        verify_inputs(folder)
        result = result_for(rows, controls, stage=stage, prior=prior_rows(folder, stage))
        if stage in EXTENSIONS:
            status.update(cumulative_hands=result['cumulative_hands'])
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
    parser.add_argument('--stage', choices=['match', *EXTENSIONS], required=True)
    parser.add_argument('--machine', choices=MACHINE_MEMORY_MIB)
    parser.add_argument('--run-name', required=True)
    for name in ('assessment-run', 'control-run', 'resume-from'):
        parser.add_argument('--'+name)
    run_cloud(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
