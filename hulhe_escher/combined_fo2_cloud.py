"""Separate Batch entry points for engineering and matched FO2 play."""
import argparse
import gzip
import json
from pathlib import Path
import re
import time
import traceback

from . import combined_engineering as eng, combined_fo2_evaluate as match
from .advanced_fo2_cloud import storage, prepare_source, verify_inputs
from .advanced_fo2_protocol import (DEFAULT_BUCKET, REPLICATION_PROTOCOL, REPLICATION_SEED,
                                    GROUPS, ORIGINAL_URI, source_spec)
from .advanced_fo2_replication import load_sample, verify_opponent
from .checkpointing import sha256_file
from .combined_checks import preflight
from .fo2_setup import prepare as prepare_fo2, verify_build
from .train import write_json

PREFIX = {'assessment':'hulhe-p320-combined-threads-', 'match':'hulhe-p320-combined-fo2-'}
CONTROL_PREFIX = 'hulhe-wide-p320-advanced-fo2-rep-'


def _run(name, prefix):
    if (not isinstance(name, str) or not name.startswith(prefix)
            or not re.fullmatch('[a-z][a-z0-9-]{1,61}[a-z0-9]', name)):
        raise ValueError('Expected a Batch job name starting with '+prefix)
    return DEFAULT_BUCKET+'/'+name


def design(stage, run_name, assessment_run=None, control_run=None, resume_from=None):
    output_uri = _run(run_name, PREFIX[stage])
    inputs = {k:dict(uri=ORIGINAL_URI+'/inputs/'+k, sha256=v['sha256'])
              for k,v in source_spec()['files'].items()}
    plan = dict(stage=stage, run_name=run_name, output_uri=output_uri,
                protocol=eng.ASSESSMENT if stage=='assessment' else eng.MATCH,
                identity=eng.identity(), policy_inputs=inputs, training=False,
                assessment_run=assessment_run, control_run=control_run, resume_from=resume_from,
                references={})
    if stage == 'assessment':
        if any(x is not None for x in (assessment_run, control_run, resume_from)):
            raise ValueError('Engineering assessment requires no prior results')
        plan.update(scored_hands=0, launches_match=False)
    else:
        assessment_uri = _run(assessment_run, PREFIX['assessment'])
        control_uri = _run(control_run, CONTROL_PREFIX)
        refs = plan['references']
        refs['assessment.json'] = assessment_uri+'/report.json'
        refs['assessment_status.json'] = assessment_uri+'/cloud_status.json'
        refs['controls_status.json'] = control_uri+'/cloud_status.json'
        for name in ('design.json', 'report.json', 'confirmatory.jsonl'):
            refs[name] = control_uri+'/evaluation/'+name
        if resume_from is not None:
            if resume_from == run_name:
                raise ValueError('Use a new resume prefix')
            refs['resume.json.gz'] = _run(resume_from, PREFIX['match'])+'/progress.json.gz'
        plan.update(groups=GROUPS, seed=REPLICATION_SEED, scored_hands=2*GROUPS,
                    matched_hands=6*GROUPS, primary=list(match.PRIMARY), alpha_per_primary=.025,
                    stopping='All predeclared deal IDs, no outcome or elapsed time stopping.')
    return plan


def _json(path):
    return json.loads(path.read_text())


def validate_references(plan, folder):
    """Run on both submission and VM. Bind retries to identical controls and solver."""
    assessment = _json(folder/'assessment.json')
    threads = eng.qualified_threads(assessment)
    for name, protocol, run in (('assessment_status', eng.ASSESSMENT, plan['assessment_run']),
                                ('controls_status', REPLICATION_PROTOCOL, plan['control_run'])):
        status = _json(folder/(name+'.json'))
        if (status['status'] != 'COMPLETE' or status['protocol'] != protocol
                or status['output_uri'] != DEFAULT_BUCKET+'/'+run
                or status.get('source_preserved') is not True):
            raise ValueError('Incomplete or incompatible reference '+run)
        if name == 'assessment_status' and status['report_sha256'] != sha256_file(folder/'assessment.json'):
            raise ValueError('Engineering report digest mismatch')
    controls = load_sample(folder, replication=True)
    if _json(folder/'design.json')['source_metadata']['staged_input_uri'] != (
            DEFAULT_BUCKET+'/'+plan['control_run']+'/inputs'):
        raise ValueError('Wrong matched control provenance')
    binding = dict(protocol=plan['protocol'], identity=plan['identity'], seed=plan['seed'],
                   groups=plan['groups'], threads=threads,
                   references={k:sha256_file(folder/k) for k in plan['references'] if k!='resume.json.gz'})
    rows = []
    if plan['resume_from']:
        with gzip.open(folder/'resume.json.gz','rt') as stream:
            saved = json.load(stream)
        if saved['binding'] != binding or saved['run_name'] != plan['resume_from']:
            raise ValueError('Resume journal belongs to a different experiment')
        rows = saved['rows']
        match.validate_rows(rows)
    return binding, controls, rows


def save_snapshot(path, run_name, binding, rows):
    temp = path.with_suffix('.tmp')
    with gzip.open(temp, 'wt', compresslevel=2) as stream:
        json.dump(dict(run_name=run_name, binding=binding, rows=rows), stream, allow_nan=False)
    temp.replace(path)


def render(report):
    if report['protocol'] == eng.ASSESSMENT:
        lines = ['# Wide P320 engineering assessment', '',
                 'Rates are completed updates per second of decision time. Ratios compare each position with 12 threads.',
                 '', '| Threads | Workers | Turn open | Turn facing bet | River open | River facing raise | Min ratio | Fallbacks | Eligible |',
                 '|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for key in sorted(report['layouts'], key=int):
            v = report['layouts'][key]
            rates = ' | '.join(f"{v['rates'][k]:.2f}" for k in eng.POSITIONS)
            lines.append(f"| {key} | {v['workers']} | {rates} | {min(v['ratios'].values()):.1%} | {v['fallbacks']} | {v['eligible']} |")
        lines += ['', (f"Selected {report['selected_threads']} threads per decision with {report['workers']} matches. The estimated search time is {report['projected_match_hours']:.1f} hours for 20,000 new hands, assuming the original decision frequencies."
                      if report['selected_threads'] else 'The reference needs review before a match can run.'),
                  'No scored hands were played. The match requires a separate submission.']
    else:
        lines = ['# Wide P320 versus Fell Omen 2', '',
                 f"Each policy played {report['hands_per_arm']:,} hands across {report['completed_groups']:,} matched deals.",
                 'Positive differences favour Combined Search. The two primary intervals use a 5% family error budget.',
                 '', '| Outcome | bb/100 | Confidence | Interval | Conclusion |', '|---|---:|---:|---|---|']
        for key, value in report['results'].items():
            low, high = value['interval']
            lines.append(f"| {key} | {value['bb_per_100']:+.3f} | {value['confidence']:.1%} | [{low:+.3f}, {high:+.3f}] | {value['conclusion']} |")
        lines += ['', 'Both primary lower bounds must exceed zero for joint success.',
                  'The comparison concerns this fixed checkpoint against FO2. It measures the complete search package, including the additional CPU allocation.']
    return '\n'.join(lines)+'\n'


def run_cloud(workspace, stage, run_name, **options):
    plan = design(stage, run_name, **options)
    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=False)
    uri = plan['output_uri']
    started = time.monotonic()
    status = dict(protocol=plan['protocol'], output_uri=uri, stage=stage, run_name=run_name)

    def upload(name, value=None):
        if value is not None:
            write_json(root/name, value)
        storage('cp', root/name, uri+'/'+name)

    def progress(state, **details):
        status.update(status=state, elapsed_seconds=time.monotonic()-started, **details)
        upload('cloud_status.json', status)

    try:
        progress('PREPARING')
        upload('design.json', plan)
        folder = root/'inputs'
        checkpoint = prepare_source(folder, uri+'/inputs')
        if stage == 'match':
            for name in plan['references']:
                storage('cp', uri+'/inputs/'+name, folder/name)
            binding, controls, rows = validate_references(plan, folder)
            upload('binding.json', binding)
        progress('CHECKING_SOLVER')
        import torch
        torch.set_num_threads(1)
        game = eng.SearchGame()
        blueprint = eng.LoadedHULHEPolicy(game.engine, checkpoint)
        checks = preflight(game, blueprint, thread_counts=eng.LAYOUTS if stage=='assessment'
                           else (binding['threads'],))
        upload('preflight.json', checks)
        if stage == 'assessment':
            progress('ASSESSING')
            def assessed(records):
                upload('measurements.json', records)
                progress('ASSESSING', decisions=len(records), last_threads=records[-1]['threads'])
            result = eng.assessment(checkpoint, assessed)
            status.update(selected_threads=result['selected_threads'], qualification=result['status'],
                          projected_match_hours=result['projected_match_hours'])
        else:
            assets = root/'fo2'
            build = prepare_fo2(assets)
            verify_opponent(controls.opponent_build, build)
            def save(records):
                save_snapshot(root/'progress.json.gz', run_name, binding, records)
                upload('progress.json.gz')
                progress('PLAYING', completed_groups=len(records))
            progress('PLAYING', threads=binding['threads'], completed_groups=len(rows))
            if rows:
                save(rows)
            match.collect(checkpoint, assets, binding['threads'], rows, save)
            if verify_build(assets) != build:
                raise RuntimeError('FO2 assets changed during play')
            result = match.report(rows, controls, binding['threads'])
            result.update(binding=binding, opponent_build=build)
            status.update(completed_groups=result['completed_groups'], opponent_preserved=True)
        verify_inputs(folder)
        status.update(source_preserved=True)
        upload('report.json', result)
        (root/'summary.md').write_text(render(result))
        upload('summary.md')
        progress('COMPLETE', report_sha256=sha256_file(root/'report.json'), result_status=result['status'])
        return status
    except Exception:
        progress('FAILED', error=traceback.format_exc())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--stage', choices=PREFIX, required=True)
    parser.add_argument('--run-name', required=True)
    for name in ('assessment-run','control-run','resume-from'):
        parser.add_argument('--'+name)
    run_cloud(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
