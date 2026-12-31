#!/usr/bin/env python3
"""Complete a deferred Combined vs Advanced analysis without replaying hands."""
import argparse
import gzip
import json
import math
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hulhe_escher import combined_fo2_match as study
from hulhe_escher.advanced_fo2_cloud import storage
from hulhe_escher.advanced_fo2_replication import verify_opponent
from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.train import write_json


def match_stage(run):
    return 'extension' if run.startswith(study.PREFIX['extension']) else 'match'


def compare(match_run, control_run, folder):
    """Require the complete, unchanged candidate journal and the prespecified controls."""
    if not control_run:
        raise ValueError('A completed Advanced Search replication is required')
    status = json.loads((folder/'combined_status.json').read_text())
    stage = match_stage(match_run)
    candidate = study.design(stage, match_run, machine=status['machine'])
    paired = study.design(stage, match_run, control_run=control_run, machine=status['machine'])
    journal = folder/'progress.json.gz'
    if (status.get('status') != 'COMPLETE' or status.get('run_name') != match_run
            or status.get('output_uri') != candidate['output_uri']
            or status.get('protocol') != candidate['protocol']
            or status.get('source_preserved') is not True or status.get('opponent_preserved') is not True
            or status.get('completed_groups') != candidate['groups']
            or status.get('journal_sha256') != sha256_file(journal)):
        raise ValueError('Missing or inconsistent Combined Search completion record')
    expected, _, _ = study.validate_references(candidate, folder)
    with gzip.open(journal, 'rt') as stream:
        data = json.load(stream)
    if data['run_name'] != match_run or data['binding'] != expected:
        raise ValueError('Combined journal differs from the eight-thread match')
    binding, controls, _ = study.validate_references(paired, folder)
    report = json.loads((folder/'combined_report.json').read_text())
    if (status.get('report_sha256') != sha256_file(folder/'combined_report.json')
            or report['binding'] != expected or not report['controls_pending']):
        raise ValueError('Incompatible Combined Search report')
    verify_opponent(controls.opponent_build, report['opponent_build'])
    prior = study.prior_rows(folder) if stage == 'extension' else None
    result = study.result_for(data['rows'], controls, prior=prior)
    samples = [(report, result)]
    if prior is not None:
        samples.append((report['pooled'], result['pooled']))
    for saved, computed in samples:
        before, after = saved['results']['combined_bb'], computed['results']['combined_bb']
        if (any(not math.isclose(before[k], after[k], abs_tol=1e-10)
                for k in ('bb_per_100', 'standard_error_bb100', 'confidence'))
                or any(not math.isclose(a, b, abs_tol=1e-8)
                       for a, b in zip(before['interval'], after['interval'], strict=True))):
            raise ValueError('Combined Search score differs from the completed match')
    return dict(result, binding=binding, match_run=match_run, control_run=control_run,
                journal_sha256=status['journal_sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--match-run', required=True)
    parser.add_argument('--control-run', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = study.design(match_stage(args.match_run), args.match_run, control_run=args.control_run)
    files = dict(plan['references'])
    for target, source in (('combined_status.json', 'cloud_status.json'),
                           ('combined_report.json', 'report.json'),
                           ('progress.json.gz', 'progress.json.gz')):
        files[target] = plan['output_uri']+'/'+source
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, uri in files.items():
            storage('cp', uri, folder/name)
        result = compare(args.match_run, args.control_run, folder)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'comparison.json', result)
    summary = study.render(result)
    (args.output/'summary.md').write_text(summary)
    print(summary)


if __name__ == '__main__':
    main()
