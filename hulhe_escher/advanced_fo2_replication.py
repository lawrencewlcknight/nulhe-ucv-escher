"""Reconcile the original FO2 match and its independent, matched replication."""
import json
import math
from pathlib import Path
from typing import NamedTuple

from .advanced_fo2_evaluate import _validated_scores
from .advanced_fo2_protocol import ORIGINAL_EVALUATION, ORIGINAL_JOB, ORIGINAL_URI, specification
from .checkpointing import sha256_file
from .evaluation_stats import estimate
from .train import write_json


class Sample(NamedTuple):
    summary: dict
    scores: dict
    opponent_build: dict


def verify_opponent(original_build, build):
    # The fingerprint covers the asset manifest, setup code and Java bridge.
    # Compiled class bytes can differ across JDK patch releases.
    for key in ('fingerprint', 'upstream_commit'):
        if not original_build.get(key) or original_build[key] != build.get(key):
            raise ValueError('FO2 opponent differs from the original evaluation')


def load_sample(directory, *, replication) -> Sample:
    """Check provenance, match every score to its four hands, and retain pairing."""
    directory = Path(directory)
    if not replication:
        for name, digest in ORIGINAL_EVALUATION.items():
            path = directory/name
            if path.is_symlink() or sha256_file(path) != digest:
                raise ValueError('Original evaluation checksum mismatch: ' + name)
    design = json.loads((directory/'design.json').read_text())
    report = json.loads((directory/'report.json').read_text())
    spec = specification(replication=replication)
    settings = spec['evaluation']
    seed, n = settings['seed'], settings['groups']
    if (design['seed'] != seed or design['groups'] != n or design['workers'] != spec['workers']
            or design['max_seconds'] != settings['max_seconds']
            or not design['no_significance_stopping']
            or (replication and report.get('seed') != seed)):
        raise ValueError('Unexpected FO2 design, seed or sample size')
    for record in (design, report):
        if (record['identity']['sha256'] != spec['policy_sha256']
                or record['source_metadata']['protocol'] != spec['protocol']
                or record['search_config'] != spec['search']
                or record['primary'] != spec['primary'] or record['pilot_groups'] != 0
                or record['alpha_per_endpoint'] != settings['alpha']
                or record['sampling'] != spec['sampling']):
            raise ValueError('Incompatible FO2 evaluation settings')
    if (report['status'] != 'COMPLETE' or not report['source_preserved']
            or not report['comparison_meaningful'] or report['partial_groups']
            or report['completed_groups'] != n or report['planned_groups'] != n
            or report['completed_hands'] != 4*n or report['completed_hands_per_arm'] != 2*n):
        raise ValueError('Only complete, verified FO2 runs can be combined')

    journal = directory/'confirmatory.jsonl'
    with journal.open() as handle:
        rows = [json.loads(line) for line in handle]
    # The original journal predated per-row seed recording. Its digest binds it
    # to the original design. Every new row must identify its actual worker seed.
    if (len(rows) != n or {r['group_id'] for r in rows} != set(range(n))
            or any(r['phase'] != 'confirmatory' or type(r['group_id']) is not int
                   or (replication and r.get('seed') != seed) for r in rows)):
        raise ValueError('Invalid confirmation journal group identities or seeds')
    # The Combined Search follow-up joins these observations by deal ID.
    scores = _validated_scores(sorted(rows, key=lambda row: row['group_id']))
    for key, values in scores.items():
        measured = estimate(values, alpha=settings['alpha'] if key in spec['primary'] else .05)
        recorded = report['results'][key]
        if (any(not math.isclose(measured[k], recorded[k], abs_tol=1e-10)
                for k in ('bb_per_100', 'standard_error_bb100', 'confidence'))
                or len(recorded['interval']) != 2
                or any(not math.isclose(a, b, abs_tol=1e-8)
                       for a, b in zip(measured['interval'], recorded['interval']))):
            raise ValueError('Reported FO2 result disagrees with the four-hand returns')
    summary = {key: report[key] for key in ('results', 'joint_success', 'completed_groups',
               'completed_hands', 'completed_hands_per_arm', 'search_coverage_percent',
               'search_fallback_percent', 'elapsed_seconds')}
    summary.update(seed=seed, protocol=spec['protocol'], journal_sha256=sha256_file(journal))
    return Sample(summary, scores, report['opponent_build'])


def write_combined(original: Sample, evaluation, output_uri):
    """Pool deal means and within-deal differences, never independent arm errors."""
    first, left, build = original
    second, right, new_build = load_sample(evaluation, replication=True)
    verify_opponent(build, new_build)
    if first['seed'] == second['seed'] or first['journal_sha256'] == second['journal_sha256']:
        raise ValueError('Refusing to count the same FO2 sample twice')
    first = dict(first, job=ORIGINAL_JOB, uri=ORIGINAL_URI)
    second.update(uri=output_uri)
    spec = specification(replication=True)
    pooled = {}
    for key in left:
        alpha = spec['evaluation']['alpha'] if key in spec['primary'] else .05
        result = estimate(left[key] + right[key], alpha=alpha, complete=False)
        result['conclusion'] = 'descriptive'
        pooled[key] = result
    groups = first['completed_groups'] + second['completed_groups']
    combined = dict(completed_groups=groups, completed_hands=4*groups,
                    completed_hands_per_arm=2*groups, results=pooled, confirmatory=False)
    report = dict(protocol=spec['protocol'], policy_sha256=spec['policy_sha256'],
        opponent_fingerprint=build['fingerprint'], unit=spec['unit'], primary=spec['primary'],
        original=first, replication=second, pooled=combined,
        interpretation='The new sample tests replication independently. The decision to replicate followed the original result, so pooled intervals are descriptive.')
    write_json(Path(evaluation)/'combined.json', report)
    lines = ['# Wide P320 against Fell Omen 2', '', report['interpretation'], '',
             'Scores and Student intervals are in bb/100. Each deal contributes one seat-averaged score per arm and one paired difference.', '',
             '| Sample | Seed | Hands per arm | Search (97.5%) | Baseline (95%) | Paired uplift (97.5%) |',
             '|---|---:|---:|---:|---:|---:|']
    for label, sample in (('Original', first), ('Replication', second), ('Pooled', combined)):
        cells = [label, str(sample.get('seed', 'Both')), f"{sample['completed_hands_per_arm']:,}"]
        for key in ('search_bb', 'baseline_bb', 'delta_bb'):
            value = sample['results'][key]
            low, high = value['interval']
            cells.append(f"{value['bb_per_100']:+.3f} [{low:+.3f}, {high:+.3f}]")
        lines.append('| ' + ' | '.join(cells) + ' |')
    outcome = 'met' if second['joint_success'] else 'did not meet'
    lines.extend(['', f'The replication {outcome} the joint success criterion. Both the search score and the paired uplift must have a positive lower confidence bound.'])
    (Path(evaluation)/'combined_report.md').write_text('\n'.join(lines)+'\n')
    return report
