"""Locked public-river assessment after all four student fits are frozen.

This is descriptive evidence, not model selection. Values integrate compatible
hidden hands exactly. Synthetic ranges change the assessment distribution while
holding the declared deployed belief model and committed hero policy fixed.
"""
from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch

from .checkpointing import sha256_file
from .river_learning_data import load_root
from .river_learning_model import learned_profile, load_model
from .river_learning_training import _loss
from .river_resolving_core import RiverCards, counterfactual_values, river_tree
from .train import write_json


def decision_family(public):
    """A public, coarse family; this is not information-state equivalence."""
    ranks = [c//4 for c in public['board']]
    suit_count = max([sum(c%4 == s for c in public['board']) for s in range(4)])
    board = 'paired' if len(set(ranks)) < len(ranks) else 'unpaired'
    colour = 'flush_possible' if suit_count >= 3 else 'no_flush'
    raises = sum(a == 2 for a in public['actions'][0])
    prefix = 'limped' if raises == 0 else 'single_raised' if raises == 1 else 'reraised'
    turn = 'turn_aggressive' if 2 in public['actions'][2] else 'turn_passive'
    return '/'.join((prefix, turn, board, colour))


def opponent_ranges(cards, blueprint_reach):
    _, inverse = np.unique(cards.ranks, return_inverse=True)
    strength = inverse/max(1, int(inverse.max()))
    ranges = dict(blueprint=np.asarray(blueprint_reach, dtype=float),
                  uniform=np.ones(len(cards.hands)), strong=np.exp(4*(strength-.5)),
                  weak=np.exp(-4*(strength-.5)))
    return {name: weight/weight.sum() for name, weight in ranges.items()}


def expected_action_counts(cards, root, profile, hero, own, opponent, check=lambda: None):
    """Expected folds/calls/raises across this entire river per root hand."""
    reach = np.stack([own, opponent] if hero == 0 else [opponent, own])
    mass = float(own @ cards.compatible_mass(opponent))
    counts = np.zeros(3)
    def visit(node, factors):
        check()
        if node.terminal:
            return
        for action, child in node.children.items():
            child_reach = factors.copy()
            child_reach[node.actor] *= profile[node.path][:, action]
            if node.actor == hero:
                counts[action] += float(child_reach[hero] @ cards.compatible_mass(child_reach[1-hero]))/mass
            visit(child, child_reach)
    visit(root, reach)
    return counts


def fixed_opponent_score(cards, root, profile, blueprint, hero, own, opponent, check=lambda: None):
    """Remaining river EV and response gap against fixed blueprint actions.

    Opponent best response is also reported separately; a reduced own response
    gap is not a claim that the complete strategy is less exploitable.
    """
    mass = float(own @ cards.compatible_mass(opponent))
    if mass <= 1e-14:
        raise ValueError('No compatible assessment hand pairs')
    value = float(own @ counterfactual_values(cards, root, profile, hero, opponent, check=check))/mass
    best = float(own @ counterfactual_values(cards, root, blueprint, hero, opponent,
                                           best_response=True, check=check))/mass
    other = float(opponent @ counterfactual_values(cards, root, profile, 1-hero, own,
                                                   best_response=True, check=check))/mass
    if not np.isfinite([value, best, other]).all() or best-value < -1e-8:
        raise ArithmeticError('Invalid exact fixed-opponent assessment')
    actions = expected_action_counts(cards, root, profile, hero, own, opponent, check)
    return dict(value_bb=value, own_best_response_bb=best, own_response_gap_bb=max(0., best-value),
                opponent_best_response_bb=other, expected_folds=float(actions[0]),
                expected_calls=float(actions[1]), expected_raises=float(actions[2]))


def _teacher_for_hero(root, nodes, hero):
    return {path: (root['teacher'][path] if nodes[path].actor == hero else probability)
            for path, probability in root['blueprint'].items()}


def evaluate_root(artifact, models, *, opponent_floor=1e-6, value_loss_weight=.25, check=lambda: None):
    """Assess one untouched root with every retained seed; no root rejection."""
    if artifact['split'] != 'audit':
        raise ValueError('Only locked audit roots can enter held-out assessment')
    public, blueprint = artifact['public'], artifact['blueprint']
    cards = RiverCards(public['board'])
    if not np.array_equal(cards.hands, artifact['hands']):
        raise ValueError('Audit hand order mismatch')
    root, nodes = river_tree(public)
    report = dict(id=artifact['id'], family=artifact['family'], decision_family=decision_family(public),
                  status='COMPLETE', scores=[], approximation={},
                  teacher_diagnostics=artifact['diagnostics'], profile_diagnostics={})
    for entry, model in models:
        check()
        label = f'{entry["arm"]}-seed-{entry["seed"]}'
        metrics = []
        with torch.inference_mode():
            for sample in artifact['samples'][entry['arm']]:
                check()
                _, metric = _loss(model, artifact, sample, cards, value_loss_weight)
                metrics.append(metric)
        report['approximation'][label] = {
            name: float(np.mean([row[name] for row in metrics])) for name in metrics[0]}
    for hero in (0, 1):
        check()
        deployment = artifact.get('deployment_root_reach', {})
        reach = deployment.get(hero, deployment.get(str(hero)))
        unsupported = reach is None
        if unsupported:
            # This history is impossible under the known own blueprint before
            # the river. Do not invent own-policy probability: assess the
            # documented blueprint fallback on the recorded generating ranges.
            reach = artifact['root_reach']
            report.setdefault('fallback_heroes', []).append(hero)
            report['fallback_interpretation'] = ('Unsupported known-own blueprint prefix: all students use blueprint fallback; '
                'scores use recorded generating ranges only as a labelled diagnostic, not a claimed deployed conditional range')
        profiles = dict(blueprint=blueprint, teacher=_teacher_for_hero(artifact, nodes, hero))
        for entry, model in models:
            label = f'{entry["arm"]}-seed-{entry["seed"]}'
            if unsupported:
                profiles[label] = blueprint
                report['profile_diagnostics'][f'{label}/seat{hero}'] = dict(unsupported_prefix_blueprint_fallback=True)
            else:
                profiles[label] = learned_profile(model, public, hero, blueprint, reach, cards,
                                                   opponent_likelihood_floor=opponent_floor, check=check)
                report['profile_diagnostics'][f'{label}/seat{hero}'] = dict(model.last_profile_diagnostics)
        for range_name, opponent in opponent_ranges(cards, reach[1-hero]).items():
            check()
            baseline = fixed_opponent_score(cards, root, blueprint, blueprint, hero, reach[hero], opponent, check)
            for label, profile in profiles.items():
                value = (baseline if label == 'blueprint' else fixed_opponent_score(
                    cards, root, profile, blueprint, hero, reach[hero], opponent, check))
                report['scores'].append(dict(hero=hero, opponent_range=range_name, policy=label, **value,
                    known_own_prefix_supported=not unsupported,
                    root_range_source='recorded_generator_for_blueprint_fallback' if unsupported else 'declared_deployment_beliefs',
                    gain_vs_blueprint_bb=value['value_bb']-baseline['value_bb'],
                    response_gap_reduction_bb=baseline['own_response_gap_bb']-value['own_response_gap_bb'],
                    opponent_br_change_bb=value['opponent_best_response_bb']-baseline['opponent_best_response_bb'],
                    fold_count_change=value['expected_folds']-baseline['expected_folds'],
                    call_count_change=value['expected_calls']-baseline['expected_calls'],
                    raise_count_change=value['expected_raises']-baseline['expected_raises']))
    return report


def summarise(rows):
    """Average seats within roots; roots are the reported independent units."""
    groups, by_family, approximation = {}, {}, {}
    for row in rows:
        if row.get('status') != 'COMPLETE':
            continue
        local = {}
        for value in row['scores']:
            if value['policy'] == 'blueprint':
                continue
            key = f'{value["policy"]}/{value["opponent_range"]}'
            local.setdefault(key, []).append(value)
        for key, values in local.items():
            reduced = {name: float(np.mean([v[name] for v in values])) for name in (
                'gain_vs_blueprint_bb', 'response_gap_reduction_bb', 'opponent_br_change_bb', 'value_bb',
                'fold_count_change', 'call_count_change', 'raise_count_change')}
            groups.setdefault(key, []).append(reduced)
            by_family.setdefault(row['decision_family'], {}).setdefault(key, []).append(reduced)
        for label, values in row['approximation'].items():
            approximation.setdefault(label, []).append(values)
    def aggregate(values):
        gains = [v['gain_vs_blueprint_bb'] for v in values]
        return dict(roots=len(values), improved_roots=sum(v > 1e-8 for v in gains),
                    regressed_roots=sum(v < -1e-8 for v in gains),
                    unchanged_roots=sum(abs(v) <= 1e-8 for v in gains),
                    **{f'mean_{key}': float(np.mean([v[key] for v in values])) for key in values[0]})
    complete = [row for row in rows if row.get('status') == 'COMPLETE']
    return dict(completed_roots=len(complete), planned_roots=len(rows),
                unsupported_prefix_fallback_roots=sum(bool(row.get('fallback_heroes')) for row in complete),
                unsupported_prefix_fallback_heroes=sum(len(row.get('fallback_heroes', [])) for row in complete),
                by_policy_and_range={key: aggregate(value) for key, value in groups.items()},
                by_decision_family={family: {key: aggregate(value) for key, value in values.items()}
                                    for family, values in by_family.items()},
                approximation={label: {f'mean_{key}': float(np.mean([v[key] for v in values]))
                                      for key in values[0]} for label, values in approximation.items()},
                teacher_gap=dict(mean_blueprint_nash_conv_bb=float(np.mean([
                    row['teacher_diagnostics']['blueprint']['nash_conv_bb'] for row in complete])) if complete else None,
                    mean_teacher_nash_conv_bb=float(np.mean([
                    row['teacher_diagnostics']['teacher']['nash_conv_bb'] for row in complete])) if complete else None),
                confirmatory=False, models_selected_using_audit=False,
                range_interpretation='Alternative opponent ranges are robustness distributions; committed student beliefs stay fixed',
                gap_interpretation='Own response gap is against fixed blueprint actions; opponent BR change is reported separately')


_context = None
_error = None


def _initialise(dataset_dir, fit_dir, entries, source_hash, settings):
    global _context, _error
    torch.set_num_threads(1)
    _error = None
    try:
        models = [(entry, load_model(Path(fit_dir)/entry['path'], expected_sha256=entry['sha256'],
                                    expected_source_sha256=source_hash)) for entry in entries]
        _context = (Path(dataset_dir), models, settings)
    except Exception as exc:
        _error = f'{type(exc).__name__}: {exc}'


def _task(task):
    item, deadline = task
    start = time.monotonic()
    result = dict(id=item['id'], status='FAILED')
    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError('Held-out river assessment deadline')
    try:
        if _error:
            raise RuntimeError(_error)
        directory, models, settings = _context
        check()
        path = (directory/item['path']).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError('Audit root escapes dataset directory')
        if sha256_file(path) != item['sha256']:
            raise ValueError('Audit root digest mismatch')
        artifact = load_root(path)
        if any(artifact[key] != item[key] for key in ('id', 'family', 'split')):
            raise ValueError('Audit artifact identity mismatch')
        result = evaluate_root(artifact, models, opponent_floor=settings['opponent_likelihood_floor'],
                               value_loss_weight=settings['value_loss_weight'], check=check)
    except Exception as exc:
        result['reason'] = f'{type(exc).__name__}: {exc}'
    result['wall_seconds'] = time.monotonic()-start
    return result


def audit(dataset_dir, fit_dir, output, spec, deadline):
    """Run the predeclared audit after fits.json freezes all four students."""
    dataset_dir, fit_dir, output = Path(dataset_dir), Path(fit_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output/'audit.json').exists():
        raise FileExistsError('Refusing to overwrite locked assessment')
    manifest = json.loads((dataset_dir/'dataset.json').read_text())
    fits = json.loads((fit_dir/'fits.json').read_text())
    if manifest['status'] != 'COMPLETE' or fits['dataset_sha256'] != sha256_file(dataset_dir/'dataset.json'):
        raise ValueError('Audit requires complete immutable dataset used by fitting')
    if fits['source_sha256'] != manifest['source_sha256']:
        raise ValueError('Audit source mismatch')
    entries = fits['models']
    expected_seeds = set(spec['training']['fit_seeds'])
    if len(entries) != 4 or {(e['arm'], e['seed']) for e in entries} != {
            (arm, seed) for arm in ('control', 'candidate') for seed in expected_seeds}:
        raise ValueError('Exactly two retained seeds per arm are required')
    planned = [r for r in manifest['roots'] if r['split'] == 'audit']
    if len(planned) != spec['data']['audit_roots']:
        raise ValueError('Incomplete locked audit panel')
    settings = dict(opponent_likelihood_floor=spec['training'].get('opponent_likelihood_floor', 1e-6),
                    value_loss_weight=spec['training'].get('value_loss_weight', .25))
    report = dict(status='STARTING', roots=[dict(id=r['id'], status='NOT_STARTED') for r in planned],
                  dataset_sha256=fits['dataset_sha256'], fits_sha256=sha256_file(fit_dir/'fits.json'),
                  source_sha256=fits['source_sha256'], model_selection_frozen=True)
    write_json(output/'audit.json', report)
    try:
        with mp.get_context('spawn').Pool(int(spec.get('workers', 8)), initializer=_initialise,
                initargs=(str(dataset_dir), str(fit_dir), entries, manifest['source_sha256'], settings)) as pool:
            pending = pool.imap(_task, [(item, deadline) for item in planned], chunksize=1)
            for index in range(len(planned)):
                if time.monotonic() >= deadline:
                    raise TimeoutError('Held-out audit deadline')
                try:
                    row = pending.next(timeout=max(.001, deadline-time.monotonic()))
                except mp.TimeoutError as exc:
                    raise TimeoutError('Held-out audit worker deadline') from exc
                report['roots'][index] = row
                write_json(output/'audit.json', report)
        report['status'] = ('COMPLETE' if all(r['status'] == 'COMPLETE' for r in report['roots']) else 'INCOMPLETE')
    except Exception as exc:
        report.update(status='INCOMPLETE', reason=f'{type(exc).__name__}: {exc}')
    report['summary'] = summarise(report['roots'])
    write_json(output/'audit.json', report)
    return report
