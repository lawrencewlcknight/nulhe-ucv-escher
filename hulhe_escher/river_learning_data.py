"""Frozen public-river panels and full-range CFR+ teaching targets.

These are auxiliary policy/value targets, never instantaneous UCV regret updates.
Both players' action-reach factors and exact card compatibility define each local
imperfect-information game. No actual dealt private hand enters a root artifact.
"""
from __future__ import annotations

from collections import OrderedDict
from itertools import combinations
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import time

import numpy as np

from .checkpointing import LoadedHULHEPolicy, sha256_file
from .game import load_hulhe_game
from .position_investigation.common import visible_position
from .river_resolving import BlueprintTables
from .river_resolving_core import (RiverCards, UnsupportedRange, counterfactual_values,
                                   compatible_joint_distribution,
                                   regret_policy, river_tree, terminal_value)
from .strategic_audit.library import build_state, canonical_board, digest
from .train import write_json


class EfficientBlueprintTables(BlueprintTables):
    """Batched frozen inference, with bounded public-prefix caching.

    Batched GEMMs need not be bitwise equal to singleton inference. This module
    uses this same declared batched blueprint for every arm's local targets.
    """
    def table(self, public, check=lambda: None):
        key = digest(public)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        board = list(public['board'])
        actions = [list(a) for a in public['actions']]
        actor = (0 if len(actions) == 1 else 1) ^ (len(actions[-1]) % 2)
        hands = list(combinations([c for c in range(52) if c not in board], 2))
        rows = []
        for start in range(0, len(hands), 256):
            check()
            states = [build_state(dict(board=board, actions=actions, hero=actor, hole=list(h)))[0]
                      for h in hands[start:start+256]]
            if hasattr(self.policy, 'model') and hasattr(self.policy, '_torch'):
                torch = self.policy._torch
                encoder = self.policy.feature_encoder
                features = np.stack([s.information_state_tensor(actor) if encoder is None else
                                     encoder.information_state(s, actor) for s in states])
                masks = np.asarray([s.legal_actions_mask(actor) for s in states], dtype=bool)
                with torch.inference_mode():
                    logits = self.policy.model(torch.as_tensor(features, dtype=torch.float32))
                    mask = torch.as_tensor(masks, dtype=torch.bool)
                    probability = torch.softmax(logits.masked_fill(~mask, -1e21), dim=-1).cpu().numpy()
            else:
                probabilities = [self.policy.action_probabilities(s) for s in states]
                probability = np.array([[p.get(a, 0.) for a in range(3)] for p in probabilities])
            if not np.isfinite(probability).all() or np.any(probability < 0):
                raise FloatingPointError('Invalid blueprint probabilities')
            mass = probability.sum(1, keepdims=True)
            if np.any(mass <= 0):
                raise ValueError('Empty blueprint legal policy')
            rows.append(probability / mass)
        result = (np.concatenate(rows), {h: i for i, h in enumerate(hands)})
        self.cache[key] = result
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return result


def data_settings(spec, smoke=False):
    """One configuration namespace, with explicit tiny smoke defaults."""
    data = dict(spec.get('data', {}))
    defaults = dict(train_roots=2 if smoke else 2048, validation_roots=1 if smoke else 256,
                    audit_roots=1 if smoke else 256, seed=int(spec.get('seed', 20261210)),
                    exploration_probability=.25, exploration_epsilon=.1,
                    teacher_iterations=4 if smoke else 4096,
                    average_delay=0 if smoke else 16, max_root_seconds=300., max_trials=500000,
                    opponent_likelihood_floor=spec.get('training', {}).get('opponent_likelihood_floor', 1e-6))
    settings = {key: data.get(key, spec.get(key, value)) for key, value in defaults.items()}
    for key in ('train_roots', 'validation_roots', 'audit_roots', 'teacher_iterations', 'max_trials'):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if not 0 <= settings['average_delay'] < settings['teacher_iterations']:
        raise ValueError('Averaging delay must leave at least one averaging iteration')
    for key in ('exploration_probability', 'exploration_epsilon'):
        if not 0 <= settings[key] <= 1:
            raise ValueError(f'{key} outside [0,1]')
    if settings['max_root_seconds'] <= 0:
        raise ValueError('Positive root timeout required')
    return settings


def split_for_family(family, settings):
    """A suit-canonical flop orbit has one permanent, outcome-blind partition."""
    counts = [settings[k] for k in ('train_roots', 'validation_roots', 'audit_roots')]
    value = int(digest([settings['seed'], 'flop-family-split', list(family)])[:16], 16) / 2**64
    cut = np.cumsum(counts) / sum(counts)
    return ('train', 'validation', 'audit')[min(int(np.searchsorted(cut, value, side='right')), 2)]


def make_panel(blueprint, settings, check=lambda: None):
    """Sample river entries by reach, before evaluating any teacher or outcome.

    A trajectory is exploratory with the predeclared probability; its action
    policy is epsilon-uniform mixed with the blueprint. The selected mode and
    epsilon are recorded and used when constructing both players' root ranges.
    Duplicate full-board orbits across different flop families are rejected so
    a transposed board cannot bridge partitions. Quota rejection occurs before
    solving and depends only on public cards, histories, and the locked split.
    """
    wanted = dict(zip(('train', 'validation', 'audit'),
                      [settings[k] for k in ('train_roots', 'validation_roots', 'audit_roots')]))
    rows, counts, seen, board_families = [], {k: 0 for k in wanted}, set(), {}
    game = load_hulhe_game()
    for trial in range(settings['max_trials']):
        check()
        rng = np.random.default_rng(np.random.SeedSequence([settings['seed'], trial, 7101]))
        deal = rng.choice(52, 9, replace=False)
        exploratory = bool(rng.random() < settings['exploration_probability'])
        epsilon = float(settings['exploration_epsilon'] if exploratory else 0.)
        state = game.new_initial_state()
        chance, dealt = iter(deal), 0
        while not state.is_terminal():
            check()
            if state.is_chance_node():
                state.apply_action(int(next(chance)))
                dealt += 1
                continue
            if dealt == 9:
                break
            legal = state.legal_actions()
            probabilities = blueprint.action_probabilities(state)
            p = np.array([probabilities.get(a, 0.) for a in legal], dtype=float)
            if not np.isfinite(p).all() or np.any(p < 0) or p.sum() <= 0:
                raise ValueError('Invalid collection policy')
            p = (1-epsilon) * p / p.sum() + epsilon / len(legal)
            state.apply_action(int(rng.choice(legal, p=p)))
        if state.is_terminal():
            continue
        position = visible_position(state)
        public = dict(board=position['board'], actions=position['actions'][:3] + [[]])
        family = canonical_board(public['board'][:3])
        split = split_for_family(family, settings)
        if counts[split] >= wanted[split]:
            continue
        full = canonical_board(public['board'])
        if full in board_families and board_families[full] != family:
            continue
        key = digest([public, epsilon])
        if key in seen:
            continue
        seen.add(key)
        board_families[full] = family
        rows.append(dict(id=f'root-{len(rows):05d}', family=list(family), split=split,
                         public=public, exploration_epsilon=epsilon,
                         collection_mode='exploration' if exploratory else 'blueprint', exploratory=exploratory, trial=trial))
        counts[split] += 1
        if counts == wanted:
            return rows
    raise RuntimeError(f'Panel collection exhausted {settings["max_trials"]} trials: {counts} of {wanted}')


def root_reaches(public, tables, hands, *, epsilon=0., likelihood_floors=(0., 0.), check=lambda: None):
    """Exact factorized action likelihoods, never conditioned on actual holes."""
    if len(likelihood_floors) != 2 or any(not 0 <= x < 1 for x in likelihood_floors):
        raise ValueError('Two likelihood floors in [0,1) required')
    logs = np.zeros((2, len(hands)))
    for street, actions in enumerate(public['actions'][:3]):
        board = public['board'][:(0, 3, 4)[street]]
        for index, action in enumerate(actions):
            check()
            actor = (0 if street == 0 else 1) ^ (index % 2)
            prefix = dict(board=board, actions=public['actions'][:street] + [actions[:index]])
            probabilities = tables.subset(prefix, hands, check)
            # Legality is shared by all hands; zero blueprint probability is
            # not evidence an action is illegal.
            native, _ = build_state(dict(prefix, hero=actor, hole=hands[0].tolist()))
            legal = native.legal_actions()
            mixed = (1-epsilon)*probabilities[:, legal] + epsilon/len(legal)
            if likelihood_floors[actor]:
                mixed = np.maximum(mixed, likelihood_floors[actor])
                mixed /= mixed.sum(1, keepdims=True)
            p = mixed[:, legal.index(action)]
            with np.errstate(divide='ignore'):
                logs[actor] += np.log(p)
    reaches = np.zeros_like(logs)
    for player in (0, 1):
        finite = np.isfinite(logs[player])
        if not finite.any():
            raise UnsupportedRange('Generating strategy assigns zero mass to this public prefix')
        reaches[player, finite] = np.exp(logs[player, finite] - logs[player, finite].max())
        reaches[player] /= reaches[player].sum()
    return reaches


def prepare_root(public, tables, *, epsilon=0., likelihood_floors=(0., 0.), check=lambda: None):
    cards = RiverCards(public['board'])
    root, nodes = river_tree(public)
    reach = root_reaches(public, tables, cards.hands, epsilon=epsilon, likelihood_floors=likelihood_floors, check=check)
    blueprint = {}
    for node in nodes.values():
        check()
        if not node.terminal:
            prefix = dict(board=public['board'], actions=public['actions'][:3] + [list(node.path)])
            blueprint[node.path] = tables.subset(prefix, cards.hands, check)
    return cards, root, nodes, blueprint, reach


def profile_diagnostics(cards, root, strategy, reach, check=lambda: None):
    """Independent best-response recursion; integrate hidden hands before max."""
    reach, marginal, log_mass = compatible_joint_distribution(cards, reach)
    values, responses = [], []
    for player in (0, 1):
        denominator = cards.compatible_mass(reach[1-player])
        for destination, best_response in ((values, False), (responses, True)):
            cfv = counterfactual_values(cards, root, strategy, player, reach[1-player],
                                        best_response=best_response, check=check)
            conditional = np.divide(cfv, denominator, out=np.zeros_like(cfv), where=denominator > 0)
            destination.append(float(marginal[player] @ conditional))
    gap = sum(responses) - sum(values)
    if not np.isfinite(values + responses).all() or gap < -1e-8 or abs(sum(values)) > 1e-8:
        raise ArithmeticError('Invalid zero-sum profile assessment')
    return dict(values_bb=values, best_response_values_bb=responses,
                nash_conv_bb=max(0., float(gap)), compatible_joint_mass=float(np.exp(log_mass)),
                compatible_joint_log_mass=log_mass)


def solve_teacher(cards, root, nodes, reach, iterations, *, average_delay=16, check=lambda: None):
    """Unconstrained two-player CFR+ with delayed linear own-reach averaging.

    This is a fixed-range local zero-sum game, not the earlier max-margin safe
    gadget. It carries no full-game safety guarantee. Every legal native action
    and every board-compatible hand remains in the game.
    """
    if iterations < 1 or not 0 <= average_delay < iterations:
        raise ValueError('Invalid CFR budget or averaging delay')
    decisions = [node for node in nodes.values() if not node.terminal]
    count = len(cards.hands)
    regrets = {node.path: np.zeros((count, 3)) for node in decisions}
    totals = {node.path: np.zeros((count, 3)) for node in decisions}
    snapshots, diagnostics = {}, {}
    halfway = max(average_delay+1, iterations//2)
    budgets = {halfway, iterations}
    for iteration in range(1, iterations+1):
        check()
        for player in (0, 1):
            policies = {n.path: regret_policy(regrets[n.path], n.legal) for n in decisions}
            def visit(node, other):
                if node.terminal:
                    return terminal_value(cards, node, other, player)
                pi = policies[node.path]
                if node.actor == player:
                    action_values = np.stack([visit(node.children[a], other) for a in node.legal], axis=1)
                    value = (action_values*pi[:, node.legal]).sum(1)
                    regrets[node.path][:, node.legal] = np.maximum(
                        0., regrets[node.path][:, node.legal] + action_values-value[:, None])
                    return value
                return sum(visit(node.children[a], other*pi[:, a]) for a in node.legal)
            visit(root, reach[1-player])
        policies = {n.path: regret_policy(regrets[n.path], n.legal) for n in decisions}
        weight = max(0, iteration-average_delay)
        if weight:
            def accumulate(node, own):
                if node.terminal:
                    return
                pi = policies[node.path]
                totals[node.path] += weight*own[node.actor, :, None]*pi
                for action, child in node.children.items():
                    descendant = own.copy()
                    descendant[node.actor] *= pi[:, action]
                    accumulate(child, descendant)
            accumulate(root, reach.copy())
        if iteration in budgets:
            averaged = {}
            for node in decisions:
                total = totals[node.path]
                mass = total.sum(1, keepdims=True)
                fallback = np.zeros_like(total)
                fallback[:, node.legal] = 1/len(node.legal)
                averaged[node.path] = np.divide(total, mass, out=fallback, where=mass > 0)
                if not np.isfinite(averaged[node.path]).all():
                    raise FloatingPointError('Nonfinite averaged teacher')
            snapshots[iteration] = averaged
            diagnostics[str(iteration)] = profile_diagnostics(cards, root, averaged, reach, check)
    first, last = snapshots[halfway], snapshots[iterations]
    delta = float(np.mean([np.abs(first[path]-last[path]).sum(1).mean() for path in last]))
    return last, dict(iterations=iterations, average_delay=average_delay,
                      snapshots=diagnostics, halfway_iteration=halfway,
                      halfway_to_final_mean_policy_l1=delta,
                      convergence_measured=True, converged_claim=False)


def profile_samples(cards, root, strategies, root_reach, check=lambda: None):
    """Targets and descendant beliefs from the same exported complete profile."""
    root_reach, _, root_log_mass = compatible_joint_distribution(cards, root_reach)
    samples, unreachable = [], []
    def visit(node, reach):
        check()
        if node.terminal:
            return
        try:
            normalized, _, conditional_log_joint = compatible_joint_distribution(cards, reach)
        except UnsupportedRange:
            unreachable.append(node.path)
            return
        # Keep absolute node reach for the sample weight; factor normalisation
        # is only for conditioning. Log products avoid an arbitrary cutoff on
        # positive but rare public branches (also on platforms where longdouble
        # has the same range as float64).
        log_joint = conditional_log_joint + np.log(reach.sum(1)).sum()
        values = []
        for player in (0, 1):
            denominator = cards.compatible_mass(normalized[1-player])
            cfv = counterfactual_values(cards, node, strategies, player, normalized[1-player], check=check)
            values.append(np.divide(cfv, denominator, out=np.zeros_like(cfv), where=denominator > 0))
        # This scale is public and invariant across the two teachers. Maximum
        # legal payoff is conservative and avoids division by tiny pot values.
        def maximum_payoff(n):
            if n.terminal:
                return abs(n.fold_value) if n.fold_value is not None else n.stake
            return max(maximum_payoff(c) for c in n.children.values())
        samples.append(dict(path=node.path, actor=node.actor, legal=node.legal,
                            reach=normalized, policy=strategies[node.path].copy(),
                            values=np.asarray(values), node_probability=float(np.exp(log_joint-root_log_mass)),
                            pot_scale_bb=max(1., float(maximum_payoff(node)))))
        for action, child in node.children.items():
            descendant = reach.copy()
            descendant[node.actor] *= strategies[node.path][:, action]
            visit(child, descendant)
    visit(root, np.asarray(root_reach, dtype=float))
    return samples, unreachable


def rebuild_profile_samples(result, check=lambda: None):
    """Recreate descendants from saved profiles without solving or selecting.

    The original root, split, reaches and complete strategies are retained.
    Invalid roots/profiles fail the repair instead of silently dropping data.
    """
    if result.get('diagnostics', {}).get('status') != 'COMPLETE':
        raise ValueError('Only a complete saved teacher root can be repaired')
    cards = RiverCards(result['public']['board'])
    root, nodes = river_tree(result['public'])
    if not np.array_equal(result['hands'], cards.hands):
        raise ValueError('Saved hand enumeration differs from the public board')
    compatible_joint_distribution(cards, result['root_reach'])
    expected = {path for path, node in nodes.items() if not node.terminal}
    rebuilt, unreachable, changes = {}, {}, {}
    for arm, key in (('control', 'blueprint'), ('candidate', 'teacher')):
        profile = result[key]
        if set(profile) != expected:
            raise ValueError(f'{arm}: saved profile does not cover the native tree')
        for path in expected:
            check()
            probability = np.asarray(profile[path])
            legal = nodes[path].legal
            if (probability.shape != (len(cards.hands), 3)
                    or not np.isfinite(probability).all() or (probability < 0).any()
                    or not np.allclose(probability.sum(1), 1., rtol=0., atol=1e-5)
                    or np.any(probability[:, list(set(range(3))-set(legal))] != 0)):
                raise ValueError(f'{arm}: invalid saved policy at path {path}')
        rebuilt[arm], unreachable[arm] = profile_samples(
            cards, root, profile, result['root_reach'], check)
        for sample in rebuilt[arm]:
            compatible_joint_distribution(cards, sample['reach'])
            if not np.isfinite(sample['values']).all():
                raise FloatingPointError(f'{arm}: nonfinite values at path {sample["path"]}')
        before = {tuple(s['path']) for s in result['samples'][arm]}
        after = {tuple(s['path']) for s in rebuilt[arm]}
        changes[arm] = dict(before_samples=len(before), after_samples=len(after),
                            removed_paths=sorted(before-after), added_paths=sorted(after-before))
    repaired = dict(result)
    repaired['samples'] = rebuilt
    repaired['diagnostics'] = dict(result['diagnostics'], unreachable_paths=unreachable,
                                   sample_support_repair=dict(version=1, arms=changes,
                                       source_profiles_retained=True, teacher_resolved=False))
    return repaired


def build_root(row, policy, settings, deadline):
    """One public root; return an explicit failed artifact on technical failure."""
    started = time.monotonic()
    stop = min(deadline, started+settings['max_root_seconds'])
    def check():
        if time.monotonic() >= stop:
            raise TimeoutError('Public root target-generation deadline')
    result = dict(row, diagnostics=dict(status='STARTING'))
    try:
        tables = EfficientBlueprintTables(policy, capacity=64)
        cards, root, nodes, blueprint, reach = prepare_root(
            row['public'], tables, epsilon=row['exploration_epsilon'], check=check)
        deployment_reach, deployment_errors = {}, {}
        for hero in (0, 1):
            try:
                deployment_reach[hero] = root_reaches(row['public'], tables, cards.hands,
                    likelihood_floors=tuple(0. if p == hero else settings['opponent_likelihood_floor'] for p in (0, 1)),
                    check=check)
            except UnsupportedRange as exc:
                deployment_errors[hero] = str(exc)
        prepared = time.monotonic()
        teacher, convergence = solve_teacher(cards, root, nodes, reach, settings['teacher_iterations'],
                                             average_delay=settings['average_delay'], check=check)
        control, control_unreachable = profile_samples(cards, root, blueprint, reach, check)
        candidate, candidate_unreachable = profile_samples(cards, root, teacher, reach, check)
        baseline = profile_diagnostics(cards, root, blueprint, reach, check)
        final = convergence['snapshots'][str(settings['teacher_iterations'])]
        result.update(hands=cards.hands, root_reach=reach, blueprint=blueprint, teacher=teacher,
                      deployment_root_reach=deployment_reach, deployment_reach_errors=deployment_errors,
                      samples=dict(control=control, candidate=candidate), diagnostics=dict(
                          status='COMPLETE', hands=len(cards.hands), public_nodes=len(nodes),
                          prepare_seconds=prepared-started, blueprint=baseline, teacher=final,
                          convergence=convergence,
                          nash_conv_change_bb=final['nash_conv_bb']-baseline['nash_conv_bb'],
                          unreachable_paths=dict(control=control_unreachable, candidate=candidate_unreachable),
                          teacher_selected_by_outcomes=False))
    except Exception as exc:
        result['diagnostics'] = dict(status='FAILED', reason=f'{type(exc).__name__}: {exc}',
                                     teacher_selected_by_outcomes=False)
    result['diagnostics']['wall_seconds'] = time.monotonic()-started
    return result


def load_root(path):
    with Path(path).open('rb') as handle:
        result = pickle.load(handle)
    if result.get('diagnostics', {}).get('status') != 'COMPLETE':
        raise ValueError('Incomplete teacher root cannot be used for fitting')
    return result


_worker_policy = None
_worker_error = None


def _initialise(policy_path):
    global _worker_policy, _worker_error
    import torch
    torch.set_num_threads(1)
    _worker_error = None
    try:
        _worker_policy = LoadedHULHEPolicy(load_hulhe_game(), policy_path)
    except Exception as exc:
        _worker_error = f'{type(exc).__name__}: {exc}'


def _task(task):
    row, settings, deadline, directory = task
    if _worker_error:
        artifact = dict(row, diagnostics=dict(status='FAILED', reason=_worker_error, wall_seconds=0.))
    else:
        artifact = build_root(row, _worker_policy, settings, deadline)
    path = Path(directory) / f'{row["id"]}.pkl'
    with path.open('xb') as handle:
        pickle.dump(artifact, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return dict(id=row['id'], family=row['family'], split=row['split'], path=path.name,
                sha256=sha256_file(path), diagnostics=artifact['diagnostics'])


def make_dataset(policy_path, output, spec, workers, deadline, smoke=False):
    """Lock panel first, then stream bounded worker artifacts and their hashes.

    COMPLETE requires every predeclared root. Failed teachers remain listed and
    cannot be silently replaced, pruned, or accepted through benefit screening.
    """
    import torch
    if workers < 1:
        raise ValueError('Positive worker count required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output/'dataset.json').exists():
        raise FileExistsError('Refusing to overwrite a locked dataset manifest')
    settings = data_settings(spec, smoke)
    torch.set_num_threads(1)
    source_hash = sha256_file(policy_path)
    manifest = dict(status='STARTING', source_sha256=source_hash, settings=settings,
                    roots=[], smoke=bool(smoke), split_unit='suit_canonical_flop_family',
                    targets='unconstrained_full_range_CFR_plus_delayed_linear_average',
                    actual_private_cards_in_artifacts=False)
    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError('Dataset deadline')
    try:
        policy = LoadedHULHEPolicy(load_hulhe_game(), policy_path)
        panel = make_panel(policy, settings, check)
        manifest['panel_sha256'] = digest(panel)
        write_json(output/'panel.json', dict(rows=panel, sha256=manifest['panel_sha256']))
        manifest['roots'] = [dict(id=r['id'], family=r['family'], split=r['split'],
                                  path=None, sha256=None, diagnostics=dict(status='NOT_STARTED')) for r in panel]
        write_json(output/'dataset.json', manifest)
        with mp.get_context('spawn').Pool(workers, initializer=_initialise, initargs=(str(policy_path),)) as pool:
            pending = pool.imap(_task, [(r, settings, deadline, str(output)) for r in panel], chunksize=1)
            for index in range(len(panel)):
                check()
                try:
                    row = pending.next(timeout=max(.001, deadline-time.monotonic()))
                except mp.TimeoutError as exc:
                    raise TimeoutError('Dataset worker deadline') from exc
                manifest['roots'][index] = row
                write_json(output/'dataset.json', manifest)
        manifest['status'] = ('COMPLETE' if all(r['diagnostics']['status'] == 'COMPLETE'
                                              for r in manifest['roots']) else 'INCOMPLETE')
    except Exception as exc:
        manifest.update(status='INCOMPLETE', reason=f'{type(exc).__name__}: {exc}')
    finally:
        manifest['source_preserved'] = sha256_file(policy_path) == source_hash
        if not manifest['source_preserved']:
            manifest.update(status='FAILED', reason='Source policy changed')
        manifest['completed_roots'] = sum(r['diagnostics']['status'] == 'COMPLETE' for r in manifest['roots'])
        write_json(output/'dataset.json', manifest)
    return manifest
