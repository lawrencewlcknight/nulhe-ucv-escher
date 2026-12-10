"""Paired, seed-averaged full-game tests of learned public-river strategies.

Actual hole cards are used only by each policy's own action lookup and by the
payoff evaluator, never by the all-hand strategy constructor.
"""
import atexit
import json
import math
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import norm

from .checkpointing import LoadedHULHEPolicy, sha256_file
from .evaluate import AlwaysCallPolicy
from .evaluation_stats import estimate, sample_plan
from .fell_omen2 import FellOmen2Policy, validate_probabilities
from .game import load_hulhe_game
from .river_learning_data import EfficientBlueprintTables, prepare_root
from .river_learning_model import load_model, learned_profile
from .river_resolving import river_public
from .river_resolving_core import UnsupportedRange
from .river_resolving_evaluate import advance_to_river
from .train import write_json


def river_values(state, hero, blueprint, opponent, profiles, hand):
    """Integrate all river actions for BP and all four fitted profiles jointly."""
    def visit(position, path):
        if position.is_terminal():
            return np.repeat(position.returns()[hero]/100., 1+len(profiles))
        if position.is_chance_node():
            raise ValueError('River evaluation contains future chance')
        actor, legal = position.current_player(), position.legal_actions()
        policy = blueprint if actor == hero else opponent
        distribution = policy.action_probabilities(position)
        distribution = validate_probabilities([distribution.get(a, 0.) for a in range(3)], legal)
        bp = np.array([distribution[a] for a in legal])
        probabilities = [bp]
        for profile in profiles:
            if actor != hero or profile is None:
                probabilities.append(bp)
            else:
                p = validate_probabilities(profile[path][hand], legal)
                probabilities.append(np.array([p[a] for a in legal]))
        children = np.stack([visit(position.child(a), path+(a,)) for a in legal])
        return np.sum(np.stack(probabilities)*children.T, axis=1)
    return visit(state, ())


def group_scores(legs, entries):
    values = np.mean(legs, axis=0)
    by_arm = {arm: [float(values[i+1]) for i, e in enumerate(entries) if e['arm'] == arm]
              for arm in ('control', 'candidate')}
    if any(len(v) != 2 for v in by_arm.values()):
        raise ValueError('Both matched fitting seeds must be retained for each arm')
    baseline = float(values[0])
    candidate, control = float(np.mean(by_arm['candidate'])), float(np.mean(by_arm['control']))
    return dict(baseline_bb=baseline, candidate_bb=candidate, control_bb=control,
                delta_bb=candidate-baseline, control_delta_bb=control-baseline,
                candidate_control_bb=candidate-control, by_seed_bb={
                    f'{e["arm"]}_{e["seed"]}': float(values[i+1]) for i, e in enumerate(entries)})


def paired_group(blueprint, tables, models, entries, opponents, design, pair):
    seed = design['seed']
    deal = np.random.default_rng(np.random.SeedSequence([seed,pair,314159])).choice(52,9,replace=False)
    game = load_hulhe_game()
    row = dict(pair=pair, scores={}, inference=[])
    for label, opponent in opponents.items():
        legs = []
        for hero in (0,1):
            policies = [blueprint,opponent] if hero == 0 else [opponent,blueprint]
            state = advance_to_river(game,policies,deal,seed=seed,pair=pair,leg=hero)
            if state.is_terminal():
                legs.append(np.repeat(state.returns()[hero]/100.,1+len(models)))
                continue
            public = river_public(state)
            started = time.monotonic()
            deadline = started + design['max_root_seconds']
            def check():
                if time.monotonic() >= deadline:
                    raise TimeoutError('Public range/profile construction exceeded its guard')
            profiles, status, branch_fallbacks = [], 'LEARNED', 0
            try:
                floors = [0.,0.]; floors[1-hero] = design['opponent_likelihood_floor']
                cards, _, _, bp, reach = prepare_root(public,tables,check=check,likelihood_floors=floors)
                for model in models:
                    check()
                    profiles.append(learned_profile(model,public,hero,bp,reach,cards=cards,check=check))
                    branch_fallbacks += model.last_profile_diagnostics['unreachable_own_branches']
                check()
                own = tuple(np.flatnonzero(np.asarray(state.information_state_tensor(hero))[2:54]))
                hand = cards.lookup[own]
            except UnsupportedRange:
                # This predeclared fallback remains in the scored population.
                profiles, hand, status = [None]*len(models), None, 'BLUEPRINT_UNSUPPORTED_RANGE'
            legs.append(river_values(state,hero,blueprint,opponent,profiles,hand))
            row['inference'].append(dict(opponent=label,hero=hero,status=status,
                                         seconds=time.monotonic()-started,unreachable_own_branches=branch_fallbacks))
        row['scores'][label] = group_scores(legs, entries)
    return row


_context = None
_error = None


def initialise(policy, fit_dir, entries, assets, smoke, design, expected_hash):
    global _context, _error
    from multiprocessing.util import Finalize
    import signal
    torch.set_num_threads(1)
    _error = None
    opponents = {}
    def close():
        for opponent in opponents.values():
            if hasattr(opponent,'close'): opponent.close()
    def terminate(*_):
        close()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM,terminate)
    Finalize(None,close,exitpriority=10); atexit.register(close)
    try:
        if sha256_file(policy) != expected_hash:
            raise ValueError('Evaluation blueprint source checksum mismatch')
        blueprint = LoadedHULHEPolicy(load_hulhe_game(),policy)
        models = []
        for entry in entries:
            path = Path(fit_dir)/entry['path']
            if sha256_file(path) != entry['sha256']:
                raise ValueError('Frozen fitted model checksum mismatch')
            models.append(load_model(path,expected_sha256=entry['sha256'],expected_source_sha256=expected_hash))
        opponents['fo2'] = AlwaysCallPolicy() if smoke else FellOmen2Policy(load_hulhe_game(),assets,free_fold='check')
        opponents['p320'] = blueprint
        _context = (blueprint,EfficientBlueprintTables(blueprint),models,entries,opponents,design)
    except Exception as exc:
        _error = f'{type(exc).__name__}: {exc}'
        close()


def task(pair):
    if _error: raise RuntimeError(_error)
    return paired_group(*_context,pair)


def collect(pool,count,offset,workers,deadline,path):
    rows = []
    with Path(path).open('x') as handle:
        for start in range(offset,offset+count,workers*2):
            stop = min(offset+count,start+workers*2)
            pending = pool.imap(task,range(start,stop))
            for _ in range(start,stop):
                remaining = deadline-time.monotonic()
                if remaining <= 0: return rows
                try: row = pending.next(timeout=remaining)
                except mp.TimeoutError: return rows
                handle.write(json.dumps(row,allow_nan=False)+'\n'); handle.flush()
                rows.append(row)
    return rows


def plan_confirmation(pilot,design,rate,remaining_seconds):
    plan = sample_plan([r['scores']['fo2']['delta_bb'] for r in pilot],
        minimum=design['minimum_groups'],maximum=design['maximum_groups'],
        effect_bb100=design['target_effect_bb100'],alpha=design['alpha'],power=design['power'])
    affordable = max(0,int(.8*remaining_seconds*rate))
    selected = min(plan['selected'],affordable)
    variance = plan['pilot_variance_bb2']
    plan.update(affordable_groups=affordable,selected=selected,
        feasible=selected>=design['minimum_groups'],groups_per_second=rate,
        remaining_seconds=remaining_seconds,estimated_confirmation_seconds=selected/rate,
        power_limited=selected<plan['required'],pilot_excluded=True,
        fixed_before_confirmation=True,selection_uses='variance and whole-pipeline throughput only')
    if selected and variance > 0:
        z = norm.ppf(1-design['alpha']/2)
        shift = design['target_effect_bb100']/100 * math.sqrt(selected/variance)
        plan['estimated_power'] = float(norm.cdf(-z-shift)+norm.sf(z-shift))
        plan['estimated_detectable_effect_bb100'] = float(100*(z+norm.ppf(design['power']))*math.sqrt(variance/selected))
    else:
        plan['estimated_power'] = None
        plan['degenerate_pilot'] = True
        plan['power_limited'] = True
    return plan


def summarise(rows,complete):
    report = dict(primary='fo2.delta_bb', fitting_seed_count=2,
                  observation='Mean across both seeds and two seats within each independent deal group',
                  uncertainty='Deal-sampling uncertainty conditional on these two fitted seeds; not uncertainty over future training runs')
    for label in ('fo2','p320'):
        report[label] = {}
        if len(rows) < 2: continue
        for metric in ('baseline_bb','candidate_bb','control_bb','delta_bb','control_delta_bb','candidate_control_bb'):
            stat = estimate([r['scores'][label][metric] for r in rows],complete=complete)
            if (label,metric) != ('fo2','delta_bb'):
                stat['confirmatory'] = False
                stat['interpretation'] = 'secondary descriptive interval'
            report[label][metric] = stat
    inference = [v for row in rows for v in row['inference']]
    report['inference'] = dict(river_entries=len(inference),
        fallback_count=sum(v['status']!='LEARNED' for v in inference),
        unreachable_own_branches=sum(v.get('unreachable_own_branches',0) for v in inference),
        mean_seconds=float(np.mean([v['seconds'] for v in inference])) if inference else None)
    return report


def evaluate(policy,fit_dir,assets,output,*,spec,deadline):
    output = Path(output); output.mkdir(parents=True,exist_ok=False)
    manifest = json.loads((Path(fit_dir)/'fits.json').read_text())
    entries = manifest['models']
    expected = {(arm,seed) for arm in ('control','candidate') for seed in spec['training']['fit_seeds']}
    if len(entries)!=4 or {(e['arm'],e['seed']) for e in entries} != expected:
        raise ValueError('Evaluation requires both matched seeds of both arms')
    report = dict(status='STARTING',smoke=spec['smoke'],
        opponent_variant='check_call_fixture' if spec['smoke'] else 'FO2_free_fold_to_check')
    design, workers = spec['evaluation'],spec['workers']
    try:
        with mp.get_context('spawn').Pool(workers,initializer=initialise,
                initargs=(str(policy),str(fit_dir),entries,str(assets),spec['smoke'],design,spec['policy_sha256'])) as pool:
            started = time.monotonic()
            pilot = collect(pool,design['pilot_groups'],0,workers,deadline,output/'pilot.jsonl')
            write_json(output/'pilot.json',summarise(pilot,False))
            if len(pilot)!=design['pilot_groups']:
                report['status']='INCOMPLETE_PILOT'; return report
            plan = plan_confirmation(pilot,design,len(pilot)/(time.monotonic()-started),max(0,deadline-time.monotonic()))
            write_json(output/'plan.json',plan); report['plan']=plan
            if not plan['feasible']:
                report['status']='INFEASIBLE_WITHIN_BUDGET'; return report
            rows = collect(pool,plan['selected'],design['pilot_groups'],workers,deadline,output/'confirmation.jsonl')
            complete = len(rows)==plan['selected']
            report.update(status='COMPLETE' if complete else 'INCOMPLETE_CONFIRMATION',
                completed_groups=len(rows),results=summarise(rows,complete and not spec['smoke']))
    except BaseException as exc:
        report.update(status='FAILED',reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(output/'report.json',report)
    return report
