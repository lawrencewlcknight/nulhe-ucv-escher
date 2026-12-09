"""Pinned P200 identities, paired inference, bounded evaluation and Batch packaging."""
from copy import deepcopy
import json
import pickle

import numpy as np
import pytest
import torch

from test_policy_sampling_experiment import frozen_source
from hulhe_escher import p200_round_robin as comparison
from hulhe_escher.checkpointing import load_checkpoint_payload, sha256_file
from hulhe_escher.features import make_feature_encoder, StructuredHULHEMLP
from hulhe_escher.deep_model import DeepResidualHULHEMLP
from hulhe_escher.scaling_config import scaling_config, deep_scaling_config, hybrid_scaling_config
from hulhe_escher.hybrid_model import HybridResidualHULHEMLP
from hulhe_escher.sequential_model import ProtectedSequentialNetwork
from hulhe_escher.sequential_training import sequential_config


@pytest.fixture
def pinned(frozen_source, tmp_path, monkeypatch):
    torch.set_num_threads(1)
    _, policy = frozen_source
    base = load_checkpoint_payload(policy)
    root = tmp_path/'inputs'
    root.mkdir()
    files, policies = {}, {}
    for label, iteration in zip(comparison.LABELS, (1126, 1943, 1703, 1516, 1347)):
        payload = deepcopy(base)
        if label != 'Standard-P200':
            if label == 'Sequential-P200':
                config=sequential_config()
                encoder=make_feature_encoder(config['feature_encoder_id'])
                model=ProtectedSequentialNetwork(encoder.policy_layout)
            else:
                factory,cls={'Wide-P200':(scaling_config,StructuredHULHEMLP),
                    'Deep-P200':(deep_scaling_config,DeepResidualHULHEMLP),
                    'Hybrid-P200':(hybrid_scaling_config,HybridResidualHULHEMLP)}[label]
                config=factory(small=True)
                encoder=make_feature_encoder(config['feature_encoder_id'])
                model=cls(encoder.policy_layout,config['average_policy_network_layers'],3,
                          branch_width=config['structured_branch_width'])
            payload.update(training_config=config, policy_state_dict=model.state_dict(),
                policy_model=model.checkpoint_metadata(),
                policy_network_layers=config['average_policy_network_layers'])
        payload.update(outer_iteration=iteration, training_elapsed_seconds=720700.)
        with (root/(label+'.pkl')).open('wb') as f:
            pickle.dump(payload, f)
        marker = dict(label='P200', outer_iteration=iteration, smoke=False, active_seconds=720700.,
            sha256=sha256_file(root/(label+'.pkl')),
            metrics=dict(policy_validation=dict(group_sampling='objective_mass')))
        if label == 'Sequential-P200':
            marker['metrics']['policy_validation'].update(policy_sampling_seed=[payload['seed'],iteration],
                protected_training=dict(protocol='protected_selective_v1',coefficient=.3))
        (root/(label+'.json')).write_text(json.dumps(marker))
        policies[label] = dict(iteration=iteration, active_seconds=720700., model=payload['policy_model'])
    for path in root.iterdir():
        files[path.name] = dict(uri='gs://test/source/'+path.name, sha256=sha256_file(path))
    sources = tmp_path/'sources.json'
    sources.write_text(json.dumps(dict(files=files, policies=policies)))
    monkeypatch.setattr(comparison, 'SOURCES', sources)
    return root


def test_hashes_checked_before_deserialisation(pinned, monkeypatch):
    specs, _ = comparison.verify_inputs(pinned)
    assert len(specs) == 5
    (pinned/'Deep-P200.pkl').write_bytes(b'wrong')
    monkeypatch.setattr(comparison, 'load_checkpoint_payload', lambda p: pytest.fail('hash check first'))
    with pytest.raises(ValueError, match='checksum'):
        comparison.verify_inputs(pinned)


@pytest.mark.parametrize('field,value', [('outer_iteration', 953), ('training_elapsed_seconds', 115200.),
                                         ('feature_encoder', {'wrong': True}), ('policy_model', {'type':'wrong'})])
def test_wrong_identity_or_contract_rejected(pinned, monkeypatch, field, value):
    original = comparison.load_checkpoint_payload
    def wrong(path):
        p = original(path)
        if path.name.startswith('Deep'):
            p[field] = value
        return p
    monkeypatch.setattr(comparison, 'load_checkpoint_payload', wrong)
    with pytest.raises(ValueError, match='mismatch|matched'):
        comparison.verify_inputs(pinned)


def test_uncorrected_export_rejected_even_with_matching_file_hash(pinned):
    path = pinned/'Standard-P200.json'
    marker = json.loads(path.read_text())
    marker['metrics']['policy_validation']['group_sampling'] = 'uniform'
    path.write_text(json.dumps(marker))
    sources = json.loads(comparison.SOURCES.read_text())
    sources['files'][path.name]['sha256'] = sha256_file(path)
    comparison.SOURCES.write_text(json.dumps(sources))
    with pytest.raises(ValueError, match='provenance'):
        comparison.verify_inputs(pinned)


def rows(values):
    return [dict(pair_id=j, **{name: dict(mean_bb=v*(i+1), legs_bb=[v*(i+1)-1, v*(i+1)+1])
             for i, (name, *_) in enumerate(comparison.MATCHUPS)}) for j,v in enumerate(values)]


def test_ten_pairings_and_power_plan():
    data = rows([-2., -1., 1., 2.])
    assert len({frozenset([a,b]) for _,a,b,_ in comparison.MATCHUPS}) == 10
    assert len({s for *_,s in comparison.MATCHUPS}) == 10
    assert all(sum(label in (a,b) for _,a,b,_ in comparison.MATCHUPS) == 4 for label in comparison.LABELS)
    plan = comparison.common_plan(data, 1000., 10000.)
    assert plan['alpha_per_test'] == .005 and plan['familywise_alpha'] == .05
    assert plan['total_confirmation_hands'] == 20*plan['selected']
    assert plan['hands_per_matchup'] == 2*plan['selected']
    assert all(p['alpha'] == .005 and p['power'] == .9 and p['pilot_excluded'] for p in plan['by_matchup'].values())
    assert all(p['selected'] == plan['selected'] for p in plan['by_matchup'].values())
    short = comparison.common_plan(data, 1., 1.)
    assert not short['full_selected_sample_fits'] and short['selected'] == plan['selected']
    shifted = comparison.common_plan(rows([998.,999.,1001.,1002.]), 1000., 10000.)
    assert plan == shifted  # Planning depends on variance, never how favourable pilot scores look.
    first = plan['by_matchup'][comparison.MATCHUPS[0][0]]
    assert first['estimated_power_at_target'] >= .9
    assert first['estimated_detectable_effect_bb100'] <= 1.
    assert plan['power_limited']  # Higher-variance pairings cannot achieve the target within the cap.
    zero = comparison.common_plan(rows([0.,0.]), 1e9, 1e9)
    assert zero['power_limited'] and all(p['variance_unresolved'] for p in zero['by_matchup'].values())
    assert all(p['estimated_power_at_target'] is None for p in zero['by_matchup'].values())


def test_compact_scores_preserve_estimates_and_reject_bad_groups():
    data = rows([1., 2., 3., 4.])
    compact = comparison.ScoreRows(4)
    for row in data: compact.append(row)
    assert compact.values.nbytes == 4*10*8
    for name,*_ in comparison.MATCHUPS:
        np.testing.assert_array_equal(comparison.observations(compact, name), comparison.observations(data, name))
        assert comparison.estimate(comparison.observations(compact,name),alpha=.005) == comparison.estimate(comparison.observations(data,name),alpha=.005)
    assert comparison.common_plan(compact, 1000., 10000.) == comparison.common_plan(data, 1000., 10000.)
    with pytest.raises(ValueError, match='deal group'): compact.append(data[0])
    bad = comparison.ScoreRows(4)
    with pytest.raises(ValueError, match='deal group'): bad.append(data[1])
    name = comparison.MATCHUPS[0][0]
    data[0][name]['mean_bb'] += 1
    with pytest.raises(ValueError, match='two finite'): bad.append(data[0])
    data[0][name]['mean_bb'] -= 1
    data[0][name]['legs_bb'][0] = float('nan')
    with pytest.raises(ValueError, match='two finite'): bad.append(data[0])


def test_shared_deals_seats_and_action_streams(monkeypatch):
    from hulhe_escher import learning_evaluate as evaluator
    calls=[]
    def hand(game, policies, deal, **kw):
        calls.append((policies, deal, kw))
        return dict(returns_chips=[100,-100], actions=[])
    monkeypatch.setattr(evaluator, 'play_hand', hand)
    monkeypatch.setattr(evaluator, '_policies', dict(zip(comparison.LABELS, comparison.LABELS)))
    monkeypatch.setattr(evaluator, '_initialisation_error', None)
    evaluator.batch((comparison.DEAL_SEED, 0, 2, comparison.MATCHUPS))
    assert len(calls) == 40
    assert all(c[1] == calls[0][1] for c in calls[:20])
    assert all(c[1] == calls[20][1] for c in calls[20:])
    assert calls[0][1] != calls[20][1]
    for i,(_,a,b,offset) in enumerate(comparison.MATCHUPS):
        first, second = calls[2*i:2*i+2]
        assert first[0] == [a,b] and second[0] == [b,a]
        assert first[2]['leg'] == 0 and second[2]['leg'] == 1
        assert first[2]['seed'] == second[2]['seed'] == comparison.DEAL_SEED+offset


def test_actual_spawned_mixed_architecture_smoke(pinned, tmp_path):
    before = {p:sha256_file(p) for p in pinned.iterdir()}
    output = tmp_path/'evaluation'
    result = comparison.run_evaluation(pinned, output, workers=2, max_seconds=120, smoke=True)
    assert result['status'] == 'COMPLETE', result
    assert result['completed_groups'] == 8 and result['completed_hands'] == 160
    assert len(result['results']) == 10
    for r in result['results'].values():
        assert r['observations'] == [8] and not r['confirmatory']
        assert r['confidence'] == .995 and r['conclusion'] == 'smoke_only'
    assert all(sha256_file(p) == sha for p,sha in before.items())
    matrix = json.loads((output/'winrate_matrix.json').read_text())
    assert matrix['descriptive']
    for a in comparison.LABELS:
        for b in comparison.LABELS:
            assert matrix['matrix'][a][b] == -matrix['matrix'][b][a]


class FakePool:
    def __init__(self, *a, **kw): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass


@pytest.mark.parametrize('mode', ['complete', 'partial', 'error', 'pilot', 'budget', 'changed'])
def test_pilot_exclusion_and_no_partial_significance(tmp_path, monkeypatch, mode):
    verifications=[]
    def verify(*a):
        verifications.append(1)
        if mode == 'changed' and len(verifications)>1: raise ValueError('input changed')
        return {},{}
    monkeypatch.setattr(comparison, 'verify_inputs', verify)
    monkeypatch.setattr(comparison.mp, 'get_context', lambda _: type('Context', (), {'Pool':FakePool}))
    monkeypatch.setattr(comparison, 'PILOT_GROUPS', 4)
    monkeypatch.setattr(comparison, 'common_plan', lambda *a, **kw: dict(selected=4,
        by_matchup={}, full_selected_sample_fits=mode!='budget'))
    seeds = []
    def collect(pool, *, seed, count, rows, **kw):
        seeds.append(seed)
        if len(seeds) == 1:
            values = [999.]*(1 if mode=='pilot' else count)
        else:
            assert (tmp_path/'out/plan.json').is_file()  # Fixed before confirmation.
            values = [1.,2.,3.,4.][:2 if mode in ('error','partial') else 4]
        for row in globals()['rows'](values): rows.append(row)
        if mode == 'error' and len(seeds)>1: raise RuntimeError('failure')
        return rows
    monkeypatch.setattr(comparison, 'collect', collect)
    report = comparison.run_evaluation(tmp_path, tmp_path/'out')
    if mode in ('pilot', 'budget'):
        assert not report['results'] and len(seeds)==1
    else:
        assert seeds == [comparison.DEAL_SEED, comparison.DEAL_SEED+1]
        r = report['results'][comparison.MATCHUPS[0][0]]
        assert r['bb_per_100'] == (150 if mode in ('partial','error') else 250)
        assert r['confirmatory'] == (mode=='complete')
        assert r['observations'] == ([2] if mode in ('partial','error') else [4])
    assert report['status'] == dict(complete='COMPLETE',partial='INCOMPLETE_TIME_LIMIT',
        error='EVALUATION_ERROR',pilot='INCOMPLETE_PILOT',budget='INSUFFICIENT_TIME_FOR_SELECTED_SAMPLE',changed='EVALUATION_ERROR')[mode]


def test_protection_and_complete_source_set(pinned):
    path=pinned/'Sequential-P200.json'
    marker=json.loads(path.read_text())
    marker['metrics']['policy_validation']['protected_training']['coefficient']=0
    path.write_text(json.dumps(marker))
    sources=json.loads(comparison.SOURCES.read_text())
    sources['files'][path.name]['sha256']=sha256_file(path)
    comparison.SOURCES.write_text(json.dumps(sources))
    with pytest.raises(ValueError,match='protected'): comparison.verify_inputs(pinned)
    sources['files'].pop('Standard-P200.pkl')
    comparison.SOURCES.write_text(json.dumps(sources))
    with pytest.raises(ValueError,match='Exactly five'): comparison.verify_inputs(pinned)
