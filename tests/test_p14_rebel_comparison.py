"""Pinned verified P14 exports, duplicate-deal statistics and failure retention."""
from copy import deepcopy
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_policy_sampling_experiment import frozen_source
from hulhe_escher import p14_rebel_comparison as comparison
from hulhe_escher.checkpointing import load_checkpoint_payload, sha256_file
from hulhe_escher.features import make_feature_encoder, StructuredHULHEMLP
from hulhe_escher.rebel_networks import RebelLearner
from hulhe_escher.rebel_prior import FrozenUCVPrior


@pytest.fixture
def pinned(frozen_source, tmp_path, monkeypatch):
    """Small real exports with production-style proof files; no replay training."""
    torch.set_num_threads(1)
    _, policy = frozen_source
    base = load_checkpoint_payload(policy)
    root = tmp_path/'inputs'
    root.mkdir()
    base.update(outer_iteration=423, training_elapsed_seconds=50447.)
    with (root/'Wide-P14.pkl').open('wb') as handle:
        pickle.dump(base, handle)
    wide = dict(label='P14', smoke=False, outer_iteration=423, active_seconds=50447.,
        target_active_seconds=50400., sha256=sha256_file(root/'Wide-P14.pkl'),
        metrics=dict(policy_validation=dict(group_sampling='objective_mass')))
    (root/'Wide-P14.json').write_text(json.dumps(wide))
    encoder = make_feature_encoder(base['training_config']['feature_encoder_id'])
    models = [StructuredHULHEMLP(encoder.policy_layout, [8, 8], 3, branch_width=4) for _ in range(2)]
    prior = FrozenUCVPrior(models, encoder)
    learner = RebelLearner(width=8, depth=1, seed=12, value_replay_capacity=2, policy_replay_capacity=2)
    rebel = dict(label='P14', smoke=False, iteration=184, active_seconds=50605.,
        target_active_seconds=50400., ucv_active_seconds=29871., value_updates=5888,
        public_policy_updates=5888, policy_validation=dict(group_sampling='objective_mass'))
    exported = dict(type=comparison.POLICY_TYPE, game=base['game'], metadata=deepcopy(rebel),
        models=learner.frozen_models().state_dict(), prior=prior.state_dict())
    torch.save(exported, root/'Rebel-P14.rebel.pt')
    rebel['rebel_sha256'] = sha256_file(root/'Rebel-P14.rebel.pt')
    (root/'Rebel-P14.json').write_text(json.dumps(rebel))
    verified = dict(label='P14', active_seconds=rebel['active_seconds'], verified=True,
        full_joint_state=True, all_shard_hashes_verified=True, all_export_weights_exact=True,
        policy_predictions_exact=True)
    (root/'verify-Rebel-P14.json').write_text(json.dumps(verified))
    sources = dict(files={path.name: dict(uri='gs://test/'+path.name, sha256=sha256_file(path))
        for path in root.iterdir()}, policies={
        'Wide-P14': dict(iteration=423, active_seconds=50447., model=base['policy_model']),
        'Rebel-P14': dict(iteration=184, active_seconds=50605., ucv_active_seconds=29871.,
            public_model=dict(width=8, depth=1, canonicalize=False, prior_uniform_mix=.01),
            prior_model=models[0].checkpoint_metadata())})
    source_path = tmp_path/'sources.json'
    source_path.write_text(json.dumps(sources))
    monkeypatch.setattr(comparison, 'SOURCES', source_path)
    return root


def repin(path):
    sources = json.loads(comparison.SOURCES.read_text())
    sources['files'][path.name]['sha256'] = sha256_file(path)
    comparison.SOURCES.write_text(json.dumps(sources))


def test_exact_deployed_provenance_and_narrow_artifact_set():
    sources = json.loads(comparison.SOURCES.read_text())
    assert set(sources['files']) == comparison.EXPECTED_FILES
    assert len(sources['files']) == 5
    assert sources['files']['Wide-P14.pkl']['sha256'] == '2ae6f24d6d10cea57f000ec595fea20d994300bad0c02e24eb2763a303ed3689'
    assert sources['files']['Rebel-P14.rebel.pt']['sha256'] == 'acc9f23c780eca6d265bb31459e4b1419b510c7a19f65c60409113cb60ce21a9'
    assert sources['policies']['Wide-P14']['iteration'] == 423
    assert sources['policies']['Rebel-P14']['iteration'] == 184
    assert all('P14' in value['uri'] for value in sources['files'].values())


def test_hashes_precede_deserialisation_and_verified_p14_is_accepted(pinned, monkeypatch):
    specs, _ = comparison.verify_inputs(pinned)
    assert specs['Wide-P14']['kind'] == 'checkpoint'
    assert specs['Rebel-P14']['kind'] == 'rebel_public'
    # The later source run failed; there deliberately is no run completion marker.
    assert not (pinned/'experiment.json').exists()
    (pinned/'Rebel-P14.rebel.pt').write_bytes(b'wrong')
    monkeypatch.setattr(comparison, 'load_checkpoint_payload', lambda _: pytest.fail('hash first'))
    monkeypatch.setattr(comparison.torch, 'load', lambda *a, **k: pytest.fail('hash first'))
    with pytest.raises(ValueError, match='checksum'):
        comparison.verify_inputs(pinned)


@pytest.mark.parametrize('field', ['verified', 'full_joint_state', 'all_shard_hashes_verified',
                                  'all_export_weights_exact', 'policy_predictions_exact'])
def test_verification_proof_required_even_if_file_rehashed(pinned, field):
    path = pinned/'verify-Rebel-P14.json'
    proof = json.loads(path.read_text())
    proof[field] = False
    path.write_text(json.dumps(proof))
    repin(path)
    with pytest.raises(ValueError, match='successful complete-checkpoint verification'):
        comparison.verify_inputs(pinned)


@pytest.mark.parametrize('name,field,value', [
    ('Rebel-P14.json', 'label', 'P20'), ('Rebel-P14.json', 'smoke', True),
    ('Rebel-P14.json', 'ucv_active_seconds', 50605.), ('Wide-P14.json', 'outer_iteration', 424)])
def test_provenance_mismatches_rejected(pinned, name, field, value):
    path = pinned/name
    marker = json.loads(path.read_text())
    marker[field] = value
    path.write_text(json.dumps(marker))
    repin(path)
    with pytest.raises(ValueError, match='provenance mismatch'):
        comparison.verify_inputs(pinned)


def test_public_playable_metadata_is_checked(pinned, monkeypatch):
    original = torch.load
    def wrong(*args, **kwargs):
        payload = original(*args, **kwargs)
        # Pickled Wide tensor storage also calls torch.load internally.
        if isinstance(payload, dict) and payload.get('type') == comparison.POLICY_TYPE:
            payload['metadata']['iteration'] += 1
        return payload
    monkeypatch.setattr(comparison.torch, 'load', wrong)
    with pytest.raises(ValueError, match='playable metadata mismatch'):
        comparison.verify_inputs(pinned)


def row(index, value):
    return dict(pair_id=index, score=dict(mean_bb=value, legs_bb=[value-1, value+1]))


def test_fixed_plan_is_mean_independent_and_never_shrinks_for_time():
    values = [-2., -1., 1., 2.]
    plan = comparison.fixed_plan(values, 1., 10000.)
    assert plan['selected'] == 5000 and plan['confirmation_hands'] == 10000
    assert plan['pilot_excluded'] and plan['no_significance_stopping']
    assert plan['full_selected_sample_fits']
    short = comparison.fixed_plan(values, 1., 100.)
    assert short['selected'] == 5000 and not short['full_selected_sample_fits']
    assert plan == comparison.fixed_plan(np.asarray(values)+1000, 1., 10000.)
    zero = comparison.fixed_plan([0., 0.], 1., 10000.)
    assert zero['variance_unresolved'] and zero['estimated_detectable_effect_bb100'] is None
    assert comparison.EVALUATION_SECONDS < comparison.TASK_SECONDS == 14400


def test_scores_validate_duplicate_pair_unit():
    rows = comparison.ScoreRows(3)
    for index, value in enumerate([1., 2., 3.]): rows.append(row(index, value))
    np.testing.assert_array_equal(rows.scores(), [1., 2., 3.])
    with pytest.raises(ValueError, match='deal group'): rows.append(row(0, 1.))
    invalid = comparison.ScoreRows(3)
    with pytest.raises(ValueError, match='deal group'): invalid.append(row(1, 2.))
    bad = row(0, 1.)
    bad['score']['mean_bb'] = 10.
    with pytest.raises(ValueError, match='two finite'): invalid.append(bad)


class FakePool:
    def __init__(self, *args, **kwargs): pass
    def __enter__(self): return self
    def __exit__(self, *args): pass


@pytest.mark.parametrize('mode', ['complete', 'partial', 'error', 'pilot', 'budget', 'changed', 'smoke'])
def test_pilot_exclusion_failure_reports_and_no_partial_inference(tmp_path, monkeypatch, mode):
    checks = []
    def verify(inputs):
        checks.append(1)
        if mode == 'changed' and len(checks) > 1: raise ValueError('input changed')
        return {}, {}
    monkeypatch.setattr(comparison, 'verify_inputs', verify)
    monkeypatch.setattr(comparison.mp, 'get_context', lambda _: SimpleNamespace(Pool=FakePool))
    monkeypatch.setattr(comparison, 'PILOT_GROUPS', 4)
    monkeypatch.setattr(comparison, 'CONFIRMATION_GROUPS', 8)
    monkeypatch.setattr(comparison, 'fixed_plan', lambda *a, **k: dict(selected=k['count'],
        full_selected_sample_fits=mode != 'budget'))
    calls = []
    def collect(pool, *, count, seed, rows, matchups, **kwargs):
        calls.append((seed, count, matchups))
        if len(calls) == 1:
            values = [999.]*(1 if mode == 'pilot' else count)
        else:
            assert (tmp_path/'evaluation/plan.json').is_file()
            values = [1., 2., 3., 4.]*(1 if mode in ('partial', 'error') else 2)
        for i, value in enumerate(values): rows.append(row(i, value))
        if mode == 'error' and len(calls) > 1: raise RuntimeError('diagnostic failure')
        return rows
    monkeypatch.setattr(comparison, 'collect', collect)
    report = comparison.run(tmp_path, tmp_path/'evaluation', smoke=mode == 'smoke')
    if mode in ('pilot', 'budget'):
        assert len(calls) == 1 and report['result'] is None
    else:
        assert calls[1][0] == calls[0][0]+1
        assert all(call[2] == [('score', 'Rebel-P14', 'Wide-P14', 0)] for call in calls)
        assert report['result']['bb_per_100'] == 250.  # Excludes deliberately extreme pilot.
        assert report['completed_hands'] == report['completed_groups']*2
        assert report['result']['confirmatory'] == (mode == 'complete')
        if mode == 'smoke': assert report['result']['conclusion'] == 'smoke_only'
        if mode in ('error', 'changed'):
            assert report['status'] == 'EVALUATION_ERROR'
            error = json.loads((tmp_path/'evaluation/error.json').read_text())
            assert 'Traceback' in error['traceback']
    assert json.loads((tmp_path/'evaluation/report.json').read_text()) == report
    assert (tmp_path/'evaluation/comparison_report.md').is_file()


def test_real_exports_play_duplicate_hands_without_search(pinned, monkeypatch):
    """Exercise the actual loader, belief tracking, all-hand prior and seat swap."""
    from hulhe_escher import learning_evaluate as evaluator
    from hulhe_escher import rebel_search
    monkeypatch.setattr(rebel_search, 'solve', lambda *a, **k: pytest.fail('online search used'))
    specs, _ = comparison.verify_inputs(pinned)
    before = {p.name: sha256_file(p) for p in pinned.iterdir()}
    evaluator.initialise(specs)
    rows = evaluator.batch((comparison.SMOKE_SEED, 0, 1, comparison.MATCHUPS))
    assert len(rows) == 1
    checked = comparison.ScoreRows(1)
    checked.append(rows[0])
    public = evaluator._policies['Rebel-P14']
    assert public.last_diagnostics['online_search'] is False
    assert public.last_diagnostics['full_hand_rows'] == 1326
    assert before == {p.name: sha256_file(p) for p in pinned.iterdir()}
