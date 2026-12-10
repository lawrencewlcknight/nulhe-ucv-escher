"""Held-out river assessment uses complete committed policies and exact ranges."""
from copy import deepcopy
import json
import time

import numpy as np
import pytest
import torch

from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.evaluate import AlwaysCallPolicy
from hulhe_escher.river_learning_audit import (audit, decision_family, evaluate_root,
    expected_action_counts, fixed_opponent_score, opponent_ranges, summarise)
from hulhe_escher.river_learning_data import build_root, data_settings
from hulhe_escher.river_learning_model import RiverStudent
from hulhe_escher.river_learning_protocol import specification
from hulhe_escher.strategic_audit.library import canonical_board
from test_river_learning_data import PUBLIC, small_game


def test_exact_response_gap_and_action_frequencies_use_fixed_hidden_ranges():
    cards, root, nodes = small_game()
    reach = np.array([[.4, .6], [.7, .3]])
    bp = {(): np.array([[0., .8, .2], [0., .25, .75]]),
          (2,): np.array([[.7, .3, 0.], [.1, .9, 0.]])}
    result = fixed_opponent_score(cards, root, bp, bp, 0, *reach)
    direct = sum(reach[0, i]*reach[1, j]*(bp[()][i, 1]*np.sign(i-j) +
                  bp[()][i, 2]*(bp[(2,)][j, 0]+2*bp[(2,)][j, 1]*np.sign(i-j)))
                 for i in range(2) for j in range(2))
    assert result['value_bb'] == pytest.approx(direct)
    assert result['own_response_gap_bb'] >= 0
    actions = expected_action_counts(cards, root, bp, 0, *reach)
    np.testing.assert_allclose(actions, [0., .47, .53])
    other = expected_action_counts(cards, root, bp, 1, reach[1], reach[0])
    assert other.sum() == pytest.approx(.53)
    ranges = opponent_ranges(cards, reach[1])
    assert ranges['strong'][1] > ranges['strong'][0]
    assert ranges['weak'][1] < ranges['weak'][0]
    for value in ranges.values():
        assert value.sum() == pytest.approx(1.)


def fixture_root():
    settings = data_settings({}, smoke=True)
    row = dict(id='root-audit', family=list(canonical_board(PUBLIC['board'][:3])),
               split='audit', public=PUBLIC, exploration_epsilon=0., exploratory=False,
               collection_mode='blueprint')
    artifact = build_root(row, AlwaysCallPolicy(), settings, time.monotonic()+120)
    assert artifact['diagnostics']['status'] == 'COMPLETE', artifact['diagnostics']
    return artifact


def test_audit_retains_both_seeds_and_reports_teacher_versus_fixed_blueprint():
    torch.set_num_threads(1)
    artifact = fixture_root()
    models = []
    for seed in (11, 12):
        torch.manual_seed(seed)
        model = RiverStudent().eval()
        for arm in ('control', 'candidate'):
            models.append((dict(seed=seed, arm=arm), deepcopy(model)))
    before = [v.clone() for _, model in models for v in model.parameters()]
    result = evaluate_root(artifact, models)
    assert result['status'] == 'COMPLETE'
    assert len(result['scores']) == 2*4*6  # seats, distributions, all six policies
    assert set(result['approximation']) == {f'{arm}-seed-{seed}' for arm in ('control', 'candidate') for seed in (11, 12)}
    for score in result['scores']:
        assert score['response_gap_reduction_bb'] == pytest.approx(score['gain_vs_blueprint_bb'])
        if score['policy'] == 'blueprint':
            assert score['gain_vs_blueprint_bb'] == 0
    after = [v for _, model in models for v in model.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    summary = summarise([result])
    assert summary['completed_roots'] == 1
    assert summary['models_selected_using_audit'] is False
    assert summary['confirmatory'] is False
    assert 'teacher/weak' in summary['by_policy_and_range']
    assert 'mean_fold_count_change' in summary['by_policy_and_range']['candidate-seed-11/weak']
    modified = dict(artifact, split='validation')
    with pytest.raises(ValueError, match='Only locked audit'):
        evaluate_root(modified, models)


def test_unsupported_own_prefix_is_retained_as_explicit_blueprint_fallback():
    artifact = fixture_root()
    artifact['deployment_root_reach'].pop(0)
    result = evaluate_root(artifact, [])
    assert result['status'] == 'COMPLETE'
    assert result['fallback_heroes'] == [0]
    assert len(result['scores']) == 2*4*2
    assert all(row['root_range_source'] == 'recorded_generator_for_blueprint_fallback'
               for row in result['scores'] if row['hero'] == 0)
    summary = summarise([result])
    assert summary['completed_roots'] == 1
    assert summary['planned_roots'] == 1
    assert summary['unsupported_prefix_fallback_heroes'] == 1


def test_frozen_audit_rejects_mutated_dataset_and_missing_seed_before_workers(tmp_path):
    dataset, fits = tmp_path/'dataset', tmp_path/'fits'
    dataset.mkdir(); fits.mkdir()
    manifest = dict(status='COMPLETE', source_sha256='frozen', roots=[])
    (dataset/'dataset.json').write_text(json.dumps(manifest))
    record = dict(dataset_sha256='wrong', source_sha256='frozen', models=[])
    (fits/'fits.json').write_text(json.dumps(record))
    with pytest.raises(ValueError, match='complete immutable'):
        audit(dataset, fits, tmp_path/'audit1', specification(True), time.monotonic()+30)
    record['dataset_sha256'] = sha256_file(dataset/'dataset.json')
    (fits/'fits.json').write_text(json.dumps(record))
    with pytest.raises(ValueError, match='Exactly two retained'):
        audit(dataset, fits, tmp_path/'audit2', specification(True), time.monotonic()+30)


def test_decision_family_uses_only_public_context():
    family = decision_family(PUBLIC)
    assert family.startswith('limped/turn_passive/')
    raised = dict(PUBLIC, actions=[[2, 1], [1, 1], [2, 1], []])
    assert decision_family(raised).startswith('single_raised/turn_aggressive/')
