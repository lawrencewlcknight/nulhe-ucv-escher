"""Independent support/chance oracles and exact value-only recovery checks."""
import numpy as np
import pytest
import torch

from hulhe_escher.belief_value_core import (
    ValueLearner, FrozenValueModel, load_value_model, river_teacher, boundary_target,
    pbs_from_public, pbs_to_dict, pbs_from_dict, public_from_pbs, value_weights,
    solve_turn, TARGET_SEMANTICS,
)
from hulhe_escher.rebel_public import HAND_ARRAY, HAND_INDEX, NUM_HANDS, blocker_mass
from hulhe_escher.rebel_search import SearchConfig, IncompleteSearch, solve
from hulhe_escher.rebel_selfplay import sample_private_pair, chance_value_estimate

BOARD = [12, 17, 22, 27, 32]


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def river(reach=None):
    return pbs_from_public(dict(board=BOARD, actions=[[1, 1], [1, 1], [1, 1], []]), reach)


def turn(chance=False, reach=None):
    return pbs_from_public(dict(board=BOARD[:4], actions=[[1, 1], [1, 1], [1, 1] if chance else []]), reach)


def concentrated(tiny=0.):
    reach = np.zeros((2, NUM_HANDS))
    reach[0, HAND_INDEX[(0, 1)]] = 1.
    reach[1, HAND_INDEX[(2, 3)]] = 1.
    reach[:, HAND_INDEX[(4, 5)]] = tiny
    return reach


def test_public_roundtrip_retains_chance_phase_and_every_factor():
    for pbs in (river(), turn(), turn(True)):
        restored = pbs_from_dict(pbs_to_dict(pbs))
        assert restored.public_key == pbs.public_key
        np.testing.assert_allclose(restored.reach, pbs.reach, rtol=1e-15)
        other = pbs_from_public(public_from_pbs(pbs), pbs.reach)
        assert other.public_key == pbs.public_key
        assert not {'hole', 'private_cards'} & set(pbs_to_dict(pbs))


@pytest.mark.parametrize('tiny', [1e-30, 1e-200, 0.])
def test_blocker_mass_preserves_tiny_support_and_does_not_invent_it(tiny):
    weight = np.zeros(NUM_HANDS)
    weight[HAND_INDEX[(0, 1)]] = 1.
    weight[HAND_INDEX[(4, 5)]] = tiny
    expected = np.array([weight[~np.isin(HAND_ARRAY, hand).any(1)].sum() for hand in HAND_ARRAY])
    actual = blocker_mass(weight)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)
    assert actual[HAND_INDEX[(0, 2)]] == tiny


def test_positive_compatible_pair_whose_joint_product_underflows_is_supported():
    reach = np.zeros((2, NUM_HANDS))
    # All large-mass holdings share card zero; the only disjoint pair has
    # probability 1e-400. It remains real support, not an impossible state.
    reach[0, HAND_INDEX[(0, 1)]] = 1.
    reach[0, HAND_INDEX[(0, 4)]] = 1e-200
    reach[1, HAND_INDEX[(0, 2)]] = 1.
    reach[1, HAND_INDEX[(1, 2)]] = 1e-200
    pbs = river(reach)
    assert np.any((pbs.reach[0] > 0) & (blocker_mass(pbs.reach[1], pbs.board) > 0))
    joint = pbs.joint()
    assert joint[HAND_INDEX[(0, 4)], HAND_INDEX[(1, 2)]] == 1.
    assert sample_private_pair(pbs, np.random.default_rng(9)) == (HAND_INDEX[(0, 4)], HAND_INDEX[(1, 2)])
    result = river_teacher(pbs, iterations=4, audit_iterations=0)
    assert np.isfinite(result.target).all()
    assert np.abs(result.target).max() <= 20


def test_chance_estimator_preserves_tiny_conditional_opponent_mass():
    reach = concentrated()
    reach[1] = 0
    reach[1, HAND_INDEX[(0, 1)]] = 1
    reach[1, HAND_INDEX[(4, 5)]] = 1e-200
    parent = turn(True, reach)
    values = np.full((2, NUM_HANDS), 3.)
    target = chance_value_estimate(parent, values, (32,))
    # This own hand blocks the entire large opponent atom. Its genuine tiny
    # compatible mass cancels in the ratio; it is not a zero-value hand.
    own = HAND_INDEX[(0, 2)]
    assert target[0, own] == pytest.approx(3. * 48 / 44)


def test_boundary_constant_values_survive_all_cards_and_counterfactual_extensions():
    parent = turn(True, concentrated())
    calls = []
    def constant(child):
        calls.append(child)
        assert child.phase == 'decision' and len(child.board) == 5
        return np.tile(np.array([7., -2.])[:, None], (1, NUM_HANDS))
    target, report = boundary_target(parent, constant, return_diagnostics=True)
    for player, value in enumerate((7., -2.)):
        supported = value_weights(parent)[player] > 0
        np.testing.assert_allclose(target[player, supported], value, atol=1e-13)
        assert np.all(target[player, ~supported] == 0)
    assert report['public_outcomes'] == 48
    assert report['counterfactual_extensions'] > 0
    # No board is rejection-resampled merely because reached own hands collide.
    assert {child.board[-1] for child in calls} == set(range(52)) - set(parent.board)


def test_full_chance_contraction_matches_independent_hidden_pair_enumeration():
    rng = np.random.default_rng(7)
    ids = np.array([HAND_INDEX[h] for h in ((0, 1), (2, 3), (4, 5), (6, 7))])
    reaches = np.zeros((2, NUM_HANDS))
    reaches[:, ids] = rng.random((2, 4))
    parent = turn(True, reaches)
    score = 1 + HAND_ARRAY.sum(1).astype(float)
    # A river-card-dependent zero-sum terminal operator, evaluated by a separate
    # dense opponent enumeration rather than the production chance estimator.
    def child_values(child):
        result = np.zeros((2, NUM_HANDS))
        for player in (0, 1):
            positive = np.flatnonzero(child.reach[1-player] > 0)
            for own in np.flatnonzero(child.valid_hands):
                allowed = ~np.isin(HAND_ARRAY[positive], HAND_ARRAY[own]).any(1)
                weights = child.reach[1-player, positive] * allowed
                if weights.sum():
                    result[player, own] = (1 + child.board[-1]) * (score[own] - weights @ score[positive] / weights.sum())
        return result
    actual = boundary_target(parent, child_values)
    selected = [HAND_INDEX[h] for h in ((0, 1), (2, 3), (8, 9), (10, 11))]
    for player in (0, 1):
        for own in selected:
            numerator = denominator = 0.
            for opponent in ids:
                if set(HAND_ARRAY[own]) & set(HAND_ARRAY[opponent]):
                    continue
                weight = parent.reach[1-player, opponent]
                remaining = set(range(52)) - set(parent.board) - set(HAND_ARRAY[own]) - set(HAND_ARRAY[opponent])
                assert len(remaining) == 44
                numerator += weight * np.mean([(1+c)*(score[own]-score[opponent]) for c in remaining])
                denominator += weight
            assert actual[player, own] == pytest.approx(numerator / denominator, abs=1e-11)


def test_river_teacher_uses_rebel_iteration_mean_and_independent_profile_audit():
    pbs = river()
    teacher = river_teacher(pbs, iterations=8, audit_iterations=16, seed=4)
    reference = solve(pbs, lambda _: pytest.fail('River must never query a neural leaf'),
                      config=SearchConfig(iterations=8, warm_start_iterations=0, algorithm='cfr_d'),
                      rng=np.random.default_rng(4))
    np.testing.assert_allclose(teacher.target, reference.value_target, atol=1e-12)
    assert teacher.diagnostics['target_semantics'] == TARGET_SEMANTICS
    assert teacher.diagnostics['reference']['algorithm'] == 'independent_CFR_plus'
    assert teacher.diagnostics['reference']['target_definitions_differ_at_finite_budget']
    assert teacher.reference_values.shape == (2, NUM_HANDS)
    assert teacher.diagnostics['teacher']['nash_conv_bb'] >= 0


def test_refined_teacher_retains_iteration_mean_and_reuses_immutable_reference(monkeypatch):
    from copy import deepcopy
    from hulhe_escher import river_learning_data
    pbs = river()
    initial = river_teacher(pbs, iterations=4, audit_iterations=8, seed=29)
    saved_report = deepcopy(initial.diagnostics['reference'])
    expected = river_teacher(pbs, iterations=16, audit_iterations=0, seed=29)
    monkeypatch.setattr(river_learning_data, 'solve_teacher',
        lambda *args, **kwargs: pytest.fail('A passing immutable reference must not be solved again'))
    refined = river_teacher(pbs, iterations=16, audit_iterations=8, seed=29,
        reference_audit=dict(diagnostics=initial.diagnostics['reference'],
            values=initial.reference_values, source_sha256='immutable-source'))
    np.testing.assert_array_equal(refined.target, expected.target)
    assert initial.diagnostics['reference'] == saved_report
    reference = refined.diagnostics['reference']
    assert reference['reused'] and reference['target_comparison_available']
    assert reference['profile'] == saved_report['profile']
    assert reference['two_player_rounds'] == 8
    assert reference['target_vs_reference_profile'] != saved_report['target_vs_reference_profile']
    np.testing.assert_array_equal(refined.reference_values, initial.reference_values)
    assert not np.shares_memory(refined.reference_values, initial.reference_values)
    legacy = river_teacher(pbs, iterations=16, audit_iterations=8, seed=29,
        reference_audit=dict(diagnostics=saved_report, source_sha256='legacy-source'))
    assert not legacy.diagnostics['reference']['target_comparison_available']
    assert 'target_vs_reference_profile' not in legacy.diagnostics['reference']
    assert legacy.reference_values is None
    np.testing.assert_array_equal(legacy.target, refined.target)


def test_teacher_and_independent_reference_have_separate_budget_units():
    # Alternating signed CFR-D updates and CFR+ two-player rounds are not
    # interchangeable. A stronger teacher need not rerun a passing reference.
    result = river_teacher(river(), iterations=8, audit_iterations=4)
    assert result.diagnostics['iterations'] == 8
    assert result.diagnostics['reference']['two_player_rounds'] == 4


def test_refinement_rejects_nonfinite_reference_before_solving():
    report = dict(algorithm='independent_CFR_plus', two_player_rounds=4,
                  profile=dict(nash_conv_bb=float('nan')))
    with pytest.raises(ValueError, match='finite convergence'):
        river_teacher(river(), iterations=8, audit_iterations=4,
                      reference_audit=dict(diagnostics=report, source_sha256='invalid'))


def test_value_only_full_state_resume_frozen_copy_and_provenance(tmp_path):
    pbs = river(concentrated())
    learner = ValueLearner(width=16, depth=2, capacity=4, seed=21)
    learner.add(pbs, np.ones((2, NUM_HANDS)))
    learner.add(river(), np.full((2, NUM_HANDS), -2.))
    own_zero = HAND_INDEX[(6, 7)]
    assert pbs.reach[0, own_zero] == 0 and learner.replay.records[0]['weights'][0, own_zero] == 1
    learner.fit(2, 2)
    frozen = learner.freeze()
    before = frozen.values(pbs)
    state = learner.state_dict()
    resumed = ValueLearner(**learner.config).load_state_dict(state)
    first, second = learner.fit(2, 3), resumed.fit(2, 3)
    assert first == second
    for key, value in learner.model.state_dict().items():
        torch.testing.assert_close(value, resumed.model.state_dict()[key], atol=0, rtol=0)
    np.testing.assert_array_equal(frozen.values(pbs), before)
    path = tmp_path / 'river.pt'
    receipt = frozen.save(path, dict(source_sha256='source', dataset_sha256='dataset'))
    restored = load_value_model(path, expected_sha256=receipt['sha256'], expected_source_sha256='source')
    np.testing.assert_array_equal(restored.values(pbs), before)
    np.testing.assert_allclose(restored.many_values([pbs, pbs])[0], before, atol=1e-6)
    with pytest.raises(ValueError, match='source mismatch'):
        load_value_model(path, expected_source_sha256='other')
    with pytest.raises(ValueError, match='digest mismatch'):
        load_value_model(path, expected_sha256='wrong')
    assert not any('policy' in name for name in learner.state_dict())


def test_checkpoint_view_shares_payload_but_default_snapshot_and_restore_own_it():
    from hulhe_escher.belief_value_experiment import state_digest
    learner = ValueLearner(width=8, depth=1, capacity=3, seed=81)
    for target in (1., -2.):
        learner.add(river(), np.full((2, NUM_HANDS), target))
    learner.fit(2, 1)  # Include initialized Adam moments in the ownership check.
    snapshot = learner.state_dict()
    snapshot_digest = state_digest(snapshot)
    view = learner.readonly_state_dict()
    assert state_digest(view) == snapshot_digest
    assert view['config'] is not learner.config
    for source, borrowed, copied in zip(learner.replay.records,
            view['replay']['records'], snapshot['replay']['records']):
        assert borrowed is not source
        for key, array in source.items():
            assert np.shares_memory(array, borrowed[key])
            assert not borrowed[key].flags.writeable
            assert not np.shares_memory(array, copied[key].numpy())
    for key, value in learner.model.state_dict().items():
        assert view['model'][key].data_ptr() == value.data_ptr()
        assert snapshot['model'][key].data_ptr() != value.data_ptr()
    for key, values in learner.optimizer.state_dict()['state'].items():
        for name, value in values.items():
            if torch.is_tensor(value):
                assert view['optimizer']['state'][key][name].data_ptr() == value.data_ptr()
                assert snapshot['optimizer']['state'][key][name].data_ptr() != value.data_ptr()
    restored = ValueLearner(**learner.config).load_state_dict(view)
    assert state_digest(restored.readonly_state_dict()) == snapshot_digest
    for source, copied in zip(learner.replay.records, restored.replay.records):
        assert all(not np.shares_memory(source[key], copied[key]) for key in source)
    view['optimizer']['param_groups'][0]['lr'] = 99.
    assert learner.optimizer.param_groups[0]['lr'] != 99.
    # The borrowed model payload intentionally follows its owner after resume;
    # independent rollback snapshots and restored learners cannot follow it.
    learner.fit(2, 1)
    assert state_digest(snapshot) == snapshot_digest
    assert state_digest(restored.readonly_state_dict()) == snapshot_digest
    restored.fit(2, 1)
    assert state_digest(learner.readonly_state_dict()) == state_digest(restored.readonly_state_dict())


def test_partial_turn_round_is_deployment_only_and_prior_snapshot_is_immutable(monkeypatch):
    from hulhe_escher import belief_value_core as core
    model = ValueLearner(width=8, depth=1, kind='turn_boundary').freeze()
    pbs = turn()
    exact = solve_turn(pbs, model, iterations=2, seed=9)
    original = core._Search.step
    def fail_after_round(search):
        if search.completed_updates == 2:
            # Mimic a deadline after the next step has modified average tables.
            search.root.strategy_sum[:] = 0
            raise IncompleteSearch('Deadline inside incomplete next round')
        return original(search)
    monkeypatch.setattr(core._Search, 'step', fail_after_round)
    partial = solve_turn(pbs, model, iterations=4, seed=9, allow_partial=True, min_iterations=2)
    assert partial.diagnostics['completed_updates'] == 2
    assert partial.diagnostics['training_labels_eligible'] is False
    np.testing.assert_array_equal(partial.policy_targets[0].policy, exact.policy_targets[0].policy)
    with pytest.raises(IncompleteSearch):
        solve_turn(pbs, model, iterations=4, seed=9)
    with pytest.raises(IncompleteSearch):
        solve_turn(pbs, model, iterations=4, seed=9, allow_partial=True, min_iterations=4)
