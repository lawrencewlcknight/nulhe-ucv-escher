"""Four-hand FO2 contrasts and a predeclared, pilot-free evaluation sample."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hulhe_escher.advanced_fo2_evaluate import (
    evaluate_with_runner, paired_group, summarize_groups,
)


class ToyGame:
    def __init__(self):
        self.states = []

    def new_initial_state(self):
        state = ToyState()
        self.states.append(state)
        return state

    def max_game_length(self):
        return 12


class ToyState:
    def __init__(self):
        self.cards, self.actions = [], []
        self._native = self

    def is_terminal(self):
        return len(self.actions) == 2

    def is_chance_node(self):
        return len(self.cards) < 9

    def current_player(self):
        return len(self.actions)

    def legal_actions(self):
        return [0, 1]

    def decision_view(self):
        return SimpleNamespace(player=self.current_player(), legal_mask=(1, 1))

    def apply_action(self, action):
        (self.cards if self.is_chance_node() else self.actions).append(action)

    def returns(self):
        profit = self.cards[0] - self.cards[1] + 100 * (self.actions[0] - self.actions[1])
        return [profit, -profit]


class Blueprint:
    def __init__(self, probabilities=None):
        self.probabilities = probabilities or {0: 1., 1: 0.}
        self.calls = 0

    def action_probabilities(self, state):
        self.calls += 1
        return self.probabilities


class Opponent(Blueprint):
    def __init__(self, probabilities=None, *, adapted=False):
        super().__init__(probabilities)
        self.last_diagnostics = ({'legalization': 'explicit_free_fold_to_check'} if adapted else {})


class Search:
    def __init__(self, seed, probabilities=None, random_draws=0):
        self.seed, self.calls, self.resets = seed, 0, 0
        self.probabilities = probabilities or {0: 0., 1: 1.}
        self.rng, self.random_draws = np.random.default_rng(seed), random_draws

    def reset_hand(self):
        self.resets += 1

    def action_probabilities(self, state):
        self.calls += 1
        self.rng.random(self.random_draws)
        return self.probabilities

    def diagnostics(self):
        return {'searched_decisions': self.calls, 'fallback_decisions': 0}


def row(index, search, baseline, phase='confirmatory', *, searched=2):
    return dict(group_id=index, phase=phase, complete=True,
        legs={'search': [search-30, search+30], 'baseline': [baseline-50, baseline+50]},
        scores=dict(search_bb=search, baseline_bb=baseline, delta_bb=search-baseline),
        search_decisions=2, baseline_decisions=2, opponent_decisions=4,
        diagnostics=dict(searched_decisions=searched, fallback_decisions=2-searched),
        adaptations=dict(search=0, baseline=0))


def test_four_hands_keep_deal_and_hero_return_direction_and_count_adapters():
    game, policies = ToyGame(), []
    blueprint, opponent = Blueprint(), Opponent(adapted=True)

    def factory(received_game, received_blueprint, config, seed):
        assert received_game is game and received_blueprint is blueprint
        assert config == {'test': True}  # No opponent/range/hole-card input is supplied.
        policy = Search(seed)
        policies.append(policy)
        return policy

    progress = []
    result = paired_group(game, blueprint, opponent, factory, {'test': True},
        seed=81, phase='confirmatory', group_id=7, progress=progress.append)
    assert result['complete']
    assert result['scores'] == pytest.approx(dict(search_bb=1., baseline_bb=0., delta_bb=1.))
    assert len(result['legs']['search']) == len(result['legs']['baseline']) == 2
    assert len(game.states) == 4
    assert all(s.cards == game.states[0].cards for s in game.states)
    assert len(set(game.states[0].cards)) == 9
    assert [s.actions for s in game.states] == [[1, 0], [0, 0], [0, 1], [0, 0]]
    assert len(policies) == 2 and policies[0].seed != policies[1].seed
    assert all(p.resets == 1 for p in policies)
    assert blueprint.calls == result['baseline_decisions'] == 2
    assert opponent.calls == result['opponent_decisions'] == 4
    assert result['search_decisions'] == result['diagnostics']['searched_decisions'] == 2
    assert result['adaptations'] == dict(search=2, baseline=2)
    assert len(progress[0]['legs']['search']) == 1 and not progress[0]['legs']['baseline']


def test_phase_and_group_streams_are_independent_and_reproducible():
    outcomes = []
    for phase, group in [('pilot', 0), ('confirmatory', 0), ('pilot', 1), ('pilot', 0)]:
        game = ToyGame()
        result = paired_group(game, Blueprint(), Opponent(), lambda g, b, c, s: Search(s), {},
            seed=1, phase=phase, group_id=group)
        outcomes.append((game.states[0].cards, result['legs']))
    assert outcomes[0] == outcomes[3]
    assert outcomes[0][0] != outcomes[1][0] and outcomes[0][0] != outcomes[2][0]


def test_identical_stochastic_arms_have_zero_delta_with_independent_hero_streams():
    different_seat_trajectories = 0
    for group in range(50):
        game = ToyGame()
        p = {0: .5, 1: .5}
        result = paired_group(game, Blueprint(p), Opponent(p),
            lambda g, b, c, s: Search(s, p), {}, seed=29, phase='pilot', group_id=group)
        assert result['scores']['delta_bb'] == 0
        assert result['legs']['search'] == result['legs']['baseline']
        assert game.states[0].actions == game.states[1].actions
        assert game.states[2].actions == game.states[3].actions
        different_seat_trajectories += game.states[0].actions != game.states[2].actions
    assert different_seat_trajectories > 0


def test_search_rng_consumption_cannot_change_deals_or_action_uniforms():
    outcomes = []
    for draws in (0, 10000):
        for group in range(10):
            game = ToyGame()
            result = paired_group(game, Blueprint({0: .3, 1: .7}), Opponent({0: .7, 1: .3}),
                lambda g, b, c, s: Search(s, {0: .5, 1: .5}, draws), {},
                seed=9, phase='pilot', group_id=group)
            outcomes.append((result['legs'], [s.cards for s in game.states]))
    assert outcomes[:10] == outcomes[10:]


def test_native_engine_views_expose_only_current_hero_hand_and_revealed_board():
    from hulhe_escher.search_game import SearchGame
    game, views = SearchGame(), []

    class NativeCall:
        last_diagnostics = {}

        def action_probabilities(self, native):
            assert not hasattr(native, '_native')
            return {1: 1.}

    class ViewCall(Search):
        def action_probabilities(self, state):
            self.calls += 1
            view = state.decision_view()
            native = state._native
            history = native.full_history()
            dealt = [int(event.action) for event in history if event.player == -1]
            own = tuple(map(int, np.flatnonzero(np.asarray(native.information_state_tensor(view.player))[2:54])))
            assert view.hole_cards == own
            assert view.board_cards == tuple(dealt[4:])
            assert len(view.board_cards) in (0, 3, 4, 5)
            assert all(view.public_history[i] == 0 for i, event in enumerate(history) if event.player == -1)
            assert set(vars(view)) == {'player', 'actor', 'street', 'hole_cards', 'board_cards',
                                      'legal_mask', 'native_actions', 'public_history', 'action_menu'}
            views.append(view)
            return {1: 1.}

    result = paired_group(game, NativeCall(), NativeCall(),
        lambda g, b, c, s: ViewCall(s), {}, seed=21, phase='pilot', group_id=4)
    assert result['complete'] and result['scores']['delta_bb'] == 0
    assert {view.street for view in views} == {0, 1, 2, 3}


def test_partial_four_hand_group_is_never_an_independent_observation():
    clock = FakeClock()
    def progress(snapshot):
        clock.time = 10
    result = paired_group(ToyGame(), Blueprint(), Opponent(), lambda g, b, c, s: Search(s), {},
        seed=1, phase='pilot', group_id=0, deadline=5, clock=clock, progress=progress)
    assert not result['complete']
    assert len(result['legs']['search']) + len(result['legs']['baseline']) == 1
    with pytest.raises(ValueError):
        summarize_groups([result])


def test_opponent_technical_failure_is_not_treated_as_a_poker_loss():
    class BrokenOpponent(Opponent):
        def action_probabilities(self, state):
            raise RuntimeError('bridge failed')
    with pytest.raises(RuntimeError, match='bridge failed'):
        paired_group(ToyGame(), Blueprint(), BrokenOpponent(), lambda g, b, c, s: Search(s), {},
            seed=1, phase='pilot', group_id=0)


def test_summary_uses_between_group_variance_and_two_adjusted_primaries():
    summary = summarize_groups([row(0, 1., 0.), row(1, 3., 1.)])
    assert summary['completed_groups'] == 2 and summary['completed_hands'] == 8
    results = summary['results']
    assert results['search_bb']['bb_per_100'] == pytest.approx(200.)
    assert results['delta_bb']['bb_per_100'] == pytest.approx(150.)
    assert results['baseline_bb']['bb_per_100'] == pytest.approx(50.)
    assert results['search_bb']['standard_error_bb100'] == pytest.approx(100.)
    assert results['delta_bb']['standard_error_bb100'] == pytest.approx(50.)
    assert results['search_bb']['observations'] == results['delta_bb']['observations'] == [2]
    assert results['search_bb']['confidence'] == results['delta_bb']['confidence'] == .975
    assert results['baseline_bb']['confidence'] == .95
    assert not results['baseline_bb']['confirmatory']
    with pytest.raises(ValueError):
        summarize_groups([row(0, 1., 0.), row(0, 3., 1.)])


def test_summary_cannot_pool_pilot_with_confirmation():
    with pytest.raises(ValueError, match='Pilot and confirmation'):
        summarize_groups([row(0, 1., 0., 'pilot'), row(1, 2., 0.)])


def test_summary_verifies_scores_against_the_four_hand_returns():
    invalid = row(0, 1., 0.)
    invalid['scores']['delta_bb'] = 1000.
    with pytest.raises(ValueError, match='Group score differs'):
        summarize_groups([invalid, row(1, 2., 0.)])


class FakeClock:
    def __init__(self):
        self.time = 0.

    def __call__(self):
        return self.time


class FakeRunner:
    def __init__(self, output, clock, *, confirmation=None, partial=None, seconds=1., error=None):
        self.output, self.clock = Path(output), clock
        self.confirmation, self.partial = confirmation, partial or []
        self.seconds, self.error = seconds, error
        self.calls, self.closed = [], False

    def collect(self, phase, count, deadline):
        self.calls.append((phase, count, deadline))
        assert phase == 'confirmatory'
        plan = json.loads((self.output/'plan.json').read_text())
        assert plan['frozen_before_confirmation'] and plan['selected'] == count
        self.clock.time += self.seconds
        result = dict(rows=self.confirmation if self.confirmation is not None else
                      [row(i, 1.+2*i, .1+.1*i) for i in range(count)],
                      partial=self.partial, seconds=self.seconds)
        if self.error:
            result['error'] = self.error
        return result

    def close(self):
        self.closed = True


def test_fixed_identity_and_sample_are_saved_before_only_collection(tmp_path):
    output, clock = tmp_path/'evaluation', FakeClock()
    runner = FakeRunner(output, clock)
    identity = dict(checkpoint='frozen-P320.pkl', sha256='abcdef')
    report = evaluate_with_runner(runner, output, identity=identity, groups=2,
        max_seconds=10, clock=clock)
    assert runner.closed and report['status'] == 'COMPLETE'
    assert report['results']['search_bb']['bb_per_100'] == pytest.approx(200.)
    assert report['results']['delta_bb']['bb_per_100'] == pytest.approx(185.)
    assert report['completed_groups'] == 2 and report['completed_hands'] == 8
    assert report['missing_groups'] == 0 and runner.calls == [('confirmatory', 2, 10)]
    assert report['pilot_groups'] == 0 and report['pilot_excluded'] is False
    assert report['sampling'] == 'fixed_sample_no_pilot'
    assert 'pilot' not in report and not list(output.glob('pilot*'))
    assert report['plan']['selected'] == report['plan']['planned_groups'] == 2
    design = json.loads((output/'design.json').read_text())
    assert design['identity'] == identity
    assert design['alpha_per_endpoint'] == .025
    assert design['family_alpha'] == .05
    assert design['pilot_groups'] == 0 and design['pilot_excluded'] is False
    assert design['sampling'] == 'fixed_sample_no_pilot'
    assert design['no_significance_stopping']


@pytest.mark.parametrize('scale,seconds', [(0., .01), (1., 1.), (10000., 9.)])
def test_sample_is_not_changed_by_observed_variance_effect_or_speed(tmp_path, scale, seconds):
    output, clock = tmp_path/'evaluation', FakeClock()
    runner = FakeRunner(output, clock,
        confirmation=[row(i, scale*i, -.5*scale*i) for i in range(3)], seconds=seconds)
    report = evaluate_with_runner(runner, output, identity={}, groups=3,
        max_seconds=10, clock=clock)
    assert report['status'] == 'COMPLETE'
    assert runner.calls == [('confirmatory', 3, 10)]
    assert report['plan']['selected'] == report['completed_groups'] == 3
    assert report['sampling'] == 'fixed_sample_no_pilot'


def test_incomplete_confirmation_keeps_partial_out_of_all_primary_estimates(tmp_path):
    output, clock = tmp_path/'evaluation', FakeClock()
    partial = dict(group_id=2, phase='confirmatory', complete=False,
                   legs=dict(search=[999999.], baseline=[]))
    runner = FakeRunner(output, clock, confirmation=[row(0, 1., 0.), row(1, 3., 1.)], partial=[partial])
    report = evaluate_with_runner(runner, output, identity={}, groups=3,
        max_seconds=10, clock=clock)
    assert report['status'] == 'INCOMPLETE_TIME_LIMIT'
    assert report['missing_groups'] == 1
    assert report['partial_groups'] == [partial]
    assert report['results']['search_bb']['bb_per_100'] == pytest.approx(200.)
    assert report['completed_groups'] == 2 and report['completed_hands'] == 8
    assert all(not result['confirmatory'] for result in report['results'].values())


@pytest.mark.parametrize('completed', [0, 1])
def test_early_timeout_preserves_plan_without_claiming_an_estimate(tmp_path, completed):
    output, clock = tmp_path/'evaluation', FakeClock()
    runner = FakeRunner(output, clock,
        confirmation=[row(i, 1., 0.) for i in range(completed)], seconds=10)
    report = evaluate_with_runner(runner, output, identity={}, groups=3,
        max_seconds=10, clock=clock)
    assert report['status'] == 'INCOMPLETE_TIME_LIMIT'
    assert report['missing_groups'] == 3-completed
    assert report['plan']['selected'] == 3 and len(runner.calls) == 1
    assert report['results'] == {} and not report['joint_success']
    assert json.loads((output/'report.json').read_text())['status'] == report['status']


def test_existing_start_time_is_included_in_evaluation_deadline(tmp_path):
    output, clock = tmp_path/'evaluation', FakeClock()
    clock.time = 8
    runner = FakeRunner(output, clock)
    report = evaluate_with_runner(runner, output, identity={}, groups=2,
        max_seconds=10, started=2, clock=clock)
    assert runner.calls == [('confirmatory', 2, 12)]
    assert report['status'] == 'COMPLETE' and report['elapsed_seconds'] == 7


def test_zero_search_coverage_in_confirmation_is_not_success(tmp_path):
    output, clock = tmp_path/'evaluation', FakeClock()
    runner = FakeRunner(output, clock, confirmation=[
        row(0, 1., 0., searched=0), row(1, 2., .5, searched=0)])
    report = evaluate_with_runner(runner, output, identity={}, groups=2,
        max_seconds=10, clock=clock)
    assert report['status'] == 'SEARCH_NEVER_APPLIED'
    assert not report['comparison_meaningful'] and not report['joint_success']
    assert all(not result['confirmatory'] for result in report['results'].values())


def test_worker_error_never_produces_confirmatory_inference(tmp_path):
    output, clock = tmp_path/'evaluation', FakeClock()
    runner = FakeRunner(output, clock, error='FO2 bridge failed')
    report = evaluate_with_runner(runner, output, identity={}, groups=2,
        max_seconds=10, clock=clock)
    assert report['status'] == 'EVALUATION_ERROR'
    assert all(not result['confirmatory'] for result in report['results'].values())


@pytest.mark.parametrize('malformation', ['duplicate_identity', 'wrong_score', 'mixed_phase',
    'pilot_phase', 'negative_identity', 'outside_sample', 'fractional_identity', 'boolean_identity'])
def test_malformed_confirmation_preserves_error_report(tmp_path, malformation):
    output, clock = tmp_path/'evaluation', FakeClock()
    confirmation = [row(0, 1., 0.), row(1, 3., 1.)]
    if malformation == 'duplicate_identity':
        confirmation[1]['group_id'] = 0
    elif malformation == 'wrong_score':
        confirmation[0]['scores']['delta_bb'] = 999.
    elif malformation == 'mixed_phase':
        confirmation[0]['phase'] = 'pilot'
    elif malformation == 'pilot_phase':
        for record in confirmation:
            record['phase'] = 'pilot'
    else:
        confirmation[0]['group_id'] = {'negative_identity': -1, 'outside_sample': 2,
            'fractional_identity': .5, 'boolean_identity': False}[malformation]
    runner = FakeRunner(output, clock, confirmation=confirmation)
    report = evaluate_with_runner(runner, output, identity={}, groups=2,
        max_seconds=10, clock=clock)
    assert runner.closed and report['status'] == 'EVALUATION_ERROR'
    assert report['error']
    saved = json.loads((output/'report.json').read_text())
    assert saved['status'] == 'EVALUATION_ERROR'
    assert not saved['joint_success']
    assert all(not result['confirmatory'] for result in saved['results'].values())


def test_partial_records_prevent_completion_even_if_complete_count_is_met(tmp_path):
    output, clock = tmp_path/'evaluation', FakeClock()

    class PartialRunner(FakeRunner):
        def collect(self, phase, count, deadline):
            result = super().collect(phase, count, deadline)
            result['partial'] = [dict(group_id=count, phase=phase, complete=False,
                                       legs=dict(search=[999999.], baseline=[]))]
            return result

    runner = PartialRunner(output, clock)
    report = evaluate_with_runner(runner, output, identity={}, groups=2,
        max_seconds=10, clock=clock)
    assert report['status'] != 'COMPLETE' and not report['joint_success']
    assert all(not result['confirmatory'] for result in report['results'].values())


@pytest.mark.parametrize('failure', ['changed_policy', 'missing_policy', 'missing_opponent_assets'])
def test_final_source_verification_revokes_confirmatory_results(tmp_path, monkeypatch, failure):
    import hulhe_escher.advanced_fo2_evaluate as evaluator
    from hulhe_escher import checkpointing, fo2_setup

    output, clock = tmp_path/'evaluation', FakeClock()
    checkpoint = tmp_path/'P320.pkl'
    checkpoint.write_bytes(b'frozen checkpoint identity, never unpickled in this test')
    policy_hash = checkpointing.sha256_file(checkpoint)
    monkeypatch.setattr(evaluator, 'POLICY_SHA256', policy_hash)
    monkeypatch.setattr(evaluator, 'verify_implementation', lambda: None)
    monkeypatch.setattr(evaluator, 'specification', lambda **kw: dict(search={}, evaluation=dict(
        groups=2, alpha=.025, seed=evaluator.SEED)))
    build = dict(bridge_sha256='frozen bridge identity')
    build_checks = []

    def verify_build(_):
        build_checks.append(True)
        if failure == 'missing_opponent_assets' and len(build_checks) > 1:
            raise FileNotFoundError('FO2 bridge vanished after evaluation')
        return build

    monkeypatch.setattr(fo2_setup, 'verify_build', verify_build)

    class SourceMutatingRunner(FakeRunner):
        def collect(self, phase, count, deadline):
            collection = super().collect(phase, count, deadline)
            if phase == 'confirmatory':
                if failure == 'changed_policy':
                    checkpoint.write_bytes(b'checkpoint changed during evaluation')
                elif failure == 'missing_policy':
                    checkpoint.unlink()
            return collection

    runner = SourceMutatingRunner(output, clock)
    monkeypatch.setattr(evaluator, 'ProcessGroupRunner', lambda *args: runner)
    with pytest.raises(RuntimeError, match='Frozen policy or FO2 assets'):
        evaluator.run_evaluation(checkpoint, tmp_path/'assets', output, max_seconds=10)
    assert runner.closed
    saved = json.loads((output/'report.json').read_text())
    assert saved['status'] == 'SOURCE_CHANGED' and saved['source_preserved'] is False
    assert not saved['joint_success']
    assert saved['completed_groups'] == 2
    assert all(not result['confirmatory'] for result in saved['results'].values())
    assert all(saved['results'][key]['conclusion'] == 'invalid_source_changed'
               for key in ('search_bb', 'delta_bb'))
    if failure != 'changed_policy':
        assert saved['source_verification_error']


@pytest.mark.parametrize('options', [dict(groups=1), dict(groups=2.5), dict(groups=True),
    dict(workers=0), dict(workers=1.5), dict(workers=True),
    dict(max_seconds=math.inf), dict(max_seconds=math.nan), dict(max_seconds=0),
    dict(alpha=0), dict(alpha=.5), dict(seed=-1), dict(seed=1.5), dict(seed=True)])
def test_invalid_design_fails_before_creating_output(tmp_path, options):
    output, clock = tmp_path/'evaluation', FakeClock()
    runner = FakeRunner(output, clock)
    with pytest.raises(ValueError):
        evaluate_with_runner(runner, output, identity={}, clock=clock, **options)
    assert not output.exists() and not runner.calls
