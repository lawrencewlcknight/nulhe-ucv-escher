"""Paired estimands, time censoring and immutable resumable stream identities."""
import json
import os
import signal
from types import SimpleNamespace

import numpy as np
import pytest

from hulhe_escher.belief_value_evaluate import (
    COMPARISONS, Journal, group_streams, paired_group, summarize_groups,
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

    def apply_action(self, action):
        (self.cards if self.is_chance_node() else self.actions).append(action)

    def returns(self):
        value = self.cards[0]-self.cards[1]+100*(self.actions[0]-self.actions[1])
        return [value, -value]


class Policy:
    def __init__(self, probabilities, seed=0, draws=0):
        self.probabilities, self.calls = probabilities, 0
        self.rng, self.draws = np.random.default_rng(seed), draws

    def reset_hand(self):
        self.calls = 0

    def action_probabilities(self, state):
        self.calls += 1
        self.rng.random(self.draws)
        return self.probabilities

    def diagnostics(self):
        return dict(searched_decisions=self.calls, fallback_decisions=0)


def factory(probabilities, draws=0):
    return lambda game, blueprint, seed: Policy(probabilities, seed, draws)


def group(comparison, index=0, *, candidate=None, control=None, game=None, draws=0, **kwargs):
    return paired_group(game or ToyGame(), object(), Policy({0: .5, 1: .5}),
        factory(candidate or {0: 0., 1: 1.}, draws), factory(control or {0: 1., 1: 0.}),
        seed=81, comparison=comparison, group_id=index, **kwargs)


def test_h2h_both_search_systems_play_both_seats_and_correct_estimand():
    game = ToyGame()
    row = group(COMPARISONS[0], game=game)
    assert row['complete'] and len(game.states) == 2
    assert game.states[0].cards == game.states[1].cards
    assert [s.actions for s in game.states] == [[1, 0], [0, 1]]
    assert row['scores']['candidate_bb'] == pytest.approx(1.)
    assert row['scores']['control_bb'] == pytest.approx(-1.)
    # H2H win rate is candidate return, not twice its zero-sum return.
    assert row['scores']['delta_bb'] == pytest.approx(1.)
    assert row['decisions'] == dict(candidate=2, control=2, opponent=0)


def test_fo2_arms_have_both_seats_same_deal_and_common_action_uniforms():
    for index in range(20):
        game = ToyGame()
        row = group(COMPARISONS[1], index, game=game,
            candidate={0: .5, 1: .5}, control={0: .5, 1: .5})
        assert len(game.states) == 4
        assert all(state.cards == game.states[0].cards for state in game.states)
        assert game.states[0].actions == game.states[1].actions
        assert game.states[2].actions == game.states[3].actions
        assert row['legs']['candidate'] == row['legs']['control']
        assert row['scores']['delta_bb'] == 0
        assert row['decisions'] == dict(candidate=2, control=2, opponent=4)


def test_stream_ids_independent_reproducible_and_unaffected_by_solver_rng_consumption():
    decks = []
    for comparison, index in [(COMPARISONS[0], 0), (COMPARISONS[1], 0), (COMPARISONS[0], 1)]:
        decks.append(np.random.default_rng(group_streams(81, comparison, index)[0]).permutation(52).tolist())
    assert len({tuple(deck) for deck in decks}) == 3
    for comparison in COMPARISONS:
        left = group(comparison, candidate={0: .4, 1: .6}, draws=0)
        right = group(comparison, candidate={0: .4, 1: .6}, draws=10000)
        assert left['legs'] == right['legs']
    with pytest.raises(ValueError):
        group_streams(-1, COMPARISONS[0], 0)


def test_summary_only_scores_complete_prefix_and_reports_censoring():
    first, gap, later = (group(COMPARISONS[1], index) for index in range(3))
    partial = dict(gap, complete=False)
    summary = summarize_groups([first, later], [partial])
    result = summary['comparisons'][COMPARISONS[1]]
    assert result['prefix_groups'] == 1
    assert result['completed_groups'] == 2
    assert result['excluded_beyond_prefix'] == 1
    assert result['censored_group_ids'] == [1]
    assert result['endpoints']['delta_bb']['interval'] is None
    extended = summarize_groups([first, gap, later], [partial])
    result = extended['comparisons'][COMPARISONS[1]]
    assert result['prefix_groups'] == 3 and result['censored_group_ids'] == []
    for endpoint in result['endpoints'].values():
        assert endpoint['confidence'] == .95
        assert endpoint['confirmatory'] is False
        assert endpoint['conclusion'] == 'descriptive_exploratory'
    assert not extended['confirmatory'] and extended['exploratory']
    with pytest.raises(ValueError, match='Duplicate'):
        summarize_groups([first, first])
    with pytest.raises(ValueError, match='complete paired'):
        summarize_groups([partial])


def test_group_target_reports_hand_counts_and_fixed_sample_only_when_complete():
    rows = [group(kind, index) for kind in COMPARISONS for index in range(3)]
    censored = summarize_groups(rows[:-1], groups_per_comparison=3)
    assert censored['sample_complete'] is False
    assert censored['fixed_sample'] is False
    assert censored['target_hands'] == 18
    assert censored['comparisons'][COMPARISONS[0]]['target_hands'] == 6
    assert censored['comparisons'][COMPARISONS[1]]['target_hands'] == 12
    assert 'Time-censored' in censored['inference']
    finished = summarize_groups(rows, groups_per_comparison=3)
    assert finished['sample_complete'] and finished['fixed_sample']
    assert not finished['confirmatory']
    assert all(row['prefix_groups'] == row['target_groups'] == 3
               for row in finished['comparisons'].values())
    with pytest.raises(ValueError, match='outside'):
        summarize_groups(rows, groups_per_comparison=2)


def test_partial_group_preserves_completed_legs_without_scoring_them():
    ticks = iter([0.]*23+[10.]*100)
    row = group(COMPARISONS[1], deadline=5., clock=lambda: next(ticks))
    assert not row['complete']
    assert 'scores' not in row
    assert row['partial_leg']['hero'] in (0, 1)


def test_journal_validates_frozen_artifacts_retains_pending_and_never_duplicates(tmp_path):
    identity = dict(policy='abc', model='def', config={'cap': 60}, fo2='fixed', seed=81)
    complete = group(COMPARISONS[0])
    pending = dict(group(COMPARISONS[1]), complete=False)
    journal = Journal(tmp_path, identity)
    journal.append('scheduled', complete)
    journal.append('complete', complete)
    journal.append('scheduled', pending)
    journal.append('censored', pending)
    journal.close()
    with pytest.raises(FileExistsError):
        Journal(tmp_path, identity)
    with pytest.raises(ValueError, match='identity differs'):
        Journal(tmp_path, dict(identity, model='changed'), resume=True)
    resumed = Journal(tmp_path, identity, resume=True)
    assert set(resumed.completed) == {(COMPARISONS[0], 0)}
    assert set(resumed.partial) == {(COMPARISONS[1], 0)}
    with pytest.raises(ValueError, match='Duplicate complete'):
        resumed.append('complete', complete)
    with pytest.raises(ValueError, match='completed group'):
        resumed.append('scheduled', complete)
    resumed.append('complete', group(COMPARISONS[1]))
    assert not resumed.partial
    resumed.close()


def test_journal_recovers_only_torn_final_write_and_detects_tampering(tmp_path):
    journal = Journal(tmp_path, {'frozen': 1})
    journal.append('complete', group(COMPARISONS[0]))
    journal.close()
    path = tmp_path/'events.jsonl'
    with path.open('ab') as handle:
        handle.write(b'{"seq":1')
    resumed = Journal(tmp_path, {'frozen': 1}, resume=True)
    assert len(resumed.completed) == 1
    resumed.append('stage_end', {'seconds': 1})
    resumed.close()
    lines = path.read_text().splitlines()
    row = json.loads(lines[0]); row['value']['scores']['delta_bb'] = 100
    path.write_text(json.dumps(row)+'\n'+lines[1]+'\n')
    with pytest.raises(ValueError, match='hash chain'):
        Journal(tmp_path, {'frozen': 1}, resume=True)


def test_invalid_claimed_score_rejected():
    row = group(COMPARISONS[1])
    row['scores']['delta_bb'] += 1
    with pytest.raises(ValueError, match='Scores differ'):
        summarize_groups([row])


def test_run_has_one_total_clock_including_startup_shutdown_and_summary(tmp_path, monkeypatch):
    from hulhe_escher import belief_value_evaluate as module
    completed = [group(kind) for kind in COMPARISONS]
    ticks = SimpleNamespace(now=0.)
    monkeypatch.setattr(module, 'time', SimpleNamespace(
        monotonic=lambda: ticks.now, time=lambda: ticks.now))
    def identity(*args):
        ticks.now += 7.  # Policy/assets/source verification counts in startup.
        return {'immutable': 1}
    monkeypatch.setattr(module, '_frozen_identity', identity)
    calls = []
    class Runner:
        def __init__(self, *args):
            calls.append(('start', args[-1]))
            ticks.now += 5.
        def collect(self, journal, deadline, **kwargs):
            calls.append(('collect', deadline))
            ticks.now = deadline
            for row in completed:
                journal.append('complete', row)
            return {'error': None}
        def close(self, *, deadline):
            calls.append(('close', deadline))
            ticks.now = deadline
    monkeypatch.setattr(module, 'ProcessGroupRunner', Runner)
    result = module.run('policy', 'candidate', tmp_path, assets='assets',
        workers=32, max_seconds=100.)
    assert calls == [('start', 80.), ('collect', 80.), ('close', 90.)]
    assert result['total_seconds'] == 90.
    assert result['coordinator_startup_seconds'] == 7.
    assert result['within_total_budget']
    assert result['new_completed_groups'] == 2
    assert (tmp_path/'summary.json').exists()
    assert result['confirmatory'] is False
    identity = json.loads((tmp_path/'frozen.json').read_text())['identity']
    journal = module.Journal(tmp_path, identity, resume=True)
    assert journal.elapsed_seconds == 90.
    journal.close()


def test_budget_cannot_exceed_ten_hours_or_32_workers(tmp_path):
    from hulhe_escher.belief_value_evaluate import run
    with pytest.raises(ValueError, match='36000'):
        run('', '', tmp_path, assets='', max_seconds=36001)
    with pytest.raises(ValueError, match='32'):
        run('', '', tmp_path, assets='', workers=33)
    with pytest.raises(ValueError, match='36000'):
        run('', '', tmp_path, assets='', max_seconds=None, groups_per_comparison=256)


@pytest.mark.parametrize('target', [0, -1, 1.5, True, float('inf')])
def test_group_target_must_be_a_positive_integer(tmp_path, target):
    from hulhe_escher.belief_value_evaluate import run
    with pytest.raises(ValueError, match='positive integer'):
        run('', '', tmp_path, assets='', groups_per_comparison=target)


def test_run_stops_at_target_and_resume_freezes_count_without_starting_more_workers(tmp_path, monkeypatch):
    from hulhe_escher import belief_value_evaluate as module
    ticks = SimpleNamespace(now=0.)
    monkeypatch.setattr(module, 'time', SimpleNamespace(
        monotonic=lambda: ticks.now, time=lambda: ticks.now))
    monkeypatch.setattr(module, '_frozen_identity', lambda *args: {'frozen': 1})
    starts = []
    class Runner:
        def __init__(self, *args):
            starts.append(args[-1])
        def collect(self, journal, deadline, *, max_groups_per_comparison):
            assert deadline == 80.
            assert max_groups_per_comparison == 2
            for kind in COMPARISONS:
                for index in range(max_groups_per_comparison):
                    journal.append('complete', group(kind, index))
            ticks.now += 5.
            return {'error': None}
        def close(self, *, deadline):
            assert deadline <= 90.
            ticks.now += 1.
    monkeypatch.setattr(module, 'ProcessGroupRunner', Runner)
    result = module.run('', '', tmp_path, assets='', max_seconds=100., groups_per_comparison=2)
    assert starts == [80.]
    assert result['total_seconds'] == 6.
    assert result['status'] == 'SAMPLE_COMPLETE'
    assert result['stopped_reason'] == 'group_target_reached'
    assert result['sample_complete'] and result['fixed_sample']
    assert result['target_hands'] == 12 and result['within_total_budget']
    resumed = module.run('', '', tmp_path, assets='', max_seconds=100.,
        groups_per_comparison=2, resume=True)
    assert starts == [80.]  # No policy/Java startup for an already complete sample.
    assert resumed['sample_complete'] and resumed['new_completed_groups'] == 0
    for target in (3, None):
        with pytest.raises(ValueError, match='identity differs'):
            module.run('', '', tmp_path, assets='', max_seconds=100.,
                groups_per_comparison=target, resume=True)
    identity = json.loads((tmp_path/'frozen.json').read_text())['identity']
    journal = Journal(tmp_path, identity, resume=True)
    with pytest.raises(ValueError, match='outside'):
        journal.append('scheduled', dict(comparison=COMPARISONS[0], group_id=2))
    journal.close()


def test_time_cap_still_aggregates_completed_prefix_when_group_target_is_unfinished(tmp_path, monkeypatch):
    from hulhe_escher import belief_value_evaluate as module
    ticks = SimpleNamespace(now=0.)
    monkeypatch.setattr(module, 'time', SimpleNamespace(
        monotonic=lambda: ticks.now, time=lambda: ticks.now))
    monkeypatch.setattr(module, '_frozen_identity', lambda *args: {'frozen': 2})
    class Runner:
        def __init__(self, *args):
            assert args[-1] == 80.
        def collect(self, journal, deadline, *, max_groups_per_comparison):
            assert max_groups_per_comparison == 256
            for kind in COMPARISONS:
                journal.append('complete', group(kind))
            pending = dict(comparison=COMPARISONS[1], group_id=1, complete=False)
            journal.append('scheduled', pending)
            journal.append('censored', pending)
            ticks.now = deadline
            return {'error': None, 'censored_groups': 1}
        def close(self, *, deadline):
            ticks.now = deadline
    monkeypatch.setattr(module, 'ProcessGroupRunner', Runner)
    result = module.run('', '', tmp_path, assets='', max_seconds=100., groups_per_comparison=256)
    assert result['total_seconds'] == 90. and result['within_total_budget']
    assert result['target_hands'] == 1536
    assert result['status'] == 'STAGE_COMPLETE' and result['error'] is None
    assert result['sample_complete'] is False and result['fixed_sample'] is False
    assert result['comparisons'][COMPARISONS[0]]['prefix_groups'] == 1
    assert result['comparisons'][COMPARISONS[1]]['censored_group_ids'] == [1]
    assert result['completion_rule'] == 'group_target_or_total_clock'
    assert result['partial_groups'] and not result['confirmatory']


def test_coordinator_sigterm_runs_bounded_cleanup_and_restores_signal_handlers(tmp_path, monkeypatch):
    from hulhe_escher import belief_value_evaluate as module
    monkeypatch.setattr(module, '_frozen_identity', lambda *args: {'signal_test': 1})
    previous = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    closed = []
    class Runner:
        def __init__(self, *args):
            pass
        def collect(self, *args, **kwargs):
            os.kill(os.getpid(), signal.SIGTERM)
            raise AssertionError('SIGTERM should interrupt collection')
        def close(self, *, deadline):
            closed.append(deadline)
            assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
            assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    monkeypatch.setattr(module, 'ProcessGroupRunner', Runner)
    report = module.run('', '', tmp_path, assets='', max_seconds=100.)
    assert closed and report['within_total_budget']
    assert 'Evaluation interrupted by signal' in report['error']
    assert previous == {number: signal.getsignal(number) for number in previous}
    assert (tmp_path/'summary.json').exists()


def test_native_duplicate_group_exercises_real_frozen_candidate_turn_search():
    """Tiny model and budgets, native full Hold'em hands, no mock search solver."""
    import time
    import torch
    from hulhe_escher.advanced_search import AdvancedSearchConfig, AdvancedSearchPolicy
    from hulhe_escher.belief_value_core import FrozenValueModel
    from hulhe_escher.belief_value_policy import BeliefValueSearchConfig, BeliefValueSearchPolicy
    from hulhe_escher.rebel_networks import RangeValueNetwork
    from hulhe_escher.search_game import SearchGame
    torch.set_num_threads(1)
    class CallingBlueprint:
        def action_probabilities(self, native):
            return {action: float(action == 1) for action in native.legal_actions()}
    model = FrozenValueModel(RangeValueNetwork(width=8, depth=1), kind='turn_boundary')
    frozen = {key: value.clone() for key, value in model.model.state_dict().items()}
    game, blueprint, candidates = SearchGame(), CallingBlueprint(), []
    def candidate(g, b, seed):
        policy = BeliefValueSearchPolicy(g, b, model, BeliefValueSearchConfig(
            seed=seed, turn_iterations=2, turn_min_iterations=2,
            late_iterations=2, late_min_iterations=2, late_average_delay=0,
            late_prior_iterations=2, late_min_board_samples=1,
            turn_min_updates_per_board=1, max_decision_seconds=60.))
        candidates.append(policy)
        return policy
    def control(g, b, seed):
        # Exercise the real advanced wrapper's structural fallback. This makes
        # the integration probe small without replacing any candidate logic.
        return AdvancedSearchPolicy(g, b, AdvancedSearchConfig(
            seed=seed, late_max_nodes=1, max_decision_seconds=60.))
    row = paired_group(game, blueprint, None, candidate, control,
        seed=83, comparison=COMPARISONS[0], group_id=0,
        deadline=time.monotonic()+30.)
    assert row['complete']
    assert row['diagnostics']['candidate']['turn_value_searches'] > 0
    assert row['diagnostics']['candidate']['turn_value_queries'] > 0
    assert row['diagnostics']['control']['late_stop_structural_limit'] > 0
    assert all(policy.config.max_decision_seconds == 60. for policy in candidates)
    for key, value in model.model.state_dict().items():
        assert torch.equal(value, frozen[key])
    assert not model.model.training
    assert all(not parameter.requires_grad for parameter in model.model.parameters())
    assert row['scores']['delta_bb'] == pytest.approx(np.mean(row['legs']['candidate']))
