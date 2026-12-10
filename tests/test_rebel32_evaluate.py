"""Deterministic evaluation tests; no policy loading, workers or FO2 downloads."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from hulhe_escher import rebel32_evaluate as evaluation
from hulhe_escher.rebel32_config import CHECKPOINT_HOURS, specification


def test_predeclared_primary_and_eleven_corrected_secondary_tests():
    cases = evaluation.comparisons()
    assert len(cases) == len({c[0] for c in cases}) == 12
    assert cases[0] == ('P32-vs-UCV-P32', 'P32', 'UCV-P32', .05)
    assert cases[1] == ('P32-vs-FO2', 'P32', 'FO2', .05/11)
    assert all(c[3] == .05/11 for c in cases[1:])
    assert {c[0] for c in cases[1:]} == {
        'P8-vs-P4', 'P14-vs-P8', 'P20-vs-P14', 'P26-vs-P20', 'P32-vs-P26',
        'P4-vs-FO2', 'P8-vs-FO2', 'P14-vs-FO2', 'P20-vs-FO2', 'P26-vs-FO2', 'P32-vs-FO2'}


class FakePool:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def panel_harness(monkeypatch, *, selected=12000, partial=None, short_pilot=False,
                  fail_confirmation=False, actual_plan=False):
    """Pilot has a deliberately different mean from the confirmation sample."""
    calls, planning = [], []
    clock = iter(i*.25 for i in range(1000))
    monkeypatch.setattr(evaluation.time, 'monotonic', lambda: next(clock))
    monkeypatch.setattr(evaluation.mp, 'get_context', lambda kind: SimpleNamespace(
        Pool=lambda *args, **kwargs: FakePool()))

    def collect(pool, *, count, seed, matchups, path, deadline, workers, rows=None):
        calls.append(dict(count=count, seed=seed, matchups=matchups, path=path,
                          deadline=deadline, workers=workers))
        if rows is None:
            size = count-1 if short_pilot else count
            return [{'score': {'mean_bb': 50. if i % 2 else 150.}} for i in range(size)]
        size = count if partial is None else partial
        rows.extend({'score': {'mean_bb': .1 if i % 2 else .3}} for i in range(size))
        if fail_confirmation:
            raise RuntimeError('worker failed after partial collection')
        return rows

    def sample_plan(pilot, **kwargs):
        planning.append((pilot, kwargs))
        return dict(selected=selected, required=selected, capped=False)

    monkeypatch.setattr(evaluation, 'collect', collect)
    if not actual_plan:
        monkeypatch.setattr(evaluation, 'sample_plan', sample_plan)
    return calls, planning


def run_panel(tmp_path, **kwargs):
    options = dict(seed=456, alpha=.05/11, workers=8, seconds=100)
    options.update(kwargs)
    return evaluation.panel({'a': {'kind': 'fake'}, 'b': {'kind': 'fake'}},
                            'a', 'b', tmp_path/'panel', **options)


def test_panel_excludes_pilot_and_collects_one_fixed_confirmation_sample(tmp_path, monkeypatch):
    calls, planning = panel_harness(monkeypatch)
    report = run_panel(tmp_path)
    assert report['status'] == 'COMPLETE'
    assert [c['count'] for c in calls] == [1000, 12000]
    assert [c['seed'] for c in calls] == [456, 457]
    assert [c['path'].name for c in calls] == ['pilot.jsonl', 'confirmation.jsonl']
    assert all(c['matchups'] == [('score', 'a', 'b', 0)] for c in calls)
    assert planning[0][1] == dict(minimum=10000, maximum=1000000, effect_bb100=2., alpha=.05/11)
    assert len(planning[0][0]) == 1000 and sum(planning[0][0])/1000 == 100.
    assert report['plan']['pilot_excluded'] and report['plan']['sample_not_reduced_for_runtime']
    assert report['completed_groups'] == 12000 and report['completed_hands'] == 24000
    assert report['result']['observations'] == [12000]
    assert report['result']['bb_per_100'] == pytest.approx(20.)
    assert report['result']['confidence'] == pytest.approx(1-.05/11)
    assert report['result']['confirmatory']
    assert json.loads((tmp_path/'panel/report.json').read_text()) == report


@pytest.mark.parametrize('fail_confirmation,expected', [(False, 'INCOMPLETE'), (True, 'EVALUATION_ERROR')])
def test_partial_confirmation_cannot_make_significance_claim(tmp_path, monkeypatch, fail_confirmation, expected):
    calls, _ = panel_harness(monkeypatch, partial=400, fail_confirmation=fail_confirmation)
    report = run_panel(tmp_path)
    assert report['status'] == expected
    assert calls[-1]['count'] == report['plan']['selected'] == 12000
    assert report['completed_groups'] == 400
    assert not report['result']['confirmatory']
    assert report['result']['conclusion'] == 'incomplete_or_degenerate'


def test_insufficient_time_preserves_plan_and_does_not_collect_smaller_sample(tmp_path, monkeypatch):
    calls, _ = panel_harness(monkeypatch, actual_plan=True)
    report = run_panel(tmp_path, seconds=1)
    assert report['status'] == 'INSUFFICIENT_TIME_FOR_PLANNED_SAMPLE'
    assert report['plan']['selected'] == 1000000 and report['plan']['capped']
    assert not report['plan']['full_selected_sample_fits']
    assert report['plan']['sample_not_reduced_for_runtime']
    assert len(calls) == 1 and calls[0]['count'] == 1000
    assert report['result'] is None and report['completed_groups'] == 0


def test_short_pilot_never_creates_a_confirmation_plan(tmp_path, monkeypatch):
    calls, planning = panel_harness(monkeypatch, short_pilot=True)
    report = run_panel(tmp_path)
    assert report['status'] == 'INCOMPLETE_PILOT'
    assert len(calls) == 1 and not planning
    assert 'plan' not in report and report['result'] is None


def test_smoke_run_is_never_confirmatory(tmp_path, monkeypatch):
    calls, planning = panel_harness(monkeypatch, selected=8)
    report = run_panel(tmp_path, smoke=True)
    assert report['status'] == 'COMPLETE'
    assert [c['count'] for c in calls] == [4, 8]
    assert planning[0][1]['minimum'] == planning[0][1]['maximum'] == 8
    assert not report['result']['confirmatory']
    assert report['result']['conclusion'] == 'smoke_only'


def checkpoint_fixture(root, *, smoke=False, complete=True):
    root.mkdir()
    (root/'training').mkdir()
    (root/'experiment.json').write_text(json.dumps(dict(training_complete=complete, smoke=smoke)))
    for hour in CHECKPOINT_HOURS:
        label = f'P{hour}'
        record = dict(smoke=smoke)
        for suffix, key in [('rebel.pt', 'rebel_sha256'), ('ucv.pkl', 'ucv_sha256')]:
            payload = f'fixture-{label}-{suffix}'.encode()
            (root/'training'/f'{label}.{suffix}').write_bytes(payload)
            record[key] = hashlib.sha256(payload).hexdigest()
        (root/'training'/f'{label}.json').write_text(json.dumps(record))
    return root


@pytest.mark.parametrize('smoke,partial', [(False, None), (False, 'P14-vs-P8'), (True, None)])
def test_run_keeps_every_predeclared_panel_independent_of_results(tmp_path, monkeypatch, smoke, partial):
    root = checkpoint_fixture(tmp_path/'run', smoke=smoke)
    calls, verifications = [], []
    def verify(path):
        verifications.append(path)
        return {'fixed_build': 'fixture'}
    def panel(specs, a, b, output, **kwargs):
        calls.append((specs, a, b, output, kwargs))
        # A negative primary result must not select or suppress other tests.
        return dict(status='INCOMPLETE' if output.name == partial else 'COMPLETE',
                    result={'bb_per_100': -500. if not calls[:-1] else 500.})
    monkeypatch.setattr(evaluation, 'verify_build', verify)
    monkeypatch.setattr(evaluation, 'panel', panel)
    report = evaluation.run(root, seconds=1000, workers=3, smoke=smoke)
    cases = evaluation.comparisons()
    assert report['status'] == ('EVALUATION_INCOMPLETE' if partial else 'COMPLETE')
    assert list(report['tests']) == [c[0] for c in cases]
    assert len(calls) == 12
    assert calls[0][1:3] == ('P32', 'UCV-P32')
    assert calls[0][4]['seconds'] == 500.
    assert len(verifications) == (0 if smoke else 2)
    for index, ((specs, a, b, output, kwargs), (name, expected_a, expected_b, alpha)) in enumerate(zip(calls, cases)):
        assert (a, b, output.name) == (expected_a, expected_b, name)
        assert set(specs) == {a, b}
        assert kwargs['seed'] == specification()['evaluation_seed']+10*index
        assert kwargs['alpha'] == alpha and kwargs['workers'] == 3 and kwargs['smoke'] == smoke
        assert specs[a]['kind'] == 'rebel_public'
        if b == 'UCV-P32':
            assert specs[b]['kind'] == 'checkpoint'
        elif b == 'FO2':
            assert specs[b]['kind'] == ('check_call' if smoke else 'fo2')
    assert json.loads((root/'evaluation/report.json').read_text()) == report


def test_total_deadline_keeps_unstarted_tests_visible(tmp_path, monkeypatch):
    root = checkpoint_fixture(tmp_path/'run', smoke=True)
    clock = iter([0.] + [2.]*12)
    monkeypatch.setattr(evaluation.time, 'monotonic', lambda: next(clock))
    monkeypatch.setattr(evaluation, 'panel', lambda *a, **k: pytest.fail('Started panel past deadline'))
    report = evaluation.run(root, seconds=1, smoke=True)
    assert report['status'] == 'EVALUATION_INCOMPLETE'
    assert len(report['tests']) == 12
    assert all(t['status'] == 'NOT_STARTED_TIME_LIMIT' for t in report['tests'].values())


@pytest.mark.parametrize('invalid', ['unfinished', 'smoke', 'binary'])
def test_evaluation_rejects_unverified_or_mismatched_training_inputs(tmp_path, monkeypatch, invalid):
    root = checkpoint_fixture(tmp_path/'run', smoke=invalid == 'smoke', complete=invalid != 'unfinished')
    if invalid == 'binary':
        (root/'training/P32.rebel.pt').write_bytes(b'tampered')
    monkeypatch.setattr(evaluation, 'panel', lambda *a, **k: pytest.fail('Evaluated invalid inputs'))
    monkeypatch.setattr(evaluation, 'verify_build', lambda *a: pytest.fail('Built FO2 before checking inputs'))
    with pytest.raises(ValueError, match='Require completed|Checkpoint identity differs'):
        evaluation.run(root)
