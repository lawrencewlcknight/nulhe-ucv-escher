"""Real collector expectations, independent card enumeration and CLI gate."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hulhe_escher import public_reuse_preflight as preflight


@pytest.mark.parametrize('actor', (0, 1))
def test_actual_collector_both_seat_action_expectations_with_inaccurate_baselines(actor):
    result = preflight.action_expectation(actor)
    assert result['passed'] and result['actor'] == actor
    assert result['seats_checked'] == 2 and result['hand_rows'] == 1326
    assert result['action_draws'] == result['baseline_queries'] == 2
    assert result['baseline_maximum_error'] > 10.
    assert result['maximum_absolute_error'] < 2e-12
    assert result['exact_fold_for_every_draw']
    assert result['opponent_action_probability_included_once']


def test_actual_chance_collection_uses_48_public_proposals_and_44_compatible_cards():
    result = preflight.chance_expectation()
    assert result['passed'] and result['seats_checked'] == 2
    assert result['public_proposals'] == 48
    assert result['private_deal_outcomes'] == 44
    assert result['seat_private_deals'] > 10
    assert result['maximum_absolute_error'] < 2e-14
    assert result['raw_reaches_preserved']


def test_preflight_records_failed_checks_and_continues_without_training(tmp_path, monkeypatch):
    def failed():
        raise AssertionError('deliberate native mismatch')
    monkeypatch.setattr(preflight, 'native_oracle', failed)
    monkeypatch.setattr(preflight, 'action_expectation', lambda actor: dict(passed=True, actor=actor))
    monkeypatch.setattr(preflight, 'chance_expectation', lambda: dict(passed=True))
    monkeypatch.setattr(preflight, 'critic_units', lambda: dict(passed=True))
    report = preflight.run(tmp_path/'failed')
    assert not report['passed'] and not report['training_performed']
    assert report['wall_clock_deadline'] is None
    assert report['checks']['native_oracle'] == dict(passed=False, error_type='AssertionError',
                                                    error='deliberate native mismatch')
    assert report['checks']['critic_units']['passed']
    assert json.loads((tmp_path/'failed'/'report.json').read_text()) == report


def test_cli_preflight_runs_native_math_gate_and_writes_success_report(tmp_path):
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment['PYTHONPATH'] = os.pathsep.join(filter(None, (str(root), environment.get('PYTHONPATH'))))
    output = tmp_path/'cli-preflight'
    result = subprocess.run([sys.executable, '-m', 'hulhe_escher.public_reuse_preflight',
                             '--output', str(output)], cwd=root, env=environment,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((output/'report.json').read_text())
    assert report['passed'] and not report['training_performed']
    assert report['wall_clock_deadline'] is None
    assert set(report['checks']) == {'native_oracle', 'action_actor_0', 'action_actor_1',
                                     'chance_expectation', 'critic_units'}
    assert all(check['passed'] for check in report['checks'].values())
    assert report['checks']['native_oracle']['compatible_private_deals'] > 10
    assert 'PASS' in result.stdout
