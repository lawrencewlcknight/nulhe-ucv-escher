"""Confirmation validity: sampling, paired references, gates and cloud execution."""
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pytest

from test_p104_supervision import frozen
from hulhe_escher.diagnostic_probes import positions
from hulhe_escher.position_investigation.common import visible_position
from hulhe_escher.supervision_statistics import decomposition
from hulhe_escher.target_precision_runtime import load_runtime
from hulhe_escher.precision_confirmation_protocol import specification, ARMS, PIN
from hulhe_escher.precision_confirmation_positions import select_positions, connect, keys, analyse, matched_reference
from hulhe_escher.precision_confirmation_statistics import summarise, aggregate, decision, forecast


def synthetic_rows():
    rng = np.random.default_rng(91)
    rows = []
    for street in (4, 5):
        for hero in (0, 1):
            for _ in range(400):
                i = len(rows)
                rows.append(dict(id=f't{i}', trajectory=i, hero=hero,
                                 board=rng.choice(52, size=street, replace=False).tolist()))
    return rows


def test_panel_is_locked_balanced_weighted_and_disjoint():
    rows = synthetic_rows(); config = specification()
    panel = select_positions(rows, config)
    assert panel == select_positions(rows[::-1], config)
    assert panel['status'] == 'COMPLETE'
    pilot = [r for r in panel['positions'] if r['partition'] == 'pilot']
    assessment = [r for r in panel['positions'] if r['partition'] == 'assessment']
    assert len(pilot) == 16 and len(assessment) == 192
    protected = {k for r in pilot for k in keys(r)}
    assert not any(protected.intersection(keys(r)) for r in assessment)
    for s in (4, 5):
        for h in (0, 1):
            cell = [r for r in assessment if len(r['board']) == s and r['hero'] == h]
            assert len(cell) == 48
            assert sum(r['encounter_weight'] for r in cell) == pytest.approx(panel['strata'][f'assessment/{s}/{h}'])
    assert panel['components']['overall'] >= 48
    assert min(panel['components'][str(s)] for s in (4, 5)) >= 24
    config['minimum_components'] = 10000
    failed = select_positions(rows, config)
    assert failed['status'] == 'INCOMPLETE_COVERAGE'
    assert failed['positions'] == panel['positions']  # No searching for another panel.


def test_components_preserve_transitive_observed_deals_and_boards():
    a = dict(id='a', trajectory=1, board=[0, 5, 10, 15])
    b = dict(id='b', trajectory=1, board=[16, 21, 26, 31])
    c = dict(id='c', trajectory=2, board=[16, 21, 26, 35, 40])
    d = dict(id='d', trajectory=3, board=[36, 41, 46, 51])
    joined = connect([a, b, c, d])
    assert len({r['component'] for r in joined[:3]}) == 1
    assert joined[0]['component'] != joined[3]['component']
    # B is a bridge only when it is an actual analytical unit.
    separated = connect([a, c, d])
    assert separated[0]['component'] != separated[1]['component']


def position_from_state(state):
    return dict(visible_position(state), id='fixture', trajectory=2_000_000,
                priority='12345678', partition='assessment', component='fixture', encounter_weight=1.)


def test_real_river_reference_pairing_balanced_timing_and_no_source_mutation(frozen):
    _, _, source, policy = frozen
    runtime = load_runtime(source, policy, True)
    p = position_from_state(positions()[0]['state'])
    p['hole'] = [8, 13]  # Non-nut hand: exact values differ across opponent hands.
    r, a = analyse(runtime, p, hidden=8, repeats=4, reference_samples=16)
    assert r['reference']['exact'] and r['timing_order_counts'] == {'AB': 32, 'BA': 32}
    np.testing.assert_allclose(a['combined'], np.broadcast_to(a['reference_by_hand'][None, :, None, :], a['combined'].shape), atol=1e-12)
    stats, draws, uncertainty = summarise(r, a, 32)
    assert max(stats['combined']['reference_error_se_bb']) < 1e-9
    assert max(abs(x) for x in stats['combined']['reference_error_bb']) < 1e-9
    assert stats['combined']['legal_variance_bb2'] > 0  # Hidden-hand variance was not removed from primary.
    mask = np.array(r['legal_mask'], bool)
    expected = np.mean([decomposition(d*r['bb_scale'])['variance'][mask].sum() for d in a['current']])
    assert stats['current']['legal_variance_bb2'] == pytest.approx(expected)
    assert draws['current'].shape == (32, 7)
    assert len(uncertainty['paired_mean_variance_bb2']) == 3


def test_turn_reference_uses_independent_direct_rollouts_and_keeps_noise(frozen, monkeypatch):
    _, _, source, policy = frozen
    runtime = load_runtime(source, policy, True)
    root = runtime.game.new_initial_state()
    dealt = 0
    for action in positions()[0]['state'].history():
        dealt += int(root.is_chance_node())
        root.apply_action(action)
        if dealt == 8 and not root.is_chance_node():
            break
    assert len(visible_position(root)['board']) == 4
    # Limit enumeration here; direct() always receives real states but no critic is needed.
    p = position_from_state(root)
    ids = np.array([0, 0, 0, 0]); calls = []
    def direct(state, hero, rng, check):
        # Different conditional action values, with independent continuation noise.
        value = rng.normal()*(1+state.history()[-1])
        calls.append(value)
        return value
    monkeypatch.setattr(runtime, 'direct', direct)
    monkeypatch.setattr(runtime, 'controls', lambda *a: pytest.fail('Reference queried critic'))
    ref, within, r = matched_reference(runtime, [root], ids, np.ones(1), p, 16, 31, lambda: None)
    assert not r['exact'] and r['repeats_per_hidden'] == 4
    assert len(calls) == 16*len(root.legal_actions())
    assert within.max() > 0
    # Common streams across forced actions preserve covariance; random stream is independently repeatable.
    ref2, within2, _ = matched_reference(runtime, [root], ids, np.ones(1), p, 16, 31, lambda: None)
    np.testing.assert_array_equal(ref, ref2); np.testing.assert_array_equal(within, within2)
    with pytest.raises(ValueError, match='continuations'):
        matched_reference(runtime, [root], ids, np.ones(1), p, 7, 31, lambda: None)


def synthetic_measurement(bias=0., seed=1):
    rng = np.random.default_rng(seed); h, r = 64, 8
    ref = rng.normal(size=(h, 3))*50
    a = dict(reference_by_hand=ref, reference_within=np.zeros((h, 3)))
    for arm, noise in [('current', 5.), ('combined', 0.)]:
        a[arm] = np.broadcast_to(ref[None, :, None, :], (2, h, r, 3)).copy()
        a[arm] += rng.normal(size=a[arm].shape)*noise
        if arm == 'combined':
            a[arm] += bias
        a[arm+'_cpu'] = np.ones((2, h, r))*(1 if arm == 'current' else .5)
    report = dict(id=f'p{seed}', hidden=h, repeats=r, bb_scale=1., legal_mask=[1, 1, 1],
                  position=dict(priority=f'{seed:08x}', component=f'c{seed}', partition='assessment', encounter_weight=1., board=[0, 1, 2, 3]))
    report['statistics'], draws, _ = summarise(report, a, replicas=32)
    return report, draws


def test_reference_matching_removes_nuisance_but_preserves_primary_variance():
    report, draws = synthetic_measurement()
    stats = report['statistics']['combined']
    assert stats['legal_variance_bb2'] > 1000
    np.testing.assert_allclose(stats['reference_error_bb'], 0., atol=1e-12)
    np.testing.assert_allclose(stats['reference_error_se_bb'], 0., atol=1e-12)
    np.testing.assert_allclose(draws['combined'][:, 4:], 0., atol=1e-12)


def test_turn_reference_noise_is_retained_in_hidden_block_uncertainty():
    rng = np.random.default_rng(37)
    h, r = 128, 4
    truth = rng.normal(size=(h, 3))*100
    reference_noise = rng.normal(size=(h, 3))*2
    arrays = dict(reference_by_hand=truth+reference_noise)
    for arm in ARMS:
        arrays[arm] = np.broadcast_to(truth[None, :, None, :], (2, h, r, 3)).copy()
        arrays[arm+'_cpu'] = np.ones((2, h, r))
    report = dict(hidden=h, repeats=r, bb_scale=1., legal_mask=[1, 1, 1], position=dict(priority='87654321'))
    stats, draws, _ = summarise(report, arrays, 128)
    np.testing.assert_allclose(stats['combined']['reference_error_se_bb'],
                               reference_noise.std(axis=0, ddof=1)/np.sqrt(h))
    assert np.all(draws['combined'][:, 4:].std(axis=0) > .1)


def test_bias_is_not_hidden_by_paired_reference_or_efficiency_gain():
    reports, replicas = [], {}
    for seed in range(1, 9):
        r, draws = synthetic_measurement(bias=.2, seed=seed)
        reports.append(r); replicas[r['id']] = draws
    summary = aggregate(reports, replicas, bootstrap=100)
    assert summary['reduction'] > .4
    np.testing.assert_allclose(summary['reference_error_bb'], .2, atol=1e-12)
    assert not summary['means_resolved']
    cfg = specification(); cfg.update(minimum_components=1, minimum_components_per_street=1)
    verdict = decision(summary, {'4': summary, '5': summary}, cfg)
    assert not verdict['eligible_for_strength_followup']
    assert 'overall_mean_equivalence' in verdict['failed_checks']
    reports[0]['position']['partition'] = 'pilot'
    with pytest.raises(ValueError, match='untouched'):
        aggregate(reports, replicas, 10)


def test_gates_fail_closed_and_smoke_cannot_qualify():
    base = dict(estimable=True, components=50, reduction=.3, interval95=[.2, .4], means_resolved=True)
    config = specification()
    assert decision(base, {'4': base, '5': base}, config)['eligible_for_strength_followup']
    assert not decision(base, {'4': base, '5': base}, specification(True))['eligible_for_strength_followup']
    for field, value in [('components', 47), ('means_resolved', False), ('reduction', .19), ('interval95', [-.1, .4])]:
        changed = dict(base, **{field: value})
        assert not decision(changed, {'4': base, '5': base}, config)['eligible_for_strength_followup']
    for field, value in [('components', 23), ('means_resolved', False), ('reduction', -.11)]:
        assert not decision(base, {'4': base, '5': dict(base, **{field: value})}, config)['eligible_for_strength_followup']


def test_pilot_forecast_has_fixed_sample_and_mean_precision():
    pilots, positions_ = [], []
    for street in (4, 5):
        for hero in (0, 1):
            p = dict(board=list(range(street)), hero=hero, encounter_weight=1.)
            positions_.append(p)
            pilots.append(dict(position=p, hidden=64, repeats=4, reference=dict(reference_samples=1024),
                stage_cpu_seconds=dict(ranges=1., warmup=1., reference=2., sampling=3.),
                mean_uncertainty=dict(paired_mean_variance_bb2=[1.]*3, candidate_reference_mean_variance_bb2=[2.]*3)))
    projection = forecast(pilots, positions_, specification(), 8)
    assert projection['estimated_cpu_seconds'] == 2*(2+32+192)+2*(2+2+192)
    assert not projection['sample_reduction_allowed'] and not projection['early_success_allowed']
    assert set(projection['approximate_mean_half_widths_bb']) == {'overall', '4', '5'}


def test_real_spawned_confirmation_locks_before_targets_and_preserves_source(frozen, tmp_path):
    _, _, state, policy = frozen
    output = tmp_path/'audit'
    result = subprocess.run([sys.executable, '-m', 'hulhe_escher.precision_confirmation',
        '--state', str(state), '--policy', str(policy), '--output', str(output),
        '--workers', '2', '--max-seconds', '240', '--smoke'], capture_output=True, text=True, timeout=260)
    assert result.returncode == 0, result.stdout+result.stderr
    report = json.loads((output/'summary.json').read_text())
    assert report['status'] == 'COMPLETE' and report['source_preserved']
    assert not report['eligible_for_strength_followup'] and len(report['positions']) == 8
    locked = (output/'confirmation_lock.json').stat().st_mtime
    for p in report['positions']:
        assert p['arms'] == list(ARMS) and not p['pilot']
        assert (output/'positions'/(p['id']+'.json')).stat().st_mtime >= locked
    for path in output.rglob('*.json'):
        json.loads(path.read_text(), parse_constant=lambda value: pytest.fail('Nonfinite JSON: '+value))


def test_batch_dry_run_archive_and_no_automatic_submission(tmp_path, monkeypatch, capsys):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
    import launch_precision_confirmation_batch as launcher
    calls = []; monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **k: calls.append(a))
    launcher.main(['--run-name', 'hulhe-precision-confirm-test', '--output', str(tmp_path/'bundle')])
    assert not calls
    plan = json.loads((tmp_path/'bundle/launch.json').read_text())
    job = json.loads((tmp_path/'bundle/job.json').read_text())
    assert plan['hidden'] == 1024 and plan['repeats'] == 16 and plan['assessment_positions'] == 192
    assert plan['metadata_only_download'] and not plan['training_iterations']
    assert job['taskGroups'][0]['taskSpec']['maxRunDuration'] == '21600s'
    assert job['taskGroups'][0]['taskSpec']['maxRetryCount'] == 0
    with tarfile.open(tmp_path/'bundle/source.tar.gz') as tar:
        assert 'hulhe_escher/precision_confirmation.py' in tar.getnames()
        assert not any(n.startswith('outputs/') or n.endswith(('.env', '.pkl', '.pt')) for n in tar.getnames())
    capsys.readouterr()


def test_cloud_failure_receipt_and_source_overlap(tmp_path, monkeypatch):
    from hulhe_escher import precision_confirmation_cloud as cloud
    calls = []
    monkeypatch.setattr(cloud, 'storage', lambda *a: calls.append(a))
    def fail(root):
        raise ValueError('source rejection')
    monkeypatch.setattr(cloud, 'prepare_inputs', fail)
    with pytest.raises(ValueError, match='source rejection'):
        cloud.run_cloud(tmp_path/'cloud', 'gs://test-bucket/new')
    assert json.loads((tmp_path/'cloud/results/cloud_status.json').read_text())['status'] == 'FAILED'
    assert calls[-1][0] == 'cp' and str(calls[-1][1]).endswith('cloud_status.json')
    with pytest.raises(ValueError, match='overlap'):
        cloud.run_cloud(tmp_path/'overlap', PIN['source_uri'])
    assert not (tmp_path/'overlap').exists()


def test_cloud_completed_inconclusive_is_success_and_does_not_launch_training(tmp_path, monkeypatch):
    from hulhe_escher import precision_confirmation_cloud as cloud
    calls = []
    monkeypatch.setattr(cloud, 'storage', lambda *a: calls.append(a))
    monkeypatch.setattr(cloud, 'prepare_inputs', lambda root: (root/'state', root/'policy', {'metadata_only': True}))
    commands = []
    def child(command, log, timeout):
        commands.append(command)
        output = Path(command[command.index('--output')+1]); output.mkdir()
        (output/'summary.json').write_text(json.dumps(dict(status='COMPLETE', source_preserved=True,
                                                         eligible_for_strength_followup=False)))
        return dict(returncode=0, timed_out=False)
    monkeypatch.setattr(cloud, 'run_child', child)
    result = cloud.run_cloud(tmp_path/'cloud', 'gs://test-bucket/new')
    assert result['status'] == 'COMPLETE' and not result['eligible_for_strength_followup']
    assert len(commands) == 1 and commands[0][2] == 'hulhe_escher.precision_confirmation'
    assert calls[-1][0] == 'cp'
