"""Fresh initialization, declared fitting budgets, eight real recoveries and safe Batch plans."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest
import torch

from hulhe_escher.config import make_solver
from hulhe_escher.scaling_config import scaling_config
from hulhe_escher.wide_data_config import (ARMS, CHECKPOINT_HOURS, SEED,
                                         wide_data_config, specification)
from hulhe_escher import scaling_experiment, wide_data_experiment
from hulhe_escher.continuation_evaluate import run_suite
from hulhe_escher.training_state import read_training_state
from test_optimization import assert_tree_equal


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


def test_only_declared_settings_change_and_initial_weights_match():
    baseline = scaling_config()
    a, b = [wide_data_config(arm) for arm in ARMS]
    assert {k for k in a if a[k] != baseline[k]} == {'num_traversals'}
    assert {k for k in b if b[k] != a[k]} == {'advantage_batch_size'}
    assert a['num_traversals'] == b['num_traversals'] == 20000
    assert (a['advantage_batch_size'], a['advantage_network_train_steps']) == (2048, 750)
    assert (b['advantage_batch_size'], b['advantage_network_train_steps']) == (4096, 750)
    assert specification(ARMS[0])['regret_example_presentations_per_player_iteration'] == 1536000
    assert specification(ARMS[1])['regret_example_presentations_per_player_iteration'] == 3072000
    sa, sb = [make_solver(wide_data_config(arm, small=True), seed=SEED) for arm in ARMS]
    for ta, tb in zip([*sa.regret_trainers, sa.ave_policy_trainer],
                      [*sb.regret_trainers, sb.ave_policy_trainer]):
        assert sum(p.numel() for p in ta.model.parameters()) == 777731
        assert_tree_equal(ta.model.state_dict(), tb.model.state_dict())
    assert sa.num_traversals == sb.num_traversals == 32


def launcher():
    tools = Path(__file__).resolve().parents[1]/'tools'
    sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location('wide_data_launcher', tools/'launch_wide_data_batch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('arm,prefix', [(ARMS[0], 'data'), (ARMS[1], 'batch')])
def test_batch_contract_source_and_no_implicit_submission(tmp_path, monkeypatch, arm, prefix):
    module = launcher()
    calls = []
    monkeypatch.setattr(module, 'submit_scaling', lambda path: calls.append(path))
    bundle = tmp_path/'bundle'
    plan = module.build_bundle(bundle, arm=arm, run_name=f'hulhe-wide-{prefix}48-test')
    assert not calls
    assert plan['active_training_hours'] == 48
    assert plan['checkpoint_hours'] == list(range(6, 49, 6))
    assert plan['config'] == wide_data_config(arm)
    assert plan['collection_workers'] == plan['training_threads'] == 8
    job = json.loads((bundle/'job.json').read_text())
    task = job['taskGroups'][0]['taskSpec']
    assert task['maxRetryCount'] == 0 and task['maxRunDuration'] == str(82*3600)+'s'
    assert job['allocationPolicy']['instances'][0]['policy']['machineType'] == 'c4-standard-16'
    script = (bundle/'batch.sh').read_text()
    assert 'hulhe_escher.wide_data_experiment' in script and f'--arm {arm}' in script
    assert '--resume' not in script and '--source-uri' not in script
    subprocess.run(['bash', '-n', str(bundle/'batch.sh')], check=True)
    with tarfile.open(bundle/'source.tar.gz') as archive:
        names = archive.getnames()
    assert 'hulhe_escher/wide_data_experiment.py' in names
    assert not any(n.startswith(('outputs/', '.env', '.git/')) for n in names)
    module.submit(bundle)
    assert calls == [bundle]
    with pytest.raises(FileExistsError):
        module.build_bundle(bundle, arm=arm, run_name=f'hulhe-wide-{prefix}48-test')
    (bundle/'scaling-config.json').write_text('{}')
    with pytest.raises(ValueError, match='configuration'):
        module.submit(bundle)


def test_checkpoint_clock_is_cumulative_and_only_later_stages_resume(tmp_path, monkeypatch):
    config = tmp_path/'config.json'
    config.write_text(json.dumps(wide_data_config(ARMS[0])))
    commands = []
    monkeypatch.setattr(scaling_experiment, 'run_child',
        lambda command, *a, **kw: commands.append(command) or dict(returncode=0))

    def publish(training, root, label):
        hour = int(label[1:])
        training.mkdir(exist_ok=True)
        (training/f'metrics_{hour:06d}.json').write_text(json.dumps(dict(iteration=hour,
            nodes=100, trajectories=40, learner_seconds=60, policy_fit_seconds=1,
            persistence_seconds=1, collection_and_overhead_seconds=30, policy_replay={})))
        return dict(active_seconds=hour*3600+25, outer_iteration=hour,
            metrics=dict(policy_validation=dict(group_sampling='objective_mass', policy_sampling_seed=[SEED, hour])))

    monkeypatch.setattr(scaling_experiment, 'publish_policy', publish)
    report = scaling_experiment.train_stages(tmp_path, config, checkpoint_hours=CHECKPOINT_HOURS)
    train = [c for c in commands if '--additional-training-seconds' in c]
    assert len(train) == 8 and len(commands) == 16
    assert '--resume' not in train[0] and all('--resume' in c for c in train[1:])
    assert float(train[0][train[0].index('--additional-training-seconds')+1]) == 21600
    assert all(float(c[c.index('--additional-training-seconds')+1]) == 21600-25 for c in train[1:])
    assert report['active_hours'] == 48 and report['labels'] == [f'P{h}' for h in CHECKPOINT_HOURS]
    assert report['final_recovery_verified']


@pytest.mark.parametrize('hours', [(), (0, 6), (6, 6), (12, 6), (6, 12.0)])
def test_invalid_training_grid_fails_before_any_collection(tmp_path, hours):
    with pytest.raises(ValueError, match='Checkpoint hours'):
        scaling_experiment.train_stages(tmp_path, tmp_path/'absent.json', checkpoint_hours=hours)


def test_preflight_failure_prevents_training_and_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(wide_data_experiment, 'memory_gate',
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('memory failure')))
    monkeypatch.setattr(wide_data_experiment, 'train_stages',
        lambda *a, **kw: pytest.fail('Training must not start'))
    with pytest.raises(RuntimeError, match='memory failure'):
        wide_data_experiment.run(tmp_path/'failed', arm=ARMS[0], smoke=True)
    assert json.loads((tmp_path/'failed/failure.json').read_text())['reason'] == 'memory failure'


@pytest.mark.parametrize('arm', ARMS)
def test_actual_fresh_training_exports_and_evaluation(tmp_path, arm):
    root = tmp_path/'run'
    result = subprocess.run([sys.executable, '-m', 'hulhe_escher.wide_data_experiment',
        '--output', str(root), '--arm', arm, '--smoke'], capture_output=True, text=True,
        env={**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}, timeout=480)
    assert result.returncode == 0, result.stdout[-4000:]+result.stderr[-4000:]+str(
        (root/'failure.json').read_text() if (root/'failure.json').exists() else '')
    training = json.loads((root/'scaling.json').read_text())
    assert training['status'] == 'TRAINING_COMPLETE' and training['fresh_initialization']
    assert training['final_recovery_verified'] and training['active_hours'] == 48
    assert len(training['checkpoints']) == 8 and training['checkpoints']['P6']['outer_iteration'] == 1
    for hour in CHECKPOINT_HOURS:
        marker = json.loads((root/f'P{hour}.json').read_text())
        assert marker['smoke'] and marker['experimental_smoke']
        assert (root/f'P{hour}.pkl').is_file() and (root/f'reload-P{hour}.json').is_file()
        assert marker['metrics']['policy_validation']['group_sampling'] == 'objective_mass'
    data = json.loads((root/'data-budget.json').read_text())
    assert data['iterations'] == 8 and all(p['rows'] > 0 for p in data['players'])
    fit = training['checkpoints']['P48']['metrics']['regret_fits'][0]
    assert fit['updates'] == 2
    state = read_training_state(root/'training'/training['checkpoints']['P48']['recovery'])
    assert len(state['regret_trainers']) == 2 and state['config'] == wide_data_config(arm, small=True)
    evaluation = json.loads((root/'evaluation/report.json').read_text())
    assert evaluation['status'] == 'COMPLETE' and evaluation['smoke']
    assert evaluation['primary'] == 'P48-vs-P6' and evaluation['fresh_initialization']
    assert len(evaluation['head_to_head']) == 8 and len(evaluation['fo2']['estimates']) == 8
    assert evaluation['secondary_family_size'] == 14 and evaluation['secondary_alpha'] == pytest.approx(.05/14)
    assert evaluation['fo2']['smoke'] and not evaluation['primary_passed']
    assert all(not x['confirmatory'] for x in evaluation['fo2']['improvements'].values())
    assert json.loads((root/'evaluation/fo2/manifest.json').read_text())['source'] == 'scaling.json'
    assert 'fresh 48-hour' in (root/'evaluation/continuation_report.md').read_text()
    with pytest.raises(ValueError, match='six-hour checkpoint grid'):
        run_suite(root, tmp_path/'bad', training_report='scaling.json', checkpoint_hours=(6, 10, 48), smoke=True)
    with pytest.raises(ValueError, match='six-hour checkpoint grid'):
        run_suite(root, tmp_path/'bad', training_report='scaling.json', checkpoint_hours=(6, 12, 18), smoke=True)


@pytest.mark.parametrize('arm', ARMS)
def test_changed_collection_and_batch_resume_exactly(tmp_path, arm):
    config = tmp_path/'config.json'
    config.write_text(json.dumps(wide_data_config(arm, small=True)))
    common = [sys.executable, '-m', 'hulhe_escher.train', '--config', str(config), '--seed', '43',
              '--threads', '1', '--policy-every', '1', '--checkpoint-every', '1', '--recovery-seconds', '0']
    for name, iterations, resume in [('control', 2, False), ('continued', 1, False), ('continued', 2, True)]:
        result = subprocess.run([*common, '--output', str(tmp_path/name), '--iterations', str(iterations),
            *(['--resume'] if resume else [])], capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stderr[-4000:]+result.stdout[-2000:]
    expected = read_training_state(tmp_path/'control/state_000002')
    actual = read_training_state(tmp_path/'continued/state_000002')
    for key in ('regret_trainers', 'average_policy_trainer', 'q_ensemble', 'calibration',
                'gate_controller', 'rng', 'replay_rng', 'actors'):
        assert_tree_equal(expected[key], actual[key])
