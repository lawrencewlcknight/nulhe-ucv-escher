"""Actual fresh-process recovery of full-width public-supervision training."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from hulhe_escher.public_supervision_config import configuration
from hulhe_escher.public_supervision_preflight import native_oracle
from hulhe_escher.training_state import read_training_state
from test_optimization import assert_tree_equal


def test_native_oracle_checks_complete_river_tree_and_zero_own_reach():
    result = native_oracle()
    assert result['passed']
    assert result['compatible_private_deals'] > 10
    assert result['decision_slices'] >= 10
    assert result['maximum_absolute_error'] < 1e-10
    assert result['zero_own_reach_preserved']


def _isolated_source(destination):
    """Snapshot the real shipped package files, avoiding concurrent edit drift."""
    repository = Path(__file__).resolve().parents[1]
    destination.mkdir()
    for package in ('hulhe_escher', 'unbiased_escher', 'adaptive_escher', 'vr_deep_cfr'):
        for path in (repository/package).rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.json', '.java'):
                output = destination/path.relative_to(repository)
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, output)
    return destination


def test_full_width_cli_resume_preserves_learner_replay_optimizer_and_rng(tmp_path):
    torch.set_num_threads(1)
    source = _isolated_source(tmp_path/'source')
    config_path = tmp_path/'config.json'
    config_path.write_text(json.dumps(configuration(True)))
    command = [sys.executable, '-m', 'hulhe_escher.train', '--config', str(config_path),
        '--seed', '43', '--threads', '1', '--workers', '1', '--policy-every', '1',
        '--checkpoint-every', '1', '--recovery-seconds', '0']
    environment = dict(os.environ)
    environment.update(PYTHONPATH=str(source), OMP_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    for name, iterations, resume in [('continuous', 2, False), ('resumed', 1, False), ('resumed', 2, True)]:
        result = subprocess.run([*command, '--output', str(tmp_path/name),
            '--iterations', str(iterations), *(['--resume'] if resume else [])],
            cwd=source, env=environment, capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout[-3000:]+result.stderr[-6000:]
    continuous, resumed = [read_training_state(tmp_path/name/'state_000002')
                           for name in ('continuous', 'resumed')]
    for key in ('regret_trainers', 'average_policy_trainer', 'q_ensemble', 'calibration',
                'gate_controller', 'rng', 'replay_rng', 'actors'):
        assert_tree_equal(continuous[key], resumed[key])
    assert continuous['solver']['episode'] == resumed['solver']['episode']
    assert continuous['solver']['nodes_touched'] == resumed['solver']['nodes_touched']
    replay = resumed['average_policy_trainer']['buffer']
    weights = replay['sample_weight']
    assert weights.dtype == np.float64 and len(weights) == replay['size'] > 0
    assert np.isfinite(weights).all() and np.all(weights > 0)
    for name in ('continuous', 'resumed'):
        metrics = json.loads((tmp_path/name/'metrics_000002.json').read_text())
        assert metrics['policy_validation']['group_sampling'] == 'objective_mass'
        assert metrics['public_supervision']['public_trajectories'] == 2
        assert metrics['calibration_fit'] is None
