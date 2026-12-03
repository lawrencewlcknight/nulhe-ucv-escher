"""Predeclared frozen-P128 sampler diagnostic; safe to import without Torch."""
import json
from pathlib import Path

from .policy_reach_protocol import BUCKET, validate_output_uri

PIN = json.loads((Path(__file__).parent/'data/standard_p128_continuation_source.json').read_text())
PROTOCOL = 'hulhe_p128_residual_second_moment_v1'
ARMS = ('current', 'second_moment', 'uniform')
SEED = 12033101
QUOTAS = {0:12, 3:12, 4:24, 5:48}
HIDDEN = 64
REPEATS = 8
REFERENCE_REPEATS = 8
TRAJECTORIES = 20000
BOOTSTRAPS = 2000
MATERIAL_MEAN_BB = .05


def specification(smoke=False):
    return dict(protocol=PROTOCOL, smoke=smoke, arms=list(ARMS),
        source_label='P128', source_iteration=PIN['iteration'],
        prospective_iteration=PIN['iteration']+1, beta=1., uniform_floor_mass=.2,
        variance_floor=1e-5, source_read_only=True, training_iterations=0,
        historical_replay_used=False, policy_exports=0,
        trajectories_per_arm=256 if smoke else TRAJECTORIES,
        positions=16 if smoke else sum(QUOTAS.values()),
        hidden_draws=4 if smoke else HIDDEN, continuation_repeats=2 if smoke else REPEATS,
        reference_repeats=2 if smoke else REFERENCE_REPEATS,
        primary='Encounter-weighted sum of legal centered-regret variances times CPU seconds per target; recursive B/A.',
        decision=dict(minimum_point_reduction=.20, confidence=.95, minimum_components=12,
            maximum_street_regression=.10, material_mean_difference_bb=MATERIAL_MEAN_BB),
        selection='No candidate selection. Pilot excluded; all 96 positions are assessment.',
        mean_guard='Simultaneous paired A/B mean intervals must lie within +/-0.05 bb; otherwise inconclusive.',
        scope='Frozen instantaneous strategies and calibration; precision audit, not playing-strength evaluation.')
