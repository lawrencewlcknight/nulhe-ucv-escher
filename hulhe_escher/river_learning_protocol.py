"""Predeclared frozen Wide P320 river-supervision experiment."""
from .advanced_search_protocol import (BUCKET, SOURCE_URI, POLICY_SHA256,
    MANIFEST_SHA256, validate_output_uri)

PROTOCOL = 'hulhe_wide_p320_river_learning_v1'
TASK_SECONDS = 24 * 3600
EXPERIMENT_SECONDS = 22 * 3600


def specification(smoke=False):
    return dict(protocol=PROTOCOL, smoke=bool(smoke), source_uri=SOURCE_URI,
        policy_sha256=POLICY_SHA256, manifest_sha256=MANIFEST_SHA256,
        policy_label='wide_P320', iteration=9128, workers=8,
        base_retrained=False, replay_downloaded=False,
        data=dict(train_roots=2 if smoke else 2048,
            validation_roots=1 if smoke else 256, audit_roots=1 if smoke else 256,
            seed=121001, exploration_probability=.25, exploration_epsilon=.1,
            max_trials=1000000, teacher_iterations=16 if smoke else 4096,
            average_delay=2 if smoke else 16, max_root_seconds=180),
        training=dict(fit_seeds=[104729,130363], fit_epochs=[1] if smoke else [5,10,20],
            learning_rate=.0003, value_loss_weight=.25, gradient_clip=1.,
            torch_threads=1 if smoke else 8, opponent_likelihood_floor=1e-6),
        evaluation=dict(seed=121003, pilot_groups=2 if smoke else 512,
            minimum_groups=2 if smoke else 10000, maximum_groups=4 if smoke else 100000,
            target_effect_bb100=2., alpha=.05, power=.8,
            max_root_seconds=180, opponent_likelihood_floor=1e-6),
        guards=dict(total_seconds=1800 if smoke else EXPERIMENT_SECONDS,
            data_seconds=600 if smoke else 6*3600,
            fitting_seconds=600 if smoke else 4*3600,
            audit_seconds=300 if smoke else 2*3600),
        primary='Two-seed mean candidate-minus-P320 score against FO2 per independent duplicate deal group',
        secondary='Imitation control, candidate minus control, and direct P320 matches are descriptive',
        inference='One primary 95% Student interval; excluded pilot fixes sample using variance and throughput only; no significance stopping',
        limitations='River-local learning, not safe full-game resolving; diagnostic value head is not used to choose actions',
        planning_runtime_hours=[8,16], maximum_batch_hours=24)
