"""Locked 32-hour Wide Precision + public-belief search training protocol."""
from .precision56_config import configuration, SEED, BUCKET

CHECKPOINT_HOURS = (4, 8, 14, 20, 26, 32)
PREFIX = 'hulhe-wide-rebel32-'
TRAINING_WALL_HOURS = 44
EVALUATION_WALL_HOURS = 20
JOB_HOURS = 72


def rebel_config(*, smoke=False):
    return dict(search_iterations=4 if smoke else 1024, warm_start_iterations=0 if smoke else 15,
                search_algorithm='cfr_avg', max_search_nodes=4096,
                exploration_probability=.25, episodes_per_cycle=1 if smoke else 8,
                value_updates=1 if smoke else 32, policy_updates=1 if smoke else 32,
                public_batch_size=1 if smoke else 8, width=32 if smoke else 1536,
                depth=2 if smoke else 6, learning_rate=.0003,
                prior_uniform_mix=.01,
                canonicalize=False, zero_value_output=bool(smoke),
                value_replay_capacity=32 if smoke else 2048,
                policy_replay_capacity=128 if smoke else 8192,
                search_workers=1 if smoke else 8,
                cycle_guard_seconds=600 if smoke else 7200)


def specification(*, smoke=False):
    return dict(protocol='hulhe_wide_precision_rebel32_v1', seed=SEED,
                baseline=configuration(smoke, network='wide'), rebel=rebel_config(smoke=smoke),
                checkpoint_hours=list(CHECKPOINT_HOURS), active_training_hours=32,
                initialization='Fresh UCV and public-belief networks, replay, optimizers and RNGs',
                active_clock='UCV iteration plus public-belief collection, search and fitting; excludes export and persistence',
                search='Full native current-street tree, alternating signed Linear CFR-AVG, no action pruning',
                supervision='All board-compatible private hands for both players; exact blocker conditioning',
                ucv_connection='Current frozen regret strategy conditions a residual public-belief policy initializer',
                deployment='Learned public-belief policy without online search; UCV-only average policy also exported',
                primary='P32 learned public-belief policy versus its same-run UCV-only P32 export',
                primary_alpha=.05, secondary_alpha=.05/11, evaluation_seed=12103201,
                pilot_pairs=1000, minimum_pairs=10000, maximum_pairs=1000000,
                effect_bb100=2., target_power=.8,
                training_wall_hours=TRAINING_WALL_HOURS, evaluation_wall_hours=EVALUATION_WALL_HOURS,
                max_job_hours=JOB_HOURS, automatic_retries=0,
                caveats=['This is a UCV/ReBeL hybrid, not the unreleased original ReBeL poker code.',
                         'Current-regret policy conditioning and finite training resources are explicit adaptations.',
                         'Modified CFR-AVG with learned leaves has no claimed safety or equilibrium guarantee.',
                         'Equal total active time gives fewer UCV iterations than an ordinary Wide Precision run.',
                         'One training seed; statistical intervals cover deal sampling, not training-seed variability.',
                         'Evaluation must finish its pilot-planned sample; a time cap can leave it inconclusive.'])
