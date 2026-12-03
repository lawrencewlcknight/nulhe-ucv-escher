"""Fresh wide-network collection/minibatch experiments; no production defaults change."""
from .config import validate_config
from .scaling_config import scaling_config


ARMS = ('more_data', 'more_data_large_batch')
CHECKPOINT_HOURS = tuple(range(6, 49, 6))
SEED = 20261115
TRAINING_WALL_HOURS = 60
EVALUATION_WALL_HOURS = 18
JOB_HOURS = 82  # Preflight/setup + training + evaluation + final publication.
EVALUATION_SEED_OFFSETS = {'more_data': 20000000, 'more_data_large_batch': 21000000}
COMPARISON_CAVEAT = (
    'Both arms start fresh with the same wide architecture, seed and 20,000 trajectories '
    'per player per iteration. Both use 750 regret updates; the larger-minibatch arm '
    'doubles regret example presentations from 1,536,000 to 3,072,000 per player per iteration. '
    'This combines a minibatch change with additional fitting work per iteration. '
    'Equal active hours do not imply equal iterations, samples or compute. There is no new 10,000-trajectory '
    'control; historical wide results are contextual evidence. One seed per arm limits '
    'conclusions about training variability. Adaptive reach-weighting and target-precision '
    'changes remain separate experiments; only objective-mass policy grouping is enabled here.'
)


def wide_data_config(arm, *, small=False):
    if arm not in ARMS:
        raise ValueError('Unknown wide data-budget experiment arm')
    config = scaling_config(small=small)
    config['num_traversals'] *= 2
    if arm == 'more_data_large_batch':
        config['advantage_batch_size'] *= 2
    validate_config(config)
    return config


def specification(arm):
    config = wide_data_config(arm)
    return dict(arm=arm, config=config, seed=SEED, active_training_hours=48,
        initialization='Fresh models, replay, optimizers and RNG; no inherited checkpoint',
        checkpoint_hours=list(CHECKPOINT_HOURS), labels=[f'P{h}' for h in CHECKPOINT_HOURS],
        per_network_parameters=777731, policy_group_sampling='objective_mass',
        regret_example_presentations_per_player_iteration=(config['advantage_batch_size'] *
                                                          config['advantage_network_train_steps']),
        memory_preflight_hours=2, training_wall_hours=TRAINING_WALL_HOURS,
        evaluation_wall_hours=EVALUATION_WALL_HOURS, max_job_hours=JOB_HOURS,
        primary='P48 vs P6 within this run; alpha .05',
        secondary='Seven adjacent checkpoint matches and seven paired FO2 improvements from P6; alpha .05/14, gated by primary success',
        absolute_fo2_scores='Descriptive scores for all eight policies',
        pilot_pairs=10000, minimum_pairs=100000, maximum_pairs=1000000,
        effect_bb100=2., target_power=.8, evaluation_seed_offset=EVALUATION_SEED_OFFSETS[arm],
        comparison_caveat=COMPARISON_CAVEAT)
