"""Locked fresh standard and wide target-precision training experiments."""
from .config import baseline_config, smoke_config
from .scaling_config import scaling_config

CHECKPOINT_HOURS = (4, 8, 14, 20, 26, 32, 38, 44, 50, 56)
SEED = 20261115
TRAINING_WALL_HOURS = 70
EVALUATION_WALL_HOURS = 20
JOB_HOURS = 96
PREFIX = 'hulhe-precision56-'
BUCKET = 'gs://clever-overview-399515-fhp-escher-results/hulhe'
CAVEAT = ('One fresh training seed compared with archived policies. Historical early exports used '
          'legacy grouping; corrected historical P56 inherited that training history. This tests '
          'the complete recipe, not an isolated causal effect or training-seed uncertainty. '
          'The main adaptive path and its historical reach-weighting assumptions are unchanged.')


NETWORKS = ('standard', 'wide')
WIDE_PREFIX = 'hulhe-wide-precision56-'
WIDE_CAVEAT = ('One fresh wide Precision training seed. This uses the established wide recipe, '
    'including 12-million-row policy replay and earlier validation candidates; the comparison '
    'with standard Precision is not a network-size-only ablation. Equal active hours do not '
    'imply equal iterations, visited nodes or FLOPs. Historical early standard exports used '
    'legacy grouping. The precision estimator and main adaptive reach assumptions are unchanged.')


def experiment_prefix(network='standard'):
    if network not in NETWORKS: raise ValueError('Unknown Precision network')
    return WIDE_PREFIX if network == 'wide' else PREFIX


def configuration(smoke=False, *, network='standard'):
    experiment_prefix(network)
    c = scaling_config(small=smoke) if network == 'wide' else (smoke_config() if smoke else baseline_config())
    c.update(policy_group_sampling='objective_mass', regret_target_estimator='precision_combined_v1')
    return c


def specification(network='standard'):
    result = dict(protocol='hulhe_fresh_precision56_v1', config=configuration(network=network), seed=SEED,
        active_training_hours=56, checkpoint_hours=list(CHECKPOINT_HOURS),
        initialization='Fresh networks, replay, optimizers and random states',
        target_scope='Every visited traverser turn/river row; one replacement, no auxiliary replay',
        main_path='Unchanged adaptive collector and native returned estimates',
        auxiliary='Confirmed combined estimator; 64-node river guard; private deterministic RNG',
        primary=['P56 versus historical standard P56',
                 'P56 minus historical standard P56 performance against Fell Omen 2'],
        primary_alpha=.025, secondary_family_size=19, secondary_alpha=.05/19,
        pilot_pairs=10000, minimum_pairs=100000, maximum_pairs=1000000,
        effect_bb100=2., target_power=.8, evaluation_seed=12065601,
        comparison_caveat=CAVEAT, memory_preflight_hours=2, integration_preflight_hours=1,
        training_wall_hours=TRAINING_WALL_HOURS, evaluation_wall_hours=EVALUATION_WALL_HOURS,
        max_job_hours=JOB_HOURS, automatic_retries=0)
    if network == 'wide':
        result.update(protocol='hulhe_fresh_wide_precision56_v1', network='wide',
            per_regret_or_policy_network_parameters=777731,
            secondary_family_size=20, secondary_alpha=.05/20, evaluation_seed=12095601,
            added_secondary='P56 versus standard Precision P56 from hulhe-precision56-20261206-124404',
            comparison_caveat=WIDE_CAVEAT)
    return result
