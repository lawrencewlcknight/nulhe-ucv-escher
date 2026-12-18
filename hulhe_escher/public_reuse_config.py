"""Fresh Wide PUBLIC REUSE run with a soft 32-active-hour target."""
PROTOCOL = 'hulhe_public_reuse32_v2'
PREFIX = 'hulhe-public-reuse32-'
CHECKPOINT_HOURS = (4, 8, 14, 20, 26, 32)
SEED = 20261115
EVALUATION_SEED = 12183201
PROJECT = 'praxis-citron-391817'
REGION = 'us-central1'
BUCKET = 'gs://praxis-citron-391817-fhp-escher-results/hulhe'
SERVICE_ACCOUNT = '494844078624-compute@developer.gserviceaccount.com'
CAVEAT = (
    'One fresh training seed compared with archived Wide P32. This tests the complete '
    'PUBLIC REUSE recipe, not an isolated architectural change or training-seed '
    'uncertainty. Equal active time is not equal iterations, visited nodes, independent '
    'public positions or FLOPs. Private-hand rows from one public position are correlated. '
    'No online search is used by evaluated policies.'
)


def configuration(smoke=False):
    """Smoke reduces collection and fitting, retaining all policy and critic widths."""
    from .scaling_config import scaling_config
    config = scaling_config(small=smoke)
    config.update(policy_group_sampling='objective_mass',
        regret_target_estimator='public_reuse_v2', num_traversals=2 if smoke else 256,
        public_river_samples=1, public_baseline_hands=1, public_critic_rows=1,
        sampling_uniform_floor_mass=1.0, use_residual_calibration=False,
        public_reuse_exact_probability=.125, public_reuse_hand_rows=64,
        regret_street_scales=[1.0, 4.0, 16.0, 32.0],
        public_range_critic_width=256, public_range_critic_depth=3,
        public_range_critic_capacity=32 if smoke else 8192,
        public_range_critic_batch_size=2 if smoke else 32,
        public_range_critic_train_steps=2 if smoke else 256,
        public_range_critic_learning_rate=.0003, public_range_critic_max_age=16,
        baseline_buffer_size=256, baseline_network_train_steps=1, critic_min_train_steps=1)
    return config


def source_spec():
    from .public_supervision_config import source_spec as historical_sources
    return historical_sources()


def specification():
    return dict(protocol=PROTOCOL, config=configuration(), seed=SEED,
        active_training_hours=32, checkpoint_hours=list(CHECKPOINT_HOURS),
        initialization='Fresh Wide networks, replay, optimizers and random states',
        strategy_targets='Frozen current strategies for each player generation; alternating CFR updates; no local equilibrium replacement',
        public_sampling='Fixed uniform public actions, chance importance correction and explicit counterfactual/own-reach weights',
        river_work='One Bernoulli(.125) draw at the first river decision; exact and sampled arms are individually unbiased; action-proposal residual correction only, no inverse Bernoulli factor',
        private_rows='64 uniformly sampled compatible hands at every decision; public positions remain correlated',
        regret_units='Street scales [1,4,16,32] multiply new increments; the prior regret recurrence is already in scaled units',
        regret_fitting='Equal batch quotas for represented streets; deliberate reweighting of approximate shared-network optimization',
        range_critic='Additional training-only all-hand range-conditioned critic; unchanged Wide acting policy; at most one uniformly retained root per street per trajectory',
        critic_generation='2*(outer_iteration-1)+traverser; max age 16 player generations (8 outer iterations)',
        policy_group_sampling='objective_mass', online_search=False,
        primary=['P32-vs-Wide-P32', 'P32-minus-Wide-P32-vs-FO2'], primary_alpha=.025,
        primary_family_alpha=.05, secondary_family_size=5, secondary_alpha=.01,
        secondary='Five adjacent checkpoint comparisons; Bonferroni family alpha .05',
        descriptive='All six checkpoint and historical Wide P32 absolute FO2 scores',
        pilot_pairs=10000, minimum_pairs=100000, maximum_pairs=1000000,
        effect_bb100=2., target_power=.8, evaluation_seed=EVALUATION_SEED,
        stopping='Exclude pilot; freeze confirmation size before play; complete planned sample without runtime or significance stopping',
        comparison_caveat=CAVEAT, workers=8, threads=8,
        machine='c4-standard-16', boot_disk_gb=200,
        integration_preflight_hours=None, memory_preflight_hours=None,
        training_wall_hours=None, evaluation_wall_hours=None, max_job_hours=None,
        platform_limit='Google Batch retains its service-level 14-day RUNNING limit; no shorter task deadline is configured',
        soft_active_training_target=True, stop_at_completed_iteration=True,
        model_quality_stop=False, automatic_retries=0,
        checkpoints='All playable policies retained; latest verified full recovery retained. A single iteration crossing several hour targets yields identical policies with explicit actual times.',
        active_time='Collection, target computation and regret/range-critic fitting; excludes policy export, persistence and evaluation')
