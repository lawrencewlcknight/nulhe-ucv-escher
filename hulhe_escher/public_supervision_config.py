"""Fresh Wide public-state supervision run: one seed, 32 active learner hours."""
import json
from pathlib import Path

from .scaling_config import scaling_config

PROTOCOL = 'hulhe_public_supervision32_v1'
PREFIX = 'hulhe-public-supervision32-'
CHECKPOINT_HOURS = (4, 8, 14, 20, 26, 32)
SEED = 20261115
EVALUATION_SEED = 12163201
TRAINING_WALL_HOURS = 40
EVALUATION_WALL_HOURS = 12
JOB_HOURS = 56
PROJECT = 'praxis-citron-391817'
REGION = 'us-central1'
BUCKET = 'gs://praxis-citron-391817-fhp-escher-results/hulhe'
SERVICE_ACCOUNT = '494844078624-compute@developer.gserviceaccount.com'
CAVEAT = (
    'One fresh training seed compared with archived Wide P32. This tests the complete '
    'public-supervision recipe, not an isolated architectural change or training-seed '
    'uncertainty. Equal active time is not equal iterations, visited nodes, independent '
    'public positions or FLOPs. All-hand rows from one public position are correlated. '
    'No online search is used by evaluated policies.'
)


def configuration(smoke=False):
    """Smoke reduces data and fitting budgets, retaining the full Wide architecture."""
    config = scaling_config(small=smoke)
    config.update(policy_group_sampling='objective_mass',
                  regret_target_estimator='public_all_hands_v1',
                  num_traversals=1 if smoke else 64,
                  public_river_samples=1, public_baseline_hands=1,
                  public_critic_rows=64,
                  sampling_uniform_floor_mass=1.0,
                  use_residual_calibration=False)
    return config


def source_spec():
    """Use previously verified immutable policy and provenance pins."""
    source = json.loads((Path(__file__).parent/'data/scaling_corrected_sources.json').read_text())
    names = ('Wide-P32.pkl', 'Wide-P32-launch.json', 'Wide-P32-scaling.json')
    return dict(files={name: source['files'][name] for name in names},
                purpose='Evaluation only; never model initialization or replay input')


def specification():
    return dict(protocol=PROTOCOL, config=configuration(), seed=SEED,
        active_training_hours=32, checkpoint_hours=list(CHECKPOINT_HOURS),
        initialization='Fresh Wide networks, replay, optimizers and random states',
        strategy_targets='Current strategy frozen for each player collection generation; alternating CFR updates; no local equilibrium replacement',
        public_sampling='Fixed uniform public actions, chance importance correction and explicit counterfactual/own-reach weights',
        policy_group_sampling='objective_mass', online_search=False,
        primary=['P32-vs-Wide-P32', 'P32-minus-Wide-P32-vs-FO2'], primary_alpha=.025,
        primary_family_alpha=.05, secondary_family_size=5, secondary_alpha=.01,
        secondary='Five adjacent checkpoint comparisons; Bonferroni family alpha .05',
        descriptive='All six checkpoint and historical Wide P32 absolute FO2 scores',
        pilot_pairs=10000, minimum_pairs=100000, maximum_pairs=1000000,
        effect_bb100=2., target_power=.8, evaluation_seed=EVALUATION_SEED,
        stopping='Exclude pilot; freeze confirmation size before play; no significance stopping or runtime sample reduction',
        comparison_caveat=CAVEAT, workers=8, threads=8,
        machine='c4-standard-16', boot_disk_gb=200,
        integration_preflight_hours=1, memory_preflight_hours=2,
        training_wall_hours=TRAINING_WALL_HOURS,
        evaluation_wall_hours=EVALUATION_WALL_HOURS, max_job_hours=JOB_HOURS,
        automatic_retries=0,
        checkpoints='Each playable policy retained; latest verified full recovery retained for continuation',
        active_time='Collection, target computation and regret/critic/calibration fitting; excludes policy export, persistence and evaluation')
