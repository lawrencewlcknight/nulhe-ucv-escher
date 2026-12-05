"""Locked, two-arm confirmation of the P128 target-precision finding."""
from .residual_moment_protocol import PIN
from .policy_reach_protocol import BUCKET, validate_output_uri

PROTOCOL = 'hulhe_p128_target_precision_confirmation_v1'
ARMS = ('current', 'combined')
SEED = 12055101
TRAJECTORY_START = 2_000_000  # Disjoint from the original audit and its pilot.


def specification(smoke=False):
    return dict(
        protocol=PROTOCOL, smoke=smoke, arms=list(ARMS), source='standard_P128',
        source_iteration=PIN['iteration'], prospective_iteration=PIN['iteration']+1,
        source_pin=PIN, seed=SEED, collection_seed=10411001, trajectory_start=TRAJECTORY_START,
        trajectories=512 if smoke else 12000,
        pilot_positions=4 if smoke else 16, assessment_positions=8 if smoke else 192,
        hidden=4 if smoke else 1024, repeats=2 if smoke else 16,
        reference_samples=8 if smoke else 16384,
        pilot_hidden=4 if smoke else 64, pilot_repeats=2 if smoke else 4,
        pilot_reference_samples=8 if smoke else 1024,
        minimum_components=2 if smoke else 48,
        minimum_components_per_street=1 if smoke else 24,
        bootstrap_replicas=32 if smoke else 512,
        bootstrap=64 if smoke else 4000,
        beta=1., uniform_mixture=.2, river_node_limit=64,
        decision=dict(minimum_reduction=.20, maximum_street_regression=.10,
                      mean_margin_bb=.05, simultaneous_mean_checks=18),
        primary='Encounter-weighted legal regret variance times CPU seconds per target; mean over both critic folds.',
        selection='Current versus previously selected combined only; no candidate search or pooling with the original audit.',
        reference='Exact river reference per sampled hidden hand; independent turn continuations conditional on the same hidden hand.',
        timing='Untimed warm-up for both arms, identical private RNG seeds, exactly balanced AB/BA order; reference work excluded.',
        sample_rule='Fixed sample. Excluded pilot estimates runtime and mean precision; no result-dependent resizing or early success.',
        source_read_only=True, historical_replay_used=False, training_iterations=0,
        policy_exports=0, automatic_strength_followup=False)
