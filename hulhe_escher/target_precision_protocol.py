"""Predeclared P128 target-precision experiment and gated strength follow-up."""
from .residual_moment_protocol import PIN
from .policy_reach_protocol import BUCKET, validate_output_uri

PROTOCOL = 'hulhe_target_precision_v1'
ARMS = ('current', 'terminal_exact', 'all_actions', 'river_exact',
        'hand4', 'second_moment', 'regret_moment', 'combined')
SEED = 12052101
FIT_SEEDS = (12052111, 12052112)
RIVER_NODES = 64


def specification(smoke=False):
    return dict(protocol=PROTOCOL, smoke=smoke, source='standard_P128',
        source_iteration=PIN['iteration'], arms=list(ARMS),
        trajectories=512 if smoke else 12000, hidden=4 if smoke else 32,
        repeats=2 if smoke else 4, reference_samples=8 if smoke else 2048,
        validation_positions=4 if smoke else 24, assessment_positions=4 if smoke else 48,
        pilot_positions=4, river_node_limit=RIVER_NODES, hand_average_count=4,
        beta=1., uniform_mixture=.2, source_read_only=True,
        primary='Encounter-weighted legal regret variance times measured CPU seconds per target.',
        hand4_cost='Includes a fresh posterior construction per target; warm-cache cost is descriptive only.',
        decision=dict(minimum_reduction=.20, minimum_components=12, mean_margin_bb=.05,
                      maximum_street_regression=.10),
        followup=dict(seeds=list(FIT_SEEDS), cpu_seconds_per_run=7200,
            arms=['current','validation_selected'], selected_visit_fraction=.25,
            collection='Fixed-uniform traverser spine; side probes write only the selected regret row.',
            replay='Fresh buffers, no historical replay; matched fresh optimizers; source network weights.',
            minimum_iterations=4, evaluation='Fresh paired deals, matched seeds averaged within each deal.'))
