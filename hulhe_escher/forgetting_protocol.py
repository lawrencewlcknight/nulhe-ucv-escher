"""Predeclared P128 interference diagnostic, separate from production training."""
from .residual_moment_protocol import PIN
from .policy_reach_protocol import BUCKET, validate_output_uri

PROTOCOL = 'hulhe_p128_forgetting_v1'
SEED = 12064101
FIT_SEEDS = (12064111, 12064112)
PRESERVATION_WEIGHTS = (.1, 1.)


def specification(smoke=False):
    return dict(protocol=PROTOCOL, source=PIN, smoke=smoke,
        fits=2 if smoke else 4, trajectories_per_player_per_fit=24 if smoke else 10000,
        fit_seeds=list(FIT_SEEDS), updates=4 if smoke else 750,
        minibatch=32 if smoke else 2048, anchor_minibatch=32 if smoke else 256,
        historical_rows_per_player_street=128 if smoke else 4096,
        anchors_per_player_street=16 if smoke else 512,
        river_encounters=256 if smoke else 4000, rivers_per_partition=2 if smoke else 24,
        preservation_weights=list(PRESERVATION_WEIGHTS),
        source_read_only=True, policy_exports=0, production_defaults_changed=False,
        partition='Exact encoded information state plus legal mask; 80% train, 10% validation, 10% assessment.',
        collection='Native traversal with frozen P128 strategies, critics and calibration; independent trajectory chunks.',
        targets='Each seed control constructs successive cumulative targets; candidates receive those identical frozen targets.',
        preservation='MSE to discounted, signed pre-fit cumulative predictions, only at historical anchors absent from this fresh batch.',
        gate=dict(minimum_validation_rivers=16, minimum_mean_tv=.02,
                  maximum_mean_root_value_change_bb=-.005,
                  both_seeds_and_last_two_fits=True),
        selection=dict(minimum_root_value_gain_bb=.0025, minimum_drift_reduction=.20,
                       maximum_fresh_validation_mse_ratio=1.05, assessment_used=False),
        limitations=[
            'Offline interference stress test, not a faithful live continuation: collection networks remain frozen and held-out groups receive no training labels.',
            'Drift alone is not forgetting. River checks measure root-action value under fixed P128 continuations and ranges, not whole-policy strength or exploitability.',
            'Preservation is a biased auxiliary objective; an old prediction is not ground truth. Historical instantaneous regrets are never replayed.',
            'The historical panel samples retained average-policy replay positions, not all previously visited states. No inference that missing groups were never visited.',
            'Two fitting seeds share one data sequence. Position summaries are descriptive, not independent-hand confidence intervals.',
            'No average-policy refitting, buffer enlargement, reach-weight correction, or paid continuation is part of this diagnostic.'])
