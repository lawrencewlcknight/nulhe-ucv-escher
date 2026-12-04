"""Predeclared public-river resolving experiment; no training or replay changes."""
from .residual_moment_protocol import PIN
from .policy_reach_protocol import BUCKET,validate_output_uri

PROTOCOL='hulhe_p128_river_resolving_v1'
SEED=12040701
BUDGETS=(128,512,2048)


def specification(smoke=False):
    return dict(protocol=PROTOCOL,source_label='standard_P128',policy_sha256=PIN['policy_sha256'],
        smoke=smoke,seed=SEED,budgets=[4,8] if smoke else list(BUDGETS),
        validation_roots=2 if smoke else 16,assessment_roots=2 if smoke else 24,
        max_solve_seconds=60.,workers=8,training_iterations=0,replay_downloaded=False,
        hand_abstraction=False,hands_per_player=1081,compatible_other_hands=990,
        solver='CFR+ maxmargin gadget; opponent chooses its root hand; conditional chance uses our blueprint action reach.',
        protection='Exact full-river opponent CBR constraints for all supported hands; tolerance 1e-7 conditional bb.',
        fallback='Whole public strategy falls back to blueprint on timeout, unsupported range or rejected certificate.',
        selection=dict(minimum_nontrivial_fraction=.5,minimum_mix=.01,minimum_mean_gain_bb=.001,
            rule='Largest mean conditional gain versus blueprint on validation roots among eligible budgets; lower budget breaks ties.'),
        evaluation=dict(pilot_seed=SEED+100,confirmation_seed=SEED+101,
            pilot_groups=4 if smoke else 128,minimum_groups=4 if smoke else 1000,
            maximum_groups=8 if smoke else 20000,target_effect_bb100=2.,alpha=.05,power=.8,
            primary='Resolver minus original P128 score against Fell Omen 2, paired within deal and seat.',
            secondary='Resolver versus P128; changes versus P128; absolute FO2 scores, all descriptive.',
            estimator='Sample full deals and pre-river actions; integrate all remaining river actions exactly for both policies.',
            unit='Seat-swapped duplicate-deal average, pilot excluded; fresh confirmation stream.',
            cost_rule='Do not start confirmation unless the frozen sample-size plan fits the measured remaining budget.'),
        scope='Local finite-precision best-response bounds; neither an exact-GTO claim nor a whole-game exploitability measurement.')
