"""Small-game cumulative-regret audit; no Hold'em inputs or production changes."""
PROTOCOL = 'hulhe_cumulative_regret_reach_v1'
BUCKET = 'gs://clever-overview-399515-fhp-escher-results/hulhe'
ARMS = ('fixed_visit', 'adaptive_visit', 'weighted_visit', 'fixed_sum', 'cf_sum')
SEEDS = (120411, 120412, 120413, 120414)
ALPHA = 2.3
GAMMA = 2.


def specification(smoke=False):
    return dict(protocol=PROTOCOL, smoke=smoke, game='leduc_poker', arms=list(ARMS),
        exact_snapshots=4 if smoke else 24, exact_iterations=4 if smoke else 200,
        iterations=3 if smoke else 80, trajectories=16 if smoke else 256,
        fitting_updates=3 if smoke else 128, batch_size=256, learning_rate=.001,
        hidden_layers=[64,64], seeds=[SEEDS[0]] if smoke else list(SEEDS),
        alpha=ALPHA, gamma=GAMMA, beta=1., uniform_mixture=.2,
        regimes=['tabular','neural'], critics='Exact history values with bounded deterministic fold-specific errors.',
        calibration='Lagged per-information-set residual-variance estimates; refreshed after both player updates.',
        primary='Exact expectation/target/gradient identities; subsequent finite-sample exploitability is exploratory.',
        average_policy='Exact own-reach-weighted averaging of each run\'s actual strategies, held constant across arms.',
        replay='Regret rows reset at each player update; no reservoir eviction at this small-game budget.',
        unchanged='No Hold\'em training, model downloads, production traversal changes, or exported deployment policies.')
