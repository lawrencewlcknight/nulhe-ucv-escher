#!/usr/bin/env python3
"""Read-only engineering validation and optional local Wide P320 checks. No cloud work."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hulhe_escher import range_v2_fo2 as match


def smoke(inputs):
    """Use synthetic pricing and untrained predictors. Never write deployment artefacts."""
    import numpy as np
    import torch

    from hulhe_escher.advanced_fo2_cloud import verify_inputs
    from hulhe_escher.checkpointing import LoadedHULHEPolicy
    from hulhe_escher.combined_checks import fixture
    from hulhe_escher.combined_search import CombinedSearchConfig
    from hulhe_escher.offline_continuation import range_features
    from hulhe_escher.offline_preflop import Tree, GameValues, solve
    from hulhe_escher.offline_rollouts import rollout_batch
    from hulhe_escher.range_dcfr_model import ResidualNet, Predictor
    from hulhe_escher.range_dcfr_native import _library
    from hulhe_escher.range_v2_model import PredictorV2, RangeNet
    from hulhe_escher.range_v2_policy import OfflineRangeV2Policy
    from hulhe_escher.search_game import SearchGame

    torch.set_num_threads(1)
    torch.manual_seed(3405)
    game = SearchGame()
    policy = LoadedHULHEPolicy(game.engine, verify_inputs(inputs))
    tree = Tree(game)
    initial = tree.blueprint(policy)
    desc = range_features(tree, initial)[2]
    values = rollout_batch(game, policy, (None, 0.), tree, desc, np.array([8, 100]), 0, 0, 1, float("inf"))
    if values.shape != (7, 2) or not np.isfinite(values).all():
        raise ArithmeticError("Invalid continuation prices")
    # Only exercise the solver and its table format. These prices have no poker interpretation.
    fake = GameValues(tree, np.zeros((7, 169, 169)))
    table, _ = solve(fake, initial, 20, 40, float("inf"), interval=10)
    _library()
    v1 = Predictor(ResidualNet(), 0., [])
    general = PredictorV2(RangeNet(), v1, np.full((16, 2), .25))
    cfg = CombinedSearchConfig(solver_threads=2, late_iterations=64)
    results = {}
    for name, expected in (("turn_facing_bet", "full48_dcfr_1.5_0_2"),
                           ("river_open", "combined_full_range_cfr_plus")):
        agent = OfflineRangeV2Policy(game, policy, cfg, general, tree, table)
        state = fixture(game, name)
        # Exercise real preflop commitments separately. A fixed public fixture
        # can contain earlier actions unreachable under the synthetic table.
        pre = game.new_initial_state()
        for c in range(4):
            pre.apply_action(c)
        agent.action_probabilities(pre)
        if len(agent.last_rows) != 1326:
            raise ValueError("Incomplete preflop snapshot")
        agent.reset_hand()
        measured = match.engineering.measure(agent, state)
        if agent.last_solve_diagnostics.get("solver") != expected or measured["rounds"] != 64:
            raise ValueError("Wrong solver or incomplete fixture")
        results[name] = dict(solver=expected, rounds=measured["rounds"], cards=measured["cards"],
                             applied=measured["applied"], opponent_updates=len(agent.beliefs.updates))
    return dict(unscored=True, production_fit=False, threads=2, preflop_shape=tree.shape,
                rollout_prices=values.size, fixtures=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assessment", type=Path,
                        default=ROOT/"outputs"/(match.ASSESSMENT+"-results"))
    parser.add_argument("--smoke-inputs", type=Path, help="Directory with P320.pkl and continuation.json")
    args = parser.parse_args()
    output = dict(design=match.design(args.assessment))
    if args.smoke_inputs:
        output["local_mechanics"] = smoke(args.smoke_inputs)
    print(json.dumps(output, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
