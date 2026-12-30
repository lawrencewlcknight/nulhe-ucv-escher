"""Shared P320 range and preflop fitting, followed by isolated FO2 calibration."""
from math import ceil
import shutil

import numpy as np
import torch

from . import offline_continuation as continuation
from . import offline_preflop as pre
from . import offline_rollouts as rolls
from . import range_dcfr_model as v1
from . import range_v2_private as private
from . import range_v2_study as study
from . import range_v2_workers as workers
from .checkpointing import sha256_file
from .range_v2_model import PredictorV2

INF = float("inf")
SHARED = ("v1.npz", "preflop.npz")
MODELS = SHARED + ("general.npz", "specialist.npz")


def check_pair(general, specialist):
    """Allow only the fitted context offsets to differ between the two policies."""
    if general.offsets is not None or specialist.offsets is None:
        raise ValueError("Missing general or specialist model")
    a, b = general.net.state_dict(), specialist.net.state_dict()
    if (not np.array_equal(general.weights, specialist.weights) or a.keys() != b.keys()
            or not all(torch.equal(a[k], b[k]) for k in a)):
        raise ValueError("The specialist changed the general network or calibration weights")


def prices(journal, tree, kind, phase=0):
    cells = workers.payoff_cells(kind)
    chunks = ceil(len(cells)/workers.WIDTH)
    shape = () if kind == "showdown" else (len(tree.paths),)
    result = np.full((*shape, pre.N*pre.N), np.nan)
    for row in journal.batch(kind, chunks, phase=phase):
        i = row["index"]
        take = cells[i*workers.WIDTH:(i+1)*workers.WIDTH]
        values = np.load(journal.work/f"{kind}-{phase}-{i}.npy", allow_pickle=False)
        if (not len(take) or values.shape != (*shape, len(take))
                or not np.isnan(result[..., take]).all() or not np.isfinite(values).all()):
            raise ValueError("Duplicate or invalid preflop prices")
        result[..., take] = values
    if not np.isfinite(result[..., cells]).all():
        raise ValueError("Incomplete preflop prices")
    result = result.reshape(*shape, pre.N, pre.N)
    if kind == "showdown":
        upper = np.triu(result, 1)
        return upper-upper.T
    return result


def fit_preflop(journal, tree, blueprint):
    root = journal.work
    initial = tree.blueprint(blueprint)
    signs = prices(journal, tree, "showdown")
    summed = np.zeros((len(tree.paths), pre.N, pre.N))
    table, refreshes = initial, []
    active = None

    for phase, (minimum, maximum) in enumerate(pre.PHASES):
        tree.save(root/f"profile-{phase}.npz", table)
        rows = journal.batch("teacher", pre.TEACHERS, phase=phase, start=phase*pre.TEACHERS)
        count = (phase+1)*pre.TEACHERS
        def fit():
            metrics = continuation.fit(root, count, INF)
            files = []
            if metrics["accepted"] or active is not None:
                # A refresh may keep an earlier correction. Freeze its exact bytes,
                # so recovery never uses a different model for the same phase.
                source = root/"continuation.npz" if metrics["accepted"] else active
                name = f"correction-{phase}.npz"
                shutil.copyfile(source, root/name)
                files.append(name)
            return dict(correction=metrics, active=bool(files),
                        searched=sum(r["applied"] for r in rows), teachers=len(rows)), files

        metrics = journal.once(f"fit-leaves-{phase}", fit)
        active = root/f"correction-{phase}.npz" if metrics["active"] else None
        summed += prices(journal, tree, "rollout", phase)
        flop = rolls.payoffs(tree, signs, summed/(phase+1), (phase+1)*pre.BOARDS)
        game = pre.GameValues(tree, flop)
        name = f"solved-{phase}.npz"
        def solve():
            policy, checks = pre.solve(game, table, minimum, maximum, INF)
            tree.save(root/name, policy)
            return dict(before=game.audit(table), checks=checks,
                        reached_targets=bool(checks[-1]["nashconv_bb"] <= .002 and
                                             checks[-1]["reach_weighted_tv"] <= .002)), [name]
        solved = journal.once(f"solve-{phase}", solve)
        table = tree.load(root/name)
        refreshes.append(dict(**metrics, **solved))

    # The archived approach uses the blueprint for rollouts until a correction
    # earns positive validation weight. Never promote a rejected fit.
    tree.save(root/"preflop.npz", table)
    holdout_phase = len(pre.PHASES)
    tree.save(root/f"profile-{holdout_phase}.npz", table)
    if active is not None:
        shutil.copyfile(active, root/f"correction-{holdout_phase}.npz")
    held = prices(journal, tree, "rollout", holdout_phase)
    return dict(refreshes=refreshes, active_correction=active is not None,
                holdout=rolls.holdout_audit(tree, table, initial, signs, flop, held),
                paths=tree.paths, final_restricted_game=game.audit(table),
                initial_restricted_game=game.audit(initial)), ["preflop.npz"]


def fit_all(journal, game, blueprint, publish):
    root = journal.work
    tree = pre.Tree(game)
    def fit_first():
        positions = journal.batch("v1", v1.POSITIONS)
        examples = [v1.Example.load(root/f"{r['index']:04}.npz") for r in positions]
        if not all(any(r["applied"] and r["street"] == s for r in positions) for s in (2, 3)):
            raise ValueError("No usable teacher decisions on a required street")
        model, report = v1.train(examples, INF)
        model.save(root/"v1.npz")
        report.update(positions_collected=len(positions), searched=sum(r["applied"] for r in positions),
                      street_counts={str(s): sum(r["street"] == s for r in positions) for s in (2, 3)})
        return report, ["v1.npz"]

    first = journal.once("fit-v1", fit_first)
    publish("v1.json", first)
    base = v1.Predictor.load(root/"v1.npz")
    preflop = journal.once("preflop", lambda: fit_preflop(journal, tree, blueprint))
    publish("preflop.json", preflop)

    def fit_general():
        deals = journal.batch("deals", study.DEALS)
        _, validation = study.train_general(root, deals, base, INF)
        return validation, ["general.npz"]

    second = journal.once("fit-general", fit_general)
    publish("general.json", second)
    frozen = {k: sha256_file(root/k) for k in (*SHARED, "general.npz")}
    general = PredictorV2.load(root/"general.npz", base)

    def calibrate():
        def observations():
            # Enter the holdout generator only after private_study has selected,
            # saved and reloaded the offsets using fit and tuning hands alone.
            n = private.FIT+private.TUNE
            for phase, start, count in ((0, 0, n), (1, n, private.HOLDOUT)):
                if phase and not (root/"specialist.npz").is_file():
                    raise RuntimeError("Specialist must be frozen before audit")
                for row in journal.batch("calibration", count, phase=phase, start=start):
                    yield workers.read_encoded(root, row)
        audit = private.private_study(root, game, blueprint, general, observations(), encoded=True)
        return audit, ["specialist.npz"]

    calibration = journal.once("fit-specialist", calibrate)
    publish("calibration.json", calibration)
    if any(sha256_file(root/k) != v for k, v in frozen.items()):
        raise ValueError("Calibration modified a shared file")
    tree.load(root/"preflop.npz")
    check_pair(general, PredictorV2.load(root/"specialist.npz", base, private=True))
    return dict(v1_weight=first["weight"], v1_validation=first["passed"],
                v1_holdout=dict(first["overall"], positions=first["validation_positions"]),
                general_holdout=second["held_out"]["overall"],
                general_adjustment=second["general_adjustment_applied"],
                preflop_correction=preflop["active_correction"],
                preflop_nashconv_bb=preflop["final_restricted_game"]["nashconv_bb"],
                calibration=calibration, files={k: sha256_file(root/k) for k in MODELS})
