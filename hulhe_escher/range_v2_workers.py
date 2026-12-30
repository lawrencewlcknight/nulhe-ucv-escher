"""Bounded, process-local training examples and matched FO2 play for Range v2."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing as mp
from multiprocessing.util import Finalize
import os
from types import SimpleNamespace

import numpy as np

from . import combined_engineering as eng
from . import offline_continuation as continuation
from . import offline_preflop as pre
from . import offline_rollouts as rolls
from . import range_v2_fo2 as match
from . import range_v2_private as private
from . import range_v2_study as study
from .combined_search import CombinedSearchConfig
from .fell_omen2 import FellOmen2Policy
from .range_dcfr_model import Predictor
from .range_v2_model import PredictorV2

WIDTH = 128
INF = float("inf")
_CONTEXT = None


def payoff_cells(kind):
    if kind == "showdown":
        i, j = np.triu_indices(pre.N, 1)
        return i * pre.N + j
    if kind == "rollout":
        return np.arange(pre.N**2)
    raise ValueError("Unknown pricing stage")


def teams(kind):
    if kind in ("showdown", "rollout", "calibration"):
        # These tasks have one numeric thread and no nested search team.
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) < eng.CPUS:
            raise RuntimeError("Short CPU allocation")
        return [[c] for c in cpus[:eng.CPUS]]
    return eng.allocate_cpu_sets(match.WORKERS, match.MATCH_THREADS)


def load_scoring(game, root, arm):
    if arm not in match.ARMS:
        raise ValueError("Unknown agent")
    tree = pre.Tree(game)
    profile = tree.load(root/"preflop.npz")
    v1 = Predictor.load(root/"v1.npz")
    predictor = PredictorV2.load(root/f"{arm}.npz", v1, private=arm=="specialist")
    return dict(tree=tree, profile=profile, predictor=predictor)


def context(kind, phase, root, assets, game, blueprint):
    """Each process owns its oracle, native worker team and (when used) Java bridge."""
    ctx = SimpleNamespace(kind=kind, phase=phase, root=root, game=game, blueprint=blueprint,
                          config=CombinedSearchConfig(solver_threads=match.MATCH_THREADS))
    if kind in ("teacher", "rollout"):
        ctx.tree = pre.Tree(game)
        ctx.profile = ctx.tree.load(root/f"profile-{phase}.npz")
    if kind == "rollout":
        ctx.desc = continuation.range_features(ctx.tree, ctx.profile)[2]
        path = root/f"correction-{phase}.npz"
        ctx.correction = continuation.Correction.load(path) if path.exists() else (None, 0.)
    if kind in ("teacher", "deals", "calibration"):
        ctx.v1 = Predictor.load(root/"v1.npz")
    if kind == "calibration":
        ctx.general = PredictorV2.load(root/"general.npz", ctx.v1)
    if kind in match.ARMS:
        ctx.scoring = load_scoring(game, root, kind)
    if kind in (*match.ARMS, "calibration"):
        ctx.opponent = FellOmen2Policy(game.engine, assets, free_fold="check")
        Finalize(None, ctx.opponent.close, exitpriority=10)
    return ctx


def _init(kind, phase, root, assets, checkpoint, allocations):
    global _CONTEXT
    cpus = allocations.get(timeout=120)
    game, blueprint = eng.load_policy(checkpoint, cpus)
    _CONTEXT = context(kind, phase, root, assets, game, blueprint)
    _CONTEXT.cpus = cpus


def _encode(ctx, index):
    observation = private.collect_hand(ctx.game, ctx.blueprint, ctx.opponent, index)
    actions, valid = private.encode_hand(ctx.game, ctx.blueprint, ctx.general, observation)
    # The fit consumes model forecasts, legal observations and terminal blockers.
    # Never store the opponent's cards, probability tables or game outcomes.
    data = dict(valid=valid)
    if actions:
        data.update({k: np.stack(v) for k, v in zip(("rows","strength","context","emission"), zip(*actions))})
    name = f"encoded-{index}.npz"
    np.savez_compressed(ctx.root/name, **data)
    return dict(index=index, actions=len(actions)), [name]


def read_encoded(root, row):
    with np.load(root/f"encoded-{row['index']}.npz", allow_pickle=False) as data:
        valid = data["valid"]
        actions = list(zip(data["rows"], data["strength"], data["context"], data["emission"],
                           strict=True)) if row["actions"] else []
    if len(actions) != row["actions"] or valid.shape != (1326,) or not valid.any():
        raise ValueError("Invalid calibration hand")
    return row["index"], (actions, valid)


def compute(ctx, index):
    """Return small metadata and the exact files belonging to one completed task."""
    game, blueprint, root = ctx.game, ctx.blueprint, ctx.root
    kind, phase = ctx.kind, ctx.phase
    if kind == "v1":
        row = study.teacher_position(game, blueprint, index, root, INF, ctx.config)
        return row, [f"{index:04}.npz"]
    if kind == "deals":
        row = study.trajectory(game, blueprint, ctx.v1, index, root, INF, ctx.config)
        return row, [f"deal-{index}-{i}.npz" for i in range(len(row["records"]))]
    if kind == "teacher":
        row = continuation.teacher(game, blueprint, ctx.v1, ctx.tree, ctx.profile,
                                   index, root, INF, ctx.config)
        return row, [f"teacher-{index}.npz"]
    if kind in ("showdown", "rollout"):
        cells = payoff_cells(kind)[index*WIDTH:(index+1)*WIDTH]
        if kind == "showdown":
            values = rolls.showdown_batch(cells, index, pre.SHOWDOWNS, INF)
        else:
            repeats = 1 if phase == len(pre.PHASES) else pre.BOARDS
            values = rolls.rollout_batch(game, blueprint, ctx.correction, ctx.tree, ctx.desc,
                                         cells, phase, index, repeats, INF)
        name = f"{kind}-{phase}-{index}.npy"
        np.save(root/name, values, allow_pickle=False)
        return dict(index=index), [name]
    if kind == "calibration":
        return _encode(ctx, index)
    if kind in match.ARMS:
        row = match.candidate_group(game, blueprint, ctx.opponent, match.MATCH_THREADS,
                                    kind, index, **ctx.scoring)
        return row, []
    raise ValueError("Unknown work item")


def _task(index):
    result = compute(_CONTEXT, index)
    if sorted(os.sched_getaffinity(0)) != _CONTEXT.cpus:
        raise RuntimeError("Worker allocation changed")
    return result


def parallel(kind, phase, root, assets, checkpoint, indices):
    """Dispatch at most two jobs per worker. Work IDs determine all random streams."""
    if not indices:
        return
    allocations = teams(kind)[:len(indices)]
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    for cpus in allocations:
        queue.put(cpus)
    pending, ids = {}, iter(indices)
    try:
        with ProcessPoolExecutor(len(allocations), mp_context=ctx, initializer=_init,
                initargs=(kind, phase, root, assets, checkpoint, queue)) as pool:
            while True:
                while len(pending) < 2*len(allocations):
                    index = next(ids, None)
                    if index is None:
                        break
                    pending[pool.submit(_task, index)] = index
                if not pending:
                    break
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                for task in ready:
                    row, files = task.result()
                    index = pending.pop(task)
                    if row.get("index", row.get("group_id")) != index:
                        raise RuntimeError("Worker returned a different task")
                    yield index, row, files
    finally:
        queue.close()
