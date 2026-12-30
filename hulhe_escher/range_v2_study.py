"""Supervised teacher collection and Range v2 fitting. No FO2 inputs."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import random
import time

import numpy as np
import torch

from .advanced_search import CommittedBeliefs
from .combined_oracle import CombinedOracle
from .combined_search import CombinedSearchPolicy
from .range_dcfr_model import Example, features, score, LARGE_POT, SEED as V1_SEED
from .range_dcfr_search import RangeDCFRPolicy, blueprint_matrix
from .range_public import PBS
from .range_v2_model import (CONTEXTS, STYLES, PredictorV2, RangeNet, initial_styles,
                             size_emission, strength, update_styles, context)
from .search_beliefs import HAND_INDEX, PublicBeliefs, public_context

SEED = 20270127
DEALS = 4800
GRID = (0., .25, .5, .75, 1.)


def check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Range v2 work budget exhausted")


def sample_teacher_view(game, oracle, index, deadline):
    """Independent P320 deals. Select the public stratum before drawing the deal."""
    rng = random.Random((V1_SEED+2)*100000 + index)
    street = 3 if index % 4 == 3 else 2
    # Every fourth group deliberately requires a large pot. Other positions
    # remain natural, including possible additional large pots.
    require_large = (index // 4) % 4 == 0
    ordinal = rng.choices([0, 1, 2], weights=[4, 4, 2])[0]
    for attempt in range(10000):
        if time.monotonic() >= deadline:
            raise TimeoutError("Teacher generation deadline")
        state = game.new_initial_state()
        deck = iter(rng.sample(range(52), 9))
        seen = 0
        while not state.is_terminal():
            if state.is_chance_node():
                state.apply_action(next(deck))
                continue
            view = state.decision_view()
            if view.street > street:
                break
            if view.street == street:
                if seen == ordinal:
                    if (not require_large or sum(state._spent()) >= LARGE_POT) and sum(view.legal_mask) >= 2:
                        return view, attempt+1
                    break
                seen += 1
            probs = oracle.probabilities(view)
            state.apply_action(rng.choices(tuple(probs), weights=tuple(probs.values()))[0])
    raise RuntimeError("No eligible public position within the generation cap")


def teacher_position(game, blueprint, index, directory, deadline, config):
    oracle = CombinedOracle(blueprint, config.policy_cache_size)
    oracle.deadline = deadline
    view, attempts = sample_teacher_view(game, oracle, index, deadline)
    policy = CombinedSearchPolicy(game, blueprint, config)
    start = time.monotonic()
    if start + config.max_decision_seconds > deadline:
        raise TimeoutError("Insufficient time for a teacher solve")
    policy.action_probabilities_from_view(view, decision_deadline=start+config.max_decision_seconds)
    elapsed = time.monotonic()-start
    # Reuse the teacher oracle *after* the timed decision for labelling.
    # Prefix strategies generating the training deal were frozen P320.
    public, reach = PublicBeliefs(game, policy.oracle, floor=0.).at(view)
    pbs = PBS.from_state(public, reach)
    prior = blueprint_matrix(view, policy.oracle)
    # Use the actual mixed policy (including the exact P320 fallback).
    rows = policy.beliefs.committed_policies[public_context(view)]
    target = prior.copy()
    for hand, row in rows.items():
        target[HAND_INDEX[hand]] = [row.get(i, 0.) for i in range(3)]
    if not np.isfinite(target).all() or not np.allclose(target.sum(axis=1), 1.):
        raise ValueError("Invalid teacher probabilities")
    sample = Example(index, pbs, prior, target, HAND_INDEX[tuple(sorted(view.hole_cards))])
    sample.save(directory / f"{index:04}.npz")
    return dict(index=index, street=view.street, large=sample.large, attempts=attempts,
                seconds=elapsed, rows=int(pbs.valid.sum()),
                applied=bool(policy.diagnostics().get(f"street_{view.street}_searched")),
                sweeps=policy.last_solve_diagnostics.get("iterations", 0))


def behavioural_rows(style, pbs, prior):
    if style == "p320":
        return prior.copy()
    # Include hand-dependent distortions. Pure aggregate action rescaling
    # misses differences in bluffing, value thresholds and call selection.
    s = strength(pbs)
    multipliers = {
        "tight": (1.-s, -.15, -.65+1.1*s),
        "loose": (-.8+.4*s, .75-.4*s, .2-.3*s),
        "aggressive": (-.15, -.6, .8+.35*np.abs(s)),
    }[style]
    logits = np.zeros_like(prior)
    logits[:, 0], logits[:, 1] = multipliers[:2]
    logits[:, 2:] = np.broadcast_to(multipliers[2], s.shape)[:, None]
    rows = prior*np.exp(logits)
    return rows / rows.sum(1, keepdims=True)


def trajectory(game, blueprint, v1, index, directory, deadline, config):
    rng = np.random.default_rng([SEED, index])
    styles = tuple(rng.choice(STYLES, size=2).tolist())
    deck = iter(rng.permutation(52)[:9])
    oracle = CombinedOracle(blueprint, config.policy_cache_size)
    neutral = CommittedBeliefs(game, oracle, config.range_floor)
    agents, records = {}, []
    state = game.new_initial_state()
    for seat, style in enumerate(styles):
        if style == "combined":
            agents[seat] = CombinedSearchPolicy(game, blueprint, config)
        elif style == "range_dcfr":
            agents[seat] = RangeDCFRPolicy(game, blueprint, config, v1)
    while not state.is_terminal():
        check_time(deadline)
        if state.is_chance_node():
            state.apply_action(int(next(deck)))
            continue
        view = state.decision_view()
        actor = view.actor
        style = styles[actor]
        pbs = PBS.from_state(*neutral.at(view))
        prior = blueprint_matrix(view, oracle)
        dealt = HAND_INDEX[tuple(sorted(view.hole_cards))]
        applied = False
        if actor in agents:
            policy = agents[actor]
            counter = f"street_{view.street}_searched"
            before = policy.diagnostics().get(counter, 0)
            played = policy.action_probabilities_from_view(view,
                decision_deadline=min(deadline, time.monotonic()+config.max_decision_seconds))
            target = prior.copy()
            applied = policy.diagnostics().get(counter, 0) > before
            if policy.last_rows is not None:
                for h, row in policy.last_rows.items():
                    target[h] = [row.get(a, 0.) for a in range(3)]
            if not np.allclose(target[dealt], [played.get(a, 0.) for a in range(3)], atol=1e-6):
                raise ValueError("Inconsistent played teacher row")
        else:
            target = behavioural_rows(style, pbs, prior)
        if not np.allclose(target.sum(1), 1.) or target.min() < 0:
            raise ValueError("Invalid teacher probabilities")
        action = int(rng.choice(3, p=target[dealt]/target[dealt].sum()))
        sample = Example(index, pbs, prior, target, dealt)
        sample.save(directory/f"deal-{index}-{len(records)}.npz")
        records.append(dict(style=style, street=view.street, action=action,
                            large=sample.large, searched=applied))
        state.apply_action(action)
    return dict(index=index, records=records)


def partition(index):
    return "train" if index % 10 < 8 else ("tune" if index % 10 == 8 else "test")


def examples(directory, deals, split, deadline):
    for deal in sorted(deals, key=lambda row: row["index"]):
        index = deal["index"]
        if partition(index) == split:
            for n, record in enumerate(deal["records"]):
                check_time(deadline)
                sample = Example.load(directory/f"deal-{index}-{n}.npz")
                if sample.index != index or sample.pbs.street != record["street"]:
                    raise ValueError("Trajectory ordering mismatch")
                yield sample, record


def train_net(directory, deals, deadline, epochs=16):
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    net = RangeNet()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0015)
    rows = []
    for example, record in examples(directory, deals, "train", deadline):
        pbs = example.pbs
        # The exactly known teachers are hard-coded at inference. No gradients
        # from their numerous preflop rows should swamp the search teachers.
        if record["style"] == "p320" or (record["style"] in STYLES[-2:] and pbs.street < 2):
            continue
        public, hand, prior, mass = features(pbs, example.prior)
        ids = rng.choice(len(mass), 128, p=mass)
        rows.append((public, hand[ids], prior[ids], np.array([a is not None for a in pbs.native_actions]),
                     STYLES.index(record["style"]), example.target[ids], 1. + .5*example.large))
    if not rows:
        raise ValueError("Empty training split")
    tensors = [torch.from_numpy(np.stack(items)) for items in zip(*rows)]
    n = len(rows)
    del rows
    losses = []
    for _ in range(epochs):
        total = 0.
        for ids in torch.randperm(n).split(32):
            check_time(deadline)
            public, hand, prior, legal, style, target, importance = (v[ids] for v in tensors)
            # Each of the 128 sampled holdings was drawn from the actor marginal.
            logp = net(public, hand, prior, torch.full(prior.shape[:2], 1/128), legal)
            chosen = logp[torch.arange(len(ids)), :, style, :]
            loss = -(importance * (chosen * target).sum(-1).mean(-1)).mean()
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite teacher loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        losses.append(total/n)
    return net.eval(), dict(optimized_positions=n, weighted_cross_entropy=losses)


def evaluate(directory, deals, model, split, deadline):
    """Integrate over all legal actions and holdings at each public prefix."""
    losses = np.zeros((CONTEXTS, 2, len(GRID)))
    counts = np.zeros((CONTEXTS, 2), dtype=int)
    results = []
    last = None
    for sample, record in examples(directory, deals, split, deadline):
        if sample.index != last:
            styles = [initial_styles(), initial_styles()]
            last = sample.index
        pbs = sample.pbs
        actor = pbs.actor
        ref, proposal, experts, u = model.components(pbs, sample.prior, styles[actor])
        i = context(pbs)
        size = pbs.native_actions[record["action"]]
        styles[actor] = update_styles(styles[actor], experts, size_emission(pbs, size))
        if split == "tune":
            losses[i, u] += [score(sample, (1-w)*ref + w*proposal)["learned_js"] for w in GRID]
            counts[i, u] += 1
        else:
            w = model.weights[i, u]
            raw = score(replace(sample, prior=ref), (1-w)*ref + w*proposal)
            results.append(dict(raw, style=record["style"]))
    if split == "tune":
        # Shrink sparse contexts toward their street. An entirely unseen
        # pressure/size context falls back to the reference likelihood.
        for i in range(CONTEXTS):
            street = slice(i//4*4, i//4*4+4)
            pool = losses[street].sum(axis=(0, 1)) / max(1, counts[street].sum())
            for u in range(2):
                if counts[i, u]:
                    model.weights[i, u] = GRID[np.argmin(losses[i, u] + 16*pool)]
        return dict(counts=counts.tolist(), weights=model.weights.tolist())

    def summarize(rows):
        if not rows:
            return dict(positions=0)
        return dict(positions=len(rows), **{k: float(np.mean([r[k] for r in rows]))
                    for k in ("baseline_js", "learned_js", "expected_log_gain", "dealt_log_gain")})
    return dict(overall=summarize(results), large=summarize([r for r in results if r["large"]]),
                by_street=[summarize([r for r in results if r["street"] == s]) for s in range(4)],
                by_teacher={t: summarize([r for r in results if r["style"] == t]) for t in STYLES},
                reference="P320 early and frozen v1 late, evaluated on common neutral prefix ranges")


def train_general(directory, deals, v1, deadline):
    counts = Counter(partition(d["index"]) for d in deals for _ in d["records"])
    teachers = Counter(r["style"] for d in deals for r in d["records"])
    searches = Counter(r["style"] for d in deals for r in d["records"] if r["searched"])
    if set(teachers) != set(STYLES) or any(not searches[t] for t in STYLES[-2:]):
        raise ValueError("Missing teacher or no accepted search trajectories")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(6)
    try:
        net, report = train_net(directory, deals, deadline)
    finally:
        torch.set_num_threads(previous_threads)
    model = PredictorV2(net, v1, np.zeros((CONTEXTS, 2)))
    tune = evaluate(directory, deals, model, "tune", deadline)
    # Preserve the prespecified zero blend if tuning favours the reference.
    report["general_adjustment_applied"] = bool(model.weights.any())
    model.save(directory/"general.npz")
    frozen = PredictorV2.load(directory/"general.npz", v1)
    test = evaluate(directory, deals, frozen, "test", deadline)
    return frozen, dict(report, positions=dict(counts), teachers=dict(teachers),
                        accepted_searches=dict(searches), tuning=tune, held_out=test)
