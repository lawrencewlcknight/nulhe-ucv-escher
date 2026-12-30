"""Fit FO2-only action adjustments from public observations in disjoint games."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from .advanced_search import CommittedBeliefs
from .advanced_search_evaluate import _sample_action
from .combined_oracle import CombinedOracle
from .combined_search import CombinedSearchConfig
from .range_dcfr_search import blueprint_matrix
from .range_public import PBS
from .range_v2_model import (CONTEXTS, PredictorV2, adjust, context, initial_styles,
                             size_emission, strength, update_styles)
from .range_v2_study import SEED, check_time
from .search_beliefs import HAND_ARRAY

FIT, TUNE, HOLDOUT = 3200, 800, 4000
CALIBRATION_SEED = 20270129


@dataclass(frozen=True)
class Observation:
    """Only the observing player's cards and publicly observed events."""
    hero: int
    hole: tuple
    board: tuple
    actions: tuple


def collect_hand(game, blueprint, opponent, index):
    """Generate one inexpensive calibration hand with a frozen Wide P320 observer."""
    if type(index) is not int or not 0 <= index < FIT + TUNE + HOLDOUT:
        raise ValueError("Invalid calibration deal")
    streams = np.random.SeedSequence([CALIBRATION_SEED, index]).spawn(3)
    deck = iter(np.random.default_rng(streams[0]).permutation(52)[:9])
    rng = [np.random.default_rng(stream) for stream in streams[1:]]
    hero = index % 2
    state = game.new_initial_state()
    cards, actions = [], []
    while not state.is_terminal():
        if state.is_chance_node():
            cards.append(int(next(deck)))
            state.apply_native_action(cards[-1])
        else:
            actor = state.current_player()
            policy = blueprint if actor == hero else opponent
            probs = policy.action_probabilities(state._native)
            action = int(_sample_action(probs, state.legal_actions(), rng[actor]))
            actions.append(action)
            state.apply_native_action(action)
    # The native engine deals both cards of seat zero before seat one.
    return Observation(hero, tuple(cards[2*hero:2*hero+2]), tuple(cards[4:]), tuple(actions))


def opponent_moves(game, hand):
    """Rebuild each public prefix before observing that action, including folds."""
    visible = hand.hole + hand.board
    if (hand.hero not in (0, 1) or len(hand.hole) != 2 or len(hand.board) not in (0, 3, 4, 5)
            or len(set(visible)) != len(visible) or any(c not in range(52) for c in visible)):
        raise ValueError("Invalid calibration observation")
    state = game.new_initial_state()
    # Neither actual private holding enters a predictor. Anonymous placeholders
    # only allow the engine to reconstruct public events for each prefix.
    for c in [c for c in range(52) if c not in hand.board][:4]:
        state.apply_native_action(c)
    cursor = 0
    for a in hand.actions:
        while state.is_chance_node():
            if cursor == len(hand.board):
                raise ValueError("Missing board cards")
            state.apply_native_action(hand.board[cursor])
            cursor += 1
        if state.is_terminal() or a not in state.legal_actions():
            raise ValueError("Illegal action history")
        if state.current_player() != hand.hero:
            view = state.decision_view()
            # The placeholders used by the engine exclude even the final board.
            # Discard them at this boundary so a forecast is a function solely
            # of the prefix that was public at this exact decision.
            placeholder = tuple(c for c in range(52) if c not in view.board_cards)[:2]
            yield replace(view, hole_cards=placeholder), a
        state.apply_native_action(a)
    if not state.is_terminal() or cursor != len(hand.board):
        raise ValueError("Incomplete observation or unseen board cards")


def encode_hand(game, blueprint, general, hand):
    if general.offsets is not None:
        raise ValueError("Calibration requires a frozen general model")
    oracle = CombinedOracle(blueprint, CombinedSearchConfig.policy_cache_size)
    reference = CommittedBeliefs(game, oracle, CombinedSearchConfig.range_floor)
    styles, actions = initial_styles(), []
    for view, native in opponent_moves(game, hand):
        pbs = PBS.from_state(*reference.at(view))
        rows, experts, _ = general.forecast(pbs, blueprint_matrix(view, oracle), styles)
        emission = size_emission(pbs, native)
        actions.append((rows.astype('f'), strength(pbs), context(pbs), emission.astype('f')))
        styles = update_styles(styles, experts, emission)
    # Terminal blockers affect only the latent-hand integral. No forecast
    # above has access to hero's cards, later public cards or later actions.
    compatible = ~np.isin(HAND_ARRAY, hand.hole+hand.board).any(1)
    return actions, compatible


def log_evidence(hands, offsets):
    """One hidden opponent holding throughout a hand, summed out exactly.

    With no opponent decisions (e.g. first-action hero fold) the likelihood
    contribution is one. Keep such hands in the original chronological split.
    """
    observations = [(i, *action) for i, (actions, _) in enumerate(hands) for action in actions]
    if not observations:
        return offsets.sum()*0 + torch.zeros(len(hands))
    idx, rows, covariate, contexts, emissions = (torch.from_numpy(np.stack(v))
                                                  for v in zip(*observations))
    predicted = adjust(rows, covariate, offsets[contexts])
    probs = (predicted * emissions[:, None, :]).sum(-1)
    if not (probs > 0).all():
        raise ValueError("Zero likelihood for a legal observation")
    valid = torch.from_numpy(np.stack([mask for _, mask in hands]))
    joint = torch.zeros(valid.shape, dtype=probs.dtype).index_add(0, idx, probs.log())
    return joint.masked_fill(~valid, -torch.inf).logsumexp(1) - valid.sum(1).to(probs.dtype).log()


def fit_offsets(hands, deadline, epochs=10):
    # Penalize context offsets as Gaussian effects with stronger shrinkage for
    # the less identifiable hand-strength slopes.
    offsets = torch.zeros(CONTEXTS, 2, 3, requires_grad=True)
    rng = np.random.default_rng(SEED+2)
    optimizer = torch.optim.Adam([offsets], lr=.035)
    for _ in range(epochs):
        order = rng.permutation(len(hands))
        for start in range(0, len(hands), 64):
            check_time(deadline)
            batch = [hands[i] for i in order[start:start+64]]
            nll = -log_evidence(batch, offsets).mean()
            penalty = (offsets / torch.tensor([.5, .25])[None, :, None]).square().sum()
            loss = nll + .5 * penalty / len(hands)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite calibration objective")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return offsets.detach()


@torch.no_grad()
def evidence(hands, offsets, deadline):
    values = []
    for start in range(0, len(hands), 64):
        check_time(deadline)
        values.append(log_evidence(hands[start:start+64], offsets))
    return torch.cat(values).double().numpy()


def private_study(directory, game, blueprint, general, observations, deadline=float("inf"), *, encoded=False):
    """Consume the prescribed cohort in order. Open the audit split only after freezing."""
    if general.offsets is not None:
        raise ValueError("Require general input")
    source = iter(observations)
    def cohort(start, count):
        batch = []
        for i in range(start, start+count):
            check_time(deadline)
            item = next(source, None)
            if item is None or item[0] != i or (not encoded and item[1].hero != i % 2):
                raise ValueError("Missing or misordered FO2 calibration data")
            batch.append(item[1] if encoded else encode_hand(game, blueprint, general, item[1]))
        return batch

    data = cohort(0, FIT+TUNE)
    offsets = fit_offsets(data[:FIT], deadline)
    scores = [dict(scale=s, mean_log_evidence=float(evidence(data[FIT:], offsets*s, deadline).mean()))
              for s in (0., .25, .5, .75, 1.)]
    scale = max(scores, key=lambda row: row["mean_log_evidence"])["scale"]
    del data
    private = PredictorV2(general.net, general.v1, general.weights, (offsets*scale).numpy())
    private.save(directory/"specialist.npz")
    frozen = PredictorV2.load(directory/"specialist.npz", general.v1, private=True)
    held = cohort(FIT+TUNE, HOLDOUT)
    if next(source, None) is not None:
        raise ValueError("Unexpected calibration deal")
    base = evidence(held, torch.zeros_like(offsets), deadline)
    fitted = evidence(held, torch.from_numpy(frozen.offsets), deadline)
    return dict(fit_hands=FIT, tuning_hands=TUNE, tuning=scores, scale=scale,
                adjustment_applied=bool(frozen.offsets.any()), held_out_hands=HOLDOUT,
                mean_log_evidence_general=float(base.mean()), mean_log_evidence_specialist=float(fitted.mean()),
                mean_gain_nats_per_hand=float((fitted-base).mean()),
                metric="Opponent action sequence likelihood conditional on observed cards.")
