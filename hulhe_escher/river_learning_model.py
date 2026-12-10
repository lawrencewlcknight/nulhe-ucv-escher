"""Range-conditioned river student; its value head never chooses deployed actions.

Every query evaluates all board-compatible holdings before looking up the actual
hand. Ranges are factor reaches, not independent blocker-conditioned marginals.
"""
from __future__ import annotations

from collections import OrderedDict
from itertools import combinations, permutations
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .checkpointing import sha256_file
from .river_resolving_core import RiverCards, UnsupportedRange, river_tree

SCHEMA = 'hulhe_range_river_student_v1'
GLOBAL_HANDS = tuple(combinations(range(52), 2))
GLOBAL_INDEX = {h: i for i, h in enumerate(GLOBAL_HANDS)}
SUIT_PERMUTATIONS = tuple(permutations(range(4)))
HISTORY_SLOTS = 10
CONTEXT_SIZE = 2 * 1326 + 52 + 4 * HISTORY_SLOTS * 4 + 2 + 3 + 3


def _hand_indices(hands):
    ordered = np.sort(np.asarray(hands, dtype=int), axis=1)
    low, high = ordered[:, 0], ordered[:, 1]
    if np.any(low < 0) or np.any(high >= 52) or np.any(low == high):
        raise ValueError('Two distinct valid cards required per holding')
    return 52*low-low*(low+1)//2+high-low-1


def source_hash():
    return sha256_file(__file__)


def normalised_reach(reach):
    reach = np.asarray(reach, dtype=np.float64)
    if reach.ndim != 2 or reach.shape[0] != 2 or not np.isfinite(reach).all() or (reach < 0).any():
        raise ValueError('Finite nonnegative two-player factor reaches required')
    mass = reach.sum(1, keepdims=True)
    if (mass <= 0).any():
        raise UnsupportedRange('Empty factor range')
    return reach / mass


def joint_marginals(cards, reach):
    reach = normalised_reach(reach)
    weights = np.stack([reach[p] * np.maximum(cards.compatible_mass(reach[1-p]), 0) for p in (0, 1)])
    mass = weights.sum(1, keepdims=True)
    if (mass <= 1e-15).any():
        raise UnsupportedRange('No compatible hand-pair mass')
    return weights / mass


def _canonical_cards(board, hands, reach):
    """Jointly canonicalise public cards, ranges and every hypothetical holding.

    Public board order (unordered flop, then turn and river) chooses the suit
    orbit first. Ranges break remaining ties without consulting an actual hand.
    Each hypothetical hand uses its lexicographically first pair under any
    remaining range-symmetric suit relabeling. This retains suitedness and
    blockers while removing arbitrary names of the unobserved suits.
    This removes arbitrary suit names while preserving asymmetric range inputs.
    """
    board = np.asarray(board, dtype=int); hands = np.asarray(hands, dtype=int)
    candidates = []; best_board = None
    for permutation in SUIT_PERMUTATIONS:
        mapping = np.array(permutation)
        transformed = 4*(board//4)+mapping[board%4]
        key = tuple(sorted(transformed[:3])) + tuple(transformed[3:])
        if best_board is None or key < best_board:
            best_board = key; candidates = [mapping]
        elif key == best_board: candidates.append(mapping)
    best_range = None; selected = []
    for mapping in candidates:
        mapped = 4*(hands//4)+mapping[hands%4]
        indices = _hand_indices(mapped)
        dense = np.zeros((2, 1326), dtype=np.float64); dense[:, indices] = reach
        # Rounding only determines a stable tie group; encoded probabilities
        # retain full precision. It avoids permutation-order summation noise.
        key = np.round(dense, 12).tobytes()
        if best_range is None or key < best_range:
            best_range = key; selected = [(mapped, dense)]
        elif key == best_range: selected.append((mapped, dense))
    dense = np.mean([x[1] for x in selected], axis=0)
    variants = np.stack([np.sort(mapped, axis=1) for mapped, _ in selected])
    pair_codes = 52*variants[:, :, 0] + variants[:, :, 1]
    canonical_hands = variants[pair_codes.argmin(0), np.arange(len(hands))]
    hand_bits = np.zeros((len(hands), 52), dtype=np.float32)
    hand_bits[np.arange(len(hands))[:, None], canonical_hands] = 1
    board_bits = np.zeros(52, dtype=np.float32); board_bits[list(best_board)] = 1
    return board_bits, np.log1p(1326*dense).astype(np.float32), hand_bits


def context_features(public, path, actor, legal, reach, hands):
    """Only public cards/history and inferred factor ranges; no actual hole cards."""
    board = tuple(int(c) for c in public['board'])
    if len(board) != 5 or len(set(board)) != 5 or any(not 0 <= c < 52 for c in board):
        raise ValueError('Five distinct river board cards required')
    actions = [list(x) for x in public['actions'][:3]] + [list(path)]
    if len(actions) != 4 or any(len(x) > HISTORY_SLOTS for x in actions):
        raise ValueError('Unsupported public history length')
    if actor not in (0, 1) or not legal or any(a not in (0, 1, 2) for a in legal):
        raise ValueError('Invalid actor/legal action set')
    hands = np.asarray(hands, dtype=int)
    if hands.shape != (len(hands), 2) or np.isin(hands, board).any():
        raise ValueError('Hands must be board-compatible')
    indices = _hand_indices(hands)
    if len(set(indices)) != len(indices):
        raise ValueError('Duplicate holdings')
    reach = normalised_reach(reach)
    if reach.shape[1] != len(hands):
        raise ValueError('Range/hand shape mismatch')
    board_bits, ranges, _ = _canonical_cards(board, hands, reach)
    history = np.zeros((4, HISTORY_SLOTS, 4), dtype=np.float32)
    spent = [0.5, 1.0]
    for street, bets in enumerate(actions):
        for index, action in enumerate(bets):
            if action not in (0, 1, 2): raise ValueError('Invalid public action')
            history[street, index, action] = 1; history[street, index, 3] = 1
            player = (0 if street == 0 else 1) ^ (index % 2)
            if action == 1: spent[player] = max(spent)
            if action == 2: spent[player] = max(spent) + (1 if street < 2 else 2)
    seat = np.eye(2, dtype=np.float32)[actor]
    mask = np.zeros(3, dtype=np.float32); mask[list(legal)] = 1
    money = np.array([*spent, max(spent)-spent[actor]], dtype=np.float32) / 32
    return np.concatenate((ranges.ravel(), board_bits, history.ravel(), seat, mask, money))


def hand_features(hands, public=None, reach=None):
    hands = np.asarray(hands, dtype=int)
    if public is not None:
        return _canonical_cards(public['board'], hands, normalised_reach(reach))[2]
    out = np.zeros((len(hands), 52), dtype=np.float32)
    out[np.arange(len(hands))[:, None], hands] = 1
    return out


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, x):
        return x + self.net(x)


class RiverStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(CONTEXT_SIZE, 128), nn.LayerNorm(128), nn.GELU(), Residual(128))
        self.hand = nn.Sequential(nn.Linear(52, 64), nn.LayerNorm(64), nn.GELU())
        self.join = nn.Sequential(nn.Linear(192, 128), nn.GELU(), Residual(128), Residual(128), nn.LayerNorm(128))
        self.policy = nn.Linear(128, 3)
        self.value = nn.Linear(128, 2)
        self.metadata = {}

    def forward(self, context, hands):
        if context.ndim == 1: context = context.unsqueeze(0)
        if context.shape[0] != 1:
            raise ValueError('One shared public context per hand batch required')
        h = self.join(torch.cat((self.context(context).expand(len(hands), -1), self.hand(hands)), 1))
        return self.policy(h), self.value(h)


def predictions(model, public, path, actor, legal, reach, hands, pot_scale_bb=1.):
    context = torch.from_numpy(context_features(public, path, actor, legal, reach, hands))
    hand = torch.from_numpy(hand_features(hands, public, reach))
    with torch.inference_mode():
        logits, values = model(context, hand)
        mask = torch.zeros(3, dtype=torch.bool); mask[list(legal)] = True
        p = torch.softmax(logits.masked_fill(~mask, -torch.inf), -1).cpu().numpy()
    p = p.astype(np.float64)
    p /= p.sum(1, keepdims=True)
    return p, values.cpu().numpy().T.astype(np.float64) * pot_scale_bb


def save_model(model, path, metadata):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(schema=SCHEMA, implementation_sha256=source_hash(), metadata=dict(metadata),
                   state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary); temporary.replace(path)
    return dict(path=str(path), sha256=sha256_file(path))


def load_model(path, *, expected_sha256=None, expected_source_sha256=None):
    path = Path(path)
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise ValueError('Student checkpoint digest mismatch')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('schema') != SCHEMA or payload.get('implementation_sha256') != source_hash():
        raise ValueError('Student schema/implementation mismatch')
    metadata = payload['metadata']
    if expected_source_sha256 is not None and metadata.get('source_sha256') != expected_source_sha256:
        raise ValueError('Student/blueprint source mismatch')
    if not metadata.get('source_sha256') or not metadata.get('dataset_sha256'):
        raise ValueError('Student source provenance missing')
    model = RiverStudent(); model.load_state_dict(payload['state_dict'], strict=True)
    model.metadata = metadata; model.eval()
    return model


def learned_profile(model, public, hero, blueprint_profile, root_reach, cards=None,
                    *, opponent_likelihood_floor=None, check=lambda: None):
    """Commit a complete hero strategy; condition descendants on that exact plan.

    Opponent actions use a fixed smoothed blueprint likelihood model. Hero
    likelihoods are the actual deployed student probabilities, never a later
    solve or the opponent model. All branches are constructed without a hole.
    """
    if hero not in (0, 1): raise ValueError('Invalid hero')
    cards = RiverCards(public['board']) if cards is None else cards
    if tuple(cards.board) != tuple(public['board']): raise ValueError('Card/public mismatch')
    root, _ = river_tree(public)
    floor = (model.metadata.get('opponent_likelihood_floor', 1e-6)
             if opponent_likelihood_floor is None else opponent_likelihood_floor)
    if not 0 <= floor < 1: raise ValueError('Invalid opponent likelihood floor')
    result = {}
    diagnostics = dict(unreachable_own_branches=0, decisions=0,
                       fallback_definition='Only a numerically zero own-probability branch retains its parent range; that branch cannot be reached')
    def visit(node, reach):
        check()
        if node.terminal: return
        diagnostics['decisions'] += 1
        if node.actor == hero:
            probability, _ = predictions(model, public, node.path, hero, node.legal, reach, cards.hands)
        else:
            probability = np.asarray(blueprint_profile[node.path], dtype=np.float64).copy()
        if probability.shape != (len(cards.hands), 3) or not np.isfinite(probability).all():
            raise ValueError('Malformed strategy table')
        result[node.path] = probability
        likelihood = probability.copy()
        if node.actor != hero:
            likelihood[:, node.legal] = np.maximum(likelihood[:, node.legal], floor)
            likelihood /= likelihood.sum(1, keepdims=True)
        for action, child in node.children.items():
            if child.terminal: continue
            nxt = reach.copy(); nxt[node.actor] *= likelihood[:, action]
            # Illegal/zero-probability hero branches have no possible visit.
            # Softmax supplies positive legal probabilities in ordinary fits.
            if nxt[node.actor].sum() <= 0:
                nxt[node.actor] = reach[node.actor]
                diagnostics['unreachable_own_branches'] += 1
            visit(child, normalised_reach(nxt))
    visit(root, normalised_reach(root_reach))
    model.last_profile_diagnostics = diagnostics
    return result


class RiverLearnedPolicy:
    """Playable wrapper, reusing public/range preparation and a bounded cache."""
    def __init__(self, blueprint, model, *, prepare=None, cache_size=2, check=lambda: None):
        if cache_size < 1: raise ValueError('Positive cache size required')
        self.blueprint, self.model = blueprint, model
        self.cache, self.cache_size, self.check = OrderedDict(), cache_size, check
        self.fallback_count = 0
        self.fallback_definition = 'Unsupported public hand range delegates this decision to the frozen blueprint; technical failures propagate'
        if prepare is None:
            # Shared data/evaluation module prepares all hands without true holes.
            from .river_learning_data import EfficientBlueprintTables, prepare_root
            tables = EfficientBlueprintTables(blueprint)
            self.prepare = lambda public, hero: prepare_root(public, tables,
                likelihood_floors=tuple(0. if p == hero else self.model.metadata.get('opponent_likelihood_floor', 1e-6) for p in (0, 1)),
                check=self.check)
        else:
            self.prepare = prepare

    def public_solution(self, public, hero):
        key = json.dumps([public, hero], sort_keys=True)
        if key in self.cache:
            self.cache.move_to_end(key); return self.cache[key]
        prepared = self.prepare(public, hero)
        if isinstance(prepared, dict):
            cards, bp, reach = prepared['cards'], prepared['blueprint'], prepared['root_reach']
        else:
            cards, _, _, bp, reach = prepared
        profile = learned_profile(self.model, public, hero, bp, reach, cards, check=self.check)
        result = dict(cards=cards, strategies=profile)
        self.cache[key] = result
        while len(self.cache) > self.cache_size: self.cache.popitem(last=False)
        return result

    def action_probabilities(self, state, player_id=None):
        from .position_investigation.common import visible_position
        from .river_resolving import river_public
        hero = state.current_player()
        if player_id is not None and player_id != hero: raise ValueError('Wrong acting player')
        position = visible_position(state)
        if len(position['board']) < 5: return self.blueprint.action_probabilities(state, hero)
        try:
            solved = self.public_solution(river_public(state), hero)
        except UnsupportedRange:
            self.fallback_count += 1
            return self.blueprint.action_probabilities(state, hero)
        hand = solved['cards'].lookup[tuple(sorted(position['hole']))]
        probability = solved['strategies'][tuple(position['actions'][-1])][hand]
        return {a: float(probability[a]) for a in state.legal_actions()}
