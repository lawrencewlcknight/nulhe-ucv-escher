"""Value-only public-belief continuation learning for river and turn search.

Targets are conditional own-seat TOTAL returns in big blinds, in global HANDS
order. CFR-D labels are weighted means of iteration values, not evaluations of
the exported average profile. The latter are assessed independently. No policy
network, UCV optimizer, private-hand abstraction or sampled hidden opponent is
part of this module.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .checkpointing import sha256_file
from .rebel_networks import PublicRootReplay, RangeValueNetwork
from .rebel_public import PublicBeliefState, NUM_HANDS, HAND_ARRAY, HAND_INDEX, blocker_mass, encode_public
from .rebel_search import SearchConfig, SolveResult, PolicyTarget, IncompleteSearch, _Search
from .search_beliefs import rebuild_public
from .search_game import SearchGame
from .river_resolving_core import RiverCards, river_tree, counterfactual_values

SCHEMA = 'hulhe_belief_continuation_value_v1'
TRAINING_SCHEMA = SCHEMA + '_training'
TARGET_SEMANTICS = 'linear_weighted_CFR_D_iteration_mean_conditional_own_seat_total_return_bb'
KINDS = ('river', 'turn_boundary')


def implementation_hash():
    """Pin the local implementation dependencies that define value semantics."""
    root = Path(__file__).parent
    names = ('belief_value_core.py', 'rebel_public.py', 'rebel_search.py',
             'rebel_networks.py', 'river_resolving_core.py', 'river_learning_data.py')
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def _check(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise IncompleteSearch('Continuation-value operation exceeded its deadline')


def pbs_to_dict(pbs):
    """Public-only, pickle-compatible representation; no native/dummy holes."""
    return {**{k: getattr(pbs, k) for k in ('public_history', 'board', 'phase', 'actor', 'legal', 'contributions')},
            'reach': pbs.reach.copy()}


def pbs_from_dict(record):
    return PublicBeliefState(**record)


def public_from_pbs(pbs):
    actions = [[] for _ in range(pbs.street + 1)]
    deals = 0
    for event in pbs.public_history:
        if event == 0:
            deals += 1
        else:
            street = 0 if deals == 4 else deals - 6
            actions[street].append({-1.: 0, -.5: 1, 1.: 2}[event])
    return dict(board=list(pbs.board), actions=actions)


def pbs_from_public(public, reach=None, hands=None):
    """Reconstruct a decision/chance public prefix using board-only placeholders."""
    board = tuple(map(int, public['board']))
    actions = public['actions']
    if len(actions) != {0: 1, 3: 2, 4: 3, 5: 4}.get(len(board)):
        raise ValueError('Public board/history street mismatch')
    history = [0.] * 4
    for street, bets in enumerate(actions):
        if street:
            history.extend([0.] * (3 if street == 1 else 1))
        for action in bets:
            if action not in (0, 1, 2):
                raise ValueError('Invalid native action')
            history.append((-1., -.5, 1.)[action])
    if reach is not None and hands is not None:
        indices = [HAND_INDEX[tuple(sorted(map(int, hand)))] for hand in hands]
        if len(set(indices)) != len(indices):
            raise ValueError('Duplicate private holding')
        values = np.asarray(reach, dtype=float)
        if values.shape != (2, len(indices)):
            raise ValueError('Reach/private-hand shape mismatch')
        dense = np.zeros((2, NUM_HANDS))
        dense[:, indices] = values
        reach = dense
    dummy = tuple(card for card in range(52) if card not in board)[:4]
    state = rebuild_public(SearchGame(), tuple(history), board, (dummy[:2], dummy[2:]))
    return PublicBeliefState.from_state(state, reach)


def _validate_kind(pbs, kind):
    valid = (kind == 'river' and pbs.phase == 'decision' and len(pbs.board) == 5 or
             kind == 'turn_boundary' and pbs.phase == 'chance' and len(pbs.board) == 4)
    if not valid:
        raise ValueError(f'{kind} model received an incompatible public state')


def value_weights(pbs):
    """Counterfactual loss weights: opponent mass, never own-hand reach."""
    return np.stack([pbs.compatible_mass(p) for p in (0, 1)])


def value_metrics(pbs, prediction, target):
    prediction, target = np.asarray(prediction), np.asarray(target)
    if prediction.shape != (2, NUM_HANDS) or target.shape != prediction.shape:
        raise ValueError('Expected two complete private-hand value vectors')
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError('Nonfinite value metric inputs')
    weight = value_weights(pbs)
    error = prediction - target
    mass = weight.sum()
    return dict(mse_bb2=float((weight * error**2).sum() / mass),
                mae_bb=float((weight * np.abs(error)).sum() / mass),
                max_abs_bb=float(np.abs(error[weight > 0]).max()))


class FrozenValueModel:
    """A complete immutable CPU inference snapshot supporting root batches."""
    def __init__(self, model, *, kind, metadata=None, copy_model=True):
        if kind not in KINDS:
            raise ValueError('Unknown continuation-value model kind')
        self.kind = kind
        self.model = deepcopy(model) if copy_model else model
        self.model.cpu().eval().requires_grad_(False)
        self.metadata = deepcopy(metadata or {})
        self.metadata['kind'] = kind

    def values(self, pbs):
        return self.many_values([pbs])[0]

    def many_values(self, pbss):
        pbss = list(pbss)
        if not pbss:
            return np.zeros((0, 2, NUM_HANDS))
        for pbs in pbss:
            _validate_kind(pbs, self.kind)
        features = np.stack([encode_public(pbs, canonicalize=False).features for pbs in pbss])
        with torch.inference_mode():
            result = self.model(torch.from_numpy(features)).cpu().numpy().astype(np.float64)
        if result.shape != (len(pbss), 2, NUM_HANDS) or not np.isfinite(result).all():
            raise FloatingPointError('Invalid continuation-value prediction')
        for row, pbs in zip(result, pbss):
            row[:, ~pbs.valid_hands] = 0.
        return result

    def state_dict(self):
        return deepcopy(dict(schema=SCHEMA, kind=self.kind,
            width=self.model.net[0].out_features,
            depth=sum(isinstance(layer, nn.GELU) for layer in self.model.net),
            metadata=self.metadata, model=self.model.state_dict()))

    @classmethod
    def from_state_dict(cls, state):
        if state.get('schema') != SCHEMA or state.get('kind') not in KINDS:
            raise ValueError('Continuation-value checkpoint schema mismatch')
        with torch.random.fork_rng(devices=[]):
            model = RangeValueNetwork(state['width'], state['depth'])
        model.load_state_dict(state['model'], strict=True)
        return cls(model, kind=state['kind'], metadata=state['metadata'], copy_model=False)

    def save(self, path, metadata=None):
        record = self.state_dict()
        record['metadata'].update(deepcopy(metadata or {}))
        record['metadata']['kind'] = self.kind
        for key in ('source_sha256', 'dataset_sha256'):
            if not record['metadata'].get(key):
                raise ValueError(f'Value checkpoint provenance missing: {key}')
        record['implementation_sha256'] = implementation_hash()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        torch.save(record, temporary)
        temporary.replace(path)
        return dict(path=str(path), sha256=sha256_file(path), kind=self.kind)


def load_value_model(path, *, expected_sha256=None, expected_source_sha256=None):
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise ValueError('Value checkpoint digest mismatch')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('implementation_sha256') != implementation_hash():
        raise ValueError('Value checkpoint implementation mismatch')
    metadata = state.get('metadata', {})
    if not metadata.get('source_sha256') or not metadata.get('dataset_sha256'):
        raise ValueError('Value checkpoint provenance missing')
    if expected_source_sha256 is not None and metadata['source_sha256'] != expected_source_sha256:
        raise ValueError('Value checkpoint/blueprint source mismatch')
    return FrozenValueModel.from_state_dict(state)


class ValueLearner:
    """Independent value optimizer and replay; no policy parameters exist."""
    def __init__(self, *, width=512, depth=4, seed=0, learning_rate=.0003,
                 capacity=65536, kind='river', huber_delta=1., gradient_clip=10.):
        numbers = (learning_rate, huber_delta, gradient_clip)
        if (kind not in KINDS or not np.isfinite(numbers).all() or min(numbers) <= 0
                or any(type(v) is not int or v < 1 for v in (width, depth, capacity))
                or type(seed) is not int or seed < 0):
            raise ValueError('Invalid value learner configuration')
        self.config = dict(width=int(width), depth=int(depth), seed=int(seed),
            learning_rate=float(learning_rate), capacity=int(capacity), kind=kind,
            huber_delta=float(huber_delta), gradient_clip=float(gradient_clip))
        self.kind = kind
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.model = RangeValueNetwork(width, depth, zero_output=False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.replay = PublicRootReplay(capacity)
        self.rng = np.random.default_rng(seed)
        self.steps = 0

    def add(self, pbs, target):
        _validate_kind(pbs, self.kind)
        target = np.asarray(target, dtype=np.float32)
        if target.shape != (2, NUM_HANDS) or not np.isfinite(target).all():
            raise ValueError('Value target must contain two finite full-hand vectors')
        self.replay.append(dict(features=encode_public(pbs, canonicalize=False).features,
                               target=target, weights=value_weights(pbs)))

    add_value = add

    def fit(self, batch_size=64, steps=1, *, deadline=None):
        if type(steps) is not int or steps < 1:
            raise ValueError('Positive number of complete optimizer steps required')
        losses = []
        for _ in range(steps):
            _check(deadline)
            batch = self.replay.sample(batch_size, self.rng)
            self.model.train()
            predictions = self.model(batch['features'])
            errors = F.huber_loss(predictions, batch['target'], reduction='none', delta=self.config['huber_delta'])
            weights = batch['weights']
            loss = ((errors * weights).sum((1, 2)) / weights.sum((1, 2)).clamp_min(1e-20)).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite continuation-value loss')
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config['gradient_clip'], error_if_nonfinite=True)
            self.optimizer.step()
            self.steps += 1
            losses.append(float(loss.detach()))
        return dict(loss=float(np.mean(losses)), losses=losses, steps=steps,
                    total_steps=self.steps, replay_roots=len(self.replay))

    def freeze(self, metadata=None):
        return FrozenValueModel(self.model, kind=self.kind, metadata=metadata)

    def save(self, path, metadata):
        return self.freeze().save(path, metadata)

    def state_dict(self):
        # Replay.state_dict already owns independent payload arrays. An outer
        # deepcopy would transiently duplicate the complete replay a second
        # time during every rollback snapshot and checkpoint.
        return dict(schema=TRAINING_SCHEMA, config=deepcopy(self.config),
            model=deepcopy(self.model.state_dict()), optimizer=deepcopy(self.optimizer.state_dict()),
            replay=self.replay.state_dict(), rng=deepcopy(self.rng.bit_generator.state), steps=self.steps)

    def readonly_state_dict(self):
        """Borrow payload for a synchronous checkpoint of a PAUSED learner.

        This is deliberately not a rollback snapshot: model and optimizer
        tensors alias the learner, and replay arrays are shared read-only.
        Do not fit, mutate tensors, or retain this view across a learner update.
        Containers and scalar/RNG metadata are independent. load_state_dict
        accepts this schema and still makes its own independent payload copies.
        """
        def containers(value):
            if torch.is_tensor(value):
                return value.detach()
            if isinstance(value, dict):
                return {key: containers(child) for key, child in value.items()}
            if isinstance(value, list):
                return [containers(child) for child in value]
            if isinstance(value, tuple):
                return tuple(containers(child) for child in value)
            return deepcopy(value)
        return dict(schema=TRAINING_SCHEMA, config=deepcopy(self.config),
            model=containers(self.model.state_dict()), optimizer=containers(self.optimizer.state_dict()),
            replay=self.replay.readonly_state_dict(), rng=deepcopy(self.rng.bit_generator.state), steps=self.steps)

    def load_state_dict(self, state):
        if state.get('schema') != TRAINING_SCHEMA or state.get('config') != self.config:
            raise ValueError('Value learner recovery contract mismatch')
        self.model.load_state_dict(state['model'], strict=True)
        self.optimizer.load_state_dict(deepcopy(state['optimizer']))
        self.replay.load_state_dict(state['replay'])
        self.rng.bit_generator.state = deepcopy(state['rng'])
        self.steps = int(state['steps'])
        return self


class _RobustRiverKernel:
    """Map the independent cancellation-safe river operator to global hands."""
    def __init__(self, cards):
        self.cards = cards
        self.indices = np.asarray([HAND_INDEX[tuple(h)] for h in cards.hands])

    def showdown(self, weights, *, player, spent):
        if spent[0] != spent[1]:
            raise ValueError('River showdown contributions must match')
        result = np.zeros(NUM_HANDS)
        result[self.indices] = self.cards.showdown(np.asarray(weights)[self.indices]) * spent[player] / 100.
        return result


@dataclass
class TeacherResult:
    target: np.ndarray
    diagnostics: dict
    solve_result: SolveResult
    reference_values: np.ndarray | None = None

    @property
    def value_target(self):
        return self.target


def river_teacher(pbs, *, iterations=4096, audit_iterations=8192, seed=0, deadline=None,
                  reference_audit=None):
    """Complete signed linear CFR-D, with independent CFR+ profile assessment.

The optional larger reference solve audits convergence; it never substitutes
its average-profile values for the ReBeL iteration-mean training target.
``iterations`` counts alternating player updates; reference iterations are
two-player CFR+ rounds and are separately recorded.

An immutable audit of this same public belief may be reused while increasing
the CFR-D budget. The two solvers have different algorithms and iteration
units: the reference budget need not increase with the teaching budget. Its
own convergence diagnostic remains the criterion for reference quality.
Callers must bind a reused audit to the exact public belief and source digest.
"""
    _validate_kind(pbs, 'river')
    if type(audit_iterations) is not int or audit_iterations < 0:
        raise ValueError('Reference iterations must be a nonnegative integer')
    if reference_audit is not None:
        reference_report = deepcopy(reference_audit['diagnostics'])
        if (not audit_iterations or reference_report.get('algorithm') != 'independent_CFR_plus'
                or reference_report.get('two_player_rounds') != audit_iterations):
            raise ValueError('Reused independent reference budget or algorithm mismatch')
        gap = reference_report.get('profile', {}).get('nash_conv_bb')
        if gap is None or not np.isfinite(gap) or gap < 0:
            raise ValueError('Reused independent reference must have a finite convergence diagnostic')
        reference_values = reference_audit.get('values')
        if reference_values is not None:
            reference_values = np.asarray(reference_values, dtype=np.float64)
            if (reference_values.shape != (2, NUM_HANDS)
                    or not np.isfinite(reference_values).all()
                    or np.any(reference_values[:, ~pbs.valid_hands] != 0)):
                raise ValueError('Reused independent reference values are invalid')
    from .river_learning_data import solve_teacher, profile_diagnostics
    cards = RiverCards(pbs.board)
    kernel = _RobustRiverKernel(cards)
    config = SearchConfig(iterations=iterations, warm_start_iterations=0, algorithm='cfr_d')
    search = _Search(pbs, None, None, config, np.random.default_rng(seed), deadline, None)
    search.kernel = kernel
    for _ in range(iterations):
        search.step()
    result = search.finish()
    public = public_from_pbs(pbs)
    path = tuple(public['actions'][-1])
    start_public = dict(public, actions=public['actions'][:-1] + [[]])
    root, nodes = river_tree(start_public)
    for action in path:
        root = root.children[action]
    nodes = {key: node for key, node in nodes.items() if key[:len(path)] == path}
    profile = {tuple(public_from_pbs(t.pbs)['actions'][-1]): t.policy[kernel.indices]
               for t in result.policy_targets}
    reaches = pbs.reach[:, kernel.indices]
    check = lambda: _check(deadline)
    diagnostic = dict(status='COMPLETE', target_semantics=TARGET_SEMANTICS,
        iterations=iterations, player_updates=iterations // 2,
        terminal_values='exact_all_hand_blocker_aware', teacher=profile_diagnostics(cards, root, profile, reaches, check),
        search=result.diagnostics, reference=None, convergence_claim=False)
    if reference_audit is not None:
        # Old records retained the reference convergence report but not its
        # full-hand values. Never carry their old target discrepancy forward
        # as though it assessed the newly refined teaching target.
        reference_report.pop('target_vs_reference_profile', None)
        reference_report.update(reused=True,
            reused_source_sha256=reference_audit['source_sha256'],
            target_comparison_available=reference_values is not None)
        if reference_values is not None:
            reference_report['target_vs_reference_profile'] = value_metrics(
                pbs, result.value_target, reference_values)
            reference_values = reference_values.copy()
        diagnostic['reference'] = reference_report
    elif audit_iterations:
        reference, report = solve_teacher(cards, root, nodes, reaches, audit_iterations,
                                         average_delay=min(16, audit_iterations // 4), check=check)
        reference_values = np.zeros((2, NUM_HANDS))
        for player in (0, 1):
            mass = cards.compatible_mass(reaches[1-player])
            cfv = counterfactual_values(cards, root, reference, player, reaches[1-player], check=check)
            reference_values[player, kernel.indices] = np.divide(cfv, mass, out=np.zeros_like(cfv), where=mass > 0)
        diagnostic['reference'] = dict(algorithm='independent_CFR_plus', two_player_rounds=audit_iterations,
            profile=report['snapshots'][str(audit_iterations)],
            target_vs_reference_profile=value_metrics(pbs, result.value_target, reference_values),
            target_definitions_differ_at_finite_budget=True)
    else:
        reference_values = None
    if (not np.isfinite(result.value_target).all()
            or not np.isfinite(diagnostic['teacher']['nash_conv_bb'])):
        raise FloatingPointError('Nonfinite river teaching target or convergence diagnostic')
    _check(deadline)
    return TeacherResult(result.value_target.copy(), diagnostic, result, reference_values)


def boundary_target(pbs, value_evaluator, *, batch_size=32, deadline=None, return_diagnostics=False):
    """Enumerate all 48 river cards with exact blocker/chance contractions.

Undefined child beliefs use a declared player-specific counterfactual extension:
keep that player's original masked opponent factor, and replace only its own
factor by uniform board-compatible hands. Actual counterfactual mass is never
completed. Outcomes with zero opponent mass contribute zero, without resampling.
    """
    _validate_kind(pbs, 'turn_boundary')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('Positive inference batch size required')
    denominator = value_weights(pbs)
    game = SearchGame()
    requests, assignments = [], []
    completed = zero_contributions = 0
    for card in range(52):
        if card in pbs.board:
            continue
        _check(deadline)
        board = (*pbs.board, card)
        valid = ~np.isin(HAND_ARRAY, board).any(1)
        factors = pbs.reach * valid
        mass = np.stack([blocker_mass(factors[1-p], board) for p in (0, 1)])
        ratios = np.divide(mass, denominator, out=np.zeros_like(mass), where=denominator > 0) / 44.
        dummy = tuple(c for c in range(52) if c not in board)[:4]
        state = rebuild_public(game, pbs.public_history + (0.,), board, (dummy[:2], dummy[2:]))
        common = factors.sum(1).min() > 0 and np.any((factors[0] > 0) & (mass[0] > 0))
        if common:
            requests.append(PublicBeliefState.from_state(state, factors))
            assignments.append((None, ratios))
        else:
            for player in (0, 1):
                if not np.any(ratios[player] > 0):
                    zero_contributions += 1
                    continue
                extended = factors.copy()
                extended[player] = valid
                requests.append(PublicBeliefState.from_state(state, extended))
                assignments.append((player, ratios[player]))
                completed += 1
    target = np.zeros((2, NUM_HANDS))
    batched = getattr(value_evaluator, 'many_values', None)
    function = getattr(value_evaluator, 'values', value_evaluator)
    for start in range(0, len(requests), batch_size):
        _check(deadline)
        batch = requests[start:start+batch_size]
        values = np.asarray(batched(batch) if batched is not None else [function(child) for child in batch])
        if values.shape != (len(batch), 2, NUM_HANDS) or not np.isfinite(values).all():
            raise FloatingPointError('Invalid complete river child-value batch')
        for prediction, (player, ratio) in zip(values, assignments[start:start+batch_size]):
            if player is None:
                target += ratio * prediction
            else:
                target[player] += ratio * prediction[player]
    _check(deadline)
    if not np.isfinite(target).all():
        raise FloatingPointError('Nonfinite complete boundary target')
    diagnostics = dict(public_outcomes=48, child_queries=len(requests), counterfactual_extensions=completed,
        zero_opponent_mass_contributions=zero_contributions, exact_chance_enumeration=True,
        child_values_exact=False, parent_opponent_factor_before_child_normalization=True,
        unsupported_child_convention='uniform_own_factor_preserving_masked_opponent')
    return (target, diagnostics) if return_diagnostics else target


def _root_snapshot(search):
    node = search.root
    mass = node.strategy_sum.sum(1)
    policy = np.divide(node.strategy_sum, mass[:, None], out=node.default.copy(), where=mass[:, None] > 0)
    values = np.divide(search.value_sum, search.value_weight[:, None], out=np.zeros_like(search.value_sum),
                       where=search.value_weight[:, None] > 0)
    return SolveResult(search.root_pbs, values, (PolicyTarget(search.root_pbs, policy),), None, None, None,
        dict(algorithm='cfr_d', completed_updates=search.completed_updates,
             player_updates=list(search.player_updates), complete=False,
             training_labels_eligible=False, deployment_root_snapshot=True,
             value_queries=search.value_queries, decision_nodes=len(search.decisions),
             tree_nodes=len(search.nodes), chance_leaves=len(search.leaves)))


def solve_turn(pbs, boundary_model, *, iterations=1024, seed=0, deadline=None,
               max_nodes=4096, value_batch_size=32, allow_partial=False, min_iterations=512):
    """CFR-D turn solve; partial completed-round snapshots are deployment-only."""
    if pbs.phase != 'decision' or len(pbs.board) != 4:
        raise ValueError('Turn search requires a four-card decision root')
    config = SearchConfig(iterations=iterations, warm_start_iterations=0, algorithm='cfr_d',
                          max_nodes=max_nodes, value_batch_size=value_batch_size)
    if type(min_iterations) is not int or min_iterations < 2:
        raise ValueError('Minimum deployment updates must be at least two')
    search = _Search(pbs, boundary_model, None, config, np.random.default_rng(seed), deadline, None)
    snapshot = None
    try:
        for _ in range(iterations):
            search.step()
            if allow_partial and search.completed_updates % 2 == 0 and search.completed_updates >= min_iterations:
                snapshot = _root_snapshot(search)
        result = search.finish()
        result.diagnostics['training_labels_eligible'] = True
        return result
    except IncompleteSearch:
        if not allow_partial or snapshot is None:
            raise
        snapshot.diagnostics['stopped_reason'] = 'deadline_after_complete_round'
        return snapshot
