"""Fixed public sampling and all-hand UCV supervision, version 1.

No local policy optimisation occurs here. The public proposal is uniform and
independent of the strategy/private cards, so conditional regression learns a
fixed information-state scaling of counterfactual regrets. Raw opponent reach
is never normalized by its changing strategy mass. See the mathematics guide.
"""
from collections import OrderedDict
from dataclasses import replace
import time

import numpy as np
import torch

from .public_supervision_core import evaluate_public_subtree
from .public_supervision_estimators import (compatible_opponent_count,
    public_chance_importance, sampled_public_action_values)
from .rebel_public import PublicBeliefState, board_mask, blocker_mass
from .rebel_selfplay import advance_board, next_board_count
from .search_beliefs import HANDS, HAND_ARRAY, HAND_INDEX, rebuild_public
from .search_game import SearchGame, state_from_view

STAT_KEYS = tuple('public_' + k for k in (
    'trajectories', 'sampled_decisions', 'dense_roots', 'dense_decisions',
    'tree_nodes', 'chance_draws', 'policy_queries', 'policy_hand_rows',
    'regret_rows', 'policy_rows', 'zero_own_reach_rows', 'critic_rows',
    'turn_rows', 'river_rows', 'regret_squared_sum', 'collection_seconds')) + tuple(
    'public_' + key + '_' + street for street in ('preflop', 'flop', 'turn', 'river')
    for key in ('regret_count', 'regret_squared_sum', 'opponent_mass_sum'))


def _payload(features, values, mask, iteration, weights=None):
    n = len(features)
    result = dict(infostates=features, values=np.asarray(values, np.float32),
                  legal_masks=np.broadcast_to(np.asarray(mask, np.float32), (n, 3)),
                  iterations=np.full((n, 1), iteration, np.float32))
    if weights is not None:
        result['sample_weights'] = np.asarray(weights, np.float64)
    return result


class PublicScratch:
    """Exact append-only actor replay; central reservoirs alone perform sampling.

    A single complete turn tree has 100 decision slices. Grow on demand rather
    than allocating a production reservoir in every inference actor. Exceeding
    the topology bound is fatal, never silently truncated/reweighted.
    """
    def __init__(self, width, capacity, *, weighted=False, seed=0):
        self.infostate_size, self.action_size, self.device = width, 3, 'cpu'
        self.buffer_size, self.allocated, self.cur_id = int(capacity), 0, 0
        self.rng = np.random.default_rng(seed)
        self.weighted = weighted
        self.infostate_buf = np.empty((0, width), np.float32)
        self.q_value_buf = np.empty((0, 3), np.float32)
        self.q_value_mask_buf = np.empty((0, 3), np.float32)
        self.iteration_buf = np.empty((0, 1), np.float32)
        if weighted:
            self.sample_weight_buf = np.empty(0, np.float64)

    def reset(self):
        self.cur_id = 0

    def add_batch(self, payload):
        n, old = len(payload['iterations']), self.cur_id
        end = old + n
        if end > self.buffer_size:
            raise RuntimeError('Public episode exceeded exact scratch bound; no truncated replay allowed')
        fields = dict(infostate_buf='infostates', q_value_buf='values',
                      q_value_mask_buf='legal_masks', iteration_buf='iterations')
        if self.weighted:
            fields['sample_weight_buf'] = 'sample_weights'
        if end > self.allocated:
            capacity = min(self.buffer_size, max(end, 2*self.allocated, 4096))
            for field in fields:
                previous = getattr(self, field)
                array = np.empty((capacity, *previous.shape[1:]), previous.dtype)
                array[:old] = previous[:old]
                setattr(self, field, array)
            self.allocated = capacity
        for field, key in fields.items():
            getattr(self, field)[old:end] = payload[key]
        self.cur_id = end

    def nbytes(self):
        return sum(v.nbytes for v in vars(self).values() if isinstance(v, np.ndarray))

    def __len__(self):
        return self.cur_id


def install_public_scratch(solver, maximum_trajectories):
    if maximum_trajectories != 1:
        raise ValueError('Public actor dispatch must contain exactly one trajectory')
    # <=34 sampled prefix nodes plus100dense decisions; each has<=1326hands.
    capacity = 180_000
    regret = PublicScratch(solver.infostate_size, capacity)
    for trainer in solver.regret_trainers:
        trainer.buffer = regret
    solver.ave_policy_trainer.buffer = PublicScratch(solver.infostate_size, capacity,
                                                    weighted=True)
    # A public prefix supplies bounded independent, legal critic transitions.
    # No circular loss inside the worker: all rows reach the central buffer.
    from unbiased_escher.efficient_replay import CompactCircularBuffer
    for index, member in enumerate(solver.q_value_trainer.members):
        member.buffer = CompactCircularBuffer(
            134 * solver.public_critic_rows, member.input_size, member.state_size,
            member.output_size, device='cpu', seed=solver.feature_replay_seed+300+index)


class CollectionPolicy:
    """Batched *production* regret matching, with bounded per-episode features.

    Collection is synchronous: these model references cannot be fitted until
    the generation is merged. No trainable flags or optimizer state are changed.
    The fallback includes production's signed-regret maximum and tied maxima.
    """
    def __init__(self, solver, *, cache_size=128):
        self.solver, self.cache_size = solver, cache_size
        self.cache = OrderedDict()

    def features(self, pbs):
        key = pbs.public_key
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        view = pbs.public_state().decision_view()
        ids = np.flatnonzero(pbs.valid_hands)
        features = np.stack([self.solver.feature_encoder.information_state(
            state_from_view(replace(view, hole_cards=HANDS[i]))._native, pbs.actor)
            for i in ids])
        features = np.asarray(features, np.float32)
        self.cache[key] = ids, features
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return ids, features

    def __call__(self, pbs):
        ids, features = self.features(pbs)
        trainer = self.solver.regret_trainers[pbs.actor]
        mask = np.zeros(3, np.float32); mask[list(pbs.legal)] = 1
        result = np.zeros((len(HANDS), 3), np.float64)
        for start in range(0, len(ids), 1024):
            rows = slice(start, start+1024)
            x = torch.as_tensor(features[rows], device=trainer.device)
            legal = torch.as_tensor(mask, device=trainer.device).expand(len(x), -1)
            with torch.inference_mode():
                scores = trainer.model(x)
                probabilities = trainer.batched_regret_matching(scores, legal)
            result[ids[rows]] = probabilities.cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite frozen UCV strategy')
        # The public numerical kernel works in float64; avoid float32 summation
        # drift without changing support or the production fallback rule.
        result[ids] /= result[ids].sum(1, keepdims=True)
        self.solver._architecture_stats['public_policy_queries'] += 1
        self.solver._architecture_stats['public_policy_hand_rows'] += len(ids)
        return result


class PublicCollector:
    def __init__(self, solver, traverser, rng):
        self.solver, self.hero, self.rng = solver, int(traverser), rng
        self.game, self.policy = SearchGame(solver.game), CollectionPolicy(solver)
        self.stats = solver._architecture_stats
        self.scale_bb = solver.max_utility/100.

    def record(self, pbs, policy, reach, advantages=None):
        ids, features = self.policy.features(pbs)
        mask = np.zeros(3, np.float32); mask[list(pbs.legal)] = 1
        if pbs.actor == self.hero:
            if advantages is None:
                raise ValueError('A regret row requires current-strategy advantages')
            denominator = compatible_opponent_count(len(pbs.board)) * self.scale_bb
            targets = advantages[ids] / denominator
            self.solver.regret_trainers[self.hero].buffer.add_batch(
                _payload(features, targets, mask, self.solver.num_iteration))
            self.stats['public_regret_rows'] += len(ids)
            self.stats['public_regret_squared_sum'] += float(np.square(targets).sum())
            street = {0: 'preflop', 3: 'flop', 4: 'turn', 5: 'river'}[len(pbs.board)]
            self.stats['public_regret_count_' + street] += len(ids)
            self.stats['public_regret_squared_sum_' + street] += float(np.square(targets).sum())
            mass = blocker_mass(reach[1-self.hero], pbs.board)[ids]
            self.stats['public_opponent_mass_sum_' + street] += float(
                mass.sum()/compatible_opponent_count(len(pbs.board)))
        else:
            weights = reach[pbs.actor, ids]
            keep = weights > 0
            self.stats['public_zero_own_reach_rows'] += int((~keep).sum())
            if keep.any():
                self.solver.ave_policy_trainer.buffer.add_batch(_payload(
                    features[keep], policy[ids[keep]], mask, self.solver.num_iteration,
                    weights[keep]))
                self.stats['public_policy_rows'] += int(keep.sum())
        if len(pbs.board) == 4:
            self.stats['public_turn_rows'] += len(ids)
        elif len(pbs.board) == 5:
            self.stats['public_river_rows'] += len(ids)

    def dense_record(self, target):
        self.record(target.pbs, target.policy, target.factor_reach, target.advantages)
        self.stats['public_dense_decisions'] += 1
        # The early critic bootstraps into later streets. It therefore needs
        # legal later-street experience too, including terminal river actions.
        # These are full-history TD rows, never range-averaged critic labels.
        pbs = target.pbs
        available = [c for c in range(52) if c not in pbs.board]
        states = []
        for _ in range(self.solver.public_critic_rows):
            cards = tuple(map(int, self.rng.choice(available, 4, replace=False)))
            states.append(rebuild_public(self.game, pbs.public_history, pbs.board,
                                         (cards[:2], cards[2:]))._native)
        self.critic_rows(states)

    def baseline(self, pbs, reach, policy):
        """A predictable Monte Carlo control, not a substituted value target.

        Sample opponent holdings uniformly for each hero hand BEFORE choosing
        the public action. Multiply by raw opponent reach; never condition on
        a sampled live opponent. Any error cancels in the UCV residual term.
        """
        hero, solver = self.hero, self.solver
        ids = np.flatnonzero(pbs.valid_hands)
        available = np.asarray([c for c in range(52) if c not in pbs.board])
        out = np.zeros((len(HANDS), 3), np.float64)
        trace_states = []
        for sample in range(solver.public_baseline_hands):
            states, other_ids = [], []
            for hid in ids:
                own = HANDS[hid]
                pool = available[~np.isin(available, own)]
                other = tuple(sorted(map(int, self.rng.choice(pool, 2, replace=False))))
                holes = (own, other) if hero == 0 else (other, own)
                state = rebuild_public(self.game, pbs.public_history, pbs.board, holes)._native
                states.append(state); other_ids.append(HAND_INDEX[other])
            histories = np.stack([solver.feature_encoder.full_state(s) for s in states])
            predictions = np.zeros((len(ids), 3), np.float64)
            members = solver.q_value_trainer.heldout_member_indices()
            for member_id in members:
                member = solver.q_value_trainer.members[member_id]
                for start in range(0, len(ids), 1024):
                    rows = slice(start, start+1024)
                    with torch.inference_mode():
                        predictions[rows] += member.target_model(torch.as_tensor(
                            histories[rows], device=member.device)).cpu().numpy()/len(members)
            predictions *= (1 if hero == 0 else -1) * self.scale_bb
            predictions *= reach[1-hero, other_ids, None]
            if pbs.actor != hero:
                predictions *= policy[other_ids]
            out[ids] += predictions * compatible_opponent_count(len(pbs.board))
            if sample == 0:
                count = min(solver.public_critic_rows, len(ids))
                selected = self.rng.choice(len(ids), count, replace=False)
                trace_states = [states[int(i)] for i in selected]
        out /= solver.public_baseline_hands
        out[:, [a for a in range(3) if a not in pbs.legal]] = 0
        if not np.isfinite(out).all():
            raise FloatingPointError('Nonfinite public control variate')
        return out, trace_states

    def critic_rows(self, states, action=None):
        """Valid fully dealt TD transitions, disjoint from public chance samples."""
        solver = self.solver
        for state in states:
            chosen = int(self.rng.choice(state.legal_actions())) if action is None else action
            child = state.child(chosen)
            while child.is_chance_node():
                actions, probabilities = zip(*child.chance_outcomes())
                child.apply_action(int(self.rng.choice(actions, p=probabilities)))
            solver.q_value_trainer.add_data(
                solver.get_history_tensor(state), chosen, solver.get_history_tensor(child),
                solver.get_infostate_tensor(child) if not child.is_terminal() else None,
                child.legal_actions_mask() if not child.is_terminal() else None,
                child.current_player(), int(child.is_terminal()),
                child.returns()[0]/solver.max_utility)
        self.stats['public_critic_rows'] += len(states)

    def visit(self, pbs, reach):
        self.solver.nodes_touched += 1
        if pbs.phase == 'terminal':
            native = pbs.public_state(self.game)
            # Early terminal nodes are folds only; exact showdown is in core.
            payoff = native.returns()[self.hero]/100.
            return payoff * blocker_mass(reach[1-self.hero], pbs.board)
        if pbs.phase == 'chance':
            count = next_board_count(pbs)
            available = [c for c in range(52) if c not in pbs.board]
            cards = tuple(map(int, self.rng.choice(available, count, replace=False)))
            if count == 3:
                cards = tuple(sorted(cards))
            child = advance_board(pbs, cards, self.game)
            masked = reach * board_mask(child.board)[None, :]
            self.stats['public_chance_draws'] += 1
            return public_chance_importance(len(pbs.board), count) * self.visit(child, masked)
        if len(pbs.board) >= 4:
            self.stats['public_dense_roots'] += 1
            solved = evaluate_public_subtree(pbs, self.policy, reach,
                river_samples=self.solver.public_river_samples, rng=self.rng,
                collect_decisions=False, on_decision=self.dense_record)
            self.stats['public_tree_nodes'] += solved.diagnostics['nodes']
            self.stats['public_chance_draws'] += solved.diagnostics['chance_draws']
            self.solver.nodes_touched += solved.diagnostics['nodes'] - 1
            return solved.root_values[self.hero]
        policy = self.policy(pbs)
        baseline, states = self.baseline(pbs, reach, policy)
        q = 1./len(pbs.legal)
        self.solver._minimum_sample_probability = min(self.solver._minimum_sample_probability, q)
        action = int(self.rng.choice(pbs.legal))
        child_state = pbs.public_state(self.game).child(action)
        child_pbs = PublicBeliefState.from_state(child_state)
        child_reach = reach.copy()
        child_reach[pbs.actor] *= policy[:, action]
        child_value = self.visit(child_pbs, child_reach)
        estimates = sampled_public_action_values(baseline, child_value, action, q)
        value = ((policy * estimates).sum(1) if pbs.actor == self.hero
                 else estimates.sum(1))
        advantages = estimates - value[:, None]
        illegal = [a for a in range(3) if a not in pbs.legal]
        advantages[:, illegal] = 0
        self.record(pbs, policy, reach, advantages)
        self.critic_rows(states, action)
        self.stats['public_sampled_decisions'] += 1
        return value

    def run(self):
        root = self.game.new_initial_state()
        for card in range(4):
            root.apply_action(card)
        pbs = PublicBeliefState.from_state(root)
        result = self.visit(pbs, np.ones((2, len(HANDS)), np.float64))
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite public traversal return')
        return result / (compatible_opponent_count(0) * self.scale_bb)


def collect_public_trajectory(solver, traverser):
    # Independent, reproducible stream from persistent trajectory/worker IDs.
    # No wall-clock seed, uncheckpointed generator or policy prediction cache.
    rng = np.random.default_rng(np.random.SeedSequence([
        solver.feature_replay_seed, solver.num_iteration, solver.episode,
        int(traverser), 121632]))
    started = time.perf_counter()
    result = PublicCollector(solver, traverser, rng).run()
    solver._architecture_stats['public_trajectories'] += 1
    solver._architecture_stats['public_collection_seconds'] += time.perf_counter()-started
    return result
