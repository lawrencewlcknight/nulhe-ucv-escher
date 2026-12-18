"""Broad fixed-proposal public sampling with reusable corrected controls.

Every sampled action retains the UCV residual. The optional complete river
evaluation changes precision, never the current-strategy value definition.
Public inclusion and uniform hand-row thinning are fixed across generations;
their state-specific constants cancel in conditional regret regression and
within-information-set temporal policy averaging.
"""
from collections import OrderedDict
import hashlib
import time

import numpy as np
import torch

from .public_supervision_core import evaluate_public_subtree
from .public_supervision_estimators import compatible_opponent_count, public_chance_importance
from .public_supervision_training import PublicScratch, STAT_KEYS as PUBLIC_STAT_KEYS, _payload
from .public_reuse_features import PublicFeatureCache
from .public_reuse_critic import make_record
from .rebel_public import PublicBeliefState, board_mask, blocker_mass
from .rebel_selfplay import advance_board, next_board_count
from .river_resolving_core import RiverCards
from .search_beliefs import HANDS, HAND_INDEX
from .search_game import SearchGame

STAT_KEYS = PUBLIC_STAT_KEYS + tuple('reuse_'+name for name in (
    'exact_opportunities', 'exact_roots', 'sampled_decisions', 'critic_roots',
    'regret_rows_available', 'policy_rows_available', 'regret_rows_retained',
    'policy_rows_retained', 'baseline_queries', 'baseline_zero_version'))


def install_reuse_scratch(solver, maximum_trajectories):
    if maximum_trajectories != 1:
        raise ValueError('Public reuse actors dispatch one complete trajectory')
    # At most 34 sampled prefix decisions plus ten complete river decisions.
    capacity = 134 * solver.public_reuse_hand_rows
    regret = PublicScratch(solver.infostate_size, capacity)
    for trainer in solver.regret_trainers:
        trainer.buffer = regret
    solver.ave_policy_trainer.buffer = PublicScratch(
        solver.infostate_size, capacity, weighted=True)


class ReusePolicy:
    def __init__(self, solver):
        self.solver = solver
        if not hasattr(solver, '_public_reuse_feature_cache'):
            solver._public_reuse_feature_cache = PublicFeatureCache(solver.feature_encoder)
        self.encoder = solver._public_reuse_feature_cache
        self.cache = OrderedDict()

    def features(self, pbs):
        return self.encoder.features(pbs)

    def many_policies(self, pbss):
        """Batch public decisions by actor while preserving native hand order."""
        missing = {pbs.public_key: pbs for pbs in pbss if pbs.public_key not in self.cache}
        for actor in (0, 1):
            nodes = [pbs for pbs in missing.values() if pbs.actor == actor]
            if not nodes:
                continue
            encoded = [self.features(pbs) for pbs in nodes]
            features = np.concatenate([row[1] for row in encoded])
            masks = np.concatenate([np.broadcast_to(np.isin(np.arange(3), pbs.legal),
                (len(ids), 3)) for pbs, (ids, _) in zip(nodes, encoded)])
            trainer = self.solver.regret_trainers[actor]
            probabilities = []
            for start in range(0, len(features), 4096):
                with torch.inference_mode():
                    x = torch.as_tensor(features[start:start+4096], device=trainer.device)
                    mask = torch.as_tensor(masks[start:start+4096], device=trainer.device)
                    probabilities.append(trainer.batched_regret_matching(trainer.model(x), mask).cpu().numpy())
            probabilities = np.concatenate(probabilities).astype(np.float64)
            offset = 0
            for pbs, (ids, _) in zip(nodes, encoded):
                result = np.zeros((len(HANDS), 3))
                result[ids] = probabilities[offset:offset+len(ids)]
                result[ids] /= result[ids].sum(1, keepdims=True)
                if not np.isfinite(result).all():
                    raise FloatingPointError('Nonfinite public reuse strategy')
                self.cache[pbs.public_key] = result
                offset += len(ids)
                self.solver._architecture_stats['public_policy_queries'] += 1
                self.solver._architecture_stats['public_policy_hand_rows'] += len(ids)
        result = [self.cache[pbs.public_key] for pbs in pbss]
        while len(self.cache) > 128:
            self.cache.popitem(last=False)
        return result

    def __call__(self, pbs):
        return self.many_policies([pbs])[0]


class ReuseCollector:
    def __init__(self, solver, traverser, *, action_rng=None):
        self.solver, self.hero = solver, int(traverser)
        identity = [solver.feature_replay_seed, solver.num_iteration, solver.episode, self.hero, 121832]
        streams = np.random.SeedSequence(identity).spawn(4)
        self.rng = np.random.default_rng(streams[0]) if action_rng is None else action_rng
        self.row_rng = np.random.default_rng(streams[1])
        self.root_rng = np.random.default_rng(streams[2])
        self.exact_rng = np.random.default_rng(streams[3])
        self.game, self.policy = SearchGame(solver.game), ReusePolicy(solver)
        self.stats = solver._architecture_stats
        self.scale_bb = solver.max_utility / 100.
        self.generation = 2*(solver.num_iteration-1) + self.hero
        self.river_coin_used = False
        self.root_candidates, self.root_seen = {}, {}
        self.kernels = {}

    def critic_record(self, pbs, policy, reach, action_values, exact):
        # One uniformly selected public decision per street per trajectory.
        # This prevents an expanded subtree from monopolising root replay.
        street = pbs.street
        self.root_seen[street] = self.root_seen.get(street, 0)+1
        if self.root_rng.integers(self.root_seen[street]) != 0:
            return
        key = hashlib.sha256(repr((self.generation, self.solver.episode, pbs.public_key)).encode()).hexdigest()
        self.root_candidates[street] = make_record(pbs, policy, reach, action_values,
            self.scale_bb, self.generation, key, exact)

    def record(self, pbs, policy, reach, action_values, *, exact=False):
        ids, features = self.policy.features(pbs)
        count = min(self.solver.public_reuse_hand_rows, len(ids))
        selected = self.row_rng.choice(len(ids), count, replace=False)
        chosen = ids[selected]
        mask = np.isin(np.arange(3), pbs.legal).astype(np.float32)
        if pbs.actor == self.hero:
            q = action_values[self.hero]
            values = (policy*q).sum(1)
            advantages = (q-values[:, None])*mask
            denominator = compatible_opponent_count(len(pbs.board))*self.scale_bb
            unscaled = advantages[chosen]/denominator
            target = unscaled*self.solver.regret_street_scales[pbs.street]
            self.solver.regret_trainers[self.hero].buffer.add_batch(
                _payload(features[selected], target, mask, self.solver.num_iteration))
            street = ('preflop','flop','turn','river')[pbs.street]
            self.stats['public_regret_count_'+street] += count
            self.stats['public_regret_squared_sum_'+street] += float(np.square(unscaled).sum())
            self.stats['public_opponent_mass_sum_'+street] += float(
                blocker_mass(reach[1-self.hero], pbs.board)[chosen].sum()/compatible_opponent_count(len(pbs.board)))
            self.stats['public_regret_squared_sum'] += float(np.square(unscaled).sum())
            self.stats['public_regret_rows'] += count
            self.stats['reuse_regret_rows_available'] += len(ids)
            self.stats['reuse_regret_rows_retained'] += count
        else:
            weights = reach[pbs.actor, chosen]
            keep = weights > 0
            self.stats['public_zero_own_reach_rows'] += int((~keep).sum())
            if keep.any():
                self.solver.ave_policy_trainer.buffer.add_batch(_payload(
                    features[selected[keep]], policy[chosen[keep]], mask,
                    self.solver.num_iteration, weights[keep]))
            self.stats['public_policy_rows'] += int(keep.sum())
            self.stats['reuse_policy_rows_available'] += len(ids)
            self.stats['reuse_policy_rows_retained'] += int(keep.sum())
        if pbs.street in (2,3):
            self.stats['public_'+('turn' if pbs.street == 2 else 'river')+'_rows'] += count
        self.critic_record(pbs, policy, reach, action_values, exact)

    def terminal(self, pbs, reach):
        state = pbs.public_state(self.game)
        result = np.zeros((2,len(HANDS)))
        # At a fold, native returns do not depend on dummy private cards.
        if pbs.public_history[-1] == -1.:
            for player in (0,1):
                result[player] = state.returns()[player]/100.*blocker_mass(reach[1-player], pbs.board)
        else:
            if len(pbs.board) != 5:
                raise ValueError('Non-river showdown')
            if pbs.board not in self.kernels:
                cards = RiverCards(pbs.board)
                self.kernels[pbs.board] = cards, np.asarray([HAND_INDEX[tuple(h)] for h in cards.hands])
            cards, ids = self.kernels[pbs.board]
            spent = state._spent()
            if spent[0] != spent[1]:
                raise ValueError('Unmatched showdown contributions')
            for player in (0,1):
                result[player,ids] = spent[0]/100.*cards.showdown(reach[1-player,ids])
        return result

    def visit(self, pbs, reach):
        self.solver.nodes_touched += 1
        if pbs.phase == 'terminal':
            return self.terminal(pbs, reach)
        if pbs.phase == 'chance':
            count = next_board_count(pbs)
            available = [c for c in range(52) if c not in pbs.board]
            cards = tuple(map(int,self.rng.choice(available,count,replace=False)))
            if count == 3:
                cards = tuple(sorted(cards))
            child = advance_board(pbs,cards,self.game)
            self.stats['public_chance_draws'] += 1
            return public_chance_importance(len(pbs.board),count)*self.visit(
                child,reach*board_mask(child.board)[None,:])
        if len(pbs.board) == 5 and not self.river_coin_used:
            self.river_coin_used = True
            self.stats['reuse_exact_opportunities'] += 1
            if self.exact_rng.random() < self.solver.public_reuse_exact_probability:
                self.stats['reuse_exact_roots'] += 1
                self.stats['public_dense_roots'] += 1
                def record(target):
                    self.record(target.pbs,target.policy,target.factor_reach,
                                target.all_action_values,exact=True)
                    self.stats['public_dense_decisions'] += 1
                solved = evaluate_public_subtree(pbs,self.policy,reach,
                    collect_decisions=False,on_decision=record)
                self.solver.nodes_touched += solved.diagnostics['nodes']-1
                self.stats['public_tree_nodes'] += solved.diagnostics['nodes']
                return solved.root_values
        policy = self.policy(pbs)
        baseline = self.solver.range_critic.raw_values(pbs,policy,reach,self.scale_bb)
        self.stats['reuse_baseline_queries'] += 1
        if self.solver.range_critic.version == 0:
            self.stats['reuse_baseline_zero_version'] += 1
        # Folds have exact payoffs and need no learned baseline.
        if 0 in pbs.legal:
            state = pbs.public_state(self.game).child(0)
            folded = PublicBeliefState.from_state(state)
            next_reach = reach.copy(); next_reach[pbs.actor] *= policy[:,0]
            baseline[:,:,0] = self.terminal(folded,next_reach)
        q = 1./len(pbs.legal)
        self.solver._minimum_sample_probability = min(self.solver._minimum_sample_probability,q)
        action = int(self.rng.choice(pbs.legal))
        child = PublicBeliefState.from_state(pbs.public_state(self.game).child(action))
        next_reach = reach.copy(); next_reach[pbs.actor] *= policy[:,action]
        child_value = self.visit(child,next_reach)
        estimates = baseline.copy()
        estimates[:,:,action] += (child_value-baseline[:,:,action])/q
        estimates[:,:,[a for a in range(3) if a not in pbs.legal]] = 0
        self.record(pbs,policy,reach,estimates)
        result = np.zeros_like(child_value)
        result[pbs.actor] = (policy*estimates[pbs.actor]).sum(1)
        result[1-pbs.actor] = estimates[1-pbs.actor].sum(1)
        self.stats['public_sampled_decisions'] += 1
        self.stats['reuse_sampled_decisions'] += 1
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite corrected public continuation')
        return result

    def run(self):
        root = self.game.new_initial_state()
        for card in range(4):
            root.apply_action(card)
        result = self.visit(PublicBeliefState.from_state(root),np.ones((2,len(HANDS))))
        records = [self.root_candidates[s] for s in sorted(self.root_candidates)]
        self.stats['reuse_critic_roots'] += len(records)
        # Actors append complete records for ordered driver merging; the serial
        # learner inserts them immediately but does not fit until the iteration ends.
        if hasattr(self.solver,'_public_reuse_records'):
            self.solver._public_reuse_records.extend(records)
        else:
            self.solver.range_critic.add_records(records)
        return result[self.hero]/(compatible_opponent_count(0)*self.scale_bb)


def collect_reuse_trajectory(solver,traverser):
    started = time.perf_counter()
    result = ReuseCollector(solver,traverser).run()
    solver._architecture_stats['public_trajectories'] += 1
    solver._architecture_stats['public_collection_seconds'] += time.perf_counter()-started
    return result
