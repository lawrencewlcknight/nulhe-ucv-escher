"""Playable river wrapper: public solve, private-hand lookup, blueprint fallback."""
from collections import OrderedDict
from itertools import combinations
import json
from pathlib import Path
import time
import numpy as np

from .checkpointing import LoadedHULHEPolicy,sha256_file
from .game import load_hulhe_game
from .position_investigation.common import visible_position
from .residual_moment_protocol import PIN
from .river_resolving_core import RiverCards,river_tree,solve,certify,UnsupportedRange
from .strategic_audit.library import build_state,digest


class ResolveTimeout(Exception):pass


def river_public(state):
    position=visible_position(state)
    if len(position['board'])!=5:raise ValueError('Not a river decision')
    return dict(board=position['board'],actions=position['actions'][:3]+[[]])


def load_blueprint(path,smoke=False):
    if not smoke and sha256_file(path)!=PIN['policy_sha256']:raise ValueError('Pinned standard P128 policy required')
    return LoadedHULHEPolicy(load_hulhe_game(),Path(path))


def load_resolver(manifest,policy):
    """Reload the selected inference recipe with verified original neural weights."""
    from .river_resolving_protocol import PROTOCOL
    recipe=json.loads(Path(manifest).read_text())
    if recipe['protocol']!=PROTOCOL or sha256_file(policy)!=recipe['source_sha256']:
        raise ValueError('Resolver recipe/source mismatch')
    return RiverResolvedPolicy(load_blueprint(policy),iterations=recipe['iterations'],
        max_seconds=recipe['max_solve_seconds'])


class BlueprintTables:
    """Small public-prefix cache; keys contain no player's actual hole cards."""
    def __init__(self,policy,capacity=128):
        self.policy=policy;self.capacity=capacity;self.cache=OrderedDict()

    def table(self,public,check=lambda:None):
        key=digest(public)
        if key in self.cache:
            self.cache.move_to_end(key);return self.cache[key]
        board=list(public['board']);actions=[list(a) for a in public['actions']]
        actor=(0 if len(actions)==1 else 1)^(len(actions[-1])%2)
        hands=list(combinations([c for c in range(52) if c not in board],2));rows=[]
        for start in range(0,len(hands),128):
            check();states=[build_state(dict(board=board,actions=actions,hero=actor,hole=list(h)))[0] for h in hands[start:start+128]]
            # Match the deployed blueprint's singleton inference and subsequent
            # probability normalisation exactly. Batched GEMMs can introduce
            # rounding differences in the very bounds being protected.
            probabilities=[self.policy.action_probabilities(s) for s in states]
            probability=np.array([[p.get(a,0.) for a in range(3)] for p in probabilities])
            if not np.isfinite(probability).all():raise FloatingPointError('Nonfinite blueprint policy')
            rows.append(probability/probability.sum(1,keepdims=True))
        result=(np.concatenate(rows),{h:i for i,h in enumerate(hands)})
        self.cache[key]=result
        while len(self.cache)>self.capacity:self.cache.popitem(last=False)
        return result

    def subset(self,public,hands,check=lambda:None):
        probability,lookup=self.table(public,check)
        return probability[[lookup[tuple(h)] for h in hands]]


def prefix_reach(public,tables,hands,hero,check=lambda:None):
    """Own action reach only; future board cards are NOT exposed to the model."""
    log_reach=np.zeros(len(hands))
    for street,actions in enumerate(public['actions'][:3]):
        board=public['board'][:(0,3,4)[street]]
        for i,action in enumerate(actions):
            actor=(0 if street==0 else 1)^(i%2)
            if actor!=hero:continue  # Counterfactual reach excludes opponent actions.
            prefix=dict(board=board,actions=public['actions'][:street]+[actions[:i]])
            p=tables.subset(prefix,hands,check)[:,action]
            with np.errstate(divide='ignore'):log_reach+=np.log(p)
    finite=np.isfinite(log_reach)
    if not finite.any():raise UnsupportedRange('Public prefix has zero own reach')
    reach=np.zeros(len(hands));reach[finite]=np.exp(log_reach[finite]-log_reach[finite].max())
    reach/=reach.sum()
    return reach


def prepare_public(public,tables,hero,check=lambda:None):
    """All board-compatible holes, not the hands compatible with our actual hole."""
    cards=RiverCards(public['board']);root,nodes=river_tree(public)
    reach=prefix_reach(public,tables,cards.hands,hero,check)
    blueprint={}
    for node in nodes.values():
        check()
        if not node.terminal:
            blueprint[node.path]=tables.subset(dict(board=public['board'],actions=public['actions'][:3]+[list(node.path)]),cards.hands,check)
    return cards,root,nodes,blueprint,reach


def resolve(public,tables,hero,budgets=(128,512,2048),*,max_seconds=60.,check=lambda:None):
    tick=time.monotonic();cpu=time.process_time();deadline=tick+max_seconds
    def bounded():
        check()  # A whole-experiment timeout must not be turned into a fallback.
        if time.monotonic()>=deadline:raise ResolveTimeout('Per-public-solve inference limit')
    record=dict(public=public,hero=hero,budgets=list(budgets),results={})
    try:
        cards,root,nodes,blueprint,reach=prepare_public(public,tables,hero,bounded)
        prepared=time.monotonic()
        candidates=solve(cards,root,nodes,blueprint,hero,reach,budgets,bounded)
        accepted={}
        for budget in sorted(candidates):
            accepted[budget],certificate=certify(cards,root,blueprint,candidates[budget],hero,reach,check=bounded)
            # Descriptive gain against the original opponent, weighting by its
            # own blueprint prefix is computed by the experiment, not selection
            # of a strategy at the actual dealt private hand.
            record['results'][str(budget)]=certificate
        record.update(status='RESOLVED',hands_per_player=len(cards.hands),public_nodes=len(nodes),
            prepare_seconds=prepared-tick,solve_seconds=time.monotonic()-prepared)
        return dict(cards=cards,root=root,nodes=nodes,blueprint=blueprint,reach=reach,strategies=accepted,report=record)
    except ResolveTimeout as exc:
        record.update(status='BLUEPRINT_TIMEOUT',reason=str(exc))
        return dict(report=record,strategies={})
    except UnsupportedRange as exc:
        record.update(status='BLUEPRINT_UNSUPPORTED_RANGE',reason=str(exc))
        return dict(report=record,strategies={})
    finally:
        record.update(wall_seconds=time.monotonic()-tick,cpu_seconds=time.process_time()-cpu)


class RiverResolvedPolicy:
    """API-compatible deployment wrapper; one solve at river entry, never nested.

    Use one instance per sequential hand stream. The public strategy is cached
    for both seats separately and reused at every later river node. The actual
    private hand is consulted only after solving.
    """
    def __init__(self,blueprint,iterations=512,max_seconds=60.,cache_size=8,check=lambda:None):
        if iterations<1 or max_seconds<=0:raise ValueError('Positive solve budgets required')
        self.blueprint=blueprint;self.tables=BlueprintTables(blueprint);self.iterations=iterations
        self.max_seconds=max_seconds;self.cache_size=cache_size;self.check=check
        self.cache=OrderedDict();self.records=[]

    def public_solution(self,public,hero):
        key=digest([public,hero,self.iterations])
        if key in self.cache:self.cache.move_to_end(key);return self.cache[key]
        solved=resolve(public,self.tables,hero,(self.iterations,),max_seconds=self.max_seconds,check=self.check)
        self.cache[key]=solved;self.records.append(solved['report'])
        # Detailed solve reports are diagnostic, never an unbounded hand log.
        if len(self.records)>256:del self.records[:-256]
        while len(self.cache)>self.cache_size:self.cache.popitem(last=False)
        return solved

    def action_probabilities(self,state,player_id=None):
        hero=state.current_player()
        if player_id is not None and int(player_id)!=hero:raise ValueError('Policy queries must belong to the acting player')
        position=visible_position(state)
        if len(position['board'])<5:return self.blueprint.action_probabilities(state,hero)
        solved=self.public_solution(river_public(state),hero)
        if not solved['strategies']:return self.blueprint.action_probabilities(state,hero)
        hand=solved['cards'].lookup[tuple(sorted(position['hole']))]
        p=solved['strategies'][self.iterations][tuple(position['actions'][-1])][hand]
        return {a:float(p[a]) for a in state.legal_actions()}
