"""Full-width DCFR on a finite preflop tree with fixed continuation matrices."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import time

import numpy as np

from .combined_oracle import CombinedOracle
from .search_beliefs import HAND_ARRAY, native_from_code
from .range_dcfr_search import blueprint_matrix

N = 169
SEED = 36827121
MAX_BB = 24
PHASES = ((3000, 10000), (3000, 20000), (4000, 70000))
TEACHERS = 128
BOARDS = 4
SHOWDOWNS = 4096


def _labels():
    # Identical 22..AA / suited / offsuit indexing to P368 hand_buckets.
    ranks = HAND_ARRAY // 4
    high, low = ranks.max(1), ranks.min(1)
    suited = HAND_ARRAY[:, 0] % 4 == HAND_ARRAY[:, 1] % 4
    return np.where(high == low, high, 13 + high*(high-1)//2 + low + 78*~suited).astype(int)


LABELS = _labels()
LABELS.flags.writeable = False
RANKS = "23456789TJQKA"


def check(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Offline preflop work budget exhausted")


@lru_cache(maxsize=1)
def deals():
    """Joint chance weights and exact compatible hole-card tuples per class pair."""
    masks = (np.int64(1) << HAND_ARRAY.astype(np.int64)).sum(axis=1)
    left, right = np.nonzero((masks[:, None] & masks[None, :]) == 0)
    cells = LABELS[left]*N + LABELS[right]
    counts = np.bincount(cells, minlength=N*N)
    if counts.sum() != 1326*1225 or not counts.min():
        raise ArithmeticError("Invalid private deal counts")
    cards = np.column_stack((HAND_ARRAY[left], HAND_ARRAY[right])).astype('i2')
    result = (counts.reshape(N, N)/counts.sum(), np.cumsum(counts)-counts, counts, cards[cells.argsort()])
    for array in result:
        array.flags.writeable = False
    return result


def draw_holes(cells, rng):
    _, starts, counts, cards = deals()
    return cards[starts[cells] + rng.integers(counts[cells])]


def class_name(label):
    i = np.flatnonzero(LABELS == label)[0]
    a, b = HAND_ARRAY[i] // 4
    return RANKS[b]+RANKS[a]+("" if a == b else "s" if label < 91 else "o")


@dataclass
class Node:
    path: tuple
    depth: int
    actor: int = -1
    view: object = None
    actions: tuple = ()
    children: tuple = ()
    kind: str = "decision"
    bb: float = 0.


class Tree:
    def __init__(self, game):
        state = game.new_initial_state()
        for card in range(4):
            state.apply_native_action(card)
        self.nodes = []

        def visit(s, path):
            idx = len(self.nodes)
            node = Node(path, len(path))
            self.nodes.append(node)
            if s.is_terminal():
                node.kind, node.bb = "fold", float(s.returns()[0])/100
            elif s.is_chance_node():
                a, b = s._spent()
                if a != b:
                    raise ValueError("Unequal preflop contributions")
                node.kind = "flop"
                node.bb = a/100
            else:
                v = s.decision_view()
                node.actor, node.view = v.actor, v
                node.actions = tuple(s.legal_actions())
                node.children = tuple(visit(s.child(i), path+(i,)) for i in node.actions)
            return idx

        visit(state, ())
        for kind in ("decision", "flop", "fold"):
            setattr(self, kind, np.array([i for i, n in enumerate(self.nodes) if n.kind == kind]))
        if tuple(map(len, (self.decision, self.flop, self.fold))) != (8, 7, 7):
            raise ValueError("Unexpected preflop topology")
        self.lookup = {self.nodes[i].path: j for j, i in enumerate(self.decision)}
        self.paths = [self.nodes[i].path for i in self.flop]
        self.actors = np.array([self.nodes[i].actor for i in self.decision])
        self.mask = np.zeros((len(self.decision), 3), bool)
        for j, i in enumerate(self.decision):
            self.mask[j, list(self.nodes[i].actions)] = True
        self.joint = deals()[0]
        self.fold_value = np.array([self.nodes[i].bb for i in self.fold])
        self.flop_bb = np.array([self.nodes[i].bb for i in self.flop])
        self.shape = (len(self.decision), N, 3)
        self.layers = []
        for depth in range(max(n.depth for n in self.nodes)):
            ids = np.array([j for j, i in enumerate(self.decision) if self.nodes[i].depth == depth])
            parents = self.decision[ids]
            actor = self.actors[ids[0]]
            if not np.all(self.actors[ids] == actor):
                raise ValueError("Expected alternating preflop turns")
            row, actions = np.nonzero(self.mask[ids])
            edges = np.array([child for p in parents for child in self.nodes[p].children])
            self.layers.append((actor, ids, parents, row, actions, edges))

    def validate(self, profile):
        if (profile.shape != self.shape or not np.isfinite(profile).all() or profile.min() < 0
                or np.any(profile.transpose(0, 2, 1)[~self.mask])
                or not np.allclose(profile.sum(-1), 1., rtol=0, atol=1e-7)):
            raise ValueError("Invalid preflop policy")

    def blueprint(self, policy):
        oracle = CombinedOracle(policy, 50000)
        full = np.empty(self.shape)
        for j, i in enumerate(self.decision):
            rows = blueprint_matrix(self.nodes[i].view, oracle)
            for a in range(3):
                full[j, :, a] = np.bincount(LABELS, weights=rows[:, a])/np.bincount(LABELS)
        self.validate(full)
        return full

    def rows(self, view, policy):
        """Expand the saved strategy into the committed 1,326-hand distribution."""
        if view.street != 0 or view.board_cards:
            raise ValueError("Preflop lookup outside preflop")
        path = tuple(native_from_code(c) for c in view.public_history if c)
        i = self.lookup[path]
        if self.actors[i] != view.actor or not np.array_equal(self.mask[i], view.legal_mask):
            raise ValueError("Preflop lookup does not match public state")
        legal = self.nodes[self.decision[i]].actions
        return {h: {a: float(row[a]) for a in legal} for h, row in enumerate(policy[i, LABELS])}

    def reaches(self, profile):
        reach = np.ones((len(self.nodes), 2, N))
        for actor, ids, parents, row, actions, edges in self.layers:
            reach[edges] = reach[parents[row]]
            reach[edges, actor] *= profile[ids[row], :, actions]
        return reach

    def save(self, path, profile):
        self.validate(profile)
        np.savez(path, version=1, paths=json.dumps(list(self.lookup)), labels=LABELS, policy=profile)

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            if (int(data["version"]) != 1 or not np.array_equal(data["labels"], LABELS)
                    or json.loads(str(data["paths"])) != [list(p) for p in self.lookup]):
                raise ValueError("Preflop artifact version, classes or tree changed")
            policy = data["policy"]
        self.validate(policy)
        policy.flags.writeable = False
        return policy


class GameValues:
    """Each leaf has one zero-sum payoff for every compatible class pair."""

    def __init__(self, tree, flop):
        # Units are net big blinds for seat zero, conditional on reaching
        # this exact prefix. A capped hand can invest at most 4+4+8+8 bb.
        flop = np.asarray(flop, dtype=np.float64)
        if (flop.shape != (len(tree.flop), N, N) or not np.isfinite(flop).all()
                or np.abs(flop).max() > MAX_BB+1e-8):
            raise ValueError("Invalid conditional preflop payoffs")
        self.tree = tree
        self.flop = flop*tree.joint

    def walk(self, profile, *, best=False):
        """Simultaneous counterfactual values. Maximise only after integrating rival cards."""
        t = self.tree
        r = t.reaches(profile)
        v = np.zeros_like(r)
        q = np.zeros_like(profile)
        for seat, sign in enumerate((1, -1)):
            other = r[:, 1-seat]
            joint = t.joint if seat == 0 else t.joint.T
            v[t.fold, seat] = sign*t.fold_value[:, None]*np.einsum('ij,bj->bi', joint, other[t.fold])
            v[t.flop, seat] = sign*np.einsum('bij,bj->bi' if seat == 0 else 'bij,bi->bj',
                                           self.flop, other[t.flop])
        for actor, ids, parents, row, actions, edges in reversed(t.layers):
            q[ids[row], :, actions] = v[edges, actor]
            if best:
                v[parents, actor] = np.where(t.mask[ids, None], q[ids], -np.inf).max(-1)
            else:
                v[parents, actor] = (q[ids]*profile[ids]).sum(-1)
            first = np.r_[0, np.flatnonzero(np.diff(row))+1]
            v[parents, 1-actor] = np.add.reduceat(v[edges, 1-actor], first, axis=0)
        return r, v, q

    def audit(self, profile):
        self.tree.validate(profile)
        _, v, _ = self.walk(profile)
        _, br, _ = self.walk(profile, best=True)
        values, response = v[0].sum(1), br[0].sum(1)
        if (abs(values.sum()) > 1e-7 or (response < values-1e-7).any()
                or not np.isfinite(response).all()):
            raise ArithmeticError("Inconsistent zero-sum or best-response evaluation")
        return dict(ev_bb=values.tolist(), best_response_bb=response.tolist(),
                    nashconv_bb=max(0., float(response.sum())))


def solve(values, initial, minimum, maximum, deadline, *, interval=1000, on_check=None):
    """Full simultaneous DCFR (1.5, 0, 2). Reset regrets when payoffs change."""
    if not 1 <= minimum <= maximum or interval <= 0:
        raise ValueError("Invalid DCFR budget")
    t = values.tree
    initial = np.asarray(initial, dtype=np.float64)
    t.validate(initial)
    regret = np.zeros_like(initial)
    average = np.zeros_like(initial)
    profile = initial.copy()
    previous, checks = initial, []
    for step in range(1, maximum+1):
        if step % 16 == 1:
            check(deadline)
        r, v, q = values.walk(profile)
        old = float(step-1)**1.5
        regret *= np.where(regret > 0, old/(old+1), .5)
        regret += (q-v[t.decision, t.actors, :, None])*t.mask[:, None]
        average *= ((step-1)/step)**2
        average += profile*r[t.decision, t.actors, :, None]
        positive = np.maximum(regret, 0)
        normalizer = positive.sum(-1, keepdims=True)
        profile = np.divide(positive, normalizer, out=initial.copy(), where=normalizer > 0)
        if step % interval == 0 or step == maximum:
            mass = average.sum(-1, keepdims=True)
            policy = np.divide(average, mass, out=initial.copy(), where=mass > 0)
            reach = t.reaches(policy)
            marginal = reach[t.decision, t.actors] * (reach[t.decision, 1-t.actors] @ t.joint)
            tv = float((np.abs(previous-policy).sum(-1)*marginal).sum()/(2*marginal.sum()))
            record = dict(iterations=step, reach_weighted_tv=tv, **values.audit(policy))
            checks.append(record)
            if on_check:
                on_check(record)
            previous = policy
            if step >= minimum and tv <= .002 and record["nashconv_bb"] <= .002:
                break
    return policy, checks
