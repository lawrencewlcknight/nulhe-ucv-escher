"""Read-only historical position reservoir and native, frozen-strategy collection."""
from hashlib import blake2b
from pathlib import Path
import time

import numpy as np
import torch

from .forgetting_protocol import SEED
from .policy_replay_artifacts import load_policy_replay
from .residual_moment_runtime import load_runtime
from .supervision_positions import encounters
from .supervision_runtime import conditional_ranges, exact_river_q
from .strategic_audit.library import build_state, canonical_board, digest
from .strategic_audit.engine import RiverSpace
from .target_precision_runtime import small_subtree


def key(x, mask):
    row = np.concatenate((x, mask)).astype('<f4')
    row[row == 0] = 0  # Canonicalise signed zero.
    return blake2b(row.tobytes(), digest_size=16, person=b'hulhe-forget-v1').hexdigest()


def partition(k):
    bucket = int(k[:8], 16) % 10
    return 'validation' if bucket == 0 else 'assessment' if bucket == 1 else 'train'


def describe(x, masks, encoder):
    pc, sc = encoder.replay_context_columns()
    return dict(keys=np.asarray([key(a,b) for a,b in zip(x,masks)], dtype='U32'),
                player=x[:,pc].argmax(1), street=x[:,sc].argmax(1))


def historical_panel(state, encoder, quota, anchor_cap, check=lambda:None):
    """Uniform row reservoir within each seat/street; deduplicate AFTER sampling.

    Repetition counts describe this sampled retained replay, not lifetime visits.
    Only features/masks are retained; old policy labels/increments are not used.
    """
    buffer, _, _ = load_policy_replay(state)
    rng = np.random.default_rng(SEED)
    pc,sc = encoder.replay_context_columns()
    reservoirs = {(p,s):(np.empty(0), np.empty(0,dtype=np.int64)) for p in range(2) for s in range(4)}
    totals = {cell:0 for cell in reservoirs}
    for start in range(0,buffer.buffer_size,8192):
        check(); x=buffer.infostate_buf[start:start+8192]
        player,street=x[:,pc].argmax(1),x[:,sc].argmax(1)
        priority=rng.random(len(x))
        for cell,(old,ids) in reservoirs.items():
            idx=np.flatnonzero((player==cell[0]) & (street==cell[1]));totals[cell]+=len(idx)
            scores=np.r_[old,priority[idx]]; indices=np.r_[ids,start+idx]
            chosen=np.argsort(scores,kind='stable')[:quota]
            reservoirs[cell]=(scores[chosen],indices[chosen])
    ids=np.concatenate([v[1] for v in reservoirs.values()])
    x=np.array(buffer.infostate_buf[ids]);masks=np.array(buffer.q_value_mask_buf[ids])
    info=describe(x,masks,encoder)
    unique,first,counts=np.unique(info['keys'],return_index=True,return_counts=True)
    panel=dict(x=x[first],masks=masks[first],keys=unique,counts=counts,
               player=info['player'][first],street=info['street'][first])
    panel['partition']=np.array([partition(k) for k in unique])
    anchor=np.zeros(len(unique),dtype=bool)
    for p,s in reservoirs:
        candidates=np.flatnonzero((panel['player']==p)&(panel['street']==s)&(panel['partition']=='train'))
        anchor[candidates[:anchor_cap]]=True
    panel['anchor']=anchor
    report=dict(retained_rows=buffer.buffer_size, sampled_rows=len(ids), unique_positions=len(unique),
        anchors=int(anchor.sum()), stratified_row_reservoir=True,
        strata=[dict(player=p,street=s,retained_rows=totals[p,s],sampled_rows=len(reservoirs[p,s][1]),
            unique_positions=int(((panel['player']==p)&(panel['street']==s)).sum())) for p,s in reservoirs])
    return panel,report


_RUNTIME=None
_ERROR=None
_DEADLINE=None


def initialise(state, policy, smoke, deadline):
    global _RUNTIME,_ERROR,_DEADLINE
    _ERROR=None;_DEADLINE=deadline
    try:
        torch.set_num_threads(1)
        _RUNTIME=load_runtime(Path(state),Path(policy),smoke=smoke)
    except Exception as exc:
        _ERROR=repr(exc)  # Report once instead of endlessly respawning Pool workers.


def check_worker():
    if _ERROR:raise RuntimeError(_ERROR)
    if time.monotonic()>=_DEADLINE:raise TimeoutError('Forgetting data stage exceeded budget')


def collect(runtime, player, count, seed, check=lambda:None):
    """Use the actual production DFS/estimator; replace only replay sinks.

    Restore Python hooks and NumPy RNG even on failure. No collection-time learner
    changes, extra hidden cards, historical regret labels, or reservoir eviction.
    """
    solver=runtime.solver; rows=[]; saved_rng=np.random.get_state(); hooks=[]
    def replace(obj,name,value):
        hooks.append((obj,name,getattr(obj,name)));setattr(obj,name,value)
    def ignore(*args,**kwargs):pass
    native=solver.dfs
    def dfs(*args,**kwargs):check();return native(*args,**kwargs)
    replace(solver,'dfs',dfs)
    replace(solver.q_value_trainer,'add_data',ignore)
    replace(solver.ave_policy_trainer,'add_data',ignore)
    replace(solver.calibration_trainer,'add',ignore)
    def add(x,increment,mask,iteration):
        rows.append((np.array(x,dtype=np.float32),np.array(increment,dtype=np.float32),np.array(mask,dtype=np.float32)))
    replace(solver.regret_trainers[player],'add_data',add)
    try:
        np.random.seed(seed)
        for episode in range(count):
            check();solver.q_value_trainer.active_fold=episode%2
            solver.dfs(solver.skip_chance_state(solver.game.new_initial_state()),player)
    finally:
        for obj,name,value in reversed(hooks):setattr(obj,name,value)
        np.random.set_state(saved_rng)
    if not rows:raise ValueError('No regret rows collected')
    x,increment,masks=map(np.stack,zip(*rows))
    return dict(x=x,increment=increment,masks=masks,**describe(x,masks,runtime.encoder))


def collection_task(task):
    stage,player,chunk,count,output=task;check_worker();tick=time.process_time()
    seed=int(np.random.SeedSequence([SEED,stage,player,chunk]).generate_state(1)[0])
    data=collect(_RUNTIME,player,count,seed,check_worker)
    path=Path(output)/f'fresh-{stage}-{player}-{chunk}.npz';np.savez_compressed(path,**data)
    return dict(stage=stage,player=player,chunk=chunk,rows=len(data['x']),trajectories=count,
                cpu_seconds=time.process_time()-tick,path=str(path))


def encounter_task(task):
    check_worker();start,count=task
    return encounters(_RUNTIME,SEED*10000+start,count,check=check_worker)


def river_panel(runtime, rows, quota, check=lambda:None):
    """Outcome-blind selection, at most one position per canonical board."""
    selected=[];seen=set();counts=dict(validation=0,assessment=0)
    for pos in sorted(rows,key=lambda p:p['priority']):
        check()
        if len(pos['board'])!=5:continue
        board=canonical_board(pos['board'])
        if board in seen:continue
        state,_=build_state(pos);x=runtime.encoder.information_state(state)
        k=key(x,state.legal_actions_mask());part=partition(k)
        if part not in counts or counts[part]>=quota:continue
        bounded,nodes=small_subtree(state,check=check)
        if not bounded:continue
        seen.add(board);counts[part]+=1
        selected.append(dict(pos,partition=part,key=k,subtree_nodes=nodes,id='river-'+k))
    return selected


def reference_task(pos):
    check_worker();runtime=_RUNTIME;tick=time.process_time()
    hands,roots,weights,audit=conditional_ranges(runtime,pos,check_worker)
    matrix=exact_river_q(runtime,roots,pos['hero'],check_worker)*runtime.bb_scale
    space=RiverSpace(pos)
    if not np.array_equal(space.hands,np.asarray(hands)):raise ValueError('Hidden-hand ordering mismatch')
    q=dict(opponent_reach=(weights[0]@matrix).tolist())
    for name in ('uniform','strong','weak'):
        w=space.weights(name);q[name]=((w/w.sum())@matrix).tolist()
    x=runtime.encoder.information_state(roots[0]);masks=np.asarray(roots[0].legal_actions_mask(),np.float32)
    return dict(position=pos,x=x.tolist(),masks=masks.tolist(),q_bb=q,range_audit=audit,
                reference_cpu_seconds=time.process_time()-tick,
                reference_scope='Exact hidden-hand and remaining betting-tree enumeration, frozen P128 downstream strategies.')
