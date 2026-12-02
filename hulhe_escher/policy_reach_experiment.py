"""Frozen snapshot collection and six matched fits for temporal reach correction."""
import argparse
from copy import deepcopy
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import random
import time

import numpy as np
import torch
from unbiased_escher.holdem_fitting import policy_validation_mask
from unbiased_escher.replay_grouping import IndexedFeatureRows, exact_group_indices

from .checkpointing import LoadedHULHEPolicy, sha256_file
from .game import load_hulhe_game
from .p104_policy_refit import fit_path
from .policy_reach_core import FrozenSnapshot, PairedReservoir, trajectory, load_rows, grouped, exact_mixture
from .policy_reach_protocol import (ARMS,FIT_SEEDS,BUDGETS,COLLECTION_SEED,QUERY_SEED,GAMMA,
    TRAJECTORIES_PER_PLAYER_SNAPSHOT,CAPACITY,QUERY_HANDS,PROTOCOL,SNAPSHOTS)
from .policy_sampling_experiment import cells_for_groups, fit_metrics, model_hash
from .position_investigation.common import deadline_after
from .train import write_json


def read_inputs(path, smoke):
    data = json.loads(Path(path).read_text())
    if data['smoke'] != smoke or len(data['snapshots']) != 5:
        raise ValueError('Input manifest smoke flag or snapshot count mismatch')
    for index,row in enumerate(data['snapshots']):
        if not smoke and any(row[k]!=SNAPSHOTS[index][k] for k in ('label','iteration','policy_sha256')):
            raise ValueError('Production input differs from pinned snapshot protocol')
        if (sha256_file(row['policy']) != row['policy_sha256']
                or sha256_file(Path(row['state'])/'manifest.json') != row['state_manifest_sha256']):
            raise ValueError('Input identity changed')
    return data


_SNAPSHOTS = None
_INIT_ERROR = None


def initialise_collection(inputs, smoke):
    global _SNAPSHOTS, _INIT_ERROR
    try:
        _INIT_ERROR = None
        torch.set_num_threads(1)
        _SNAPSHOTS = [FrozenSnapshot(r['state'],r['policy'])
                      for r in read_inputs(inputs,smoke)['snapshots']]
        if any(s.encoder.metadata()!=_SNAPSHOTS[0].encoder.metadata() for s in _SNAPSHOTS):
            raise ValueError('Snapshot encoders differ')
    except BaseException as exc:
        # Do not make Pool endlessly respawn failed initializers.
        _INIT_ERROR = f'{type(exc).__name__}: {exc}'


def collect_shard(task):
    if _INIT_ERROR: raise RuntimeError(_INIT_ERROR)
    index,traverser,fixed,start,count,path,deadline = task
    snapshot = _SNAPSHOTS[index]
    rows = []
    for offset in range(count):
        if time.monotonic() > deadline: raise TimeoutError('Collection guard reached')
        rng = np.random.default_rng(np.random.SeedSequence(
            [COLLECTION_SEED,index,traverser,int(fixed),start+offset]))
        rows.extend(trajectory(snapshot,traverser,rng,fixed=fixed))
    if rows:
        arrays = [np.asarray(v,dtype=np.float64 if i>=3 else np.float32)
                  for i,v in enumerate(zip(*rows))]
    else:
        arrays = [np.empty((0,snapshot.encoder.policy_size),np.float32),
                  np.empty((0,3),np.float32),np.empty((0,3),np.float32),np.empty(0),np.empty(0)]
    np.savez(path,**dict(zip(('features','targets','masks','iteration','ratio'),arrays)))
    return dict(path=path,rows=len(rows),snapshot=index,traverser=traverser,fixed=fixed,
                trajectories=count)


def ratio_summary(rows, encoder):
    player,street = encoder.replay_context_columns()
    cells = np.empty(len(rows['ratio']),dtype=np.int8)
    for start in range(0,len(cells),4096):
        sl=slice(start,start+4096); x=rows['features'][sl]
        cells[sl]=4*x[:,player].argmax(1)+x[:,street].argmax(1)
    def describe(ids):
        r=rows['ratio'][ids]; w=r*(rows['iteration'][ids]/rows['iteration'].max())**GAMMA
        if not len(r): return None
        return dict(rows=len(r),ratio_quantiles=dict(zip(('min','p50','p95','p99','max'),
            map(float,np.quantile(r,[0,.5,.95,.99,1])))),
            correction_ess=float(r.sum()**2/(r@r)),weighted_ess=float(w.sum()**2/(w@w)),
            weighted_mass=float(w.sum()),fraction_ratio_above_10=float(np.mean(r>10)),
            fraction_ratio_above_100=float(np.mean(r>100)))
    return dict(overall=describe(np.arange(len(cells))),
        by_player_street={str(c):describe(np.flatnonzero(cells==c)) for c in range(8)})


def query_set(snapshots, path, hands, check):
    """Independent uniform-deal queries and exact five-snapshot teacher targets.

    Targets use only the querying player's own action reach. The query-law
    weight divides by that player's uniform reach, not opponent/chance reach.
    All models/targets are frozen before fitting; query audit is never selected on.
    """
    rng=np.random.default_rng(QUERY_SEED); encoder=snapshots[0].encoder
    result=[]; zero_mass=0
    iterations=[s.iteration for s in snapshots]
    for _ in range(hands):
        check(); state=snapshots[0].game.new_initial_state()
        reaches=np.ones((2,len(snapshots))); reference=np.ones(2)
        while not state.is_terminal():
            if state.is_chance_node():
                actions,p=zip(*state.chance_outcomes());state.apply_action(int(rng.choice(actions,p=p)))
                continue
            actor=state.current_player();legal=state.legal_actions()
            x=encoder.information_state(state,actor)
            policies=np.asarray([s.policy(state,x) for s in snapshots])
            target,mass=exact_mixture(policies,reaches[actor],iterations,GAMMA)
            if target is not None:
                result.append((x.copy(),target,state.legal_actions_mask(),mass/reference[actor]))
            else: zero_mass+=1
            action=int(rng.choice(legal));reaches[actor]*=policies[:,action]
            reference[actor]/=len(legal);state.apply_action(action)
    if not result: raise ValueError('No positive-mass query positions')
    x,y,mask,weight=map(np.asarray,zip(*result))
    np.savez(path,features=x.astype(np.float32),targets=y.astype(np.float32),
             masks=mask.astype(np.float32),weights=weight)
    return dict(hands=hands,positions=len(x),zero_mixture_reach_omitted=zero_mass,
        target='sum(t^gamma * own_reach_t * strategy_t) / sum(t^gamma * own_reach_t)',
        query_weight='mixture own reach / uniform own reach',
        weighted_ess=float(weight.sum()**2/(weight@weight)),sha256=sha256_file(path))


def collect(inputs, output, scratch, *, workers=8, smoke=False,max_seconds=7200):
    if workers<1: raise ValueError('Positive worker count required')
    torch.set_num_threads(1)
    source=read_inputs(inputs,smoke);check=deadline_after(max_seconds)
    output,scratch=Path(output),Path(scratch)
    output.mkdir(parents=True,exist_ok=False);scratch.mkdir(parents=True,exist_ok=False)
    count=32 if smoke else TRAJECTORIES_PER_PLAYER_SNAPSHOT
    capacity=20000 if smoke else CAPACITY
    started=time.monotonic();deadline=started+max_seconds
    first=FrozenSnapshot(source['snapshots'][0]['state'],source['snapshots'][0]['policy'])
    reservoirs={name:PairedReservoir(scratch/name,capacity,first.encoder.policy_size,
                    COLLECTION_SEED+i) for i,name in enumerate(('adaptive','fixed'))}
    report=dict(status='COLLECTING',protocol=PROTOCOL,smoke=smoke,completed=[],
        trajectories_per_player_snapshot=count,inputs_sha256=sha256_file(inputs),
        correction='product of fixed-uniform / actual-proposal over earlier traverser actions only',
        clipped_weights=False,historical_replay_used=False,adaptive_rows_shared=True)
    write_json(output/'collection.json',report)
    tasks=[];shard_dir=scratch/'shards';shard_dir.mkdir()
    for index in range(5):
        for traverser in range(2):
            for fixed in (False,True):
                for start in range(0,count,1000):
                    path=shard_dir/f'{index}-{traverser}-{int(fixed)}-{start}.npz'
                    tasks.append((index,traverser,fixed,start,min(1000,count-start),str(path),deadline))
    try:
        with mp.get_context('spawn').Pool(workers,initializer=initialise_collection,
                initargs=(str(Path(inputs).resolve()),smoke)) as pool:
            # Ordered merging makes reservoir selection independent of worker completion.
            pending=pool.imap(collect_shard,tasks,chunksize=1)
            for _ in tasks:
                check()
                item=pending.next(timeout=max(1,deadline-time.monotonic()))
                with np.load(item['path']) as shard:
                    reservoir=reservoirs['fixed' if item['fixed'] else 'adaptive']
                    for row in zip(*(shard[k] for k in reservoir.arrays)):
                        reservoir.add(row)
                Path(item['path']).unlink()  # Only this run's completed scratch shard.
                item.pop('path');report['completed'].append(item)
                write_json(output/'collection.json',report)
        report['replay']={k:r.finish() for k,r in reservoirs.items()}
        report['correction_diagnostics']={k:ratio_summary(load_rows(r),first.encoder)
                                         for k,r in report['replay'].items()}
        snapshots=[FrozenSnapshot(r['state'],r['policy']) for r in source['snapshots']]
        report['snapshots']=[s.identity for s in snapshots]
        report['queries']=query_set(snapshots,scratch/'queries.npz',40 if smoke else QUERY_HANDS,check)
        report['query_path']=str((scratch/'queries.npz').resolve())
        read_inputs(inputs,smoke)
        report['status']='COMPLETE'
    except BaseException as exc:
        report.update(status='FAILED',reason=f'{type(exc).__name__}: {exc}');raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started
        write_json(output/'collection.json',report)
    return report


def partitions(features):
    valid=policy_validation_mask(features,.05)
    held=policy_validation_mask(features,.10)
    return dict(train=np.flatnonzero(~held),valid=np.flatnonzero(valid),
                audit=np.flatnonzero(held & ~valid))


def frequency_metrics(model,data,ids,cells,counts,batch):
    result=fit_metrics(model,data,ids,cells,batch)
    result['by_replay_frequency']={name:fit_metrics(model,data,ids[selector[ids]],cells,batch)['overall']
        for name,selector in [('absent',counts==0),('singleton',counts==1),
                              ('2_to_9',(counts>=2)&(counts<10)),('10_plus',counts>=10)]}
    return result


def replay_target_metrics(data, query, query_cells, query_keys, matched_groups):
    """Measure collection/grouping error directly, before neural approximation.

    KL(target || replay) may be infinite at empirical zero probabilities.
    Report that mass explicitly; never conceal it with an arbitrary floor.
    """
    ids=np.asarray([i for i,key in enumerate(query_keys) if key in matched_groups],dtype=int)
    if not len(ids):return dict(matched_positions=0,overall=None,by_street={})
    groups=np.asarray([matched_groups[query_keys[i]] for i in ids])
    teacher=query[1][ids].double().numpy();replay=data[1][groups].double().numpy()
    w=query[3][ids].double().numpy();cells=query_cells[ids]%4
    positive=teacher>0;missing=positive & (replay==0)
    terms=np.zeros_like(teacher)
    finite=positive & (replay>0)
    terms[finite]=teacher[finite]*(np.log(teacher[finite])-np.log(replay[finite]))
    kl=terms.sum(1);bad=missing.any(1);l1=np.abs(teacher-replay).sum(1)
    def describe(selected):
        mass=w[selected].sum()
        if mass==0:return None
        finite_ids=selected[~bad[selected]]
        return dict(weight_mass=float(mass),positions=len(selected),
            weighted_action_l1=float(w[selected]@l1[selected]/mass),
            weighted_kl=None if bad[selected].any() else float(w[selected]@kl[selected]/mass),
            infinite_kl=bool(bad[selected].any()),
            mass_fraction_with_infinite_kl=float(w[selected][bad[selected]].sum()/mass),
            finite_rows_weighted_kl=(float(w[finite_ids]@kl[finite_ids]/w[finite_ids].sum())
                                      if len(finite_ids) else None))
    return dict(matched_positions=len(ids),overall=describe(np.arange(len(ids))),
        by_street={name:describe(np.flatnonzero(cells==i))
                   for i,name in enumerate(('preflop','flop','turn','river'))})


def fit(inputs,collection,output,*,threads=8,smoke=False,max_seconds=7200):
    if threads<1:raise ValueError('Positive thread count required')
    source=read_inputs(inputs,smoke);torch.set_num_threads(threads);check=deadline_after(max_seconds)
    receipt=json.loads(Path(collection).read_text())
    if (receipt['status']!='COMPLETE' or receipt['smoke']!=smoke
            or receipt['inputs_sha256']!=sha256_file(inputs)):
        raise ValueError('Completed matching collection required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    loaded=LoadedHULHEPolicy(load_hulhe_game(),source['snapshots'][-1]['policy'])
    config=loaded.checkpoint['training_config'];encoder=loaded.feature_encoder
    query_path=Path(receipt['query_path'])
    if sha256_file(query_path)!=receipt['queries']['sha256']: raise ValueError('Query set changed')
    with np.load(query_path) as q:
        query=(IndexedFeatureRows(q['features'].copy(),np.arange(len(q['features'])),'cpu'),
               torch.tensor(q['targets']),torch.tensor(q['masks']),torch.tensor(q['weights'],dtype=torch.float32))
    query_cells=cells_for_groups(query[0],encoder);query_parts=partitions(query[0])
    query_lookup={row.tobytes():i for i,row in enumerate(query[0].source)}
    # Duplicate query features get identical frequency counts below.
    query_keys=[row.tobytes() for row in query[0].source]
    report=dict(status='FITTING',protocol=PROTOCOL,smoke=smoke,results=[],
        inputs_sha256=sha256_file(inputs),collection_sha256=sha256_file(collection),
        fit_seeds=list(FIT_SEEDS),arms=list(ARMS),
        target='Five frozen snapshots, iteration^2 weighting; not the historical all-iteration average',
        partitions='Stable information-set hash: 90% training, 5% validation, 5% locked audit; common across arms',
        selection='Minimum replay-validation weighted KL, ties prefer earlier budget; audit and games never select',
        loss_scaling='One scalar per arm makes mean training-group mass one; no per-snapshot/street normalization',
        production_training_changed=False)
    started=time.monotonic();write_json(output/'experiment.json',report)
    initial_hashes={};adaptive_indexes=None
    budgets=(1,2) if smoke else BUDGETS
    try:
        for arm in ARMS:
            check();rows=load_rows(receipt['replay']['fixed' if arm=='fixed' else 'adaptive'])
            if arm=='adaptive':adaptive_indexes=exact_group_indices(rows['features'])
            data,coverage,counts=grouped(rows,corrected=arm=='corrected',
                final_iteration=source['snapshots'][-1]['iteration'],gamma=GAMMA,
                indexes=adaptive_indexes if arm!='fixed' else None)
            cells=cells_for_groups(data[0],encoder);parts=partitions(data[0])
            if any(not len(ids) for ids in parts.values()): raise ValueError('Empty information-set partition')
            scale=float(data[3][parts['train']].mean());data[3].div_(scale)
            coverage['training_group_scale']=scale
            matched_counts={};matched_groups={}
            for start in range(0,len(data[0]),4096):
                for offset,(row,n) in enumerate(zip(data[0].numpy_batch(start,start+4096),counts[start:start+4096])):
                    key=row.tobytes()
                    if key in query_lookup:
                        matched_counts[key]=int(n);matched_groups[key]=start+offset
            query_counts=np.asarray([matched_counts.get(k,0) for k in query_keys])
            for seed in FIT_SEEDS:
                check();torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
                # SonnetLinear uses scipy.stats.truncnorm / NumPy, not Torch RNG.
                initial=deepcopy(loaded.model);initial.reset_parameters()
                initial_hash=model_hash(initial)
                if seed in initial_hashes and initial_hashes[seed]!=initial_hash:
                    raise ValueError('Matched-arm initialization changed')
                initial_hashes[seed]=initial_hash
                model,stats,_=fit_path(initial,data,parts['train'],seed=seed,
                    lr=.003,batch=32 if smoke else 2048,budgets=budgets,check=check,valid=parts['valid'])
                name=f'{arm}_{seed}';path=output/(name+'.pkl')
                details=dict(arm=arm,fit_seed=seed,initial_model_sha256=initial_hash,fit=stats,
                    learning_rate=.003,group_sampling='objective_mass',coverage=coverage,
                    partitions={k:len(v) for k,v in parts.items()},
                    partition_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in parts.items()})
                # Freeze the selected export before opening audit/query diagnostics.
                payload=deepcopy(loaded.checkpoint)
                payload.update(policy_state_dict={k:v.cpu().clone() for k,v in model.state_dict().items()},
                    checkpoint_kind='temporal_policy_reach_diagnostic',policy_refit=details,
                    diagnostic_protocol=PROTOCOL,resumable=False)
                with path.open('xb') as handle:pickle.dump(payload,handle,pickle.HIGHEST_PROTOCOL)
                details.update(checkpoint=path.name,sha256=sha256_file(path))
                report['results'].append(details);write_json(output/'experiment.json',report)
                details['replay_metrics']={k:frequency_metrics(model,data,ids,cells,counts,2048)
                                          for k,ids in parts.items()}
                details['exact_query_metrics']={k:frequency_metrics(model,query,ids,query_cells,query_counts,2048)
                    for k,ids in dict(all=np.arange(len(query[0])),**query_parts).items()}
                details['query_coverage']={name:int(np.count_nonzero(query_counts==0)) if name=='absent'
                    else int(np.count_nonzero(query_counts>0)) for name in ('absent','present')}
                write_json(output/'experiment.json',report)
            # Both seeds selected/frozen before revealing direct target diagnostics.
            report.setdefault('replay_target_vs_exact_query',{})[arm]=replay_target_metrics(
                data,query,query_cells,query_keys,matched_groups)
            write_json(output/'experiment.json',report)
            del data,rows
            if arm=='corrected':adaptive_indexes=None
        read_inputs(inputs,smoke);report['status']='COMPLETE'
    except BaseException as exc:
        report.update(status='FAILED',reason=f'{type(exc).__name__}: {exc}');raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started;write_json(output/'experiment.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['collect','fit']);p.add_argument('--inputs',required=True)
    p.add_argument('--output',required=True);p.add_argument('--scratch');p.add_argument('--collection')
    p.add_argument('--workers',type=int,default=8);p.add_argument('--threads',type=int,default=8)
    p.add_argument('--max-seconds',type=float,default=7200);p.add_argument('--smoke',action='store_true')
    a=p.parse_args();kw=dict(smoke=a.smoke,max_seconds=a.max_seconds)
    if a.stage=='collect': collect(a.inputs,a.output,a.scratch,workers=a.workers,**kw)
    else: fit(a.inputs,a.collection,a.output,threads=a.threads,**kw)


if __name__=='__main__':main()
