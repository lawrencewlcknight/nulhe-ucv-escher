"""Repeated production traversal/target fitting, with exact small-game evaluation."""
from pathlib import Path
import random
import time

import numpy as np
import torch

from unbiased_escher.efficient_replay import CompactReservoirBuffer
from unbiased_escher.holdem_fitting import fit_cached_regrets
from vr_deep_cfr.logger import Logger
from vr_deep_cfr.variants import VRDCFRPlusRegretTrainer
from .regret_reach_collect import Calibration,Collector,fitting_data
from .regret_reach_protocol import ALPHA
from .regret_reach_tree import Tree,divide,matching,production_targets,expected_fit
from .train import write_json


class Fitter:
    def __init__(self,tree,config,seed):
        self.tree=tree;self.trainers=[]
        for hero in (0,1):
            capacity=max(4096,config['trajectories']*len(tree.depths)+tree.count)
            t=VRDCFRPlusRegretTrainer(tree.features.shape[1],3,config['hidden_layers'],
                config['learning_rate'],capacity,config['batch_size'],config['fitting_updates'],
                Logger(writer_strings=[]),True,'cpu',ALPHA)
            t.buffer=CompactReservoirBuffer(capacity,tree.features.shape[1],3,seed=seed+hero)
            t.uniform_regret_ties=True
            t._clip_gradients=lambda t=t:torch.nn.utils.clip_grad_norm_(t.model.parameters(),10.,error_if_nonfinite=True)
            self.trainers.append(t)

    def predictions(self):
        result=np.zeros((self.tree.count,3))
        with torch.no_grad():
            for hero,t in enumerate(self.trainers):
                ids=self.tree.players==hero
                result[ids]=t.model(torch.from_numpy(self.tree.features[ids])).numpy()*self.tree.masks[ids]
        return result

    def fit(self,hero,ids,increments,weights,iteration,check):
        t=self.trainers[hero];t.buffer.reset()
        if not len(ids):return dict(rows=0,updates=0)
        if len(ids)>t.buffer.buffer_size:raise ValueError('Replay capacity would evict diagnostic rows')
        t.buffer.add_batch(dict(infostates=self.tree.features[ids],values=increments,
            legal_masks=self.tree.masks[ids],iterations=np.full((len(ids),1),iteration)))
        start=time.process_time()
        if np.all(weights==1):
            loss=fit_cached_regrets(t,iteration)
        else:
            # Normalise ONCE over the entire replay, never inside a minibatch.
            # This weights the WHOLE squared error, including previous regrets.
            w=torch.as_tensor(weights/weights.mean(),dtype=torch.float32)
            x=torch.from_numpy(t.buffer.infostate_buf[:len(ids)])
            masks=torch.from_numpy(t.buffer.q_value_mask_buf[:len(ids)])
            with torch.no_grad():
                previous=t.predict(t.target_model,x,masks).numpy()
                targets=torch.tensor(production_targets(previous,t.buffer.q_value_buf[:len(ids)],iteration),dtype=torch.float32)
            for _ in range(t.train_steps):
                check()
                selected=(slice(None) if t.batch_size>=len(ids) else
                          t.buffer.rng.choice(len(ids),size=t.batch_size,replace=False))
                error=(t.predict(t.model,x[selected],masks[selected])-targets[selected]).square().mean(1)
                loss=(error*w[selected]).mean()
                t.optimizer.zero_grad();loss.backward();t._clip_gradients();t.optimizer.step()
            t.target_model.load_state_dict(t.model.state_dict());loss=float(loss.item())
        return dict(rows=len(ids),updates=t.train_steps,loss=loss,cpu_seconds=time.process_time()-start)


def run_one(arm,regime,seed,config,output=None,deadline=None):
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    start=time.monotonic();cpu_start=time.process_time()
    def check():
        if deadline is not None and time.monotonic()>deadline:raise TimeoutError('Cumulative-regret audit budget exhausted')
    tree=Tree();calibration=Calibration(tree,seed+1000);collector=Collector(tree,calibration)
    fitter=Fitter(tree,config,seed) if regime=='neural' else None
    regrets=fitter.predictions() if fitter is not None else np.zeros((tree.count,3))
    policy=matching(regrets,tree.masks)
    numerator=np.zeros_like(policy);denominator=np.zeros(tree.count)
    curve=[];diagnostics=[];total_nodes=0;last_proposal=None;proposal_changes=[]
    status=dict(status='RUNNING',arm=arm,regime=regime,seed=seed)
    try:
        for iteration in range(1,config['iterations']+1):
            check();per_player=[]
            for hero in (0,1):
                old=regrets.copy()
                proposal=tree.uniform if arm in ('fixed_visit','fixed_sum') else calibration.proposals(hero)
                expectation=tree.expectations(policy,proposal,hero)
                desired=expected_fit(tree,expectation,old,iteration,arm,hero)
                tick=time.process_time()
                rows=collector.collect(policy,hero,iteration,arm,config['trajectories'],
                    int(np.random.SeedSequence([seed,iteration,hero,991]).generate_state(1)[0]),check)
                collection_cpu=time.process_time()-tick;total_nodes+=rows['nodes']
                ids,increments,weights=fitting_data(tree,rows,hero,arm)
                mass=np.bincount(ids,weights=weights,minlength=tree.count)
                sums=np.zeros_like(regrets);np.add.at(sums,ids,increments*weights[:,None])
                empirical=production_targets(old,divide(sums,mass),iteration)
                active=tree.players==hero;seen=(mass>0)&active
                if fitter is None:
                    regrets[seen]=empirical[seen];fit_report=dict(rows=len(ids),updates=0)
                else:
                    fit_report=fitter.fit(hero,ids,increments,weights,iteration,check)
                    regrets=fitter.predictions()
                if not np.all(np.isfinite(regrets)):raise FloatingPointError('Nonfinite regret prediction')
                policy[active]=matching(regrets[active],tree.masks[active])
                observed=np.unique(rows['ids']);coverage=np.zeros(tree.count,bool);coverage[observed]=True
                mask=tree.masks & seen[:,None]
                population=active if arm in ('fixed_sum','cf_sum') else active&(expectation['mass']>0)
                population_mask=tree.masks & population[:,None]
                unobserved_mask=tree.masks & (active&~coverage)[:,None]
                raw_weights=rows['ratio']
                per_player.append(dict(player=hero,rows=len(rows['ids']),distinct_visited=len(observed),
                    information_sets=int(active.sum()),unvisited=int((active&~coverage).sum()),
                    collection_cpu_seconds=collection_cpu,fit=fit_report,
                    sampled_target_mse_vs_population=float(np.mean((empirical-desired)[mask]**2)) if mask.any() else None,
                    fitted_mse_vs_sample_mean=float(np.mean((regrets-empirical)[mask]**2)) if mask.any() else None,
                    fitted_mse_vs_population=float(np.mean((regrets-desired)[population_mask]**2)) if population_mask.any() else None,
                    unobserved_prediction_drift_mse=float(np.mean((regrets-old)[unobserved_mask]**2)) if unobserved_mask.any() else None,
                    reach_ratio_ess=float(raw_weights.sum()**2/(raw_weights@raw_weights)) if len(raw_weights) else 0.,
                    reach_ratio_max=float(raw_weights.max()) if len(raw_weights) else None,
                    inverse_own_reach_max=float(rows['inverse_own'].max()) if len(raw_weights) else None))
            calibration.update()
            new_proposal=calibration.proposals(0)
            if last_proposal is not None:proposal_changes.append(float(np.max(np.abs(new_proposal-last_proposal))))
            last_proposal=new_proposal
            tree.average_add(numerator,denominator,policy,iteration)
            diagnostics.append(dict(iteration=iteration,players=per_player))
            if iteration==1 or iteration%10==0 or iteration==config['iterations']:
                average=np.divide(numerator,denominator[:,None],out=tree.uniform.copy(),where=denominator[:,None]>0)
                curve.append(dict(iteration=iteration,nodes=total_nodes,elapsed_seconds=time.monotonic()-start,
                    average_exploitability=tree.exploitability(average),current_exploitability=tree.exploitability(policy)))
                if output:write_json(Path(output),dict(status,curve=curve,completed_iterations=iteration))
        status.update(status='COMPLETE',curve=curve,diagnostics=diagnostics,
            maximum_lagged_proposal_change=max(proposal_changes,default=0.),
            nodes=total_nodes,seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu_start,
            iterations=config['iterations'],
            evaluation_units='OpenSpiel exploitability in Leduc chips/hand; lower is better, not Hold\'em bb/100.')
    except BaseException as exc:
        status.update(status='INCOMPLETE',reason=f'{type(exc).__name__}: {exc}',curve=curve,diagnostics=diagnostics);raise
    finally:
        if output:write_json(Path(output),status)
    return status
