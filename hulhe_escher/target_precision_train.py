"""Matched short learning runs after the independent precision gate passes.

Main traversal is fixed uniform at traverser nodes. Side probes replace one
regret row, never emit replay and never determine the main traversal's returns.
This preserves fixed-prefix collection and avoids multiplying average-policy
rows by branch count. It is a fresh-replay diagnostic, not a resumable continuation.
"""
import argparse
from copy import deepcopy
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import torch

from .checkpointing import save_policy_checkpoint,sha256_file
from .config import make_solver
from .policy_replay_artifacts import read_metadata
from .policy_sampling_experiment import model_hash
from .p104_supervision import results
from .target_precision_runtime import attached_runtime,load_runtime
from .target_precision_protocol import PROTOCOL,ARMS,FIT_SEEDS
from .train import write_json


class BudgetComplete(Exception):pass


class ProbeCollector:
    def __init__(self,solver,arm,seed,check=lambda:None,fraction=.25):
        self.solver=solver;self.arm=arm;self.seed=seed;self.check=check;self.fraction=fraction
        self.runtime=attached_runtime(solver);self.stack=[];self.probes=0;self.rows=0;self.cpu=0.
        native=solver.dfs
        solver._traverser_sampling_policy=lambda **kw:np.asarray(kw['legal_mask'],float)/np.sum(kw['legal_mask'])
        def dfs(state,*args,**kwargs):
            self.check();self.stack.append(state)
            try:return native(state,*args,**kwargs)
            finally:self.stack.pop()
        solver.dfs=dfs
        for hero,t in enumerate(solver.regret_trainers):
            original=t.add_data
            def add(x,value,mask,iteration,hero=hero,original=original):
                state=self.stack[-1];self.rows+=1
                # Selection RNG is separate from both trajectory and probe RNGs.
                key=[seed,solver.num_iteration,solver.episode,len(state.history()),hero]
                choose=np.random.default_rng(np.random.SeedSequence([*key,1]))
                if self.runtime.street(state) in (4,5) and choose.random()<fraction:
                    tick=time.process_time()
                    rng=np.random.default_rng(np.random.SeedSequence([*key,2]))
                    value=self.runtime.target(state,hero,solver.q_value_trainer.active_fold,rng,arm,self.check)
                    self.cpu+=time.process_time()-tick;self.probes+=1
                return original(x,value,mask,iteration)
            t.add_data=add


def configuration(metadata,smoke):
    c=deepcopy(metadata['config']);c['policy_group_sampling']='objective_mass'
    if not smoke:
        c.update(num_traversals=2048,advantage_buffer_size=100000,ave_policy_buffer_size=500000,
            baseline_buffer_size=250000,calibration_buffer_size=250000,
            average_policy_train_steps=5000,policy_validation_steps=[2500,5000])
    return c


def restore(metadata,c,seed):
    s=make_solver(c,seed=seed,workers=1)
    for trainer,saved in zip(s.regret_trainers,metadata['regret_trainers'],strict=True):
        for name in ('model','target_model'):getattr(trainer,name).load_state_dict(saved[name])
    for trainer,saved in zip(s.q_value_trainer.members,metadata['q_ensemble']['members'],strict=True):
        for name in ('model','target_model'):getattr(trainer,name).load_state_dict(saved[name])
        trainer.target_version=int(saved.get('target_version',0))
        trainer.target_history.clear()
        trainer.target_history.extend(deepcopy(saved.get('target_history',[])))
    for name in ('model','target_model'):getattr(s.calibration_trainer,name).load_state_dict(metadata['calibration'][name])
    s.calibration_trainer.target_version=int(metadata['calibration'].get('target_version',0))
    s.ave_policy_trainer.model.load_state_dict(metadata['average_policy_trainer']['model'])
    s.num_iteration=int(metadata['solver']['num_iteration'])
    s.logger.writer_strings=[]
    return s


def train_one(state,policy,output,arm,seed,smoke=False,cpu_seconds=7200,deadline=None):
    if arm not in ARMS or not np.isfinite(cpu_seconds) or cpu_seconds<=0:raise ValueError('Invalid training arm or budget')
    torch.set_num_threads(1 if smoke else 2)
    # Validate provenance before allocating the diagnostic learning buffers.
    checked=load_runtime(Path(state),Path(policy),smoke);del checked
    _,metadata=read_metadata(state);c=configuration(metadata,smoke);s=restore(metadata,c,seed)
    initial=[model_hash(t.model) for t in s.regret_trainers]
    start=time.process_time();wall=time.monotonic();completed=0
    def check():
        if deadline is not None and time.monotonic()>deadline:raise TimeoutError('Follow-up wall ceiling reached')
        if not smoke and time.process_time()-start>=cpu_seconds:raise BudgetComplete()
    probes=ProbeCollector(s,arm,seed,check)
    output=Path(output);output.mkdir(parents=True,exist_ok=False);report=dict(status='TRAINING',arm=arm,seed=seed)
    try:
        try:
            while True:
                check();s.iteration();completed+=1
                write_json(output/'progress.json',dict(iterations=completed,cpu_seconds=time.process_time()-start,
                    nodes=s.nodes_touched,probes=probes.probes))
                if smoke and completed==2:break
        except BudgetComplete:pass
        training_cpu=time.process_time()-start
        if completed<(2 if smoke else 4):raise RuntimeError('Too few completed iterations for a strength comparison')
        # Export uses the same corrected grouped objective and budget in both arms.
        # Matched initialization is independent of collection RNG consumption.
        torch.manual_seed(seed+4500);np.random.seed(seed+4500)
        tick=time.process_time();s.ave_policy_trainer.reset()
        initial_policy_hash=model_hash(s.ave_policy_trainer.model)
        s.ave_policy_trainer.train_model(s.num_iteration);export_cpu=time.process_time()-tick
        checkpoint=save_policy_checkpoint(s,output/'policy.pkl',seed=seed,config=c,
            checkpoint_row=dict(experiment_id=PROTOCOL,checkpoint_kind='fresh_replay_diagnostic',
                training_elapsed_seconds=training_cpu,wall_clock_seconds=time.monotonic()-wall))
        report.update(status='COMPLETE',initial_regret_hashes=initial,initial_policy_hash=initial_policy_hash,config=c,
            completed_iterations=completed,final_iteration=s.num_iteration,training_cpu_seconds=training_cpu,
            cpu_budget_seconds=cpu_seconds,policy_fit_cpu_seconds=export_cpu,probes=probes.probes,
            probe_cpu_seconds=probes.cpu,regret_rows=probes.rows,nodes=s.nodes_touched,
            policy_replay_rows=len(s.ave_policy_trainer.buffer),policy_sha256=sha256_file(checkpoint),
            checkpoint=str(checkpoint.resolve()),policy_fit=s.ave_policy_trainer.last_fit_diagnostics,
            source_iteration=metadata['solver']['num_iteration'],
            source_manifest_sha256=sha256_file(Path(state)/'manifest.json'),
            scope='Fresh-replay learning diagnostic, source weights and matched fresh optimizers; no resumable model.')
    except BaseException as exc:report.update(status='FAILED',reason=f'{type(exc).__name__}: {exc}');raise
    finally:
        report['wall_seconds']=time.monotonic()-wall;write_json(output/'report.json',report)
    return report


def task(args):return train_one(**args)


def validate_audit(report,smoke=False):
    if report.get('status')!='COMPLETE' or report.get('protocol')!=PROTOCOL or report.get('smoke')!=smoke:
        raise ValueError('Completed matching precision audit required')
    selected=report['selection']['selected']
    if selected not in ARMS or selected=='current':raise ValueError('No alternative selected')
    if not smoke and not report.get('eligible_for_strength_followup'):
        raise ValueError('Precision and mean-correctness gate did not support a follow-up')
    if not report.get('source_preserved'):raise ValueError('Audit source was not preserved')
    return selected


def run(state,policy,audit,output,max_seconds=4*3600,smoke=False):
    if not np.isfinite(max_seconds) or max_seconds<=0:raise ValueError('Positive finite runtime required')
    for source in (Path(state).resolve(),Path(policy).resolve(),Path(audit).resolve()):
        destination=Path(output).resolve()
        if source==destination or source in destination.parents or destination in source.parents:
            raise ValueError('Output overlaps source')
    report=json.loads(Path(audit).read_text());selected=validate_audit(report,smoke)
    if (sha256_file(policy)!=report['source_policy_sha256'] or
        sha256_file(Path(state)/'manifest.json')!=report['source_manifest_sha256']):
        raise ValueError('Follow-up source differs from audited checkpoint')
    output=Path(output);output.mkdir(parents=True,exist_ok=False);deadline=time.monotonic()+max_seconds
    before={p:sha256_file(p) for p in Path(state).rglob('*') if p.is_file()};before[Path(policy)]=sha256_file(policy)
    tasks=[dict(state=str(state),policy=str(policy),output=str(output/f'{label}-{seed}'),arm=arm,
                seed=seed,smoke=smoke,deadline=deadline) for seed in FIT_SEEDS for label,arm in [('control','current'),('candidate',selected)]]
    status=dict(status='TRAINING',protocol=PROTOCOL,smoke=smoke,selected=selected,audit_sha256=sha256_file(audit),runs=[])
    try:
        with mp.get_context('spawn').Pool(4) as pool:
            for r in results(pool,task,tasks,deadline):
                status['runs'].append(r);write_json(output/'summary.json',status)
        for seed in FIT_SEEDS:
            rows=[r for r in status['runs'] if r['seed']==seed]
            if rows[0]['initial_regret_hashes']!=rows[1]['initial_regret_hashes']:raise ValueError('Unmatched initial networks')
            if rows[0]['initial_policy_hash']!=rows[1]['initial_policy_hash']:raise ValueError('Unmatched policy fitting initialization')
            cpu=[r['training_cpu_seconds'] for r in rows]
            if not smoke and max(cpu)/min(cpu)>1.1:raise ValueError('Training CPU mismatch exceeds 10%')
        status['status']='COMPLETE'
    except BaseException as exc:status.update(status='FAILED',reason=f'{type(exc).__name__}: {exc}');raise
    finally:
        status['source_preserved']=all(p.exists() and sha256_file(p)==v for p,v in before.items())
        if not status['source_preserved']:status['status']='FAILED_SOURCE_INTEGRITY'
        write_json(output/'summary.json',status)
    if not status['source_preserved']:raise RuntimeError('Source changed during follow-up')
    return status


def main():
    p=argparse.ArgumentParser()
    for name in ('state','policy','audit','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--max-seconds',type=float,default=4*3600);p.add_argument('--smoke',action='store_true')
    run(**vars(p.parse_args()))


if __name__=='__main__':main()
