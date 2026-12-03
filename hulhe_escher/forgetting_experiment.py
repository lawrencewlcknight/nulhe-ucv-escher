"""Bounded P128 forgetting audit and conditionally fitted preservation arms."""
import argparse
from copy import deepcopy
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch

from . import forgetting_data as data
from . import forgetting_fit as fitting
from .checkpointing import sha256_file
from .diagnostic_probes import positions
from .forgetting_protocol import specification,FIT_SEEDS
from .p104_supervision import results
from .policy_replay_artifacts import read_metadata
from .residual_moment_runtime import load_runtime
from .train import write_json


def stage_data(records,stage,player):
    chunks=[]
    for r in sorted(records,key=lambda r:r['chunk']):
        if r['stage']==stage and r['player']==player:
            with np.load(r['path'],allow_pickle=False) as stored:
                chunks.append({k:stored[k] for k in stored.files})
    return {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def load_models(runtime,path):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if saved['kind']!='forgetting_diagnostic_regret_only':raise ValueError('Wrong diagnostic artifact')
    models=[deepcopy(t.model) for t in runtime.solver.regret_trainers]
    for model,weights in zip(models,saved['models'],strict=True):model.load_state_dict(weights);model.eval()
    return models


def probe_scores(runtime,models):
    rows=[]
    for probe in positions():
        if not probe['exact']:continue
        state=probe['state'];p=state.current_player();trainer=runtime.solver.regret_trainers[p]
        x=np.array([runtime.encoder.information_state(state)]);m=np.array([state.legal_actions_mask()],np.float32)
        pi=fitting.probabilities(trainer,fitting.prediction(models[p],x,m),m)[0]
        rows.append(dict(name=probe['name'],probabilities=pi.tolist(),
                         correct_action_probability=float(pi[probe['expected_action']])))
    return rows


def run(state,policy,output,*,workers=8,threads=8,max_seconds=4.5*3600,smoke=False):
    if workers<1 or threads<1 or not np.isfinite(max_seconds) or max_seconds<=0:raise ValueError('Invalid runtime budget')
    state,policy,output=[Path(p).resolve() for p in (state,policy,output)]
    if output.is_relative_to(state) or state.is_relative_to(output) or policy.is_relative_to(output):
        raise ValueError('Output must not overlap the read-only source')
    output.mkdir(parents=True,exist_ok=False)
    tick=time.monotonic();deadline=tick+max_seconds;spec=specification(smoke)
    def check():
        if time.monotonic()>=deadline:raise TimeoutError('Forgetting diagnostic ceiling; no silent sample reduction')
    report=dict(status='RUNNING',specification=spec,controls=[],candidates=[],assessment=[],source_preserved=False)
    write_json(output/'protocol.json',spec)
    def progress(stage):write_json(output/'progress.json',dict(stage=stage,elapsed_seconds=time.monotonic()-tick))
    before={}
    try:
        torch.set_num_threads(1)
        progress('VERIFYING_SOURCE');runtime=load_runtime(state,policy,smoke=smoke)
        _,metadata=read_metadata(state)
        report['learner']=[dict(player=p,parameters=sum(v.numel() for v in t.model.parameters()),
            alpha=t.alpha,gradient_clip_norm=t.gradient_clip_norm,
            learning_rates=[group['lr'] for group in metadata['regret_trainers'][p].get(
                'optimizer',t.optimizer.state_dict())['param_groups']],
            source_updates=t.train_steps,source_minibatch=t.batch_size)
            for p,t in enumerate(runtime.solver.regret_trainers)]
        if not smoke:
            c=runtime.config
            if (c.get('regret_policy_architecture','plain')!='plain'
                    or any(t.batch_size!=spec['minibatch'] or t.train_steps!=spec['updates'] for t in runtime.solver.regret_trainers)):
                raise ValueError('Pinned production fitting configuration mismatch')
        before={p:sha256_file(p) for p in [*state.rglob('*'),policy] if p.is_file()}
        progress('HISTORICAL_PANEL')
        panel,panel_report=data.historical_panel(state,runtime.encoder,spec['historical_rows_per_player_street'],
            spec['anchors_per_player_street'],check)
        np.savez_compressed(output/'historical-panel.npz',**panel)
        write_json(output/'historical_panel.json',panel_report);report['historical_panel']=panel_report
        raw=output/'data';raw.mkdir();fit_dir=output/'fits';fit_dir.mkdir()
        with mp.get_context('spawn').Pool(workers,initializer=data.initialise,
                initargs=(state,policy,smoke,deadline)) as pool:
            progress('COLLECTING_FROZEN_BATCHES')
            # Chunk count is part of the protocol and independent of worker count.
            chunks=2 if smoke else 8;count=spec['trajectories_per_player_per_fit']//chunks
            tasks=[(stage,p,chunk,count,raw) for stage in range(spec['fits']) for p in range(2) for chunk in range(chunks)]
            collected=[]
            for receipt in results(pool,data.collection_task,tasks,deadline):
                collected.append(receipt);write_json(output/'collection.json',dict(chunks=collected))
            report['collection_rows']=sum(r['rows'] for r in collected)
            report['collection_cpu_seconds']=sum(r['cpu_seconds'] for r in collected)
            progress('SELECTING_RIVER_PANEL')
            n=spec['river_encounters'];tasks=[(s,min(256,n-s)) for s in range(0,n,256)]
            encounters=[p for chunk in results(pool,data.encounter_task,tasks,deadline) for p in chunk]
            rivers=data.river_panel(runtime,encounters,spec['rivers_per_partition'],check)
            # Commit positions before any reference values or fitting results exist.
            write_json(output/'river_panel.json',dict(positions=rivers,selection='Outcome-blind; unique canonical boards; exact-information-set heldout.'))
            validation=[p for p in rivers if p['partition']=='validation']
            references=sorted(results(pool,data.reference_task,validation,deadline),key=lambda r:r['position']['id'])
            write_json(output/'validation_references.json',references)
        stages=[[stage_data(collected,stage,p) for p in range(2)] for stage in range(spec['fits'])]
        torch.set_num_threads(threads)
        progress('CONTROL_FITS')
        for seed in FIT_SEEDS:
            report['controls'].append(fitting.sequence(runtime,metadata,panel,stages,references,fit_dir,spec,seed,0.,check))
        gate=fitting.harmful_drift(report['controls'],spec);report['gate']=gate
        write_json(output/'gate.json',gate)
        # Smoke exercises both branches but can never authorise a scientific conclusion.
        weights=fitting.candidate_weights(gate,smoke)
        if weights:
            progress('PRESERVATION_FITS')
            for weight in weights:
                for seed in FIT_SEEDS:
                    report['candidates'].append(fitting.sequence(runtime,metadata,panel,stages,references,fit_dir,spec,seed,weight,check))
        selection=fitting.select(report['controls'],report['candidates'],spec)
        selection.update(gate_passed=gate['passed'],smoke_forced_candidate_fits=bool(smoke and not gate['passed']))
        if not gate['passed']:selection['selected_weight']=0.
        report['selection']=selection;write_json(output/'selection.json',selection)
        progress('LOCKED_ASSESSMENT')
        torch.set_num_threads(1)
        with mp.get_context('spawn').Pool(workers,initializer=data.initialise,
                initargs=(state,policy,smoke,deadline)) as pool:
            assessment=sorted(results(pool,data.reference_task,[p for p in rivers if p['partition']=='assessment'],deadline),
                              key=lambda r:r['position']['id'])
        write_json(output/'assessment_references.json',assessment)
        torch.set_num_threads(threads);trainers=runtime.solver.regret_trainers;source=[t.model for t in trainers]
        for weight in sorted({0.,selection['selected_weight']}):
            for seed in FIT_SEEDS:
                row=dict(seed=seed,weight=weight,stages=[])
                seen=[set(),set()]
                previous=source
                for stage,pair in enumerate(stages):
                    check();models=load_models(runtime,fit_dir/f'seed-{seed}-weight-{weight:g}'/f'stage-{stage+1}.pt')
                    measure=dict(stage=stage+1,players=[],rivers=fitting.river_scores(models,source,trainers,assessment),
                                 known_answers=probe_scores(runtime,models))
                    for p,d in enumerate(pair):
                        seen[p].update(d['keys'])
                        target=np.load(fit_dir/f'seed-{seed}-weight-0'/f'target-{stage}-{p}.npy',allow_pickle=False)
                        measure['players'].append(dict(player=p,
                            historical=fitting.history_scores(models[p],source[p],trainers[p],panel,p,'assessment',seen[p]),
                            adjacent_historical=fitting.history_scores(models[p],previous[p],trainers[p],panel,p,'assessment',set(d['keys'])),
                            fresh=fitting.fresh_scores(models[p],d,target,'assessment')))
                    row['stages'].append(measure)
                    previous=models
                report['assessment'].append(row)
        paired=[]
        if selection['selected_weight']:
            for seed in FIT_SEEDS:
                pair=[next(r for r in report['assessment'] if r['seed']==seed and r['weight']==w)['stages'][-1]
                      for w in (0.,selection['selected_weight'])]
                a,b=pair
                panels=a['rivers']['mean_root_value_change_bb']
                paired.append(dict(seed=seed,
                    mean_local_value_gain_bb={k:b['rivers']['mean_root_value_change_bb'][k]-panels[k] for k in panels},
                    historical_tv=[[p['historical']['all']['mean_tv'] for p in row['players']] for row in pair],
                    fresh_target_mse=[[p['fresh']['all']['legal_mse'] for p in row['players']] for row in pair]))
        report['assessment_comparison']=dict(selected_weight=selection['selected_weight'],pairs=paired,
            sufficient_river_positions=len(assessment)>=spec['gate']['minimum_validation_rivers'],
            assessment_used_for_selection=False,playing_strength_established=False,
            interpretation='Descriptive paired local-value and retention check; a new live continuation is needed to test whole-policy strength.')
        report.update(status='COMPLETE',source_manifest_sha256=sha256_file(state/'manifest.json'),
                      source_policy_sha256=sha256_file(policy),source_known_answers=probe_scores(runtime,source),
                      next_step='Inspect independent assessment before any live continuation; no production change is authorised by drift alone.')
    except BaseException as exc:
        report.update(status='FAILED',reason=f'{type(exc).__name__}: {exc}');raise
    finally:
        report['source_preserved']=bool(before) and all(p.exists() and sha256_file(p)==h for p,h in before.items())
        report['elapsed_seconds']=time.monotonic()-tick
        if report['status']=='COMPLETE' and not report['source_preserved']:
            report.update(status='FAILED',reason='Source integrity changed')
        write_json(output/'summary.json',report)
    if report['status']!='COMPLETE':raise RuntimeError(report.get('reason','Incomplete diagnostic'))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('state','policy','output'):p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--threads',type=int,default=8)
    p.add_argument('--max-seconds',type=float,default=4.5*3600);p.add_argument('--smoke',action='store_true')
    run(**vars(p.parse_args()))


if __name__=='__main__':main()
