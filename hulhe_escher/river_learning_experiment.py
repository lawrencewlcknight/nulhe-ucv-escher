"""Frozen Wide P320 range-aware river learning, audit and paired strength test."""
import argparse
import json
import math
from pathlib import Path
import time
import traceback

from .checkpointing import sha256_file
from .fo2_setup import DEFAULT_ASSETS, verify_build, asset_manifest, bridge_fingerprint
from .game import serialisable_game_definition
from .river_learning_protocol import specification, POLICY_SHA256
from .river_learning_data import make_dataset
from .river_learning_repair import repair_dataset
from .river_learning_training import fit_models
from .river_learning_audit import audit
from .river_learning_evaluate import evaluate
from .river_resolving_experiment import correctness_gate
from .train import write_json


def run(policy,output,*,assets=DEFAULT_ASSETS,smoke=False,workers=None,resume_dataset=None,max_seconds=None):
    policy, output = Path(policy).resolve(),Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    spec = specification(smoke)
    if workers is not None:
        if workers<1 or workers>8: raise ValueError('Workers must be between one and eight')
        spec['workers']=workers
    if smoke: spec['workers']=min(2,spec['workers'])
    digest = sha256_file(policy)
    if not smoke and digest!=POLICY_SHA256:
        raise ValueError('Experiment requires the pinned Wide P320 playable policy')
    spec['policy_sha256']=digest
    budget=spec['guards']['total_seconds']
    if max_seconds is not None:
        if not math.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError('Positive finite experiment time budget required')
        budget=min(budget,max_seconds)
    started=time.monotonic(); deadline=started+budget
    report=dict(protocol=spec['protocol'],status='STARTING',smoke=smoke,stages={},
        source_policy_sha256=digest,base_retrained=False,replay_downloaded=False,
        reused_teacher_dataset=resume_dataset is not None,
        auxiliary_fits_restarted=resume_dataset is not None)
    report['available_experiment_seconds']=budget
    write_json(output/'specification.json',spec)
    write_json(output/'game.json',serialisable_game_definition())
    def stage(name):
        report.update(status=name,elapsed_seconds=time.monotonic()-started)
        write_json(output/'report.json',report)
    def stop(stage_name):
        return min(deadline,time.monotonic()+spec['guards'][stage_name+'_seconds'])
    try:
        stage('PREFLIGHT')
        write_json(output/'correctness.json',correctness_gate())
        if not smoke:
            write_json(output/'opponent.json',dict(build=verify_build(assets),
                commit=asset_manifest()['commit'],bridge_fingerprint=bridge_fingerprint(),
                free_fold='check',name='Fell Omen 2'))
        stage('REPAIRING_SAVED_TARGETS' if resume_dataset is not None else 'GENERATING_TARGETS')
        tick=time.monotonic()
        if resume_dataset is None:
            data=make_dataset(policy,output/'dataset',spec,spec['workers'],stop('data'),smoke)
        else:
            data=repair_dataset(resume_dataset,output/'dataset',spec,stop('data'))
        report['stages']['data']=dict(seconds=time.monotonic()-tick,status=data['status'])
        if data['status']!='COMPLETE':
            raise RuntimeError('Predeclared teacher panel incomplete; no fitting on a selected subset')
        stage('FITTING')
        tick=time.monotonic()
        fits=fit_models(output/'dataset',output/'fits',spec,stop('fitting'))
        report['stages']['fitting']=dict(seconds=time.monotonic()-tick,models=len(fits['models']))
        if len(fits['models'])!=4: raise RuntimeError('Both seeds and both fitting arms required')
        stage('AUDITING')
        tick=time.monotonic()
        assessment=audit(output/'dataset',output/'fits',output/'audit',spec,stop('audit'))
        report['stages']['audit']=dict(seconds=time.monotonic()-tick,status=assessment['status'])
        if assessment['status']!='COMPLETE': raise RuntimeError('Held-out audit incomplete')
        stage('EVALUATING')
        tick=time.monotonic()
        evaluation=evaluate(policy,output/'fits',assets,output/'evaluation',spec=spec,deadline=deadline)
        report['stages']['evaluation']=dict(seconds=time.monotonic()-tick,status=evaluation['status'])
        report['evaluation']=evaluation
        if evaluation['status']!='COMPLETE':
            raise RuntimeError('Confirmation incomplete or infeasible; diagnostics preserved')
        report['status']='SMOKE_COMPLETE' if smoke else 'COMPLETE'
    except BaseException as exc:
        report.update(failed_stage=report['status'], status='FAILED',
                      reason=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        raise
    finally:
        report.update(elapsed_seconds=time.monotonic()-started,source_preserved=sha256_file(policy)==digest)
        if not report['source_preserved']: report.update(status='FAILED',reason='Frozen source changed')
        write_json(output/'report.json',report)
    if not report['source_preserved']: raise RuntimeError('Frozen source changed')
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--assets',default=str(DEFAULT_ASSETS))
    parser.add_argument('--workers',type=int)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume-dataset',help='Immutable solved dataset; rebuild samples without new collection or solving')
    parser.add_argument('--max-seconds',type=float,help='Remaining coordinator budget, capped by the original experiment guard')
    print(json.dumps(run(**vars(parser.parse_args(argv))),indent=2))


if __name__=='__main__': main()
