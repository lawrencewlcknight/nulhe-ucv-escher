"""Two predeclared tests; two fitting seeds averaged WITHIN each duplicate deal."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
from .checkpointing import sha256_file
from .evaluation_stats import estimate, sample_plan
from .fo2_setup import verify_build
from .learning_evaluate import initialise, collect, validate_design
from .policy_reach_protocol import ARMS,FIT_SEEDS,PILOT_SEED,CONFIRMATION_SEED,PROTOCOL
from .policy_replay_artifacts import safe_path
from .train import write_json

ALPHA=.025
TESTS=('head_to_head','fo2_improvement')


def verified_policies(manifest,smoke):
    manifest=Path(manifest);fit=json.loads(manifest.read_text())
    if fit['status']!='COMPLETE' or fit['protocol']!=PROTOCOL or fit['smoke']!=smoke:
        raise ValueError('Completed fit with matching protocol/smoke mode required')
    rows=fit['results'];expected={(arm,seed) for arm in ARMS for seed in FIT_SEEDS}
    if len(rows)!=6 or {(r['arm'],r['fit_seed']) for r in rows}!=expected:
        raise ValueError('Exactly six predeclared fits required')
    specs={}
    for seed in FIT_SEEDS:
        matched=[r for r in rows if r['fit_seed']==seed]
        if len({r['initial_model_sha256'] for r in matched})!=1:
            raise ValueError('Unmatched initial weights')
    for r in rows:
        path=safe_path(manifest.parent,r['checkpoint'])
        if sha256_file(path)!=r['sha256']: raise ValueError('Export checksum mismatch')
        specs[f"{r['arm']}_{r['fit_seed']}"]=dict(kind='checkpoint',checkpoint=str(path))
    return specs,fit


def matchups():
    result=[]
    for i,seed in enumerate(FIT_SEEDS):
        a,b=f'adaptive_{seed}',f'corrected_{seed}'
        result.extend([(f'head_{seed}',b,a,100+i),
                       (f'corrected_{seed}',b,'opponent',200+i),
                       (f'adaptive_{seed}',a,'opponent',200+i)])
    return result


def observations(rows):
    return dict(head_to_head=np.asarray([np.mean([r[f'head_{s}']['mean_bb'] for s in FIT_SEEDS]) for r in rows]),
        fo2_improvement=np.asarray([np.mean([r[f'corrected_{s}']['mean_bb']-r[f'adaptive_{s}']['mean_bb']
                                             for s in FIT_SEEDS]) for r in rows]))


def plan_from_pilot(pilot,rate,remaining,*,smoke=False):
    minimum,maximum=(8,8) if smoke else (100000,400000)
    tests={k:sample_plan(v,minimum=minimum,maximum=maximum,effect_bb100=2.,alpha=ALPHA,power=.8)
           for k,v in observations(pilot).items()}
    selected=max(p['selected'] for p in tests.values())
    for p in tests.values():
        p['estimated_detectable_effect_bb100']*=np.sqrt(p['selected']/selected)
        p.update(selected=selected,capped=p['required']>selected)
    seconds=selected/rate
    return dict(tests=tests,selected=selected,pilot_excluded=True,
        capped=any(p['capped'] for p in tests.values()),
        expected_confirmation_seconds=seconds,budgeted_confirmation_seconds=seconds/.8,
        remaining_seconds=remaining,full_selected_sample_fits=seconds/.8<=remaining,
        sample_not_reduced_for_runtime=True,pilot_groups_per_second=rate)


def evaluate(manifest,output,*,assets=None,workers=8,max_seconds=21600,smoke=False,opponent='fo2'):
    specs,fit=verified_policies(manifest,smoke)
    # Fixed sampling is the correctness/variance reference, not another tournament.
    specs={k:v for k,v in specs.items() if not k.startswith('fixed_')}
    if opponent not in ('fo2','check_call') or (not smoke and opponent!='fo2'):
        raise ValueError('Production evaluation requires Fell Omen 2')
    pilot_n=4 if smoke else 10000
    validate_design(PILOT_SEED,workers,pilot_n,8 if smoke else 100000,
                    8 if smoke else 400000,max_seconds,2.)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    build=verify_build(assets) if opponent=='fo2' else None
    specs['opponent']=dict(kind=opponent,assets=str(Path(assets or '.').resolve()))
    manifest_hash=sha256_file(manifest)
    report=dict(status='STARTING',protocol=PROTOCOL,smoke=smoke,fit_sha256=manifest_hash,
        completed_groups=0,alpha_per_test=ALPHA,familywise_alpha=.05,
        unit='Mean of two matched-seed duplicate-pair outcomes on one common deal',
        inference_scope='Conditional on five frozen snapshots, one collected replay and two fixed fitting seeds; not training-seed uncertainty')
    write_json(output/'manifest.json',dict(**report,policies=specs,opponent_build=build,workers=workers,
        matchups=matchups(),tests=list(TESTS),pilot_groups=pilot_n,pilot_seed=PILOT_SEED,
        confirmation_seed=CONFIRMATION_SEED,target_effect_bb100=2.,power=.8,
        max_seconds=max_seconds,multiplicity='Bonferroni, two 97.5% intervals'))
    started=time.monotonic();deadline=started+max_seconds;main=[]
    try:
        with mp.get_context('spawn').Pool(workers,initializer=initialise,initargs=(specs,)) as pool:
            tick=time.monotonic()
            pilot=collect(pool,count=pilot_n,seed=PILOT_SEED,matchups=matchups(),path=output/'pilot.jsonl',
                          deadline=deadline,workers=workers)
            if len(pilot)!=pilot_n: raise TimeoutError('Incomplete pilot')
            plan=plan_from_pilot(pilot,pilot_n/(time.monotonic()-tick),deadline-time.monotonic(),smoke=smoke)
            report['plan']=plan;write_json(output/'plan.json',plan)
            if not plan['full_selected_sample_fits']:
                report['status']='INSUFFICIENT_TIME_FOR_SELECTED_SAMPLE'
            else:
                report['status']='CONFIRMING';write_json(output/'report.json',report)
                collect(pool,count=plan['selected'],seed=CONFIRMATION_SEED,matchups=matchups(),
                        path=output/'confirmatory.jsonl',deadline=deadline,workers=workers,rows=main)
                report['status']='COMPLETE' if len(main)==plan['selected'] else 'INCOMPLETE_TIME_LIMIT'
        if build is not None and verify_build(assets)!=build: raise ValueError('FO2 build changed')
        if sha256_file(manifest)!=manifest_hash: raise ValueError('Fit manifest changed')
        verified_policies(manifest,smoke)
    except TimeoutError as exc:
        report.update(status='INCOMPLETE_TIME_LIMIT',reason=str(exc))
    except BaseException as exc:
        report.update(status='FAILED',reason=f'{type(exc).__name__}: {exc}');raise
    finally:
        if len(main)>=2:
            complete=report['status']=='COMPLETE' and not smoke
            report['results']={k:estimate(v,alpha=ALPHA,complete=complete) for k,v in observations(main).items()}
            report['absolute_fo2_descriptive_95']={arm:estimate(
                [np.mean([r[f'{arm}_{s}']['mean_bb'] for s in FIT_SEEDS]) for r in main],complete=False)
                for arm in ('adaptive','corrected')}
        report.update(completed_groups=len(main),completed_hands=12*len(main),
                      elapsed_seconds=time.monotonic()-started)
        write_json(output/'report.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p.add_argument('--assets');p.add_argument('--workers',type=int,default=8)
    p.add_argument('--max-seconds',type=float,default=21600);p.add_argument('--smoke',action='store_true')
    p.add_argument('--opponent',default='fo2')
    if evaluate(**vars(p.parse_args()))['status']!='COMPLETE':raise SystemExit(2)


if __name__=='__main__':main()
