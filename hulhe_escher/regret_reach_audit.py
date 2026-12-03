"""Complete small-game update audit, exact gates followed by matched learning runs."""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
from scipy.stats import t as student_t

from .p104_supervision import results
from .regret_reach_protocol import specification, ARMS
from .regret_reach_exact import run as exact_run
from .regret_reach_learning import run_one
from .train import write_json


def task(args):return run_one(**args)


def paired_summary(runs):
    report={}
    for regime in ('tabular','neural'):
        subset=[r for r in runs if r['regime']==regime]
        by_key={(r['arm'],r['seed']):r['curve'][-1]['average_exploitability'] for r in subset}
        seeds=sorted({r['seed'] for r in subset})
        comparisons=[]
        for candidate,control in [('adaptive_visit','fixed_visit'),('weighted_visit','adaptive_visit'),
                                  ('cf_sum','adaptive_visit'),('cf_sum','fixed_sum')]:
            differences=np.array([by_key[(candidate,s)]-by_key[(control,s)] for s in seeds])
            mean=float(differences.mean());interval=None
            if len(seeds)>1:
                radius=float(student_t.ppf(.975,len(seeds)-1)*differences.std(ddof=1)/np.sqrt(len(seeds)))
                interval=[mean-radius,mean+radius]
            comparisons.append(dict(candidate=candidate,control=control,
                paired_difference_chips=mean,interval95=interval,seed_differences=differences.tolist()))
        report[regime]=dict(seeds=seeds,comparisons=comparisons,
            final_mean_exploitability={a:float(np.mean([by_key[(a,s)] for s in seeds])) for a in ARMS},
            interpretation='Negative paired difference favours candidate. Four-seed, unadjusted exploratory intervals; no model/seed selection or Hold\'em performance claim.')
    return report


def forecast(pilots,config,workers):
    regimes={p['regime']:p for p in pilots}
    if set(regimes)!={'tabular','neural'}:raise ValueError('Both learning regimes require a pilot')
    cpu=sum(regimes[regime]['cpu_seconds']*config['iterations']/regimes[regime]['iterations']
        *len(ARMS)*len(config['seeds']) for regime in regimes)
    return dict(projected_cpu_seconds=cpu,conservative_wall_seconds=1.5*cpu/workers+180,
        safety_factor=1.5,sample_reduction_allowed=False,
        caveat='Excluded adaptive-arm pilots extrapolate the fixed matrix; startup/evaluation overhead and other arms may differ.')


def source_identity():
    root=Path(__file__).resolve().parents[1]
    files=['unbiased_escher/solver.py','vr_deep_cfr/variants.py','vr_deep_cfr/solver.py',
           'unbiased_escher/holdem_fitting.py','unbiased_escher/efficient_replay.py']
    return {f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}


def run(output,*,workers=8,max_seconds=7200,smoke=False):
    if workers<1 or not np.isfinite(max_seconds) or max_seconds<=0:raise ValueError('Positive worker/time limits required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    for folder in ('pilot','runs'):(output/folder).mkdir()
    config=specification(smoke);write_json(output/'protocol.json',config)
    identity=source_identity();write_json(output/'source_identity.json',identity)
    started=time.monotonic();deadline=started+max_seconds
    status=dict(status='RUNNING',protocol=config,workers=workers);runs=[];pool=None
    try:
        exact=exact_run(output/'exact',snapshots=config['exact_snapshots'],iterations=config['exact_iterations'],
                        max_seconds=min(1200,max_seconds))
        if exact['status']!='COMPLETE':raise RuntimeError('Exact gate/learning stage incomplete')
        pool=mp.get_context('spawn').Pool(workers)
        pilot_config=dict(config,iterations=2 if smoke else 4)
        tasks=[dict(arm='adaptive_visit',regime=regime,seed=120499,config=pilot_config,
                    output=str(output/'pilot'/f'{regime}.json'),deadline=deadline)
               for regime in config['regimes']]
        pilots=list(results(pool,task,tasks,deadline))
        projection=forecast(pilots,config,workers);write_json(output/'runtime_projection.json',projection)
        if not smoke and projection['conservative_wall_seconds']>deadline-time.monotonic():
            raise TimeoutError('Pilot projects insufficient remaining time; full matrix was not started')
        tasks=[dict(arm=arm,regime=regime,seed=seed,config=config,
                    output=str(output/'runs'/f'{regime}-{arm}-{seed}.json'),deadline=deadline)
               for regime in config['regimes'] for seed in config['seeds'] for arm in ARMS]
        for result in results(pool,task,tasks,deadline):
            runs.append(result)
            write_json(output/'progress.json',dict(completed=len(runs),planned=len(tasks)))
        if any(r['status']!='COMPLETE' for r in runs):raise RuntimeError('Incomplete learning run')
        runs.sort(key=lambda r:(r['regime'],r['seed'],r['arm']))
        status.update(status='COMPLETE',exact=exact,learning=paired_summary(runs),runs=runs,
            runtime_projection=projection,
            conclusion='Exact identities and separate learning curves distinguish visit-conditioned regression from per-trajectory regret accumulation. This audit does not establish a production Hold\'em fix.')
    except BaseException as exc:
        status.update(status='INCOMPLETE',reason=f'{type(exc).__name__}: {exc}',runs=runs);raise
    finally:
        if pool is not None:pool.terminate();pool.join()
        status.update(seconds=time.monotonic()-started,production_source_unchanged=source_identity()==identity)
        if not status['production_source_unchanged']:status['status']='FAILED_SOURCE_INTEGRITY'
        write_json(output/'summary.json',status)
        lines=['# Cumulative-regret reach audit','',status['status'],'',status.get('conclusion',status.get('reason',''))]
        if status['status']=='COMPLETE':
            lines += ['', 'Production target-cache parity and exact reach identities passed.',
                'For information-set-only proposals, own proposal reach cancels from the per-state infinite-data regression optimum. It still changes the shared-network loss weights.',
                '', '| Arm | Tabular final average exploitability | Neural final average exploitability |',
                '|---|---:|---:|']
            for arm in ARMS:
                lines.append(f"| {arm} | {status['learning']['tabular']['final_mean_exploitability'][arm]:.6f} | "
                             f"{status['learning']['neural']['final_mean_exploitability'][arm]:.6f} |")
            lines += ['', 'Values are Leduc chips/hand; lower is better. Paired seed intervals and all intermediate curves are in summary.json.',
                'Whole-loss reweighting is not equivalent to multiplying only the new advantage. Counterfactual-sum arms include missed information sets as zero contributions.',
                'The exact table critic and lagged calibration table isolate weighting; they do not reproduce neural critic/calibration optimisation.']
        (output/'report.md').write_text('\n'.join(lines)+'\n')
    if not status['production_source_unchanged']:raise RuntimeError('Production source changed during audit')
    return status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--max-seconds',type=float,default=7200);p.add_argument('--smoke',action='store_true')
    run(**vars(p.parse_args()))


if __name__=='__main__':main()
