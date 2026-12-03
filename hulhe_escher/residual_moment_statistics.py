"""Paired, clustered uncertainty; folds and repeated continuations are not positions."""
from collections import defaultdict
from statistics import NormalDist

import numpy as np

from .residual_moment_protocol import ARMS, BOOTSTRAPS, MATERIAL_MEAN_BB
from .residual_moment_positions import rng_for
from .residual_moment_runtime import proposal
from .supervision_statistics import decomposition


def score(data, cpu, mask):
    return float(np.mean([decomposition(d)['variance'][mask].sum()*c.mean()
                          for d,c in zip(data,cpu)]))


def local_moments(bank, controls, samples, policy, mask):
    """Analytically integrate the root draw; sample only downstream returns.

    Conditional second moments use the paired forced-action bank. Correct for
    finite-repeat noise when squaring its estimated conditional mean.
    """
    h,r,_=bank.shape
    transform=np.eye(3)-policy[:,None];transform[:,~mask]=0
    mean_draws=bank@transform
    mean=mean_draws.mean(1)
    mean_noise=mean_draws.var(1,ddof=1)/r
    second=np.zeros((h,3))
    for action in np.flatnonzero(mask):
        q=controls[:,None,:]+np.eye(3)[action][None,None,:]*(
            bank[:,:,action]-controls[:,None,action])[:,:,None]/samples[:,None,action,None]
        advantage=q@transform
        second+=samples[:,action,None]*np.mean(advantage**2,axis=1)
    within=second-mean**2+mean_noise
    between_raw=mean.var(0,ddof=1)-mean_noise.mean(0)
    return dict(mean=mean.mean(0),within=within.mean(0),between_unclipped=between_raw,
                between=np.maximum(between_raw,0),variance=within.mean(0)+np.maximum(between_raw,0))


def summarise(report, arrays, *, replicas=256):
    mask=np.asarray(report['legal_mask'],bool);policy=np.asarray(report['policy']);scale=report['bb_scale']
    h,r=arrays['current'].shape[1:3]
    result=dict(recursive={},local={},calibration=[],reference=[])
    for arm in ARMS:
        data=arrays[arm]*scale;cpu=arrays[arm+'_cpu']
        folds=[]
        for f in (0,1):
            d=decomposition(data[f])
            folds.append({k:v.tolist() for k,v in d.items()})
        result['recursive'][arm]=dict(variance_times_cpu_bb2_seconds=score(data,cpu,mask),
            cpu_seconds_per_target=float(cpu.mean()),folds=folds,
            nodes_per_target=float(arrays[arm+'_nodes'].mean()),
            correction_abs_bb_quantiles=(np.quantile(arrays[arm+'_correction'],[.5,.95,.99,1])*scale).tolist(),
            minimum_sample_probability=float(arrays[arm+'_probability'].min()))
        local=[]
        for f in (0,1):
            sample=np.array([proposal(mu,var,mask,arm) for mu,var in zip(arrays['means'][f],arrays['variances'][f])])
            moments=local_moments(arrays['bank'][f]*scale,arrays['controls'][f]*scale,sample,policy,mask)
            # Ordinary one-action cost, not the cost of generating all branches.
            cost=float(np.mean(arrays['root_cpu'][f]+np.sum(sample*arrays['bank_cpu'][f].mean(1),axis=1)))
            local.append(dict(**{k:v.tolist() for k,v in moments.items()},
                expected_cpu_seconds=cost,variance_times_cpu_bb2_seconds=float(moments['variance'][mask].sum()*cost)))
        result['local'][arm]=dict(folds=local,
            variance_times_cpu_bb2_seconds=float(np.mean([x['variance_times_cpu_bb2_seconds'] for x in local])),
            cost_caveat='Forced-action suffix timing plus measured root inference; approximate amortised one-action cost.')
    reference=arrays['reference']*scale
    reference_means=reference.mean(1)
    for f in (0,1):
        residual=arrays['bank'][f]-arrays['controls'][f,:,None,:]
        result['calibration'].append(dict(fold=f,predicted_mean_bb=(arrays['means'][f].mean(0)*scale).tolist(),
            empirical_mean_bb=(residual.mean((0,1))*scale).tolist(),
            predicted_second_moment_bb2=((arrays['variances'][f]+arrays['means'][f]**2).mean(0)*scale**2).tolist(),
            empirical_second_moment_bb2=((residual**2).mean((0,1))*scale**2).tolist()))
        for arm in ARMS:
            difference=(arrays[arm][f]*scale).mean(1)-reference_means
            result['reference'].append(dict(fold=f,arm=arm,mean_discrepancy_bb=difference.mean(0).tolist(),
                paired_standard_error_bb=(difference.std(0,ddof=1)/np.sqrt(h)).tolist(),
                interpretation='Includes hidden-draw and reference rollout uncertainty; descriptive, not a bias verdict.'))
    result['reference_mean_bb']=reference_means.mean(0).tolist()
    result['reference_standard_error_bb']=(reference_means.std(0,ddof=1)/np.sqrt(h)).tolist()
    result['paired_mean_difference_bb']=((arrays['second_moment']-arrays['current'])*scale).mean((0,1,2)).tolist()
    # Resample hidden-hand BLOCKS jointly across folds, arms, and references.
    # Retain all repeated continuations inside a block: resampling them again
    # would double-count their contribution to the noisy hidden-hand means.
    rng=rng_for(8,int(report['position']['priority'][:8],16))
    rep_scores=np.zeros((replicas,2));rep_means=np.zeros((replicas,3))
    for b in range(replicas):
        ids=rng.integers(h,size=h)
        for a,arm in enumerate(ARMS[:2]):
            rep_scores[b,a]=score(arrays[arm][:,ids]*scale,arrays[arm+'_cpu'][:,ids],mask)
        rep_means[b]=((arrays['second_moment'][:,ids]-arrays['current'][:,ids])*scale).mean((0,1,2))
    return result,dict(scores=rep_scores,means=rep_means)


def aggregate(reports, replicas, *, bootstrap=BOOTSTRAPS):
    if not reports:
        raise ValueError('No assessment positions')
    clusters=defaultdict(list)
    for r in reports:
        clusters[r['position']['component']].append(r)
    keys=sorted(clusters);rng=rng_for(9,len(reports))
    def combine(rows, replica=False):
        numerator=np.zeros(2);mean=np.zeros(3);denominator=0.
        for row in rows:
            weight=row['position']['encounter_weight'];denominator+=weight
            if replica:
                data=replicas[row['id']];b=int(rng.integers(len(data['scores'])))
                scores,means=data['scores'][b],data['means'][b]
            else:
                scores=np.array([row['statistics']['recursive'][a]['variance_times_cpu_bb2_seconds'] for a in ARMS[:2]])
                means=np.asarray(row['statistics']['paired_mean_difference_bb'])
            numerator+=weight*scores;mean+=weight*means
        return numerator/denominator,mean/denominator
    point,mean=combine(reports)
    reductions=[];mean_draws=[]
    for _ in range(bootstrap):
        chosen=rng.choice(keys,size=len(keys),replace=True)
        rows=[row for key in chosen for row in clusters[key]]
        scores,draw=combine(rows,True)
        if scores[0]>0:reductions.append(1-scores[1]/scores[0])
        mean_draws.append(draw)
    if point[0]<=0 or not reductions:
        return dict(positions=len(reports),components=len(keys),estimable=False,
                    reason='Zero estimated control variance; no efficiency ratio can be established.')
    interval=np.quantile(reductions,[.025,.975]).tolist()
    # Mean guards for overall + four street summaries, three action coordinates.
    # Bonferroni normal intervals are deliberately more conservative than the
    # primary percentile interval. Low precision is reported as inconclusive.
    z=NormalDist().inv_cdf(1-.05/(2*15))
    se=np.std(mean_draws,axis=0,ddof=1)
    intervals=np.stack([mean-z*se,mean+z*se],axis=1)
    return dict(positions=len(reports),components=len(keys),estimable=True,
        current_variance_times_cpu_bb2_seconds=float(point[0]),
        candidate_variance_times_cpu_bb2_seconds=float(point[1]),
        estimated_efficiency_reduction=float(1-point[1]/point[0]),interval95=interval,
        paired_mean_difference_bb=mean.tolist(),simultaneous_mean_intervals_bb=intervals.tolist(),
        means_resolved_within_margin=bool(np.max(np.abs(intervals))<=MATERIAL_MEAN_BB),
        material_mean_margin_bb=MATERIAL_MEAN_BB,
        uncertainty='Paired board/deal-component bootstrap, then shared hidden-hand blocks; folds and continuations retained within blocks.',
        caveat='Intervals condition on this frozen checkpoint and encounter sample; CPU microtiming is noisy.')


def reach_summary(batches):
    weights=defaultdict(list);nodes=defaultdict(int);costs=defaultdict(float)
    for batch in batches:
        for k,v in batch['weights'].items():weights[k].extend(v)
        for k,v in batch['nodes'].items():nodes[k]+=v
        for k,v in batch['cpu_seconds'].items():costs[k]+=v
    result={}
    for key,values in weights.items():
        w=np.asarray(values,float)
        if not np.all(np.isfinite(w)) or np.any(w<=0):
            raise ValueError('Nonfinite/unusable unclipped reach correction')
        # Normalise for numerical stability, without changing ESS or tail values.
        scaled=w/w.max()
        result[key]=dict(rows=len(w),ess=float(scaled.sum()**2/(scaled@scaled)),
            ess_fraction=float(scaled.sum()**2/(scaled@scaled)/len(w)),
            weight_quantiles=np.quantile(w,[0,.5,.95,.99,1]).tolist())
    return dict(by_sampler_street=result,nodes=dict(nodes),cpu_seconds=dict(costs),
        nodes_per_cpu_second={k:nodes[k]/costs[k] for k in nodes},
        note='Complete-trajectory prefixes, unclipped fixed-uniform/actual proposal ratios. Includes trace overhead; not the primary cost measurement. No average-policy replay or fitting.')
