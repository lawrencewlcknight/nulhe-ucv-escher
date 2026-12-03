"""Hold out assessment, bootstrap common board/deal and hidden-hand blocks."""
from collections import defaultdict
from statistics import NormalDist
import numpy as np

from .supervision_statistics import decomposition
from .target_precision_positions import rng_for
from .target_precision_protocol import ARMS


def values(arrays,arm,mask,scale,ids=None):
    data=arrays[arm] if ids is None else arrays[arm][:,ids]
    cpu=arrays[arm+'_cpu'] if ids is None else arrays[arm+'_cpu'][:,ids]
    ds=[decomposition(d*scale) for d in data]
    score=float(np.mean([d['variance'][mask].sum()*c.mean() for d,c in zip(ds,cpu)]))
    mean=np.mean([d['mean'] for d in ds],axis=0)
    return score,mean


def summarise(report,arrays,replicas=256):
    scale=report['bb_scale'];mask=np.array(report['legal_mask'],bool);arms=report['arms']
    h=arrays[arms[0]].shape[1];result={};samples={a:[] for a in arms}
    ref=arrays['reference']*scale;cov=arrays['reference_cov']*scale**2
    rng=rng_for(12,int(report['position']['priority'][:8],16))
    for arm in arms:
        score,mean=values(arrays,arm,mask,scale)
        ds=[decomposition(d*scale) for d in arrays[arm]]
        # Shared hidden hands correlate the two folds. Estimate mean uncertainty
        # from fold-averaged hidden blocks, never by counting folds as new hands.
        mean_variance=(arrays[arm].mean(axis=(0,2))*scale).var(axis=0,ddof=1)/h
        noise=mean_variance+np.diag(cov)
        bias_squared=np.maximum((mean-ref)**2-noise,0.)
        budget=256*float(arrays['current_cpu'].mean())
        result[arm]=dict(variance_times_cpu_bb2_seconds=score,mean_bb=mean.tolist(),
            reference_error_bb=(mean-ref).tolist(),cpu_seconds_per_target=float(arrays[arm+'_cpu'].mean()),
            reference_error_se_bb=np.sqrt(noise).tolist(),
            projected_equal_cpu_mse_bb2=float(bias_squared[mask].sum()+score/budget),
            equal_cpu_budget_seconds=budget,
            mse_caveat='256 baseline-target CPU budget; truncated noise-corrected bias estimate is descriptive, not evidence of unbiasedness.',
            within_hidden_variance_bb2=np.mean([d['within'] for d in ds],axis=0).tolist(),
            between_hidden_variance_raw_bb2=np.mean([d['between_unclipped'] for d in ds],axis=0).tolist(),
            total_variance_bb2=np.mean([d['variance'] for d in ds],axis=0).tolist())
    for _ in range(replicas):
        ids=rng.integers(h,size=h)
        reference=rng.multivariate_normal(ref,cov,check_valid='raise')
        for arm in arms:
            score,mean=values(arrays,arm,mask,scale,ids)
            samples[arm].append([score,*mean,*(mean-reference)])
    return result,{k:np.asarray(v) for k,v in samples.items()}


def select(reports):
    if not reports or any(r['position']['partition']!='validation' for r in reports):
        raise ValueError('Candidate selection requires validation only')
    weights=np.array([r['position']['encounter_weight'] for r in reports]);weights/=weights.sum()
    scores={a:float(weights@np.array([r['statistics'][a]['variance_times_cpu_bb2_seconds'] for r in reports])) for a in ARMS}
    candidate=min(ARMS,key=lambda a:scores[a])
    return dict(selected=candidate,scores=scores,assessment_used=False,
        rule='Lowest encounter-weighted variance times cold CPU cost on validation; current wins ties.')


def aggregate(reports,replicas,candidate,bootstrap=2000):
    if not reports:raise ValueError('Empty assessment')
    weights=np.array([r['position']['encounter_weight'] for r in reports],float);weights/=weights.sum()
    point=np.array([[r['statistics'][a]['variance_times_cpu_bb2_seconds'] for a in ('current',candidate)] for r in reports])
    means=np.array([np.array(r['statistics'][candidate]['mean_bb'])-r['statistics']['current']['mean_bb'] for r in reports])
    errors=np.array([r['statistics'][candidate]['reference_error_bb'] for r in reports])
    clusters=defaultdict(list)
    for i,r in enumerate(reports):clusters[r['position']['component']].append(i)
    keys=sorted(clusters);rng=rng_for(13,len(reports));draws=[]
    for _ in range(bootstrap):
        ids=[i for k in rng.choice(keys,len(keys)) for i in clusters[k]]
        ww=weights[ids];ww/=ww.sum();rows=[]
        for i in ids:
            item=replicas[reports[i]['id']];b=rng.integers(len(item['current']))
            a,c=item['current'][b],item[candidate][b]
            rows.append([a[0],c[0],*(c[1:4]-a[1:4]),*c[4:7]])
        draws.append(ww@np.asarray(rows))
    draws=np.array(draws);score=weights@point
    valid=draws[:,0]>0
    if score[0]<=0 or not valid.any():return dict(estimable=False,components=len(keys),positions=len(reports))
    reduction=1-draws[valid,1]/draws[valid,0]
    # Nine coordinate checks for each family: overall, turn, river x 3 actions.
    z=NormalDist().inv_cdf(1-.05/(2*18))
    center=np.r_[weights@means,weights@errors];se=draws[:,2:].std(0,ddof=1)
    intervals=np.stack([center-z*se,center+z*se],axis=1)
    return dict(estimable=True,components=len(keys),positions=len(reports),
        reduction=float(1-score[1]/score[0]),interval95=np.quantile(reduction,[.025,.975]).tolist(),
        variance_times_cpu_bb2_seconds=score.tolist(),
        paired_mean_difference_bb=center[:3].tolist(),reference_error_bb=center[3:].tolist(),
        simultaneous_mean_intervals_bb=intervals.tolist(),means_resolved=bool(np.max(np.abs(intervals))<=.05),
        uncertainty='Paired board/deal-component bootstrap then common hidden blocks; folds/repeats stay together. Independent reference covariance included.',
        caveat='Cold CPU microtiming and finite hidden blocks; intervals conditional on this checkpoint and sampled panel.')
