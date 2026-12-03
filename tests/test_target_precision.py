"""Actual estimators, posterior weighting, untouched assessment and fresh policies."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import numpy as np
import pytest
import torch

from test_p104_supervision import frozen
from hulhe_escher.checkpointing import sha256_file,LoadedHULHEPolicy
from hulhe_escher.diagnostic_probes import positions
from hulhe_escher.policy_replay_artifacts import read_metadata
from hulhe_escher.position_investigation.common import visible_position
from hulhe_escher.supervision_positions import encounters
from hulhe_escher.supervision_runtime import conditional_ranges,exact_river_q
from hulhe_escher.target_precision_runtime import load_runtime,centered_proposal,small_subtree
from hulhe_escher.target_precision_exact import run as exact_run
from hulhe_escher.target_precision_protocol import PROTOCOL,ARMS,FIT_SEEDS,specification
from hulhe_escher.target_precision_positions import select_positions,analyse
from hulhe_escher.target_precision_statistics import summarise,select,aggregate
from hulhe_escher.target_precision_train import ProbeCollector,configuration,restore,train_one,validate_audit
from hulhe_escher.target_precision_evaluate import observations,sample_plan


def test_actual_estimator_exhaustive_rng_gate(tmp_path):
    r=exact_run(tmp_path/'gate.json')
    assert r['maximum_error']<1e-10 and len(r['recursive'])==56
    assert r['hidden_average']['variance']==pytest.approx(4*r['hidden_average']['four_sample_variance'])


@pytest.mark.parametrize('mask',[[1,1,1],[0,1,1],[0,1,0]])
def test_centered_sampler_norm_and_support(mask):
    mask=np.array(mask,bool);p=np.array([.1,.2,.7])*mask;p/=p.sum()
    mu=np.array([1.,2.,3.]);var=np.array([.1,.4,.7])
    q=centered_proposal(mu,var,p,mask)
    assert np.all(q[mask]>=.2/mask.sum()) and not q[~mask].any()
    assert q.sum()==pytest.approx(1)
    if mask.sum()>1:
        scores=np.sqrt((var+mu**2)*(1-2*p+mask.sum()*p*p))*mask
        expected=.8*scores/scores.sum()+.2*mask/mask.sum()
        np.testing.assert_allclose(q,expected)


def test_terminal_actions_have_exact_payoffs_even_with_bad_critics(frozen):
    _,_,source,policy=frozen;runtime=load_runtime(source,policy,True)
    s=positions()[0]['state'];hero=s.current_player();p=runtime.policy(s)
    q=np.zeros(3)
    for a in s.legal_actions():assert s.child(a).is_terminal();q[a]=s.child(a).returns()[hero]/runtime.solver.max_utility
    expected=(q-p@q)*np.asarray(s.legal_actions_mask())
    for arm in ('terminal_exact','all_actions','river_exact','combined'):
        for seed in range(4):np.testing.assert_allclose(runtime.target(s,hero,0,np.random.default_rng(seed),arm),expected)
    assert small_subtree(s)[0] and not small_subtree(s,limit=1)[0]


def test_current_parity_with_previous_frozen_production_runtime(frozen):
    old,_,source,policy=frozen;new=load_runtime(source,policy,True)
    for s in [p['state'] for p in positions()]:
        for fold in (0,1):
            for seed in range(3):
                a,x=old.estimate(s.clone(),s.current_player(),fold,np.random.RandomState(seed))
                b,y=new.estimate(s.clone(),s.current_player(),fold,np.random.RandomState(seed))
                np.testing.assert_allclose(a,b);np.testing.assert_allclose(x['advantage'],y['advantage'])


def test_hidden_posterior_information_and_cold_cost(frozen):
    _,_,source,policy=frozen;runtime=load_runtime(source,policy,True);s=positions()[0]['state'];p=visible_position(s)
    hands,roots,weights,_=conditional_ranges(runtime,p)
    assert len(hands)==990 and weights[0].sum()==pytest.approx(1)
    hero=p['hero'];x=runtime.encoder.information_state(roots[0],hero)
    for i in (1,40,100):
        np.testing.assert_array_equal(x,runtime.encoder.information_state(roots[i],hero))
        np.testing.assert_array_equal(runtime.policy(roots[0]),runtime.policy(roots[i]))
    position=dict(p,id='terminal',priority='12345678',partition='validation',component='a',encounter_weight=1.)
    report,arrays=analyse(runtime,position,arms=ARMS,hidden=4,repeats=2,reference_samples=8)
    assert report['reference']['exact']
    assert np.all(arrays['hand4_cpu']>=report['stage_cpu_seconds']['ranges'])
    stats,reps=summarise(report,arrays,replicas=16);report['statistics']=stats
    assert stats['terminal_exact']['within_hidden_variance_bb2']==[0.,0.,0.]
    assert np.isfinite(stats['hand4']['variance_times_cpu_bb2_seconds'])
    choice=select([report]);report['position']['partition']='assessment'
    with pytest.raises(ValueError,match='validation'):select([report])
    a=aggregate([report],{'terminal':reps},choice['selected'],bootstrap=20)
    assert a['components']==1


def test_split_connects_orbits_and_whole_deals(frozen):
    runtime,_,_,_=frozen;rows=encounters(runtime,0,160)
    a,b=select_positions(rows,True),select_positions(list(reversed(rows)),True)
    assert a==b
    partitions={}
    for p in a['positions']:partitions.setdefault(p['component'],set()).add(p['partition'])
    assert all(len(v)==1 for v in partitions.values())


def test_probes_do_not_add_replay_or_change_main_rng_and_returns(frozen):
    _,_,source,_=frozen;_,m=read_metadata(source);c=configuration(m,True)
    a,b=restore(m,c,91),restore(m,c,91)
    x=ProbeCollector(a,'current',91,fraction=1.);y=ProbeCollector(b,'combined',91,fraction=1.)
    s=positions()[0]['state'];hero=s.current_player()
    np.random.seed(52);va=a.dfs(s.clone(),hero);ra=deepcopy(np.random.get_state())
    np.random.seed(52);vb=b.dfs(s.clone(),hero);rb=deepcopy(np.random.get_state())
    assert va==vb and x.probes==y.probes==1
    np.testing.assert_array_equal(ra[1],rb[1]);assert ra[2:]==rb[2:]
    assert len(a.regret_trainers[hero].buffer)==len(b.regret_trainers[hero].buffer)==1
    assert len(a.ave_policy_trainer.buffer)==len(b.ave_policy_trainer.buffer)==0
    assert a.q_value_trainer.fold_sizes()==b.q_value_trainer.fold_sizes()


def test_gate_rejects_unproven_candidate():
    r=dict(status='COMPLETE',protocol=PROTOCOL,smoke=False,source_preserved=True,
           selection=dict(selected='combined'),eligible_for_strength_followup=False)
    with pytest.raises(ValueError,match='did not support'):validate_audit(r)
    r['eligible_for_strength_followup']=True;assert validate_audit(r)=='combined'
    r['selection']['selected']='current'
    with pytest.raises(ValueError,match='alternative'):validate_audit(r)


def test_short_learning_exports_legal_information_only_policy(frozen,tmp_path):
    _,_,source,policy=frozen;before=sha256_file(policy)
    r=train_one(str(source),str(policy),tmp_path/'train','combined',FIT_SEEDS[0],smoke=True)
    assert r['status']=='COMPLETE' and r['completed_iterations']==2
    loaded=LoadedHULHEPolicy(load_runtime(source,policy,True).game,r['checkpoint'])
    for s in [p['state'] for p in positions()]:
        p=loaded.action_probabilities(s);assert sum(p.values())==pytest.approx(1)
    assert sha256_file(policy)==before


def test_seed_averaging_and_confirmation_not_shrunk():
    rows=[]
    for i in range(8):
        r={}
        for j,s in enumerate(FIT_SEEDS):
            r[f'head_{s}']=dict(mean_bb=(-1)**i*(j+1))
            r[f'candidate_{s}']=dict(mean_bb=i+j)
            r[f'control_{s}']=dict(mean_bb=i)
        rows.append(r)
    o=observations(rows);np.testing.assert_allclose(o['fo2_improvement'],.5)
    p=sample_plan(rows,1.,1.,False)
    assert not p['full_sample_fits'] and p['selected']>=100000 and p['pilot_excluded']


def test_spawned_audit_smoke_preserves_source_and_locks_selection(frozen,tmp_path):
    _,_,source,policy=frozen;output=tmp_path/'audit'
    run=subprocess.run([sys.executable,'-m','hulhe_escher.target_precision_audit','--state',str(source),
        '--policy',str(policy),'--output',str(output),'--workers','2','--smoke','--max-seconds','240'],
        capture_output=True,text=True,timeout=260)
    assert run.returncode==0,run.stdout+run.stderr
    r=json.loads((output/'summary.json').read_text())
    assert r['status']=='COMPLETE' and r['source_preserved'] and not r['eligible_for_strength_followup']
    assert len(r['positions'])==8
    stamp=(output/'selection.json').stat().st_mtime
    for p in r['positions']:
        if p['position']['partition']=='assessment':assert (output/'positions'/(p['id']+'.json')).stat().st_mtime>=stamp
    for path in output.rglob('*.json'):
        json.loads(path.read_text(),parse_constant=lambda x:pytest.fail('Nonfinite JSON: '+x))


def test_launch_dry_run_both_phases_and_source_archive(tmp_path,monkeypatch,capsys):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
    import launch_target_precision_batch as launch
    calls=[];monkeypatch.setattr(launch.subprocess,'run',lambda *a,**kw:calls.append(a))
    for phase in ('audit','strength'):
        args=['--output',str(tmp_path/phase),'--run-name','hulhe-target-'+phase,'--phase',phase]
        if phase=='strength':args+=['--audit-uri','gs://example-bucket/prior']
        launch.main(args);job=json.loads((tmp_path/phase/'job.json').read_text())
        assert job['taskGroups'][0]['taskSpec']['maxRetryCount']==0
        with tarfile.open(tmp_path/phase/'source.tar.gz') as tar:
            assert 'hulhe_escher/target_precision_train.py' in tar.getnames()
            assert not any(n.startswith('outputs/') or n.endswith('.env') for n in tar.getnames())
    assert not calls;capsys.readouterr()


def test_cloud_gate_before_download_and_failure_receipt(tmp_path,monkeypatch):
    from hulhe_escher import target_precision_cloud as cloud
    calls=[]
    def storage(*args):
        calls.append(args)
        if args[0]=='cp' and str(args[1]).endswith('audit/summary.json'):
            Path(args[2]).write_text(json.dumps(dict(status='INCOMPLETE')))
    monkeypatch.setattr(cloud,'storage',storage)
    monkeypatch.setattr(cloud,'prepare_inputs',lambda *a:pytest.fail('Downloaded before gate'))
    with pytest.raises(ValueError,match='matching'):
        cloud.run_cloud(tmp_path/'cloud','gs://example-bucket/new','strength','gs://example-bucket/prior')
    assert json.loads((tmp_path/'cloud/results/cloud_status.json').read_text())['status']=='FAILED'
    assert calls[-1][0]=='cp' and str(calls[-1][1]).endswith('cloud_status.json')


def test_spawned_training_and_paired_evaluation_smoke(frozen,tmp_path):
    _,_,state,policy=frozen
    audit=tmp_path/'audit.json';output=tmp_path/'training'
    audit.write_text(json.dumps(dict(status='COMPLETE',protocol=PROTOCOL,smoke=True,source_preserved=True,
        selection=dict(selected='combined'),source_policy_sha256=sha256_file(policy),
        source_manifest_sha256=sha256_file(state/'manifest.json'))))
    p=subprocess.run([sys.executable,'-m','hulhe_escher.target_precision_train','--state',str(state),
        '--policy',str(policy),'--audit',str(audit),'--output',str(output),'--max-seconds','180','--smoke'],
        capture_output=True,text=True,timeout=200)
    assert p.returncode==0,p.stdout+p.stderr
    r=json.loads((output/'summary.json').read_text());assert len(r['runs'])==4 and r['source_preserved']
    for seed in FIT_SEEDS:
        assert len({row['initial_policy_hash'] for row in r['runs'] if row['seed']==seed})==1
    evaluation=tmp_path/'evaluation'
    p=subprocess.run([sys.executable,'-m','hulhe_escher.target_precision_evaluate','--manifest',str(output/'summary.json'),
        '--output',str(evaluation),'--opponent','check_call','--workers','2','--max-seconds','120','--smoke'],
        capture_output=True,text=True,timeout=140)
    assert p.returncode==0,p.stdout+p.stderr
    r=json.loads((evaluation/'report.json').read_text())
    assert r['status']=='COMPLETE' and r['completed_groups']==8
    assert all(not x['confirmatory'] for x in r['results'].values())
