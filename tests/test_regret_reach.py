"""Expected increments versus loss optima, production traversal and repeated fits."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pytest
import torch

from hulhe_escher.regret_reach_tree import Tree,divide,production_targets,expected_fit
from hulhe_escher.regret_reach_exact import exact_gate,prescribed,independent_counterfactual,cache_parity
from hulhe_escher.regret_reach_collect import Calibration,Collector,fitting_data
from hulhe_escher.regret_reach_learning import Fitter,run_one
from hulhe_escher.regret_reach_protocol import specification,ARMS
from hulhe_escher.regret_reach_audit import forecast,paired_summary,source_identity


@pytest.fixture(scope='module')
def tree():
    torch.set_num_threads(1)
    return Tree()


def test_exact_gate_distinguishes_sum_regression_and_gradient(tree):
    result=exact_gate(tree,4)
    assert result['status']=='COMPLETE'
    assert max(result['maximum_identity_errors'].values())<1e-10
    assert min(result['negative_controls'].values())>1e-5
    assert result['cumulative_history'][-1]['corrected_cumulative_error']<1e-10
    assert result['cached_target_check']['maximum_cached_vs_uncached_target_error']<1e-6


def test_counterfactual_reference_matches_independent_open_spiel_recursion(tree):
    policy,proposal=prescribed(tree,17,zero=True)
    for hero in (0,1):
        d=tree.expectations(policy,proposal,hero)
        np.testing.assert_allclose(d['cf'],independent_counterfactual(tree,policy,hero),atol=1e-12)
        assert (d['mass'][tree.players==hero]==0).any()


def test_production_discount_clips_previous_not_new_increment():
    previous=np.array([[-4.,2.,3.]])
    increments=np.array([[-1.,-3.,.5]])
    np.testing.assert_allclose(production_targets(previous,increments,2),[[-1.,-2.2,1.7]])
    np.testing.assert_array_equal(production_targets(previous,increments,1),increments)


def test_corrected_sums_include_missed_information_sets(tree):
    hero=0;i=int(np.flatnonzero(tree.players==hero)[0])
    rows=dict(ids=np.array([i,i]),advantages=np.array([[1.,2.,0],[1.,2.,0]]),
              ratio=np.array([.5,.5]),inverse_own=np.array([2.,2.]),trajectories=10)
    ids,values,weights=fitting_data(tree,rows,hero,'cf_sum')
    np.testing.assert_allclose(values[ids==i],[[.4,.8,0.]])
    assert len(ids)==sum(tree.players==hero) and not values[ids!=i].any()
    assert np.all(weights==1)
    _,fixed,_=fitting_data(tree,rows,hero,'fixed_sum')
    np.testing.assert_allclose(fixed[ids==i],[[.2,.4,0.]])
    visit_ids,visit_values,visit_weights=fitting_data(tree,rows,hero,'weighted_visit')
    np.testing.assert_array_equal(visit_values,rows['advantages'])  # Weight the full loss, not the increment.
    np.testing.assert_array_equal(visit_weights,rows['ratio'])
    assert len(visit_ids)==2


@pytest.mark.parametrize('hero',[0,1])
def test_actual_native_dfs_counterfactual_sample_mean_and_rng(hero):
    tree=Tree('kuhn_poker');cal=Calibration(tree,54);collector=Collector(tree,cal)
    policy,proposal=prescribed(tree,18)
    proposal=cal.proposals(hero)
    expected=tree.expectations(policy,proposal,hero)['cf']
    before=deepcopy(np.random.get_state())
    n=5000
    rows=collector.collect(policy,hero,2,'cf_sum',n,871+hero)
    after=np.random.get_state()
    assert before[0]==after[0] and before[2:]==after[2:]
    np.testing.assert_array_equal(before[1],after[1])
    values=np.zeros((n,tree.count,3))
    np.add.at(values,(rows['trajectory'],rows['ids']),rows['advantages']*rows['inverse_own'][:,None])
    difference=np.abs(values.mean(0)-expected)
    se=values.std(0,ddof=1)/np.sqrt(n)
    assert np.all(difference<6*se+1e-10)
    assert len(np.unique(rows['trajectory']))<=n


def test_exact_reweighting_does_not_imply_new_conditional_targets(tree):
    policy,proposal=prescribed(tree,8)
    d=tree.expectations(policy,proposal,0)
    f=tree.expectations(policy,tree.uniform,0)
    old=np.random.default_rng(9).normal(size=(tree.count,3))*tree.masks
    a=expected_fit(tree,d,old,9,'adaptive_visit',0)
    w=expected_fit(tree,d,old,9,'weighted_visit',0)
    fixed=expected_fit(tree,f,old,9,'fixed_visit',0)
    np.testing.assert_allclose(a,w,atol=1e-12);np.testing.assert_allclose(a,fixed,atol=1e-12)
    assert np.max(np.abs(d['mass']/d['mass'].sum()-f['mass']/f['mass'].sum()))>.001


def test_weighted_fitter_matches_native_updates_for_constant_weights(tree):
    config=specification(True)
    torch.manual_seed(17);np.random.seed(17);native=Fitter(tree,config,17)
    torch.manual_seed(17);np.random.seed(17);weighted=Fitter(tree,config,17)
    ids=np.flatnonzero(tree.players==0)[:24]
    values=np.random.default_rng(19).normal(size=(len(ids),3))*tree.masks[ids]
    native.fit(0,ids,values,np.ones(len(ids)),5,lambda:None)
    # A constant different from one forces the new weighted fitting path.
    weighted.fit(0,ids,values,np.full(len(ids),2.),5,lambda:None)
    for a,b in zip(native.trainers[0].model.parameters(),weighted.trainers[0].model.parameters()):
        torch.testing.assert_close(a,b,atol=2e-7,rtol=2e-6)
    left=native.trainers[0].optimizer.state_dict()['state']
    right=weighted.trainers[0].optimizer.state_dict()['state']
    for key in left:
        for value in left[key]:
            torch.testing.assert_close(left[key][value],right[key][value],atol=2e-7,rtol=2e-6)


@pytest.mark.parametrize('arm',ARMS)
def test_repeated_neural_updates_use_fresh_replay_and_adaptive_feedback(arm,tmp_path):
    c=specification(True)
    report=run_one(arm,'neural',751,c,tmp_path/(arm+'.json'))
    assert report['status']=='COMPLETE' and len(report['diagnostics'])==3
    assert report['maximum_lagged_proposal_change']>0
    assert np.isfinite(report['curve'][-1]['average_exploitability'])
    for row in report['diagnostics']:
        for p in row['players']:
            assert p['fit']['updates'] in (0,c['fitting_updates'])
            if arm in ('fixed_sum','cf_sum'):
                assert p['fit']['rows']==p['information_sets']
            else:assert p['fit']['rows']==p['rows']
    assert any(p['fitted_mse_vs_sample_mean'] is not None for r in report['diagnostics'] for p in r['players'])


def test_full_spawned_smoke_and_read_only_production(tmp_path):
    before=source_identity();output=tmp_path/'audit'
    process=subprocess.run([sys.executable,'-m','hulhe_escher.regret_reach_audit','--output',str(output),
        '--workers','2','--smoke','--max-seconds','180'],capture_output=True,text=True,timeout=200)
    assert process.returncode==0,process.stdout+process.stderr
    result=json.loads((output/'summary.json').read_text())
    assert result['status']=='COMPLETE' and result['production_source_unchanged']
    assert len(result['runs'])==10 and source_identity()==before
    assert len(result['exact']['learning']['runs'])==6
    assert all(row['interval95'] is None for r in result['learning'].values() for row in r['comparisons'])
    assert all(r['seed']!=120499 for r in result['runs'])
    for p in output.rglob('*.json'):
        json.loads(p.read_text(),parse_constant=lambda x:pytest.fail('Nonfinite JSON: '+x))


def test_pilot_forecast_and_missing_regime():
    c=specification();pilots=[dict(regime=r,cpu_seconds=4.,iterations=4) for r in ('tabular','neural')]
    result=forecast(pilots,c,8)
    assert result['projected_cpu_seconds']==3200.
    assert result['conservative_wall_seconds']==780.
    assert not result['sample_reduction_allowed']
    with pytest.raises(ValueError,match='Both learning'):forecast(pilots[:1],c,8)


def test_batch_is_dry_by_default_and_contains_only_source(tmp_path,monkeypatch,capsys):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
    import launch_regret_reach_batch as launcher
    calls=[];monkeypatch.setattr(launcher.subprocess,'run',lambda *a,**kw:calls.append(a))
    output=tmp_path/'bundle'
    launcher.main(['--run-name','hulhe-regret-reach-test','--output',str(output)])
    capsys.readouterr();assert not calls
    plan=json.loads((output/'launch.json').read_text());job=json.loads((output/'job.json').read_text())
    assert plan['learning_runs']==40 and not plan['checkpoint_downloads']
    assert job['taskGroups'][0]['taskSpec']['maxRunDuration']=='10800s'
    assert job['taskGroups'][0]['taskSpec']['maxRetryCount']==0
    with tarfile.open(output/'source.tar.gz') as archive:
        names=archive.getnames()
        assert 'hulhe_escher/regret_reach_collect.py' in names
        assert not any(n.startswith('outputs/') or n.endswith('.env') for n in names)


def test_cloud_failure_publishes_analytical_receipt(tmp_path,monkeypatch):
    from hulhe_escher import regret_reach_cloud as cloud
    calls=[]
    monkeypatch.setattr(cloud,'run_child',lambda *a,**kw:dict(returncode=1,timed_out=False))
    monkeypatch.setattr(cloud,'storage',lambda *a:calls.append(a))
    root=tmp_path/'cloud'
    with pytest.raises(RuntimeError,match='failed or timed out'):cloud.run_cloud(root,'gs://test-bucket/hulhe-regret-reach-test')
    assert json.loads((root/'results/cloud_status.json').read_text())['status']=='FAILED'
    assert calls[-1][0]=='cp' and str(calls[-1][1]).endswith('cloud_status.json')
