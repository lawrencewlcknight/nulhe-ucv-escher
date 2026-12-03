"""Estimator parity, exact expectations, paired inference and cloud isolation."""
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
from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.diagnostic_probes import positions
from hulhe_escher.policy_replay_artifacts import read_metadata
from hulhe_escher.position_investigation.common import visible_position
from hulhe_escher.residual_moment_runtime import load_runtime, proposal, MomentRuntime
from hulhe_escher.residual_moment_exact import run as exact_run, toy
from hulhe_escher.residual_moment_positions import encounters, select_positions, analyse_position
from hulhe_escher.residual_moment_statistics import local_moments, summarise, aggregate, reach_summary
from hulhe_escher.residual_moment_audit import forecast
from hulhe_escher.strategic_audit.library import digest


@pytest.fixture(scope='module')
def exact(tmp_path_factory):
    path=tmp_path_factory.mktemp('moment-exact')/'exact.json'
    report=exact_run(path,max_seconds=120)
    assert report['status']=='COMPLETE'
    assert max(r['maximum_mean_error'] for r in report['recursive'])<1e-10
    assert max(r['maximum_error'] for r in report['reach'])<1e-10
    return path


def test_exhaustive_gate(exact):
    report=json.loads(exact.read_text())
    assert len(report['recursive'])==12 and len(report['reach'])==4


@pytest.mark.parametrize('mask',[[1,1,1],[0,1,1],[0,1,0]])
def test_support_floor_and_zero_mean_control(mask):
    variance=np.array([.0001,2.,100.]);mask=np.array(mask,bool)
    a=proposal(np.zeros(3),variance,mask,'current')
    b=proposal(np.zeros(3),variance,mask,'second_moment')
    np.testing.assert_array_equal(a,b)
    for arm in ('current','second_moment','uniform'):
        q=proposal([10,1,0],variance,mask,arm)
        assert np.all(q[mask]>=.2/mask.sum()) and np.all(q[~mask]==0)
        assert q.sum()==pytest.approx(1)
    with pytest.raises(ValueError,match='Nonfinite'):
        proposal([np.nan]*3,variance,mask,'second_moment')


@pytest.mark.parametrize('arm',['current','second_moment','uniform'])
@pytest.mark.parametrize('fold',[0,1])
def test_runtime_matches_native_recursive_estimator(frozen,monkeypatch,arm,fold):
    _,solver,state,policy=frozen
    runtime=load_runtime(state,policy,smoke=True)
    generator=torch.Generator().manual_seed(715)
    pairs=[(a.model,b.model) for a,b in zip(runtime.solver.regret_trainers,solver.regret_trainers)]
    pairs += [(a.target_model,b.target_model) for a,b in zip(runtime.solver.q_value_trainer.members,solver.q_value_trainer.members)]
    pairs += [(runtime.solver.calibration_trainer.target_model,solver.calibration_trainer.target_model)]
    with torch.no_grad():
        for i,(a,b) in enumerate(pairs):
            for p in a.parameters():p.copy_(torch.randn(p.shape,generator=generator)*.03)
            if i<2:list(a.parameters())[-1].copy_(torch.tensor([.1,.3,.6]))
            if i==4:list(a.parameters())[-1].copy_(torch.tensor([1.5,-2.]))
            b.load_state_dict(a.state_dict())
    solver.num_iteration=runtime.solver.num_iteration;solver.q_value_trainer.active_fold=fold
    if arm!='current':
        monkeypatch.setattr(solver,'_traverser_sampling_policy',lambda **kw:
            proposal(kw['residual_means'],kw['predicted_variances'],kw['legal_mask'],arm))
    for t in [*solver.regret_trainers,solver.ave_policy_trainer,solver.q_value_trainer]:
        monkeypatch.setattr(t,'add_data',lambda *a,**kw:None)
    monkeypatch.setattr(solver.calibration_trainer,'add',lambda *a,**kw:None)
    for s in [p['state'] for p in positions()]:
        hero=s.current_player()
        for seed in range(3):
            np.random.seed(seed)
            expected=solver.dfs(s.clone(),hero)
            actual,_=runtime.estimate(s.clone(),hero,fold,np.random.RandomState(seed),arm=arm)
            np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-8)
            # Enabling reach telemetry must leave the estimator and RNG identical.
            trace=[];rng=np.random.RandomState(seed)
            traced,_=runtime.estimate(s.clone(),hero,fold,rng,arm=arm,trace=lambda s,own,w:trace.append(w))
            assert traced==actual and all(np.isfinite(w) and w>0 for w in trace)


def test_beta_pins_and_writes_are_guarded(frozen):
    _,_,state,policy=frozen
    runtime=load_runtime(state,policy,smoke=True)
    with pytest.raises(RuntimeError,match='forbidden'):runtime.solver.iteration()
    with pytest.raises(ValueError,match='pinned'):load_runtime(state,policy)
    _,metadata=read_metadata(state);metadata=deepcopy(metadata)
    metadata['config']['fixed_control_variate_beta']=.5
    with pytest.raises(ValueError,match='beta=1'):MomentRuntime(metadata)


def test_local_moments_integrate_action_draw_exactly():
    means=np.array([0.,1.,4.]);variance=np.full(3,.01)
    bank=np.tile(np.stack([means-.1,means+.1])[None],(8,1,1))
    policy=np.full(3,1/3);mask=np.ones(3,bool)
    expected=toy()
    for arm in ('current','second_moment'):
        sample=np.tile(proposal(means,variance,mask,arm),(8,1))
        result=local_moments(bank,np.zeros((8,3)),sample,policy,mask)
        np.testing.assert_allclose(result['variance'].sum(),expected[arm]['total_advantage_variance'])
        np.testing.assert_allclose(result['mean'],means-means.mean())


def test_real_position_reference_and_paired_statistics(frozen):
    _,_,state,policy=frozen
    runtime=load_runtime(state,policy,smoke=True)
    position=dict(visible_position(positions()[0]['state']),id='river-test',priority=digest('test'),
                  component='one',partition='assessment',encounter_weight=1.,family='river')
    report,arrays=analyse_position(runtime,position,hidden=4,repeats=2,reference_repeats=2)
    assert report['reference_exact_given_hand'] and arrays['reference'].shape==(4,1,3)
    assert arrays['current'].shape==arrays['second_moment'].shape==(2,4,2,3)
    stats,replicas=summarise(report,arrays,replicas=40);report['statistics']=stats
    result=aggregate([report],{report['id']:replicas},bootstrap=50)
    assert result['components']==1  # Neither two folds nor eight continuations are eight positions.
    for f in (0,1):
        np.testing.assert_allclose(stats['local']['current']['folds'][f]['mean'],
                                   stats['local']['second_moment']['folds'][f]['mean'])
    json.dumps(stats,allow_nan=False)


def test_real_spawned_smoke_is_read_only(frozen,exact,tmp_path):
    _,_,state,policy=frozen
    before={p:sha256_file(p) for p in (*state.rglob('*'),policy) if p.is_file()}
    output=tmp_path/'audit'
    result=subprocess.run([sys.executable,'-m','hulhe_escher.residual_moment_audit',
        '--state',str(state),'--policy',str(policy),'--output',str(output),
        '--workers','2','--smoke','--max-seconds','240','--exact-report',str(exact)],
        timeout=260,capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    report=json.loads((output/'summary.json').read_text())
    assert report['status']=='COMPLETE' and report['source_preserved']
    assert len(report['positions'])==16 and not report['evidence_for_short_continuation']
    assert all(sha256_file(p)==h for p,h in before.items())
    panel=json.loads((output/'panel.json').read_text())
    a=[p for p in panel['positions'] if p['partition']=='assessment']
    b=[p for p in panel['positions'] if p['partition']=='pilot']
    assert len(b)==8
    assert not ({p['component'] for p in a}&{p['component'] for p in b})
    assert not ({p['trajectory'] for p in a}&{p['trajectory'] for p in b})
    for path in output.rglob('*.json'):
        json.loads(path.read_text(),parse_constant=lambda x:pytest.fail('Nonfinite JSON: '+x))


def test_panel_order_independent_and_reach_weights(frozen):
    _,_,state,policy=frozen
    runtime=load_runtime(state,policy,smoke=True)
    batch=encounters(runtime,0,64)
    a=select_positions(batch['rows'],smoke=True)
    b=select_positions(list(reversed(batch['rows'])),smoke=True)
    # Component IDs may follow union order; selected rows and splits must not.
    assert [(p['id'],p['partition']) for p in a['positions']]==[(p['id'],p['partition']) for p in b['positions']]
    summary=reach_summary([batch])
    assert summary['by_sampler_street']
    assert all(0<r['ess_fraction']<=1+1e-12 for r in summary['by_sampler_street'].values())


def test_forecast_requires_all_streets():
    rows=[dict(position=dict(board=list(range(s))),hidden_draws=4,continuation_repeats=2,
               reference_repeats=1 if s==5 else 2,stage_cpu_seconds=dict(ranges=1.,reference=2.,sampling=3.))
          for s in (0,3,4,5)]
    result=forecast(rows,[r['position'] for r in rows],workers=2,hidden=64,repeats=8,reference_repeats=8)
    assert result['estimated_cpu_seconds']==1188.
    with pytest.raises(ValueError,match='every street'):
        forecast(rows[1:],[],workers=2,hidden=64,repeats=8,reference_repeats=8)


def test_launcher_dry_run_archive_and_limits(tmp_path,monkeypatch,capsys):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
    import launch_residual_moment_batch as launcher
    calls=[];monkeypatch.setattr(launcher.subprocess,'run',lambda *a,**kw:calls.append(a))
    output=tmp_path/'bundle'
    launcher.main(['--run-name','hulhe-residual-moment-test','--output',str(output)])
    assert not calls;capsys.readouterr()
    plan=json.loads((output/'launch.json').read_text());job=json.loads((output/'job.json').read_text())
    assert plan['positions']==96 and plan['hidden_draws']==64 and plan['metadata_only_download']
    assert plan['training_iterations']==0 and plan['source_iteration']==4262
    assert job['taskGroups'][0]['taskSpec']['maxRunDuration']=='28800s'
    assert job['taskGroups'][0]['taskSpec']['maxRetryCount']==0
    assert plan['disk_gb']==100
    with tarfile.open(output/'source.tar.gz') as archive:
        names=archive.getnames()
        assert any(n.endswith('residual_moment_exact.py') for n in names)
        assert not any('/outputs/' in n or n.endswith('.env') for n in names)


def test_cloud_stops_at_exact_failure_and_uploads_receipt(tmp_path,monkeypatch):
    from hulhe_escher import residual_moment_cloud as cloud
    calls=[]
    monkeypatch.setattr(cloud,'run_child',lambda *a,**kw:dict(returncode=1,timed_out=False))
    monkeypatch.setattr(cloud,'storage',lambda *a:calls.append(a))
    monkeypatch.setattr(cloud,'prepare',lambda *a,**kw:pytest.fail('Input download before exact gate'))
    root=tmp_path/'cloud'
    with pytest.raises(RuntimeError,match='exact failed'):
        cloud.run_cloud(root,'gs://test-bucket/residual-moment')
    assert json.loads((root/'results/cloud_status.json').read_text())['status']=='FAILED'
    assert calls[-1][0]=='cp' and str(calls[-1][1]).endswith('cloud_status.json')
    with pytest.raises(ValueError,match='overlap'):
        cloud.run_cloud(tmp_path/'bad',cloud.PIN['source_uri'])
    assert not (tmp_path/'bad').exists()


def test_cloud_downloads_metadata_only_after_gate(tmp_path,monkeypatch):
    from hulhe_escher import residual_moment_cloud as cloud
    calls=[]
    def completed_gate(command,*a,**kw):
        receipt=Path(command[command.index('--output')+1])
        receipt.write_text(json.dumps(dict(status='COMPLETE')))
        return dict(returncode=0,timed_out=False)
    def prepare(uri,state,**kw):
        calls.append(kw)
        raise ValueError('fixture source rejection')
    monkeypatch.setattr(cloud,'run_child',completed_gate)
    monkeypatch.setattr(cloud,'prepare',prepare)
    monkeypatch.setattr(cloud,'storage',lambda *a:None)
    root=tmp_path/'cloud'
    with pytest.raises(ValueError,match='fixture source'):
        cloud.run_cloud(root,'gs://test-bucket/residual-moment')
    assert calls==[dict(metadata_only=True)]
    assert json.loads((root/'results/cloud_status.json').read_text())['status']=='FAILED'


def test_mean_guard_rejects_material_shift_even_with_lower_variance():
    reports=[];replicas={}
    for i in range(20):
        identity=str(i)
        reports.append(dict(id=identity,position=dict(component=identity,encounter_weight=1),
            statistics=dict(recursive={a:dict(variance_times_cpu_bb2_seconds=v)
                for a,v in [('current',2.),('second_moment',1.)]},paired_mean_difference_bb=[.2,0,0])))
        replicas[identity]=dict(scores=np.tile([2.,1.],(40,1)),means=np.tile([.2,0,0],(40,1)))
    result=aggregate(reports,replicas,bootstrap=50)
    assert result['estimated_efficiency_reduction']==.5 and result['interval95'][0]>.2
    assert not result['means_resolved_within_margin']
