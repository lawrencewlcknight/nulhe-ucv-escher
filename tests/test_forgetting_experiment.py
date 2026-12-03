"""Preservation semantics, held-out groups, native collection and real Batch smoke."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from test_p104_supervision import frozen
from hulhe_escher import forgetting_data as data
from hulhe_escher import forgetting_fit as fitting
from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.forgetting_protocol import specification,FIT_SEEDS,PIN
from hulhe_escher.policy_replay_artifacts import read_metadata
from hulhe_escher.state_storage import save_sharded_training_state


@pytest.fixture
def replay_source(frozen,tmp_path):
    runtime,solver,state,policy=frozen
    rows=[data.collect(runtime,p,128,51+p) for p in range(2)]
    x=np.concatenate([r['x'] for r in rows]);m=np.concatenate([r['masks'] for r in rows])
    _,metadata=read_metadata(state)
    metadata['average_policy_trainer']['buffer']=dict(size=len(x),cur_id=len(x),infostate=x,
        q_value=m/m.sum(1,keepdims=True),q_value_mask=m,iteration=np.ones((len(x),1),np.float32))
    for t,s in zip(metadata['regret_trainers'],solver.regret_trainers):t['optimizer']=deepcopy(s.optimizer.state_dict())
    new=tmp_path/'source-with-replay';save_sharded_training_state(new,metadata)
    return runtime,new,policy


def test_signed_preservation_has_no_old_increment_and_keeps_strategy(frozen):
    runtime,_,_,_=frozen;t=runtime.solver.regret_trainers[0]
    old=np.array([[2.,4.,-3.],[-4.,-1.,-2.]],np.float32);m=np.ones_like(old)
    kept=fitting.preservation_target(old,17,2.3)
    assert kept[0,2]<0 and kept[1,1]<0
    np.testing.assert_allclose(fitting.probabilities(t,old,m),fitting.probabilities(t,kept,m),atol=1e-7)
    new=np.array([[.3,-.1,.4],[-.2,0,.1]],np.float32)
    expected=(torch.from_numpy(old).clamp_min(0)*(16**2.3)/(16**2.3+1.5)+torch.from_numpy(new)).numpy()
    np.testing.assert_array_equal(fitting.cumulative_target(old,new,17,2.3),expected)
    assert not np.allclose(kept,fitting.cumulative_target(old,new,17,2.3))


def test_local_output_cannot_modify_source_before_verification(tmp_path):
    from hulhe_escher.forgetting_experiment import run
    source=tmp_path/'source';source.mkdir();policy=tmp_path/'policy.pkl';policy.write_bytes(b'untouched')
    with pytest.raises(ValueError,match='overlap'):
        run(source,policy,source/'diagnostic',smoke=True)
    assert list(source.iterdir())==[] and policy.read_bytes()==b'untouched'


def test_native_collection_reproducible_source_rng_and_hooks_preserved(frozen):
    runtime,_,_,_=frozen
    np.random.seed(17);rng=np.random.get_state();old=runtime.solver.dfs
    before=deepcopy(runtime.solver.regret_trainers[0].model.state_dict())
    a=data.collect(runtime,0,12,77);b=data.collect(runtime,0,12,77)
    assert runtime.solver.dfs==old
    for k in a:np.testing.assert_array_equal(a[k],b[k])
    now=np.random.get_state();assert rng[0]==now[0] and rng[2:]==now[2:]
    np.testing.assert_array_equal(rng[1],now[1])
    assert all(torch.equal(v,before[k]) for k,v in runtime.solver.regret_trainers[0].model.state_dict().items())
    with pytest.raises(RuntimeError,match='forbidden'):runtime.solver.regret_trainers[0].add_data(None)


def test_historical_reservoir_splits_duplicates_and_excludes_fresh_anchors(replay_source):
    runtime,state,_=replay_source
    panel,report=data.historical_panel(state,runtime.encoder,128,16)
    again,_=data.historical_panel(state,runtime.encoder,128,16)
    for k in panel:np.testing.assert_array_equal(panel[k],again[k])
    assert report['unique_positions']<=report['sampled_rows']
    assert set(panel['partition'][panel['anchor']])=={'train'}
    assert len(set(panel['keys']))==len(panel['keys'])
    k=panel['keys'][np.flatnonzero(panel['anchor']&(panel['player']==0))[0]]
    ids=fitting.anchor_indices(panel,0,{k})
    assert k not in panel['keys'][ids]
    x=panel['x'][0].copy();x[x==0]=-0.
    assert data.key(x,panel['masks'][0])==panel['keys'][0]


def test_control_matches_native_batch_math_and_preservation_uses_separate_rng():
    torch.manual_seed(12)
    model=torch.nn.Linear(5,3);control=deepcopy(model)
    rng=np.random.default_rng(9);x=rng.normal(size=(40,5)).astype(np.float32)
    m=np.ones((40,3),np.float32);m[:10,0]=0
    y=rng.normal(size=(40,3)).astype(np.float32)*m
    d=dict(x=x,masks=m,keys=np.array(['00000002']*40))
    opt=torch.optim.Adam(model.parameters(),lr=.001);other=torch.optim.Adam(control.parameters(),lr=.001)
    sample=np.random.default_rng(21)
    for _ in range(5):
        idx=sample.choice(40,16,replace=False)
        loss=((control(torch.from_numpy(x[idx]))*torch.from_numpy(m[idx])-torch.from_numpy(y[idx]))**2).mean()
        other.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(control.parameters(),10.);other.step()
    fitting.fit(model,opt,d,y,seed=21,updates=5,batch=16,clip=10.,
        anchors=dict(x=x[:5],masks=m[:5]),anchor_target=y[:5],weight=0.,anchor_batch=2,check=lambda:None)
    for a,b in zip(model.parameters(),control.parameters()):torch.testing.assert_close(a,b,atol=0,rtol=0)


def test_validation_group_never_enters_optimizer():
    torch.manual_seed(2);a=torch.nn.Linear(2,3);b=deepcopy(a)
    x=np.array([[1.,2.],[3.,4.]],np.float32);m=np.ones((2,3),np.float32)
    d=dict(x=x,masks=m,keys=np.array(['00000002','00000000']))
    for model,value in [(a,0.),(b,1000.)]:
        y=np.array([[1.,0.,0.],[value,value,value]],np.float32)
        fitting.fit(model,torch.optim.Adam(model.parameters()),d,y,seed=1,updates=3,batch=2,clip=10,
            anchors=dict(x=x[:0],masks=m[:0]),anchor_target=y[:0],weight=1,anchor_batch=2,check=lambda:None)
    for pa,pb in zip(a.parameters(),b.parameters()):torch.testing.assert_close(pa,pb,atol=0,rtol=0)


def test_preservation_gradient_limits_interference_on_other_features():
    torch.manual_seed(44);original=torch.nn.Linear(1,3,bias=False)
    x=np.ones((1,1),np.float32);m=np.ones((1,3),np.float32)
    d=dict(x=x,masks=m,keys=np.array(['00000002']))
    anchors=dict(x=2*x,masks=m)
    teacher=fitting.prediction(original,anchors['x'],m)
    target=np.array([[2.,-3.,1.]],np.float32)
    errors=[]
    for weight in (0.,1.):
        model=deepcopy(original)
        fitting.fit(model,torch.optim.SGD(model.parameters(),lr=.03),d,target,seed=1,
            updates=20,batch=1,clip=10.,anchors=anchors,anchor_target=teacher,
            weight=weight,anchor_batch=1,check=lambda:None)
        errors.append(float(((fitting.prediction(model,anchors['x'],m)-teacher)**2).mean()))
    assert errors[1] < .5*errors[0]


def fake_run(seed,weight,tv,value,mse):
    row=dict(stage=1,rivers=dict(positions=24,mean_root_value_change_bb=dict(opponent_reach=value)),
        players=[dict(historical_validation={'all':dict(sampled_rows=100,mean_tv=tv)},
                      validation={'all':dict(rows=100,legal_mse=mse)})]*2)
    return dict(seed=seed,weight=weight,stages=[row,dict(row,stage=2)])


def test_drift_gate_requires_local_harm_both_seeds_and_fit_guard():
    spec=specification();controls=[fake_run(seed,0,.1,-.01,1.) for seed in FIT_SEEDS]
    assert fitting.harmful_drift(controls,spec)['passed']
    harmless=[fake_run(seed,0,.1,.01,1.) for seed in FIT_SEEDS]
    assert not fitting.harmful_drift(harmless,spec)['passed']
    assert fitting.candidate_weights(fitting.harmful_drift(harmless,spec),False)==()
    assert fitting.candidate_weights(fitting.harmful_drift(harmless,spec),True)==(.1,1.)
    good=[fake_run(seed,.1,.07,-.005,1.02) for seed in FIT_SEEDS]
    assert fitting.select(controls,good,spec)['selected_weight']==.1
    bad=[fake_run(seed,.1,.07,-.005,1.1) for seed in FIT_SEEDS]
    assert fitting.select(controls,bad,spec)['selected_weight']==0
    assert not fitting.select(controls,good,spec)['assessment_used']


@pytest.mark.parametrize('failure',['prepare','child','receipt'])
def test_cloud_failure_publishes_partial_reports_and_never_succeeds(tmp_path,monkeypatch,failure):
    from hulhe_escher import forgetting_cloud as cloud
    calls=[];monkeypatch.setattr(cloud,'storage',lambda *args:calls.append(args))
    def prepare_inputs(root):
        if failure=='prepare':raise RuntimeError('download failed')
        return root/'state',root/'policy',{}
    monkeypatch.setattr(cloud,'prepare_inputs',prepare_inputs)
    monkeypatch.setattr(cloud,'prepare',lambda *args,**kwargs:{'partial_checkpoint':True})
    def child(*args,**kwargs):
        if failure=='receipt':
            folder=tmp_path/'cloud/results/diagnostic';folder.mkdir()
            (folder/'summary.json').write_text(json.dumps(dict(status='FAILED',source_preserved=True)))
        return dict(returncode=1 if failure=='child' else 0,timed_out=False)
    monkeypatch.setattr(cloud,'run_child',child)
    with pytest.raises(RuntimeError):cloud.run_cloud(tmp_path/'cloud','gs://example-bucket/forgetting')
    assert json.loads((tmp_path/'cloud/results/cloud_status.json').read_text())['status']=='FAILED'
    assert calls[-1][0]=='cp' and str(calls[-1][1]).endswith('cloud_status.json')
    exclude=calls[-2][3]
    assert r'\.npz$' in exclude and r'\.npy$' in exclude


def test_real_spawned_end_to_end(replay_source,tmp_path):
    _,state,policy=replay_source;output=tmp_path/'diagnostic'
    before={p:sha256_file(p) for p in [*state.rglob('*'),policy] if p.is_file()}
    process=subprocess.run([sys.executable,'-m','hulhe_escher.forgetting_experiment','--state',str(state),
        '--policy',str(policy),'--output',str(output),'--workers','2','--threads','1','--max-seconds','180','--smoke'],
        capture_output=True,text=True,timeout=200)
    assert process.returncode==0,process.stdout+process.stderr
    r=json.loads((output/'summary.json').read_text())
    assert r['status']=='COMPLETE' and r['source_preserved']
    assert len(r['controls'])==2 and len(r['candidates'])==4
    assert r['selection']['selected_weight']==0 and r['specification']['policy_exports']==0
    assert all(x['source_optimizer_restored'] for x in r['controls']+r['candidates'])
    assert (output/'selection.json').stat().st_mtime <= (output/'assessment_references.json').stat().st_mtime
    assert all(sha256_file(p)==h for p,h in before.items())
    assert all('NaN' not in p.read_text() and 'Infinity' not in p.read_text() for p in output.rglob('*.json'))


def test_launcher_dry_run_provenance_and_budget(tmp_path,monkeypatch,capsys):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
    import launch_forgetting_batch as launcher
    calls=[];monkeypatch.setattr(launcher.subprocess,'run',lambda *a,**kw:calls.append(a))
    # source_archive uses subprocess for tracked-file discovery; replace only that
    # dependency so this test can enforce that main does not upload or submit.
    monkeypatch.setattr(launcher,'source_archive',lambda repo,path:path.write_bytes(b'fixture archive'))
    launcher.main(['--output',str(tmp_path/'bundle'),'--run-name','hulhe-forgetting-test'])
    assert not calls
    plan=json.loads(capsys.readouterr().out);job=json.loads((tmp_path/'bundle/job.json').read_text())
    assert plan['source']['iteration']==4262 and plan['max_task_hours']==6
    assert job['taskGroups'][0]['taskSpec']['maxRetryCount']==0
    assert job['taskGroups'][0]['taskSpec']['maxRunDuration']=='21600s'
    assert job['allocationPolicy']['instances'][0]['policy']['machineType']=='c4-standard-16'
    assert '--execute' not in (tmp_path/'bundle/batch.sh').read_text()
    with pytest.raises(ValueError,match='overlap'):
        launcher.build_bundle(tmp_path/'unsafe',run_name='child-run',bucket=PIN['source_uri'])
