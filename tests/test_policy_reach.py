"""Exact expectations, production inference parity, real smoke pipeline and Batch contract."""
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pytest
import torch

from hulhe_escher.checkpointing import save_policy_checkpoint,sha256_file,LoadedHULHEPolicy
from hulhe_escher.config import smoke_config,make_solver
from hulhe_escher.game import load_hulhe_game,serialisable_game_definition
from hulhe_escher.state_storage import build_training_state,save_sharded_training_state
from hulhe_escher.policy_reach_core import (FrozenSnapshot,PairedReservoir,load_rows,
    grouped,prefix_step,ratio_value,exact_mixture,trajectory)
from hulhe_escher.policy_reach_exact import run as exact_run
from hulhe_escher.policy_reach_experiment import collect,fit,partitions,read_inputs,replay_target_metrics
from hulhe_escher.policy_reach_evaluate import (evaluate,observations,plan_from_pilot,
    verified_policies,FIT_SEEDS,matchups)


@pytest.fixture(scope='module')
def frozen(tmp_path_factory):
    root=tmp_path_factory.mktemp('reach-sources');torch.set_num_threads(1)
    config=smoke_config()
    config.update(num_hiddens=16,structured_branch_width=8,average_policy_network_layers=[16,16],
                  critic_network_layers=[16,16],calibration_network_layers=[16,16],calibration_branch_width=8)
    solver=make_solver(config,seed=190,workers=1)
    rows=[]
    for i in range(5):
        solver.num_iteration=i+1
        # Positive, differing teachers prevent empty later-street smoke replay.
        with torch.no_grad():
            for trainer in solver.regret_trainers:
                trainer.model.output.bias.copy_(torch.tensor([.3+0.1*i,2.,.6]))
            solver.calibration_trainer.target_model.output.weight.normal_(0,.1)
        policy=root/f'P{i}.pkl';state=root/f'state{i}'
        save_policy_checkpoint(solver,policy,seed=190,config=config,checkpoint_row={})
        metadata=build_training_state(solver,seed=190,checkpoint_id=f'P{i}',repository_commit='smoke',
            config=config,captured_checkpoints=[])
        metadata.update(game=serialisable_game_definition(),encoder=solver.feature_encoder.metadata())
        save_sharded_training_state(state,metadata)
        rows.append(dict(label=f'P{i}',state=str(state),policy=str(policy),iteration=i+1,
            policy_sha256=sha256_file(policy),state_manifest_sha256=sha256_file(state/'manifest.json')))
    inputs=root/'inputs.json';inputs.write_text(json.dumps(dict(smoke=True,snapshots=rows)))
    return root,inputs,solver


def test_exact_leduc_and_two_stage(tmp_path):
    result=exact_run(tmp_path/'exact.json',max_seconds=60)
    assert result['status']=='COMPLETE'
    assert len(result['leduc'])==2
    for row in result['leduc']:
        assert row['players']==[0,1] and row['information_sets']>800
        assert row['maximum_unnormalized_mass_or_numerator_error']['corrected']<1e-12
        assert row['maximum_unnormalized_mass_or_numerator_error']['adaptive']>.01


def test_prefix_and_own_reach_are_separate():
    log=prefix_step(prefix_step(0,.5,.8),1/3,.2)
    assert ratio_value(log)==pytest.approx((.5/.8)*(1/3/.2))
    with pytest.raises(ValueError):prefix_step(0,.5,0)
    y,mass=exact_mixture(np.array([[.9,.1,0],[.1,.9,0]]),np.array([.5,.25]),[1,2])
    np.testing.assert_allclose(y,([.9*.5+.1,.1*.5+.9,0])/np.array(1.5))
    assert mass==pytest.approx(.375)
    assert exact_mixture(np.ones((2,3))/3,np.zeros(2),[1,2])==(None,0.)


def test_correction_changes_targets_and_masses_exactly_once():
    rows=dict(features=np.array([[0],[0],[1]],np.float32),
        targets=np.array([[1,0,0],[0,1,0],[0,0,1]],np.float32),masks=np.ones((3,3),np.float32),
        iteration=np.array([1.,2.,2.]),ratio=np.array([4.,1.,2.]))
    data,summary,counts=grouped(rows,corrected=True,final_iteration=2)
    idx=int(np.flatnonzero(data[0].full_batch().numpy()[:,0]==0)[0])
    np.testing.assert_allclose(data[1][idx],[.5,.5,0])
    # First group mass=8; other group=8. Reweighting only sampler could not do this.
    np.testing.assert_allclose(data[3],[1,1]);assert summary['unnormalized_mass']==16
    rows['ratio'][0]=float('inf')
    with pytest.raises(ValueError):grouped(rows,corrected=True,final_iteration=2)


def test_reservoir_pairs_are_aligned_and_order_reproducible(tmp_path):
    receipts=[]
    for run in range(2):
        r=PairedReservoir(tmp_path/str(run),10,1,71)
        for i in range(100):r.add((np.array([i],np.float32),[1,0,0],[1,1,1],i+1.,i+2.))
        receipts.append(r.finish())
    a,b=map(load_rows,receipts)
    for k in a:np.testing.assert_array_equal(a[k],b[k])
    np.testing.assert_array_equal(a['ratio'],a['features'][:,0]+2)
    np.testing.assert_array_equal(a['iteration'],a['features'][:,0]+1)
    assert receipts[0]['seen']==100 and receipts[0]['retained']==10


def test_frozen_inference_matches_production_on_all_streets(frozen):
    root,inputs,solver=frozen
    last=read_inputs(inputs,True)['snapshots'][-1]
    snapshot=FrozenSnapshot(last['state'],last['policy'])
    state=load_hulhe_game().new_initial_state();rng=np.random.default_rng(22);streets=set()
    while not state.is_terminal():
        if state.is_chance_node():
            actions,p=zip(*state.chance_outcomes());state.apply_action(int(rng.choice(actions,p=p)));continue
        actor=state.current_player();x=solver.feature_encoder.information_state(state,actor)
        expected=solver.regret_trainers[actor].get_policy(state,solver.num_iteration)
        np.testing.assert_array_equal(snapshot.policy(state,x),expected)
        q,disagreement=solver.q_value_trainer.get_baseline_and_disagreement(state,actor)
        np.testing.assert_array_equal(disagreement,np.zeros(3))
        means,variance,_=solver.calibration_trainer.predict_all(x,solver.num_iteration,disagreement,actor)
        expected_q=solver._traverser_sampling_policy(q_values=q,beta=np.ones(3),residual_means=means,
            predicted_variances=variance,policy=expected,legal_mask=state.legal_actions_mask())
        np.testing.assert_array_equal(snapshot.proposal(state,actor,x),expected_q)
        streets.add(int(x[snapshot.encoder.replay_context_columns()[1]].argmax()))
        state.apply_action(1)
    assert streets=={0,1,2,3}
    before=[p.clone() for m in snapshot.regrets for p in m.parameters()]
    list(trajectory(snapshot,0,np.random.default_rng(3)))
    assert all(torch.equal(a,b) for a,b in zip(before,[p for m in snapshot.regrets for p in m.parameters()]))


@pytest.fixture(scope='module')
def fitted(frozen,tmp_path_factory):
    sources,inputs,_=frozen;root=tmp_path_factory.mktemp('reach-smoke')
    hashes={p:sha256_file(p) for p in sources.rglob('*') if p.is_file()}
    collection=collect(inputs,root/'collection',root/'scratch',workers=2,smoke=True,max_seconds=120)
    result=fit(inputs,root/'collection/collection.json',root/'fit',threads=1,smoke=True,max_seconds=120)
    assert all(sha256_file(p)==h for p,h in hashes.items())
    return root,result,collection


def test_six_matched_fits_and_real_playable_exports(fitted):
    root,result,collection=fitted
    assert result['status']==collection['status']=='COMPLETE'
    assert len(collection['completed'])==20
    assert sum(r['trajectories'] for r in collection['completed'])==640
    specs,checked=verified_policies(root/'fit/experiment.json',True)
    assert len(specs)==6 and len(checked['results'])==6
    for seed in FIT_SEEDS:
        rows=[r for r in result['results'] if r['fit_seed']==seed]
        assert len({r['initial_model_sha256'] for r in rows})==1
        ab=rows[:2]
        assert ab[0]['partition_sha256']==ab[1]['partition_sha256']
        for row in rows:
            loaded=LoadedHULHEPolicy(load_hulhe_game(),root/'fit'/row['checkpoint'])
            assert loaded.checkpoint['resumable'] is False
            assert row['fit']['selected_update'] in (1,2)
            assert np.isfinite(row['exact_query_metrics']['all']['overall']['weighted_kl'])
    with pytest.raises(ValueError,match='smoke'):verified_policies(root/'fit/experiment.json',False)


def test_paired_evaluation_end_to_end(fitted):
    root,_,_=fitted
    report=evaluate(root/'fit/experiment.json',root/'evaluation',workers=2,max_seconds=120,
                    smoke=True,opponent='check_call')
    assert report['status']=='COMPLETE' and report['completed_groups']==8
    assert report['completed_hands']==96 and len(matchups())==6
    assert all(not r['confirmatory'] for r in report['results'].values())


def test_seed_averaging_and_power_plan_never_shrinks_for_runtime():
    rows=[]
    for i in range(10):
        row={}
        for j,s in enumerate(FIT_SEEDS):
            row.update({f'head_{s}':dict(mean_bb=i*(j+1)),
                f'corrected_{s}':dict(mean_bb=i+2*j),f'adaptive_{s}':dict(mean_bb=j)})
        rows.append(row)
    obs=observations(rows)
    assert obs['head_to_head'][2]==3 and obs['fo2_improvement'][2]==2.5
    fast=plan_from_pilot(rows,1000,1e8);slow=plan_from_pilot(rows,1000,1)
    assert fast['selected']==slow['selected']==400000
    assert fast['full_selected_sample_fits'] and not slow['full_selected_sample_fits']
    assert slow['capped'] and slow['sample_not_reduced_for_runtime']


def test_launcher_is_offline_and_archive_is_clean(tmp_path):
    repo=Path(__file__).resolve().parents[1];sys.path.insert(0,str(repo/'tools'))
    from launch_policy_reach_batch import build_bundle
    out=tmp_path/'bundle';plan=build_bundle(out,run_name='hulhe-policy-reach-test')
    assert plan['machine']=='c4-standard-16' and plan['workers']==8
    assert plan['adaptive_trajectories']==plan['fixed_trajectories']==500000
    assert plan['evaluation']['sample_not_reduced_for_runtime']
    job=json.loads((out/'job.json').read_text())
    subprocess.run(['bash','-n',str(out/'batch.sh')],check=True)
    with tarfile.open(out/'source.tar.gz') as tar:
        names=tar.getnames()
        assert any(n.endswith('policy_reach_cloud.py') for n in names)
        assert all(not any(x in n.split('/') for x in ('.env','.git','outputs')) for n in names)
    with pytest.raises(ValueError,match='overlap'):
        build_bundle(tmp_path/'bad',run_name='hulhe-plus24-20261116-063535')


def test_partition_membership_is_infoset_stable_and_disjoint():
    from unbiased_escher.replay_grouping import IndexedFeatureRows
    x=np.random.default_rng(8).normal(size=(1000,4)).astype(np.float32)
    a=partitions(IndexedFeatureRows(x,np.arange(len(x)),'cpu'))
    b=partitions(IndexedFeatureRows(x,np.arange(len(x))[::-1],'cpu'))
    assert sum(map(len,a.values()))==len(x)
    for k in a:
        assert set(a[k])==set(len(x)-1-b[k])
    assert not set(a['train']) & set(a['valid'])
    assert not set(a['audit']) & (set(a['train'])|set(a['valid']))


def test_direct_replay_diagnostic_reports_infinite_kl():
    from unbiased_escher.replay_grouping import IndexedFeatureRows
    x=np.array([[1.]],np.float32);features=IndexedFeatureRows(x,np.array([0]),'cpu')
    query=(features,torch.tensor([[.5,.5,0]]),torch.ones((1,3)),torch.ones(1))
    data=(features,torch.tensor([[1.,0,0]]),torch.ones((1,3)),torch.ones(1))
    key=x[0].tobytes()
    result=replay_target_metrics(data,query,np.array([0]),[key],{key:0})
    assert result['overall']['infinite_kl'] and result['overall']['weighted_kl'] is None
    assert result['overall']['weighted_action_l1']==1


def test_changed_source_manifest_rejected(frozen,tmp_path):
    _,inputs,_=frozen
    payload=json.loads(inputs.read_text());payload['snapshots'][0]['policy_sha256']='0'*64
    bad=tmp_path/'inputs.json';bad.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match='identity'):read_inputs(bad,True)
    with pytest.raises(ValueError,match='smoke'):read_inputs(inputs,False)


def test_cloud_preparation_fetches_metadata_only(frozen,tmp_path,monkeypatch):
    import shutil
    from hulhe_escher import policy_reach_cloud as cloud
    root,inputs,_=frozen;sources=json.loads(inputs.read_text())['snapshots'];calls=[]
    pins=[dict(label=r['label'],run=r['label'],iteration=r['iteration'],policy_sha256=r['policy_sha256'])
          for r in sources]
    monkeypatch.setattr(cloud,'SNAPSHOTS',pins)
    def prepare(uri,dest,*,metadata_only):
        assert metadata_only;calls.append(uri)
        source=next(r for r in sources if '/'+r['label']+'/' in uri)
        shutil.copytree(source['state'],dest)
    def storage(command,uri,dest):
        assert command=='cp'
        source=next(r for r in sources if uri.endswith('/'+r['label']+'.pkl'))
        shutil.copyfile(source['policy'],dest)
    monkeypatch.setattr(cloud,'prepare',prepare);monkeypatch.setattr(cloud,'storage',storage)
    path=cloud.prepare_inputs(tmp_path/'prepared');payload=json.loads(path.read_text())
    assert len(calls)==5 and not payload['historical_replay_downloaded']
    assert len(payload['snapshots'])==5


def test_cloud_exact_gate_failure_publishes_status_without_collection(tmp_path,monkeypatch):
    from hulhe_escher import policy_reach_cloud as cloud
    calls=[]
    monkeypatch.setattr(cloud,'run_child',lambda *args,**kw:dict(timed_out=False,returncode=1))
    monkeypatch.setattr(cloud,'prepare_inputs',lambda *_:pytest.fail('Exact gate was bypassed'))
    monkeypatch.setattr(cloud,'storage',lambda *args:calls.append(args))
    root=tmp_path/'failed'
    with pytest.raises(RuntimeError,match='exact failed'):
        cloud.run_cloud(root,'gs://test-results/policy-reach-test')
    status=json.loads((root/'results/cloud_status.json').read_text())
    assert status['status']=='FAILED'
    assert calls[-1][0]=='cp' and str(calls[-1][1]).endswith('cloud_status.json')


def test_insufficient_time_never_starts_confirmation(fitted,tmp_path,monkeypatch):
    from hulhe_escher import policy_reach_evaluate as module
    calls=[]
    class Pool:
        def __enter__(self):return self
        def __exit__(self,*args):pass
    class Context:
        def Pool(self,*args,**kwargs):return Pool()
    monkeypatch.setattr(module.mp,'get_context',lambda *_:Context())
    def collect_mock(pool,**kw):
        calls.append(kw['seed'])
        return [{name:dict(mean_bb=float(i)) for name,_,_,_ in matchups()} for i in range(4)]
    monkeypatch.setattr(module,'collect',collect_mock)
    monkeypatch.setattr(module,'plan_from_pilot',lambda *args,**kw:dict(selected=400000,full_selected_sample_fits=False))
    result=module.evaluate(fitted[0]/'fit/experiment.json',tmp_path/'too-short',
        smoke=True,opponent='check_call',max_seconds=10)
    assert result['status']=='INSUFFICIENT_TIME_FOR_SELECTED_SAMPLE'
    assert len(calls)==1 and result['completed_groups']==0 and 'results' not in result
