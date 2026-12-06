"""Production target isolation, recovery, statistical design and fresh Batch contract."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tarfile
import numpy as np
import pytest
import torch

from hulhe_escher.config import baseline_config, make_solver, validate_config
from hulhe_escher.precision56_config import configuration, specification, CHECKPOINT_HOURS
from hulhe_escher.precision_training import STAT_KEYS
from hulhe_escher.precision56_preflight import collect_signature
from hulhe_escher.precision56_evaluate import comparisons, observations, panel
from hulhe_escher import precision56_evaluate, precision56_experiment, scaling_experiment
from hulhe_escher.training_state import read_training_state
from test_optimization import assert_tree_equal


@pytest.fixture(autouse=True)
def one_thread():torch.set_num_threads(1)


def test_locked_standard_recipe_and_defaults():
    c=configuration();old=baseline_config()
    assert set(c)-set(old)=={'policy_group_sampling','regret_target_estimator'}
    assert all(c[k]==v for k,v in old.items())
    assert CHECKPOINT_HOURS==(4,8,14,20,26,32,38,44,50,56)
    s=make_solver(configuration(True),seed=43)
    assert sum(p.numel() for p in s.regret_trainers[0].model.parameters())==180867
    assert s._precision_runtime is None
    for k,v in [('fixed_control_variate_beta',.5),('sampling_uniform_floor_mass',.1),
                ('regret_target_estimator','unknown')]:
        with pytest.raises(ValueError):validate_config(dict(c,**{k:v}))


def test_frozen_collection_preserves_rng_visits_and_nonregret_replay():
    control=collect_signature(False,32);candidate=collect_signature(True,32)
    assert control['signature']==candidate['signature']
    assert candidate['precision']['precision_turn_targets']>0
    assert candidate['precision']['precision_river_targets']>0
    assert candidate['precision']['precision_guard_nodes']>0


def test_replacement_matches_confirmed_runtime_and_does_not_mutate_state():
    from hulhe_escher.diagnostic_probes import positions
    from hulhe_escher.target_precision_runtime import attached_runtime
    from hulhe_escher.position_investigation.common import visible_position
    s=make_solver(configuration(True),seed=43);s.num_iteration=3;s.episode=9
    river=positions()[0]['state'];turn=s.game.new_initial_state()
    for a in river.history():
        turn.apply_action(a)
        if not turn.is_chance_node() and len(visible_position(turn)['board'])==4:break
    for state in [turn,river]:
        hero=state.current_player();before=state.serialize()
        for fold in (0,1):
            s.q_value_trainer.active_fold=fold
            rng=np.random.default_rng(np.random.SeedSequence([43,3,9,hero,len(state.history()),560612]))
            expected=attached_runtime(s).target(state,hero,fold,rng,'combined')
            actual=s._regret_target_for_record(state,hero,np.zeros(3))
            np.testing.assert_array_equal(actual,expected)
            assert state.serialize()==before and s.q_value_trainer.active_fold==fold
    pre=s.skip_chance_state(s.game.new_initial_state());old=np.array([1.,2.,3.])
    assert s._regret_target_for_record(pre,pre.current_player(),old) is old


def test_worker_collection_uses_precision_and_restores_private_stream():
    from unbiased_escher.grouped_parallel_solver import StructuredGroupedTraversalWorker
    from unbiased_escher.parallel_solver import ParallelUnbiasedControlVariateEscher
    c=configuration(True);driver=make_solver(c,seed=44)
    snapshot=ParallelUnbiasedControlVariateEscher._inference_snapshot(driver)
    remove=['cache_frozen_critic_targets','max_num_iterations','preserve_evaluation_rng',
            'evaluate_initial_policy','early_evaluation_node_thresholds']
    kwargs={k:v for k,v in c.items() if k not in remove}
    worker=StructuredGroupedTraversalWorker('HULHE',kwargs,55,16)
    first=worker.collect(16,0,1,snapshot,1,1)
    assert first['architecture_stats']['precision_targets']>0
    state=worker.continuation_state()
    expected=worker.collect(16,1,17,None,1,1)
    worker.restore_continuation_state(state)
    actual=worker.collect(16,1,17,snapshot,1,2)
    for k in ['regret','average_policy','q_folds','calibration','nodes_touched']:
        assert_tree_equal(expected[k],actual[k])
    for key in STAT_KEYS:
        if not key.endswith('seconds'):assert expected['architecture_stats'][key]==actual['architecture_stats'][key]


@pytest.mark.parametrize('workers', [1, pytest.param(2, marks=pytest.mark.skipif(
    os.environ.get('HULHE_RUN_RAY_TESTS') != '1', reason='Opt-in local Ray process test'))])
def test_process_resume_exact(tmp_path, workers):
    config=tmp_path/'config.json';config.write_text(json.dumps(configuration(True)))
    cmd=[sys.executable,'-m','hulhe_escher.train','--config',str(config),'--seed','43',
         '--threads','1','--workers',str(workers),'--policy-every','1','--checkpoint-every','1','--recovery-seconds','0']
    for name,n,resume in [('control',2,False),('continued',1,False),('continued',2,True)]:
        r=subprocess.run([*cmd,'--output',str(tmp_path/name),'--iterations',str(n),
            *(['--resume'] if resume else [])],capture_output=True,text=True,timeout=240)
        assert r.returncode==0,r.stdout[-2000:]+r.stderr[-4000:]
    a,b=[read_training_state(tmp_path/n/'state_000002') for n in ['control','continued']]
    for k in ['regret_trainers','average_policy_trainer','q_ensemble','calibration',
              'gate_controller','rng','replay_rng','actors']:
        assert_tree_equal(a[k],b[k])


def test_cumulative_schedule(tmp_path,monkeypatch):
    c=tmp_path/'config.json';c.write_text(json.dumps(configuration()))
    commands=[]
    monkeypatch.setattr(scaling_experiment,'run_child',lambda cmd,*a,**kw:commands.append(cmd) or dict(returncode=0))
    def publish(training,root,label):
        hour=int(label[1:]);training.mkdir(exist_ok=True)
        (training/f'metrics_{hour:06d}.json').write_text(json.dumps(dict(iteration=hour,nodes=100,
            trajectories=40,learner_seconds=1,policy_fit_seconds=1,persistence_seconds=1,
            collection_and_overhead_seconds=1,policy_replay={})))
        return dict(active_seconds=hour*3600+17,outer_iteration=hour,metrics=dict(
            policy_validation=dict(group_sampling='objective_mass',policy_sampling_seed=[20261115,hour])))
    monkeypatch.setattr(scaling_experiment,'publish_policy',publish)
    scaling_experiment.train_stages(tmp_path,c,checkpoint_hours=CHECKPOINT_HOURS)
    commands=[c for c in commands if '--additional-training-seconds' in c]
    assert len(commands)==10 and '--resume' not in commands[0]
    durations=[float(c[c.index('--additional-training-seconds')+1]) for c in commands]
    assert durations==[14400,14400-17]+[21600-17]*8


def test_comparison_family_and_two_corrected_p32_seeds():
    m=comparisons();assert len(m)==20
    assert m[0][2]==.025 and all(x[2]==.05/19 for x in m[1:])
    p=next(x for x in m if x[0]=='P32-vs-Historical-P32')
    assert p[1]==[('P32','Historical-P32-1701'),('P32','Historical-P32-1702')]
    rows=[dict(a=dict(mean_bb=4),b=dict(mean_bb=2)),dict(a=dict(mean_bb=0),b=dict(mean_bb=-2))]
    np.testing.assert_array_equal(observations(rows,{'a':.5,'b':.5}),[3,-1])
    np.testing.assert_array_equal(observations(rows,{'a':1,'b':-1}),[2,2])


def test_sample_is_not_reduced_for_runtime(tmp_path,monkeypatch):
    class Pool:
        def __enter__(self):return self
        def __exit__(self,*a):pass
    class Context:
        def Pool(self,*a,**kw):return Pool()
    monkeypatch.setattr(precision56_evaluate.mp,'get_context',lambda *a:Context())
    calls=[]
    def collect(*a,**kw):
        calls.append(kw['seed'])
        assert len(calls)==1,'Unaffordable confirmation should not start'
        return [dict(score=dict(mean_bb=(-1)**i,adaptations=0)) for i in range(10000)]
    monkeypatch.setattr(precision56_evaluate,'collect',collect)
    monkeypatch.setattr(precision56_evaluate,'sample_plan',lambda *a,**kw:dict(required=1000000,selected=1000000,capped=False))
    times=iter([0,0,100,100])
    monkeypatch.setattr(precision56_evaluate.time,'monotonic',lambda:next(times))
    r=panel({},[('score','a','b',0)],{'score':1},tmp_path/'p',alpha=.025,seed=1,workers=1,seconds=101)
    assert r['status']=='INSUFFICIENT_TIME_FOR_PLANNED_SAMPLE'
    assert r['plan']['selected']==1000000 and r['completed_groups']==0


def launcher():
    folder=Path(__file__).resolve().parents[1]/'tools';sys.path.insert(0,str(folder))
    spec=importlib.util.spec_from_file_location('precision56_launcher',folder/'launch_precision56_batch.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_batch_bundle_and_no_implicit_launch(tmp_path,monkeypatch):
    m=launcher();calls=[];monkeypatch.setattr(m,'submit_scaling',lambda x:calls.append(x))
    root=tmp_path/'bundle';plan=m.build_bundle(root,run_name='hulhe-precision56-test')
    assert not calls and plan['config']==configuration() and plan['active_training_hours']==56
    job=json.loads((root/'job.json').read_text());task=job['taskGroups'][0]['taskSpec']
    assert task['maxRunDuration']==str(96*3600)+'s' and task['maxRetryCount']==0
    assert job['allocationPolicy']['instances'][0]['policy']['machineType']=='c4-standard-16'
    subprocess.run(['bash','-n',str(root/'batch.sh')],check=True)
    with tarfile.open(root/'source.tar.gz') as a:
        names=a.getnames();assert 'hulhe_escher/precision_training.py' in names
        assert not any(x.startswith(('outputs/','.env','.git/')) for x in names)
    m.submit(root);assert calls==[root]
    (root/'scaling-config.json').write_text('{}')
    with pytest.raises(ValueError):m.submit(root)


def test_gate_failure_blocks_training(tmp_path,monkeypatch):
    monkeypatch.setattr(precision56_experiment,'run_child',lambda *a,**kw:dict(returncode=1))
    monkeypatch.setattr(precision56_experiment,'train_stages',lambda *a,**kw:pytest.fail('Training started'))
    with pytest.raises(RuntimeError,match='integration gate'):precision56_experiment.run(tmp_path/'run',smoke=True)


def test_historical_correction_record_is_bound_to_the_policy(tmp_path,monkeypatch):
    from hulhe_escher.checkpointing import sha256_file
    source=tmp_path/'policy.pkl';source.write_bytes(b'historical policy')
    record=tmp_path/'record.json'
    evidence=dict(sha256=sha256_file(source),outer_iteration=12,
        metrics=dict(policy_validation=dict(group_sampling='objective_mass')))
    record.write_text(json.dumps(evidence))
    row=dict(uri='policy',sha256=sha256_file(source),record_uri='record',
             record_sha256=sha256_file(record),grouping='objective_mass')
    manifest=tmp_path/'sources.json'
    manifest.write_text(json.dumps(dict(policies={'Historical-P56':row})))
    monkeypatch.setattr(precision56_experiment,'SOURCE_MANIFEST',manifest)
    monkeypatch.setattr(precision56_experiment,'transfer',
        lambda _,uri,path:shutil.copyfile({'policy':source,'record':record}[uri],path))
    monkeypatch.setattr(precision56_experiment,'load_checkpoint_payload',
        lambda _:dict(training_config={},outer_iteration=12))
    root=tmp_path/'valid';root.mkdir()
    precision56_experiment.prepare_historical(root)
    assert (root/'historical/sources.json').exists()
    # A genuine corrected record for a different policy cannot authorize this one.
    evidence['sha256']='0'*64;record.write_text(json.dumps(evidence))
    row['record_sha256']=sha256_file(record)
    manifest.write_text(json.dumps(dict(policies={'Historical-P56':row})))
    root=tmp_path/'wrong';root.mkdir()
    with pytest.raises(ValueError,match='identity mismatch'):
        precision56_experiment.prepare_historical(root)


def test_complete_smoke(tmp_path):
    root=tmp_path/'run'
    r=subprocess.run([sys.executable,'-m','hulhe_escher.precision56_experiment','--output',str(root),'--smoke'],
        capture_output=True,text=True,timeout=600)
    assert r.returncode==0,r.stdout[-2000:]+r.stderr[-4000:]+str(
        (root/'failure.json').read_text() if (root/'failure.json').exists() else '')
    t=json.loads((root/'scaling.json').read_text());e=json.loads((root/'evaluation/report.json').read_text())
    assert t['final_recovery_verified'] and len(t['checkpoints'])==10
    assert t['checkpoints']['P4']['outer_iteration']==1 and t['checkpoints']['P56']['outer_iteration']==10
    assert e['status']=='COMPLETE' and len(e['head_to_head'])==20
    assert len(e['fo2']['estimates'])==11
    assert (root/'evaluation/fo2/design.json').exists()
    assert (root/'historical/sources.json').exists()
    assert not e['fo2']['result']['confirmatory']
    assert all(not x['result']['confirmatory'] for x in e['head_to_head'].values())
    assert json.loads((root/'precision-metrics.json').read_text())['auxiliary_state_visits']>0
    state=read_training_state(root/'training'/t['checkpoints']['P56']['recovery'])
    assert state['config']==configuration(True)
