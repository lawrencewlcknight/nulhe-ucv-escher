"""The established wide recipe with unchanged Precision targets and fresh training."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest
import torch

from hulhe_escher import precision56_experiment, precision56_evaluate, precision56_preflight
from hulhe_escher.precision56_config import configuration, specification, CHECKPOINT_HOURS, BUCKET
from hulhe_escher.config import make_solver
from hulhe_escher.scaling_config import scaling_config
from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.training_state import build_training_state, restore_training_state
from unbiased_escher.grouped_parallel_solver import StructuredGroupedTraversalWorker
from unbiased_escher.parallel_solver import ParallelUnbiasedControlVariateEscher
from test_optimization import assert_tree_equal


@pytest.fixture(autouse=True)
def one_thread(): torch.set_num_threads(1)


def test_recipe_and_capacity_preserve_precision_and_critics():
    wide=configuration(network='wide'); previous=scaling_config()
    assert wide == dict(previous, regret_target_estimator='precision_combined_v1')
    standard=configuration()
    differences={k for k in set(wide)|set(standard) if wide.get(k)!=standard.get(k)}
    assert differences == {'num_layers','num_hiddens','average_policy_network_layers',
        'structured_branch_width','critic_branch_width','ave_policy_buffer_size','policy_validation_steps'}
    assert wide['ave_policy_buffer_size']==12000000
    assert wide['advantage_batch_size']==2048 and wide['advantage_network_train_steps']==750
    assert wide['num_traversals']==10000 and wide['policy_group_sampling']=='objective_mass'
    baseline=make_solver(configuration(True),seed=43)
    solver=make_solver(configuration(True,network='wide'),seed=43)
    for model in [solver.ave_policy_trainer.model,*[t.model for t in solver.regret_trainers]]:
        assert sum(p.numel() for p in model.parameters())==777731
    for a,b in zip(baseline.q_value_trainer.members,solver.q_value_trainer.members):
        assert a.model.checkpoint_metadata()==b.model.checkpoint_metadata()
    assert baseline.calibration_trainer.model.checkpoint_metadata()==solver.calibration_trainer.model.checkpoint_metadata()
    assert CHECKPOINT_HOURS==(4,8,14,20,26,32,38,44,50,56)
    with pytest.raises(ValueError,match='Unknown'):configuration(network='typo')


def test_wide_precision_collection_preserves_main_path():
    a=precision56_preflight.collect_signature(False,32,network='wide')
    b=precision56_preflight.collect_signature(True,32,network='wide')
    assert a['signature']==b['signature']
    assert b['precision']['precision_turn_targets']>0 and b['precision']['precision_river_targets']>0
    assert b['precision']['precision_guard_nodes']>0


def test_wide_worker_precision_and_recovery_exact():
    config=configuration(True,network='wide');driver=make_solver(config,seed=44)
    snapshot=ParallelUnbiasedControlVariateEscher._inference_snapshot(driver)
    remove=['cache_frozen_critic_targets','max_num_iterations','preserve_evaluation_rng',
            'evaluate_initial_policy','early_evaluation_node_thresholds']
    kwargs={k:v for k,v in config.items() if k not in remove}
    worker=StructuredGroupedTraversalWorker('HULHE',kwargs,55,16)
    first=worker.collect(16,0,1,snapshot,1,1)
    assert first['architecture_stats']['precision_targets']>0
    state=worker.continuation_state()
    expected=worker.collect(16,1,17,None,1,1)
    worker.restore_continuation_state(state)
    actual=worker.collect(16,1,17,snapshot,1,2)
    for k in ['regret','average_policy','q_folds','calibration','nodes_touched']:
        assert_tree_equal(expected[k],actual[k])


def test_wide_training_restore_matches_uninterrupted():
    config=configuration(True,network='wide');solver=make_solver(config,seed=43)
    solver.iteration();solver.train_average_policy()
    kwargs=dict(seed=43,repository_commit='test-wide-precision',config=config)
    state=build_training_state(solver,**kwargs,checkpoint_id='first',captured_checkpoints=[])
    solver.iteration();solver.train_average_policy()
    expected=build_training_state(solver,**kwargs,checkpoint_id='second',captured_checkpoints=[])
    restored=make_solver(config,seed=43)
    restore_training_state(restored,state,**kwargs)
    restored.iteration();restored.train_average_policy()
    actual=build_training_state(restored,**kwargs,checkpoint_id='second',captured_checkpoints=[])
    for k in ['regret_trainers','average_policy_trainer','q_ensemble','calibration',
              'gate_controller','rng','replay_rng','actors']:
        assert_tree_equal(expected[k],actual[k])


def test_comparisons_retain_original_and_add_standard_precision():
    original=precision56_evaluate.comparisons();wide=precision56_evaluate.comparisons('wide')
    assert len(original)==20 and len(wide)==21
    assert [x[:2] for x in wide[:-1]]==[x[:2] for x in original]
    assert wide[0][2]==.025 and all(x[2]==.05/20 for x in wide[1:])
    assert wide[-1]==('P56-vs-Precision-Standard-P56',[('P56','Precision-Standard-P56')],.0025)
    assert specification('wide')['evaluation_seed']!=specification()['evaluation_seed']
    sources=json.loads(precision56_experiment.WIDE_SOURCE_MANIFEST.read_text())
    original_sources=json.loads(precision56_experiment.SOURCE_MANIFEST.read_text())
    assert all(sources['policies'][k]==v for k,v in original_sources['policies'].items())
    extra=sources['policies']['Precision-Standard-P56']
    assert extra['outer_iteration']==1505 and extra['grouping']=='objective_mass'
    assert extra['sha256']=='a49f51e04b93d525a0a1b4eaec0c16eef9d55bb5f1b491d85c25b7db8c6d8c47'


def test_wrong_network_evaluation_rejected(tmp_path):
    root=tmp_path/'run';root.mkdir()
    (root/'scaling.json').write_text(json.dumps(dict(status='TRAINING_COMPLETE',
        final_recovery_verified=True, labels=[f'P{h}' for h in CHECKPOINT_HOURS],smoke=True,
        config=configuration(True))))
    with pytest.raises(ValueError,match='training contract'):
        precision56_evaluate.run(root,smoke=True,network='wide')


def test_wide_gate_and_prefix_safety(tmp_path,monkeypatch):
    calls=[]
    def child(command,*a,**kw):
        calls.append(command)
        assert command[command.index('--network')+1]=='wide'
        return dict(returncode=1)
    monkeypatch.setattr(precision56_experiment,'run_child',child)
    monkeypatch.setattr(precision56_experiment,'train_stages',lambda *a,**kw:pytest.fail('No training after failed gate'))
    with pytest.raises(RuntimeError,match='integration gate'):
        precision56_experiment.run(tmp_path/'smoke',smoke=True,network='wide')
    assert len(calls)==1
    for uri,smoke in [(BUCKET+'/hulhe-precision56-existing',False),(BUCKET+'/hulhe-wide-precision56-new',True)]:
        with pytest.raises(ValueError):
            precision56_experiment.run(tmp_path/'bad',upload_uri=uri,smoke=smoke,network='wide')
    assert not (tmp_path/'bad').exists()


def test_standard_precision_source_rejects_wrong_contract(tmp_path,monkeypatch):
    source=tmp_path/'policy';source.write_bytes(b'pinned')
    marker=tmp_path/'record'
    marker.write_text(json.dumps(dict(label='P56',smoke=False,sha256=sha256_file(source),outer_iteration=1505,
        active_seconds=201649.76751548957,metrics=dict(policy_validation=dict(group_sampling='objective_mass')))))
    row=dict(uri='policy',sha256=sha256_file(source),record_uri='record',record_sha256=sha256_file(marker),
        outer_iteration=1505,active_seconds=201649.76751548957,grouping='objective_mass')
    pins=tmp_path/'pins.json';pins.write_text(json.dumps(dict(policies={'Precision-Standard-P56':row})))
    monkeypatch.setattr(precision56_experiment,'WIDE_SOURCE_MANIFEST',pins)
    monkeypatch.setattr(precision56_experiment,'transfer',lambda _,uri,path:shutil.copyfile({'policy':source,'record':marker}[uri],path))
    payload=dict(training_config=configuration(),outer_iteration=1505,training_elapsed_seconds=row['active_seconds'],seed=20261115)
    monkeypatch.setattr(precision56_experiment,'load_checkpoint_payload',lambda _:payload)
    root=tmp_path/'valid';root.mkdir()
    precision56_experiment.prepare_historical(root,network='wide')
    payload['training_config']=configuration(network='wide')
    root=tmp_path/'wrong';root.mkdir()
    with pytest.raises(ValueError,match='contract mismatch'):
        precision56_experiment.prepare_historical(root,network='wide')


def test_batch_bundle_and_locked_submission(tmp_path,monkeypatch):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
    import launch_wide_precision56_batch as wide
    import launch_precision56_batch as base
    calls=[];monkeypatch.setattr(base,'submit_scaling',lambda p:calls.append(p))
    root=tmp_path/'bundle';plan=wide.build_bundle(root,run_name='hulhe-wide-precision56-test')
    assert not calls and plan['config']==configuration(network='wide')
    assert plan['active_training_hours']==56 and plan['checkpoint_hours']==list(CHECKPOINT_HOURS)
    assert plan['collection_workers']==8 and plan['training_threads']==8
    assert plan['secondary_family_size']==20 and plan['max_job_hours']==96
    job=json.loads((root/'job.json').read_text());task=job['taskGroups'][0]['taskSpec']
    assert task['maxRetryCount']==0 and task['maxRunDuration']==str(96*3600)+'s'
    vm=job['allocationPolicy']['instances'][0]['policy']
    assert vm['machineType']=='c4-standard-16' and vm['bootDisk']['sizeGb']==200
    assert '--network wide' in (root/'batch.sh').read_text()
    subprocess.run(['bash','-n',str(root/'batch.sh')],check=True)
    with tarfile.open(root/'source.tar.gz') as archive:
        names=archive.getnames()
    assert 'hulhe_escher/data/wide_precision56_sources.json' in names
    assert not any(n.startswith(('outputs/','.env','.git/')) or n.endswith('.pkl') for n in names)
    wide.submit(root);assert calls==[root]
    with pytest.raises(ValueError):base.submit(root)
    assert calls==[root]
    (root/'job.json').write_text('{}')
    with pytest.raises(ValueError,match='job hash'):wide.submit(root)
    assert calls==[root]
    with pytest.raises(ValueError):wide.build_bundle(tmp_path/'bad',run_name='hulhe-precision56-test')
