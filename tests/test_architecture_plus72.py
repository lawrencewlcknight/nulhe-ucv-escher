"""Pinned Deep, Hybrid and Sequential continuations and shared 72-hour design."""
import importlib
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

import pytest

from hulhe_escher import continuation_cloud as cloud, continuation_evaluate as evaluation
from hulhe_escher import scaled_continuation as scaled, sequential_continuation as sequential
from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.scaling_config import deep_scaling_config, hybrid_scaling_config
from hulhe_escher.sequential_training import sequential_config

REPO=Path(__file__).resolve().parents[1]
CASES=[('deep',104,2802,10000000),('hybrid',80,1913,11000000),('sequential',56,1126,12000000)]


def launcher():
    sys.path.insert(0,str(REPO/'tools'))
    return importlib.import_module('launch_architecture_plus72_batch')


def spec_for(variant,hours):
    return sequential.source_spec(hours) if variant=='sequential' else scaled.source_spec(variant,hours)


@pytest.fixture(params=CASES,ids=[c[0] for c in CASES])
def pinned(request,tmp_path,monkeypatch):
    variant,hours,iteration,offset=request.param
    spec=spec_for(variant,hours)
    source,trainer=tmp_path/'source',tmp_path/'trainer'
    state=source/f'training/state_{iteration:06d}'
    state.mkdir(parents=True);trainer.mkdir()
    config={'deep':deep_scaling_config,'hybrid':hybrid_scaling_config,'sequential':sequential_config}[variant]()
    fp=scaled.fingerprint(trainer)
    contract=dict(config=config,source_fingerprint=fp,smoke=False,workers=8,threads=8,seed=20261115,
        policy_every=0,checkpoint_every=0,recovery_seconds=21600.,policy_seconds=1e9)
    payload=dict(training_config=config,seed=20261115,outer_iteration=iteration,
        training_elapsed_seconds=spec['active_seconds'])
    fit=dict(group_sampling='objective_mass',policy_sampling_seed=[20261115,iteration])
    if variant=='sequential':
        payload['policy_model']=dict(type='structured_hulhe_protected_sequential_v1')
        fit['protected_training']=dict(protocol='protected_selective_v1',coefficient=.3)
    (source/f'P{hours}.pkl').write_bytes(pickle.dumps(payload))
    (source/'training_source.tar.gz').write_bytes(b'original trainer')
    (state/'manifest.json').write_text('{}')
    marker=dict(label=f'P{hours}',outer_iteration=iteration,recovery=state.name,smoke=False,
        active_seconds=spec['active_seconds'],sha256=sha256_file(source/f'P{hours}.pkl'),
        metrics=dict(policy_validation=fit))
    for path,data in [(f'P{hours}.json',marker),('training/manifest.json',contract),
        ('training/latest.json',dict(iteration=iteration,state=state.name))]:
        (source/path).write_text(json.dumps(data))
    spec.update(policy_sha256=marker['sha256'],source_fingerprint=fp,
        source_archive_sha256=sha256_file(source/'training_source.tar.gz'),
        state_manifest_sha256=sha256_file(state/'manifest.json'))
    module=sequential if variant=='sequential' else scaled
    monkeypatch.setattr(module,'source_spec',lambda *a:spec)
    monkeypatch.setattr(module,'load_checkpoint_payload',lambda p:pickle.loads(p.read_bytes()))
    return variant,hours,source,trainer,spec


@pytest.mark.parametrize('variant,hours,iteration,offset',CASES)
def test_batch_plan_and_protected_sources(tmp_path,variant,hours,iteration,offset):
    module=launcher();root=tmp_path/'plan'
    plan=module.build_bundle(root,variant=variant,run_name=f'hulhe-{variant}-p{hours}-plus72-test')
    assert plan['baseline']==spec_for(variant,hours) and plan['baseline']['iteration']==iteration
    assert plan['labels']==[f'P{hours+6*i}' for i in range(13)]
    assert plan['stage_count']==12 and plan['additional_active_hours']==72
    assert plan['evaluation_seed_offset']==offset
    assert plan['policy_group_sampling']=='objective_mass' and plan['verify_each_stage']
    assert not plan['config_changed'] and not plan['source_modified']
    assert plan['policy_replay_capacity']==(4000000 if variant=='sequential' else 12000000)
    assert (plan['training_wall_hours'],plan['evaluation_wall_hours'],plan['max_job_hours'])==(90,18,110)
    assert plan['primary']==f'{variant.capitalize()}-P{hours+72} versus its own P{hours}; alpha .05'
    assert '.05/24' in plan['secondary'] and plan['effect_bb100']==2. and plan['minimum_pairs']==100000
    job=json.loads((root/'job.json').read_text());task=job['taskGroups'][0]['taskSpec']
    assert task['maxRunDuration']=='396000s' and task['maxRetryCount']==0
    policy=job['allocationPolicy']['instances'][0]['policy']
    assert policy['machineType']=='c4-standard-16' and policy['bootDisk']['sizeGb']==200
    script=(root/'batch.sh').read_text()
    for flag in (f'--baseline-hours {hours}','--stage-count 12','--training-wall-seconds 324000',
                 '--evaluation-wall-seconds 64800','--require-corrected-sampler'):
        assert flag in script
    assert ('--sequential-source' in script) == (variant=='sequential')
    subprocess.run(['bash','-n',str(root/'batch.sh')],check=True)
    old_specs=([sequential.source_spec(h) for h in (8,32,56)] if variant=='sequential' else
        [scaled.source_spec('wide',32),scaled.source_spec('deep',32),scaled.source_spec('wide',56),
         scaled.source_spec('deep',56),scaled.source_spec('wide',104),scaled.source_spec('deep',104),
         scaled.source_spec('hybrid',32),scaled.source_spec('hybrid',80),scaled.source_spec('wide',176)])
    for old in old_specs:
        with pytest.raises(ValueError,match='independent'):
            module.build_bundle(tmp_path/'bad',variant=variant,run_name=old['source_uri'].split('/')[-1])


@pytest.mark.parametrize('change',[None,'time','sampler','archive','config','iteration'])
def test_verified_identity_and_drift(pinned,change):
    variant,hours,source,trainer,spec=pinned
    verify=lambda:(sequential.verify_sequential_source(source,trainer,hours) if variant=='sequential'
        else scaled.verify_scaled_source(source,trainer,variant,hours))
    assert verify()['status']=='VERIFIED'
    if change is None:return
    if change=='archive':(source/'training_source.tar.gz').write_bytes(b'coordinator is not trainer')
    elif change=='config':
        p=source/'training/manifest.json';d=json.loads(p.read_text());d['config']['ave_policy_buffer_size']+=1;p.write_text(json.dumps(d))
    else:
        p=source/f'P{hours}.json';d=json.loads(p.read_text())
        if change=='time':d['active_seconds']+=1
        elif change=='iteration':d['outer_iteration']+=1
        else:d['metrics']['policy_validation']['group_sampling']='uniform'
        p.write_text(json.dumps(d))
    with pytest.raises(ValueError):verify()


def test_cloud_routes_original_trainer(pinned,tmp_path,monkeypatch):
    variant,hours,source,trainer,spec=pinned
    def download(*args,**kw):
        assert args[-1]==hours and kw['expected_iteration']==spec['iteration']
        assert kw['expected_archive_sha256']==spec['source_archive_sha256']
        assert kw['expected_state_manifest_sha256']==spec['state_manifest_sha256']
        return source,trainer
    monkeypatch.setattr(cloud,'download_source',download)
    monkeypatch.setattr(cloud,'storage',lambda *a:None)
    monkeypatch.setattr(cloud,'run_transfer',lambda *a,**kw:None)
    monkeypatch.setattr(cloud,'prepare',lambda p:dict(fingerprint='fo2'))
    def train(src,archived,out,**kw):
        assert (src,archived)==(source,trainer)
        assert kw['baseline_hours']==hours and kw['stage_count']==12 and kw['wall_seconds']==324000
        assert kw['verify_each_stage'] and kw['require_objective_mass']
        assert kw['require_protected_sequential']==(variant=='sequential')
        out.mkdir(parents=True);return dict(training_source_fingerprint=spec['source_fingerprint'])
    def evaluate(*a,**kw):
        assert kw['max_seconds']==64800 and kw['extra_seed_offset']==spec['evaluation_seed_offset']
        return dict(status='COMPLETE')
    monkeypatch.setattr(cloud,'run_continuation',train);monkeypatch.setattr(cloud,'run_suite',evaluate)
    root=tmp_path/'cloud';root.mkdir()
    options=dict(sequential_source=True) if variant=='sequential' else dict(scaled_variant=variant)
    cloud.run_cloud(root,spec['source_uri'],'gs://test/new',spec['policy_sha256'],baseline_hours=hours,
        stage_count=12,require_corrected_sampler=True,training_wall_seconds=324000,evaluation_wall_seconds=64800,**options)
    p=json.loads((root/'run/provenance.json').read_text())
    assert p['additional_active_hours']==72 and p['baseline']==f'P{hours}'


@pytest.mark.parametrize('variant,hours,iteration,offset',CASES)
@pytest.mark.parametrize('change',['stages','sampler','digest','source','ancestor'])
def test_bad_cloud_request_rejected(tmp_path,monkeypatch,variant,hours,iteration,offset,change):
    spec=spec_for(variant,hours);uri=spec['source_uri'];out='gs://test/new';digest=spec['policy_sha256']
    kw=dict(baseline_hours=hours,stage_count=12,require_corrected_sampler=True)
    kw.update(sequential_source=True) if variant=='sequential' else kw.update(scaled_variant=variant)
    if change=='stages':kw['stage_count']=4
    elif change=='sampler':kw['require_corrected_sampler']=False
    elif change=='digest':digest='wrong'
    elif change=='source':uri='gs://test/wrong'
    else:out=spec_for(variant,8 if variant=='sequential' else 32)['source_uri']
    monkeypatch.setattr(cloud,'download_source',lambda *a,**kw:pytest.fail('No download'))
    with pytest.raises(ValueError):cloud.run_cloud(tmp_path,uri,out,digest,**kw)


def test_manifest_rejected_before_replay(pinned,tmp_path,monkeypatch):
    variant,hours,source,trainer,spec=pinned
    def transfer(*a):
        assert a[0]=='cp','No replay rsync before metadata validation'
        shutil.copyfile(source/a[1].removeprefix(spec['source_uri']+'/'),a[-1])
    monkeypatch.setattr(cloud,'storage',transfer)
    with pytest.raises(ValueError,match='manifest mismatch'):
        cloud.download_source(spec['source_uri'],tmp_path/'download',spec['policy_sha256'],hours,
            expected_archive_sha256=spec['source_archive_sha256'],expected_iteration=spec['iteration'],
            expected_state_manifest_sha256='bad')


@pytest.mark.parametrize('variant,hours,iteration,offset',CASES)
def test_fresh_evaluation(tmp_path,monkeypatch,variant,hours,iteration,offset):
    labels=[f'P{hours+6*i}' for i in range(13)];root=tmp_path/'run';root.mkdir()
    (root/'continuation.json').write_text(json.dumps(dict(status='TRAINING_COMPLETE',
        final_recovery_verified=True,smoke=False,baseline_hours=hours,stage_count=12,
        checkpoints={p:dict(sha256=p) for p in labels})))
    monkeypatch.setattr(evaluation,'wait_policy',lambda r,l,d:(r/f'{l}.pkl',dict(sha256=l)))
    matches=[];opponents=[]
    def match(a,b,out,**kw):matches.append((Path(a).stem,Path(b).stem,kw));return dict(status='COMPLETE',result=None)
    def fo2(*a,**kw):opponents.append(kw);return dict(status='COMPLETE')
    monkeypatch.setattr(evaluation,'run_evaluation',match);monkeypatch.setattr(evaluation,'run_fo2',fo2)
    report=evaluation.run_suite(root,tmp_path/'eval',extra_seed_offset=offset,max_seconds=64800)
    assert report['primary']==f'{labels[-1]}-vs-{labels[0]}' and report['status']=='COMPLETE'
    assert report['secondary_family_size']==24
    assert [(a,b) for a,b,_ in matches]==[(labels[-1],labels[0]),*zip(labels[1:],labels[:-1])]
    assert [kw['alpha'] for _,_,kw in matches]==[.05]+[.05/24]*12
    assert [kw['seed'] for _,_,kw in matches]==[28301+1000*(hours-8)+offset+10*i for i in range(13)]
    assert opponents[0]['seed']==29501+1000*(hours-8)+offset and list(opponents[0]['labels'])==labels


@pytest.mark.parametrize('variant,hours,iteration,offset',CASES)
def test_submit_rejects_wrong_bundle(tmp_path,monkeypatch,variant,hours,iteration,offset):
    module=launcher();root=tmp_path/'plan'
    module.build_bundle(root,variant=variant,run_name=f'hulhe-{variant}-p{hours}-plus72-test')
    calls=[];monkeypatch.setattr(module,'_submit',lambda p:calls.append(p))
    module.submit(root,variant=variant);assert calls==[root]
    plan=json.loads((root/'launch.json').read_text());plan['stage_count']=4
    (root/'launch.json').write_text(json.dumps(plan))
    with pytest.raises(ValueError,match='does not match'):module.submit(root,variant=variant)
    assert calls==[root]
