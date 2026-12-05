"""Standard P200 recovery pins, twelve-stage routing and precise evaluation."""
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

import pytest

from hulhe_escher import continuation_cloud as cloud, continuation_evaluate as evaluation
from hulhe_escher import standard_continuation as standard, corrected_continuation as corrected
from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.continuation import run_continuation
from hulhe_escher.experiment import publish_policy

REPO = Path(__file__).resolve().parents[1]
LABELS = [f'P{200+6*i}' for i in range(13)]


def launcher():
    sys.path.insert(0, str(REPO/'tools'))
    import launch_continuation_batch
    return launch_continuation_batch


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    source, trainer = tmp_path/'source', tmp_path/'trainer'
    state = source/'training/state_006608'
    state.mkdir(parents=True); trainer.mkdir()
    fingerprint = corrected.fingerprint(trainer)
    monkeypatch.setattr(corrected, 'CORRECTED_SOURCE', fingerprint)
    config = dict(ave_policy_buffer_size=4000000)
    contract = dict(config=config, source_fingerprint=fingerprint, smoke=False,
                    seed=20261115, workers=8, threads=8)
    payload = dict(training_config=config, seed=20261115, outer_iteration=6608,
                   training_elapsed_seconds=720504.7447759877)
    (source/'P200.pkl').write_bytes(pickle.dumps(payload))
    (source/'training_source.tar.gz').write_bytes(b'archived trainer')
    (state/'manifest.json').write_text('{}')
    (source/'training/manifest.json').write_text(json.dumps(contract))
    (source/'training/latest.json').write_text(json.dumps(dict(iteration=6608,state=state.name)))
    marker = dict(label='P200', outer_iteration=6608, recovery=state.name, smoke=False,
        active_seconds=payload['training_elapsed_seconds'], sha256=sha256_file(source/'P200.pkl'),
        metrics=dict(policy_validation=dict(group_sampling='objective_mass',policy_sampling_seed=[20261115,6608])))
    (source/'P200.json').write_text(json.dumps(marker))
    spec = dict(standard.source_spec(200), policy_sha256=marker['sha256'],source_fingerprint=fingerprint,
        source_archive_sha256=sha256_file(source/'training_source.tar.gz'),
        state_manifest_sha256=sha256_file(state/'manifest.json'),
        training_manifest_sha256=sha256_file(source/'training/manifest.json'))
    monkeypatch.setattr(standard,'source_spec',lambda baseline_hours=200:spec)
    monkeypatch.setattr(standard,'load_checkpoint_payload',lambda p:pickle.loads(p.read_bytes()))
    return source, trainer, spec


def test_p200_batch_plan(tmp_path):
    module=launcher()
    plan=module.build_bundle(tmp_path/'plan',project='test',region='europe-west1',bucket='gs://test/hulhe',
        service_account='runner@test',run_name='hulhe-p200-plus72-test',baseline_hours=200)
    assert plan['baseline']==standard.source_spec(200)
    assert plan['labels']==LABELS and plan['additional_active_hours']==72 and plan['stage_count']==12
    assert (plan['training_wall_hours'],plan['evaluation_wall_hours'],plan['max_job_hours'])==(90,18,110)
    assert plan['primary_minimum_pairs']==400000 and plan['primary_effect_bb100']==1.
    assert plan['secondary'].endswith('0.05/24')
    assert plan['policy_replay_capacity']==4000000 and plan['verify_each_stage']
    assert not plan['config_changed'] and not plan['source_modified']
    job=json.loads((tmp_path/'plan/job.json').read_text())
    task=job['taskGroups'][0]['taskSpec']
    assert task['maxRunDuration']=='396000s' and task['maxRetryCount']==0
    policy=job['allocationPolicy']['instances'][0]['policy']
    assert policy['machineType']=='c4-standard-16' and policy['bootDisk']['sizeGb']==200
    script=(tmp_path/'plan/batch.sh').read_text()
    for flag in ('--standard-source','--require-corrected-sampler','--baseline-hours 200',
        '--stage-count 12','--training-wall-seconds 324000','--evaluation-wall-seconds 64800',
        '--primary-minimum 400000','--primary-effect-bb100 1.0'):
        assert flag in script
    subprocess.run(['bash','-n',str(tmp_path/'plan/batch.sh')],check=True)
    for uri,_ in module.AUDITED_BASELINES.values():
        with pytest.raises(ValueError,match='independent'):
            module.build_bundle(tmp_path/'bad',project='test',region='europe-west1',bucket=uri,
                service_account='test',run_name='nested-run',baseline_hours=200)


@pytest.mark.parametrize('change',[None,'archive','contract','time','sampler','iteration','state'])
def test_source_identity(pinned,change):
    source,trainer,spec=pinned
    assert standard.verify_standard_source(source,trainer,200)['status']=='VERIFIED'
    if change is None:return
    if change=='archive':(source/'training_source.tar.gz').write_bytes(b'changed')
    elif change=='contract':
        p=source/'training/manifest.json';d=json.loads(p.read_text());d['config']['ave_policy_buffer_size']=12000000;p.write_text(json.dumps(d))
    elif change=='state':(source/'training/state_006608/manifest.json').write_text('{"changed":true}')
    else:
        p=source/'P200.json';d=json.loads(p.read_text())
        if change=='time':d['active_seconds']+=1
        elif change=='sampler':d['metrics']['policy_validation']['group_sampling']='uniform'
        else:d['outer_iteration']+=1
        p.write_text(json.dumps(d))
    with pytest.raises(ValueError):standard.verify_standard_source(source,trainer,200)


def test_cloud_routes_pinned_original(pinned,tmp_path,monkeypatch):
    source,trainer,spec=pinned
    def download(*args,**kwargs):
        assert args[-1]==200 and kwargs['expected_iteration']==6608
        assert kwargs['expected_archive_sha256']==spec['source_archive_sha256']
        assert kwargs['expected_state_manifest_sha256']==spec['state_manifest_sha256']
        return source,trainer
    monkeypatch.setattr(cloud,'download_source',download)
    monkeypatch.setattr(cloud,'storage',lambda *a:None)
    monkeypatch.setattr(cloud,'run_transfer',lambda *a,**kw:None)
    monkeypatch.setattr(cloud,'prepare',lambda p:dict(fingerprint='fo2'))
    def train(src,archived,output,**kwargs):
        assert src==source and archived==trainer
        assert kwargs['baseline_hours']==200 and kwargs['stage_count']==12
        assert kwargs['verify_each_stage'] and kwargs['require_objective_mass']
        assert kwargs['wall_seconds']==324000
        output.mkdir(parents=True)
        return dict(training_source_fingerprint=spec['source_fingerprint'])
    def evaluate(*args,**kwargs):
        assert kwargs['extra_seed_offset']==15000000 and kwargs['max_seconds']==64800
        assert kwargs['primary_minimum']==400000 and kwargs['primary_effect_bb100']==1.
        return dict(status='COMPLETE')
    monkeypatch.setattr(cloud,'run_continuation',train);monkeypatch.setattr(cloud,'run_suite',evaluate)
    (tmp_path/'cloud').mkdir()
    cloud.run_cloud(tmp_path/'cloud',spec['source_uri'],'gs://test/new',spec['policy_sha256'],
        baseline_hours=200,stage_count=12,standard_source=True,require_corrected_sampler=True,
        training_wall_seconds=324000,evaluation_wall_seconds=64800,primary_minimum=400000,primary_effect_bb100=1.)
    p=json.loads((tmp_path/'cloud/run/provenance.json').read_text())
    assert p['standard_source'] and p['additional_active_hours']==72


@pytest.mark.parametrize('change',['stages','sampler','digest','source','ancestor','previous_source','baseline','wide','sequential'])
def test_invalid_cloud_request_before_download(tmp_path,monkeypatch,change):
    spec=standard.source_spec(200);uri=spec['source_uri'];out='gs://test/new';digest=spec['policy_sha256']
    kw=dict(baseline_hours=200,stage_count=12,standard_source=True,require_corrected_sampler=True)
    if change=='stages':kw['stage_count']=4
    elif change=='sampler':kw['require_corrected_sampler']=False
    elif change=='digest':digest='bad'
    elif change=='source':uri='gs://test/other'
    elif change=='ancestor':out=spec['protected_source_uris'][0]
    elif change=='previous_source':out=standard.source_spec(128)['source_uri']
    elif change=='baseline':kw['baseline_hours']=128
    elif change=='wide':kw['scaled_variant']='wide'
    else:kw['sequential_source']=True
    monkeypatch.setattr(cloud,'download_source',lambda *a,**k:pytest.fail('No transfer'))
    with pytest.raises(ValueError):cloud.run_cloud(tmp_path,uri,out,digest,**kw)


@pytest.mark.parametrize('hours',[0,128.0,200.0,True,248])
def test_unpinned_baselines_are_rejected(hours):
    with pytest.raises(ValueError,match='pinned P128 or P200'):
        standard.source_spec(hours)


def test_manifest_mismatch_rejected_before_replay(pinned,tmp_path,monkeypatch):
    source,trainer,spec=pinned
    def transfer(*args):
        assert args[0]=='cp','Do not download replay before checking the recovery manifest'
        shutil.copyfile(source/args[1].removeprefix(spec['source_uri']+'/'),args[-1])
    monkeypatch.setattr(cloud,'storage',transfer)
    with pytest.raises(ValueError,match='manifest mismatch'):
        cloud.download_source(spec['source_uri'],tmp_path/'download',spec['policy_sha256'],200,
            expected_archive_sha256=spec['source_archive_sha256'],expected_iteration=6608,
            expected_state_manifest_sha256='wrong')


def test_p272_evaluation_plan(tmp_path,monkeypatch):
    root=tmp_path/'run';root.mkdir()
    (root/'continuation.json').write_text(json.dumps(dict(status='TRAINING_COMPLETE',
        final_recovery_verified=True,smoke=False,baseline_hours=200,stage_count=12,
        checkpoints={p:dict(sha256=p) for p in LABELS})))
    monkeypatch.setattr(evaluation,'wait_policy',lambda r,l,d:(r/f'{l}.pkl',dict(sha256=l)))
    matches=[];fo2=[]
    def match(a,b,output,**kw):matches.append((Path(a).stem,Path(b).stem,kw));return dict(status='COMPLETE',result=None)
    def opponent(*args,**kw):fo2.append(kw);return dict(status='COMPLETE')
    monkeypatch.setattr(evaluation,'run_evaluation',match);monkeypatch.setattr(evaluation,'run_fo2',opponent)
    result=evaluation.run_suite(root,tmp_path/'eval',max_seconds=64800,primary_minimum=400000,
        primary_effect_bb100=1.,extra_seed_offset=15000000)
    assert result['status']=='COMPLETE' and result['primary']=='P272-vs-P200'
    assert result['secondary_family_size']==24
    assert [(a,b) for a,b,_ in matches]==[('P272','P200'),*zip(LABELS[1:],LABELS[:-1])]
    assert matches[0][2]['minimum']==400000 and matches[0][2]['effect_bb100']==1.
    assert [kw['alpha'] for _,_,kw in matches]==[.05]+[.05/24]*12
    assert [kw['seed'] for _,_,kw in matches]==[15220301+10*i for i in range(13)]
    assert fo2[0]['seed']==15221501 and list(fo2[0]['labels'])==LABELS


def test_real_twelve_stage_standard_continuation(tmp_path,monkeypatch):
    """Reduced smoke budgets; optional original trainer, actual restore/export/evaluation."""
    trainer=tmp_path/'trainer';archive=os.environ.get('HULHE_STANDARD_ARCHIVE')
    if not archive:
        archive=tmp_path/'source.tar.gz';launcher().source_archive(REPO,archive)
    cloud.extract_source(archive,trainer)
    baseline=tmp_path/'baseline';baseline.mkdir()
    env={**os.environ,'PYTHONPATH':str(trainer),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    cmd=[sys.executable,'-m','hulhe_escher.train','--smoke','--iterations','1','--workers','1',
        '--threads','1','--seed','20261115','--policy-every','0','--policy-seconds','1000000000',
        '--output',str(baseline/'training')]
    p=subprocess.run(cmd,cwd=trainer,env=env,capture_output=True,text=True,timeout=90)
    assert p.returncode==0,p.stderr[-4000:]
    publish_policy(baseline/'training',baseline,'P200')
    hashes={p:sha256_file(p) for p in baseline.rglob('*') if p.is_file()}
    uploaded=[]
    def upload(root,uri,label):
        assert json.loads((root/f'reload-{label}.json').read_text())['status']=='VERIFIED'
        uploaded.append(label)
    monkeypatch.setattr('hulhe_escher.continuation.upload_checkpoint',upload)
    output=tmp_path/'continued'
    report=run_continuation(baseline,trainer,output,baseline_hours=200,stage_count=12,
        stage_seconds=.001,wall_seconds=360,allow_smoke=True,verify_each_stage=True,
        require_objective_mass=True,upload_uri='gs://test/new')
    assert report['status']=='TRAINING_COMPLETE' and report['final_recovery_verified']
    assert uploaded==LABELS and list(report['checkpoints'])==LABELS
    assert (output/'P200.pkl').read_bytes()==(baseline/'P200.pkl').read_bytes()
    assert all(sha256_file(p)==h for p,h in hashes.items())
    for label in LABELS[1:]:
        assert report['checkpoints'][label]['metrics']['policy_validation']['group_sampling']=='objective_mass'
    # Keep the tiny hand count fixed; allow pilot planning headroom on busy laptops.
    result=evaluation.run_suite(output,tmp_path/'eval',workers=1,max_seconds=2400,smoke=True,
        opponent='check_call',primary_minimum=400000,primary_effect_bb100=1.,extra_seed_offset=15000000)
    assert result['status']=='COMPLETE' and result['primary']=='P272-vs-P200'
    assert len(result['head_to_head'])==13 and len(result['fo2']['estimates'])==13
