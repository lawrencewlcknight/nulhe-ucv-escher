import importlib.util
import json
from pathlib import Path
import sys
import tarfile

import pytest

from hulhe_escher import river_learning_cloud as cloud
from hulhe_escher.checkpointing import sha256_file
from hulhe_escher.river_learning_protocol import specification, POLICY_SHA256


def test_bundle_source_and_resources_without_submission(tmp_path):
    tools=Path(__file__).resolve().parents[1]/'tools'
    sys.path.insert(0,str(tools))
    try:
        spec=importlib.util.spec_from_file_location('river_learning_launcher',tools/'launch_wide_p320_river_learning.py')
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        output=tmp_path/'bundle'
        plan=module.build_bundle(output,run_name='hulhe-river-learn-p320-test')
    finally: sys.path.remove(str(tools))
    job=json.loads((output/'job.json').read_text())
    task=job['taskGroups'][0]['taskSpec']
    assert task['maxRunDuration']=='86400s' and task['maxRetryCount']==0
    policy=job['allocationPolicy']['instances'][0]['policy']
    assert policy['machineType']=='c4-standard-16' and policy['bootDisk']['sizeGb']==150
    assert plan['workers']==8 and plan['source_sha256']==sha256_file(output/'source.tar.gz')
    assert plan['data']['train_roots']==2048 and plan['data']['teacher_iterations']==4096
    assert plan['evaluation']['pilot_groups']==512
    assert all('--if-generation-match=0' in cmd for cmd in plan['commands'][:-1])
    assert plan['commands'][-1][:4]==['gcloud','batch','jobs','submit']
    with tarfile.open(output/'source.tar.gz') as archive:
        names=archive.getnames()
        assert 'hulhe_escher/river_learning_experiment.py' in names
        assert not any('.pkl' in n or '.pt' in n or '.env' in n or 'outputs/' in n for n in names)


def test_cloud_publishes_complete_analytics_and_generated_artifacts(tmp_path,monkeypatch):
    calls=[];commands=[]
    def prepare(dest):
        dest.mkdir(); p=dest/'P320.pkl';p.write_text('fake');return p
    def child(command,log,timeout):
        commands.append(command)
        if 'hulhe_escher.river_learning_experiment' in command:
            dest=Path(command[command.index('--output')+1]);dest.mkdir()
            (dest/'report.json').write_text(json.dumps(dict(status='COMPLETE',evaluation=dict(
                results=dict(fo2=dict(delta_bb={'bb_per_100':3})),plan=dict(power_limited=True)))))
        return dict(returncode=0,timed_out=False)
    monkeypatch.setattr(cloud,'prepare_source',prepare)
    monkeypatch.setattr(cloud,'run_child',child)
    monkeypatch.setattr(cloud,'sha256_file',lambda p:POLICY_SHA256)
    monkeypatch.setattr(cloud,'storage',lambda *args:calls.append(args))
    result=cloud.run_cloud(tmp_path/'cloud','gs://unit-test/river-learning')
    assert result['status']=='COMPLETE' and result['source_preserved']
    assert len(commands)==2 and commands[0][2]=='hulhe_escher.fo2_setup'
    assert '.pkl' not in calls[-2][3] # final publication includes reusable generated targets
    assert calls[-1][-1].endswith('/cloud_status.json')


def test_cloud_failure_is_reported_and_published(tmp_path,monkeypatch):
    calls=[]
    def fail(_): raise ValueError('bad source')
    monkeypatch.setattr(cloud,'prepare_source',fail)
    monkeypatch.setattr(cloud,'storage',lambda *args:calls.append(args))
    with pytest.raises(ValueError,match='bad source'):
        cloud.run_cloud(tmp_path/'bad','gs://unit-test/river-learning')
    report=json.loads((tmp_path/'bad/results/cloud_status.json').read_text())
    assert report['status']=='FAILED'
    assert calls[-1][-1].endswith('/cloud_status.json')
