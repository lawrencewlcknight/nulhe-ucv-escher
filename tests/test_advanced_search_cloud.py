import importlib.util
import json
from pathlib import Path
import sys
import tarfile

import pytest

from hulhe_escher import advanced_search_cloud as cloud
from hulhe_escher.advanced_search_protocol import (SOURCE_URI, POLICY_SHA256,
    MANIFEST_SHA256, specification, validate_output_uri)
from hulhe_escher.checkpointing import sha256_file


def test_source_download_is_only_manifest_and_policy_and_checks_before_loading(tmp_path, monkeypatch):
    calls = []
    manifest = dict(status='TRAINING_COMPLETE', checkpoints=dict(P320=dict(
        sha256=POLICY_SHA256, outer_iteration=9128, smoke=False)))
    def storage(*args):
        calls.append(args)
        Path(args[-1]).write_text(json.dumps(manifest) if str(args[1]).endswith('.json') else 'policy')
    monkeypatch.setattr(cloud, 'storage', storage)
    monkeypatch.setattr(cloud, 'sha256_file', lambda p: MANIFEST_SHA256 if p.suffix=='.json' else POLICY_SHA256)
    result = cloud.prepare_source(tmp_path/'source')
    assert result.name == 'P320.pkl'
    assert [x[1] for x in calls] == [SOURCE_URI+'/continuation.json', SOURCE_URI+'/P320.pkl']
    manifest['checkpoints']['P320']['smoke'] = True
    with pytest.raises(ValueError, match='identity'): cloud.prepare_source(tmp_path/'bad')
    assert len(calls) == 3  # Refuse source BEFORE fetching its policy.


def test_bad_manifest_checksum_stops_without_model_download(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cloud, 'storage', lambda *args: calls.append(args))
    monkeypatch.setattr(cloud, 'sha256_file', lambda p: 'wrong')
    with pytest.raises(ValueError, match='checksum'): cloud.prepare_source(tmp_path/'bad')
    assert len(calls) == 1


def test_bad_policy_checksum_is_rejected(tmp_path, monkeypatch):
    def storage(*args):
        Path(args[-1]).write_text(json.dumps(dict(status='TRAINING_COMPLETE',
            checkpoints=dict(P320=dict(sha256=POLICY_SHA256, outer_iteration=9128, smoke=False)))))
    monkeypatch.setattr(cloud, 'storage', storage)
    monkeypatch.setattr(cloud, 'sha256_file', lambda p: MANIFEST_SHA256 if p.suffix=='.json' else 'wrong')
    with pytest.raises(ValueError, match='policy checksum'): cloud.prepare_source(tmp_path/'bad')


@pytest.mark.parametrize('uri', [SOURCE_URI, SOURCE_URI+'/child', SOURCE_URI.rsplit('/',1)[0],
    'gs://bucket/../source', 'gs://bucket//run', 'gs://bucket/unsafe;command'])
def test_output_never_overwrites_source(uri):
    with pytest.raises(ValueError): validate_output_uri(uri)


def test_bundle_is_self_contained_pinned_and_not_submitted(tmp_path):
    tools = Path(__file__).resolve().parents[1]/'tools'
    sys.path.insert(0, str(tools))
    try:
        spec = importlib.util.spec_from_file_location('wide_search_launcher', tools/'launch_wide_p320_advanced_search.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        output = tmp_path/'bundle'
        plan = module.build_bundle(output, run_name='hulhe-wide-p320-search-test')
    finally:
        sys.path.remove(str(tools))
    job = json.loads((output/'job.json').read_text())
    task = job['taskGroups'][0]['taskSpec']
    assert task['maxRunDuration'] == '273600s' and task['maxRetryCount'] == 0
    assert job['allocationPolicy']['instances'][0]['policy']['machineType'] == 'c4-standard-16'
    assert plan['source_sha256'] == sha256_file(output/'source.tar.gz')
    assert plan['search']['late_max_raises'] == 4
    assert plan['workers'] == 16
    assert plan['evaluation']['minimum'] == 10000
    assert plan['evaluation']['maximum'] == 250000
    assert plan['evaluation']['pilot_groups'] == 256
    assert plan['evaluation']['effect_bb100'] == 2.
    assert all('--if-generation-match=0' in cmd for cmd in plan['commands'][:-1])
    assert plan['commands'][-1][:4] == ['gcloud', 'batch', 'jobs', 'submit']
    with tarfile.open(output/'source.tar.gz') as archive:
        names = archive.getnames()
        assert 'hulhe_escher/advanced_search.py' in names
        assert 'hulhe_escher/data/advanced_search_origin.json' in names
        assert not any('.pkl' in n or '.env' in n or 'outputs/' in n for n in names)
    assert 'advanced_search_cloud' in (output/'batch.sh').read_text()


def test_cloud_coordinator_exports_analytics_and_preserves_policy(tmp_path, monkeypatch):
    uploads, launched = [], []
    def prepare(path):
        path.mkdir(); policy=path/'P320.pkl'; policy.write_text('test model'); return policy
    def run(command, log, timeout):
        launched.append((command,timeout))
        dest=Path(command[command.index('--output')+1]);dest.mkdir()
        (dest/'report.json').write_text(json.dumps(dict(status='COMPLETE', result={'bb_per_100':3}, power_limited=True)))
        return dict(returncode=0,timed_out=False)
    monkeypatch.setattr(cloud,'prepare_source',prepare)
    monkeypatch.setattr(cloud,'sha256_file',lambda p:POLICY_SHA256)
    monkeypatch.setattr(cloud,'run_child',run)
    monkeypatch.setattr(cloud,'storage',lambda *args: uploads.append(args))
    status=cloud.run_cloud(tmp_path/'work','gs://test-results/run')
    assert status['status']=='COMPLETE' and status['source_preserved']
    assert launched[0][0][2]=='hulhe_escher.advanced_search_evaluate'
    assert '--minimum' in launched[0][0] and '10000' in launched[0][0]
    assert all('source/P320.pkl' not in str(call) for call in uploads)
    assert uploads[-1][1].name=='cloud_status.json'


def test_cloud_failure_still_publishes_failure_status(tmp_path, monkeypatch):
    uploads=[]
    def failed(path): raise ValueError('source unavailable')
    monkeypatch.setattr(cloud,'prepare_source',failed)
    monkeypatch.setattr(cloud,'storage',lambda *args: uploads.append(args))
    with pytest.raises(ValueError, match='source unavailable'):
        cloud.run_cloud(tmp_path/'work','gs://test-results/run')
    status=json.loads((tmp_path/'work/results/cloud_status.json').read_text())
    assert status['status']=='FAILED'
    assert uploads[-1][1].name=='cloud_status.json'
