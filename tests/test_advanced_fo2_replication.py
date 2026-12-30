"""Offline replication, paired inference and Batch staging checks."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import pytest

from hulhe_escher import advanced_fo2_cloud as cloud, advanced_fo2_evaluate as evaluator
from hulhe_escher import advanced_fo2_protocol as protocol, advanced_fo2_replication as replication
from hulhe_escher import checkpointing, fo2_setup
from hulhe_escher.evaluation_stats import estimate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import launch_p14_rebel_comparison as destination
import launch_wide_p320_advanced_fo2 as launcher

NAME = launcher.REPLICATION_PREFIX+'test'
URI = protocol.DEFAULT_BUCKET+'/'+NAME
BUILD = dict(fingerprint='bridge', upstream_commit='commit')


def test_replication_bundle_stages_only_the_pinned_current_project_objects(tmp_path, monkeypatch):
    output = tmp_path/'bundle'
    launcher.main(['--run-name', NAME, '--output', str(output), '--replication'])
    plan = launcher.validate_prepared(output)
    assert plan['protocol'] == protocol.REPLICATION_PROTOCOL
    assert plan['specification']['evaluation'] == dict(protocol.specification()['evaluation'], seed=12133202)
    assert plan['specification']['search'] == protocol.specification()['search']
    assert plan['workers'] == 32 and plan['machine'] == 'c4-standard-32'
    assert plan['confirmation_groups'] == 10000 and plan['planned_hands'] == 40000
    assert plan['hands_per_arm'] == 20000 and plan['pooled_hands_per_arm'] == 40000
    assert plan['bucket_region'] == 'europe-west1' and plan['region'] == 'us-central1'
    assert '--replication' in (output/'batch.sh').read_text()
    with tarfile.open(output/'source.tar.gz') as archive:
        assert 'hulhe_escher/advanced_fo2_replication.py' in archive.getnames()
    calls = []
    def verify(plan, **kwargs):
        assert kwargs['required_bucket_region'] == 'europe-west1'
    monkeypatch.setattr(launcher, 'verify_cloud_destination', verify)
    monkeypatch.setattr(launcher.subprocess, 'run', lambda args, **kw: calls.append(args))
    launcher.main(['--output', str(output), '--submit-prepared'])
    expected = {protocol.ORIGINAL_URI+'/inputs/'+k for k in ('continuation.json', 'P320.pkl')}
    expected.update(protocol.ORIGINAL_URI+'/evaluation/'+k for k in protocol.ORIGINAL_EVALUATION)
    assert {call[-2] for call in calls if '/inputs/' in call[-1]} == expected
    assert all('--if-generation-match=0' in call for call in calls[:-1])
    assert calls[-1][:5] == ['gcloud', 'batch', 'jobs', 'submit', NAME]
    assert not any(protocol.SOURCE_URI in str(call) for call in calls)


@pytest.mark.parametrize('change', [dict(replication=False), dict(run_name=launcher.PREFIX+'test'),
                                  dict(region='europe-west1'), dict(bucket='gs://other-bucket/hulhe')])
def test_replication_cannot_silently_use_original_seed_or_wrong_destination(tmp_path, change):
    options = dict(run_name=NAME, replication=True)
    options.update(change)
    with pytest.raises(ValueError):
        launcher.build_bundle(tmp_path/'bundle', **options)


@pytest.mark.parametrize('location,kind', [('US-CENTRAL1', 'region'), ('EUROPE-WEST1', 'dual-region')])
def test_regional_preflight_rejects_wrong_bucket_before_staging(tmp_path, monkeypatch, location, kind):
    output = tmp_path/'bundle'
    plan = launcher.build_bundle(output, run_name=NAME, replication=True)
    responses = iter([dict(projectId=plan['project'], projectNumber='494844078624', lifecycleState='ACTIVE'),
        [dict(config=dict(name=name+'.googleapis.com')) for name in ('batch', 'compute')],
        dict(projectNumber='494844078624', location=location, locationType=kind)])
    monkeypatch.setattr(destination, '_cloud_json', lambda _: next(responses))
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **kw: pytest.fail('Unexpected staging'))
    with pytest.raises(ValueError, match='regional in europe-west1'):
        launcher.submit(output)


class TwoDeals:
    def __init__(self, seed):
        self.seed = seed

    def collect(self, phase, count, deadline):
        assert phase == 'confirmatory' and count == 2
        pairs = [(1., 0.), (4., 2.)] if self.seed == protocol.SEED else [(2., 3.), (5., 1.)]
        rows = []
        for i, (s, b) in enumerate(pairs):
            row = dict(group_id=i, phase=phase, complete=True, diagnostics=dict(searched_decisions=1),
                       legs=dict(search=[s-1, s+1], baseline=[b+1, b-1]),
                       scores=dict(search_bb=s, baseline_bb=b, delta_bb=s-b))
            if self.seed != protocol.SEED:
                row['seed'] = self.seed
            rows.append(row)
        return dict(rows=rows, seconds=1)

    def close(self):
        pass


@pytest.fixture
def original(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, 'GROUPS', 2)
    monkeypatch.setattr(checkpointing, 'sha256_file', lambda _: protocol.POLICY_SHA256)
    monkeypatch.setattr(fo2_setup, 'verify_build', lambda _: BUILD)
    monkeypatch.setattr(evaluator, 'ProcessGroupRunner', lambda *args: TwoDeals(args[-1]))
    (tmp_path/'P320.pkl').write_bytes(b'fixture')
    first = tmp_path/'first'
    evaluator.run_evaluation(tmp_path/'P320.pkl', tmp_path, first,
                             source_metadata=dict(protocol=protocol.PROTOCOL))
    for name in protocol.ORIGINAL_EVALUATION:
        monkeypatch.setitem(protocol.ORIGINAL_EVALUATION, name, hashlib.sha256((first/name).read_bytes()).hexdigest())
    return first


def test_cloud_replication_preserves_pairing_and_publishes_both_runs(tmp_path, original, monkeypatch):
    def prepare(folder, uri):
        folder.mkdir()
        return tmp_path/'P320.pkl'
    published = {}
    def transfer(command, source, dest):
        if str(source).startswith('gs://'):
            assert source == URI+'/inputs/'+dest.name
            dest.write_bytes((original/dest.name).read_bytes())
        else:
            published[dest] = source.read_bytes()
    def child(command, log, timeout):
        if 'hulhe_escher.advanced_fo2_evaluate' in command:
            assert '--replication' in command
            evaluator.main(command[3:])
        return dict(returncode=0, timed_out=False)
    monkeypatch.setattr(cloud, 'prepare_source', prepare)
    monkeypatch.setattr(cloud, 'verify_inputs', lambda _: None)
    monkeypatch.setattr(cloud, 'verify_build', lambda _: BUILD)
    monkeypatch.setattr(cloud, 'storage', transfer)
    monkeypatch.setattr(cloud, 'run_child', child)
    status = cloud.run_cloud(tmp_path/'work', URI, URI+'/inputs', replication=True)
    assert status['status'] == 'COMPLETE'
    result = json.loads(published[URI+'/evaluation/combined.json'])
    assert result['original']['seed'] == protocol.SEED
    assert result['replication']['seed'] == protocol.REPLICATION_SEED != protocol.SEED
    assert result['replication']['results']['delta_bb']['confirmatory']
    pooled = result['pooled']
    assert pooled['completed_hands'] == 16 and pooled['completed_hands_per_arm'] == 8
    for key, values in [('search_bb', [1, 4, 2, 5]), ('baseline_bb', [0, 2, 3, 1]), ('delta_bb', [1, 2, -1, 4])]:
        expected = estimate(values, alpha=.05 if key == 'baseline_bb' else .025)
        actual = pooled['results'][key]
        assert actual['interval'] == pytest.approx(expected['interval'])
        assert actual['observations'] == [4] and not actual['confirmatory']
    assert b'Pooled' in published[URI+'/evaluation/combined_report.md']
    assert not any('/inputs/' in uri for uri in published)


@pytest.mark.parametrize('defect', ['seed', 'worker_seed', 'partial', 'duplicate', 'score', 'interval', 'opponent', 'archive'])
def test_refuse_invalid_pooled_evidence(original, tmp_path, defect):
    if defect == 'archive':
        (original/'report.json').write_text('{}')
        with pytest.raises(ValueError, match='checksum'):
            replication.load_sample(original, replication=False)
        return
    ref = replication.load_sample(original, replication=False)
    new = tmp_path/'second'
    evaluator.run_evaluation(tmp_path/'P320.pkl', tmp_path, new, replication=True,
                             source_metadata=dict(protocol=protocol.REPLICATION_PROTOCOL))
    if defect in ('worker_seed', 'duplicate', 'score'):
        path = new/'confirmatory.jsonl'
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        if defect == 'worker_seed':
            rows[0]['seed'] = protocol.SEED
        elif defect == 'duplicate':
            rows[1]['group_id'] = 0
        else:
            rows[0]['legs']['baseline'][0] += 1
        path.write_text('\n'.join(map(json.dumps, rows)))
    else:
        path = new/'report.json'
        report = json.loads(path.read_text())
        if defect == 'seed':
            report['seed'] = protocol.SEED
        elif defect == 'interval':
            report['results']['delta_bb']['interval'][0] += 1
        elif defect == 'opponent':
            report['opponent_build']['fingerprint'] = 'different'
        else:
            report['status'] = 'INCOMPLETE_TIME_LIMIT'
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        replication.write_combined(ref, new, URI)
    assert not (new/'combined.json').exists()
