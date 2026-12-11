"""Cloud publication and diagnostic retention for the small P14 comparison."""
import json
from pathlib import Path

import pytest

from hulhe_escher import p14_rebel_comparison_cloud as worker
from hulhe_escher.checkpointing import sha256_file


def test_explicit_publication_keeps_logs_but_never_uploads_models(tmp_path, monkeypatch):
    root = tmp_path/'results'
    (root/'evaluation').mkdir(parents=True)
    for name in ('cloud_status.json', 'evaluation/report.json', 'evaluation/confirmation.jsonl',
                 'evaluation.log', 'evaluation/failure.json', 'accidental.pt', 'accidental.pkl',
                 'report.json.tmp'):
        (root/name).write_text('fixture')
    calls = []
    monkeypatch.setattr(worker, 'storage', lambda *args: calls.append(args))
    worker.publish_results(root, 'gs://new-results/run')
    periodic = [str(v) for call in calls for v in call]
    assert not any(v.endswith(('.pt', '.pkl', '.tmp', '.log', '.jsonl')) for v in periodic)
    assert calls[-1][-1] == 'gs://new-results/run/cloud_status.json'
    calls.clear()
    worker.publish_results(root, 'gs://new-results/run', final=True)
    final = [str(v) for call in calls for v in call]
    assert str(root/'evaluation.log') in final
    assert str(root/'evaluation/confirmation.jsonl') in final
    assert str(root/'evaluation/failure.json') in final
    assert not any(v.endswith(('.pt', '.pkl', '.tmp')) for v in final)
    assert calls[-1][-1] == 'gs://new-results/run/cloud_status.json'


@pytest.mark.parametrize('output,source', [
    ('gs://new-results/run', 'gs://other/run/inputs'),
    ('gs://new-results/run/../bad', 'gs://new-results/run/../bad/inputs'),
    ('gs://clever-overview-399515-fhp-escher-results/new-run',
     'gs://clever-overview-399515-fhp-escher-results/new-run/inputs')])
def test_output_and_staged_inputs_cannot_target_old_experiments(output, source):
    with pytest.raises(ValueError):
        worker.validate_locations(output, source)


@pytest.fixture
def fake_cloud(tmp_path, monkeypatch):
    asset = tmp_path/'asset'
    asset.write_bytes(b'immutable policy fixture')
    source_file = tmp_path/'sources.json'
    source_file.write_text(json.dumps({'files': {'policy.pkl': {
        'uri': 'gs://old-project-results/original/policy.pkl',
        'sha256': sha256_file(asset)}}}))
    monkeypatch.setattr(worker, 'SOURCES', source_file)
    monkeypatch.setattr(worker, 'verify_inputs', lambda _: None)
    copies = []
    def storage(*args):
        copies.append(args)
        if str(args[1]).startswith('gs://'):
            Path(args[-1]).write_bytes(asset.read_bytes())
    monkeypatch.setattr(worker, 'storage', storage)
    return copies


def test_child_failure_traceback_is_durable_and_forwarded(tmp_path, monkeypatch, fake_cloud, capsys):
    def fail(command, log, **kwargs):
        log.write_text('Traceback: exact original exception\nValueError: policy likelihood invalid\n')
        return dict(returncode=1, timed_out=False, seconds=1)
    monkeypatch.setattr(worker, 'run_child', fail)
    root = tmp_path/'workspace'
    with pytest.raises(RuntimeError, match='MISSING_REPORT'):
        worker.run_cloud(root, 'gs://new-results/run', 'gs://new-results/run/inputs')
    error = json.loads((root/'results/failed_child.json').read_text())
    assert 'policy likelihood invalid' in error['log_tail']
    assert 'policy likelihood invalid' in capsys.readouterr().err
    status = json.loads((root/'results/cloud_status.json').read_text())
    assert status['status'] == 'FAILED' and 'RuntimeError' in status['traceback']
    assert any(str(root/'results/evaluation.log') in map(str, call) for call in fake_cloud)
    assert fake_cloud[-1][-1] == 'gs://new-results/run/cloud_status.json'


def test_checksum_failure_prevents_deserialisation_and_evaluation(tmp_path, monkeypatch, fake_cloud):
    sources = json.loads(worker.SOURCES.read_text())
    sources['files']['policy.pkl']['sha256'] = '0'*64
    worker.SOURCES.write_text(json.dumps(sources))
    monkeypatch.setattr(worker, 'verify_inputs', lambda _: pytest.fail('Bad hash reached verifier'))
    monkeypatch.setattr(worker, 'run_child', lambda *a, **kw: pytest.fail('Bad hash reached evaluator'))
    root = tmp_path/'workspace'
    with pytest.raises(ValueError, match='checksum mismatch'):
        worker.run_cloud(root, 'gs://new-results/run', 'gs://new-results/run/inputs')
    assert json.loads((root/'results/cloud_status.json').read_text())['status'] == 'FAILED'


def test_complete_marker_is_published_after_report_and_log(tmp_path, monkeypatch, fake_cloud):
    def finish(command, log, **kwargs):
        output = Path(command[command.index('--output')+1])
        output.mkdir()
        (output/'report.json').write_text(json.dumps(dict(status='COMPLETE')))
        log.write_text('complete')
        return dict(returncode=0, timed_out=False, seconds=1)
    monkeypatch.setattr(worker, 'run_child', finish)
    root = tmp_path/'workspace'
    result = worker.run_cloud(root, 'gs://new-results/run', 'gs://new-results/run/inputs')
    assert result['status'] == 'COMPLETE' and result['source_preserved']
    assert fake_cloud[-1][-1] == 'gs://new-results/run/cloud_status.json'
    assert any(str(root/'results/evaluation/report.json') in map(str, call) for call in fake_cloud[:-1])
    downloads = [c[1] for c in fake_cloud if str(c[1]).startswith('gs://')]
    assert downloads == ['gs://new-results/run/inputs/policy.pkl']
