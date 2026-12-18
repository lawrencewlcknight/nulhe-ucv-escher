"""Safe analytical snapshots and opt-in completion-driven shared helpers."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from hulhe_escher import public_reuse_analysis as analysis
from hulhe_escher.public_reuse_config import PROTOCOL, PREFIX
from hulhe_escher.train import write_json


def test_analysis_allowlist_excludes_models_replay_journals_and_unrelated_json():
    for name in ('experiment.json', 'P32.json', 'reload-P4.json', 'training/metrics_000123.json',
                 'integration/report.json', 'evaluation/fo2/plan.json',
                 'evaluation-retry/P32-vs-Wide-P32/report.json'):
        assert analysis.analytical_name(name)
    for name in ('P32.pkl', 'training/latest.json', 'training/state_000123/manifest.json',
                 'models/weights.json', 'evaluation/fo2/confirmatory.jsonl', 'training.log',
                 'evaluation/fo2/arbitrary.json', 'source.tar.gz', '../experiment.json',
                 '/experiment.json', 'training//metrics_1.json', 'evaluation/../experiment.json'):
        assert not analysis.analytical_name(name)


def test_manifest_rejects_unsafe_entries():
    row = dict(path='experiment.json', sha256='a'*64, bytes=2,
               object='analysis_snapshots/'+'a'*64+'/experiment.json')
    manifest = dict(protocol=PROTOCOL, files=[row])
    assert analysis.validate_manifest(manifest) == [row]
    for update in ({'path': 'models/weights.json'}, {'path': '../experiment.json'},
                   {'object': 'experiment.json'}, {'bytes': -1}, {'bytes': True},
                   {'sha256': 'x'}, {'bytes': 101*1024**2}):
        with pytest.raises(ValueError):
            analysis.validate_manifest(dict(manifest, files=[dict(row, **update)]))
    with pytest.raises(ValueError):
        analysis.validate_manifest(dict(manifest, files=[row, row]))
    with pytest.raises(ValueError):
        analysis.validate_manifest(dict(manifest, protocol='other'))


def test_snapshots_freeze_exact_bytes_and_manifest_commits_last(tmp_path, monkeypatch):
    write_json(tmp_path/'experiment.json', {'generation': 1})
    (tmp_path/'P32.pkl').write_bytes(b'policy')
    write_json(tmp_path/'unrelated.json', {'never': 'published'})
    remote, calls = {}, []
    def transfer(*args):
        name = args[-1].split('/run/', 1)[1]
        calls.append(name)
        remote[name] = Path(args[-2]).read_bytes()
        if name.startswith('analysis_snapshots/'):
            write_json(tmp_path/'experiment.json', {'generation': 2})
    monkeypatch.setattr(analysis, 'transfer', transfer)
    first = analysis.sync_analysis(tmp_path, 'gs://test/run')
    assert calls[-1] == 'analysis_manifest.json'
    assert len(first['files']) == 1
    row = first['files'][0]
    assert hashlib.sha256(remote[row['object']]).hexdigest() == row['sha256']
    assert json.loads(remote[row['object']]) == {'generation': 1}
    analysis.sync_analysis(tmp_path, 'gs://test/run')
    assert json.loads(remote[row['object']]) == {'generation': 1}
    assert json.loads(remote[json.loads(remote['analysis_manifest.json'])['files'][0]['object']]) == {'generation': 2}


def test_analysis_symlinks_rejected(tmp_path, monkeypatch):
    target = tmp_path/'outside.json'; write_json(target, {})
    (tmp_path/'experiment.json').symlink_to(target)
    monkeypatch.setattr(analysis, 'transfer', lambda *a: pytest.fail('No upload of symlink'))
    with pytest.raises(ValueError, match='symlink'):
        analysis.sync_analysis(tmp_path, 'gs://test/run')


def test_downloader_fetches_only_manifest_pinned_analytical_bytes(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
    import download_public_reuse_analysis as download
    body = b'{"score": 0}\n'
    digest = hashlib.sha256(body).hexdigest()
    obj = 'analysis_snapshots/'+digest+'/evaluation/report.json'
    manifest = dict(protocol=PROTOCOL, files=[dict(path='evaluation/report.json',
        sha256=digest, bytes=len(body), object=obj)])
    calls = []
    def copy(command, **kwargs):
        calls.append(command)
        Path(command[-1]).write_bytes(json.dumps(manifest).encode() if
            command[-2].endswith('/analysis_manifest.json') else body)
    monkeypatch.setattr(download.subprocess, 'run', copy)
    assert download.download(PREFIX+'test', tmp_path/'out') == 1
    assert (tmp_path/'out/evaluation/report.json').read_bytes() == body
    assert len(calls) == 2 and calls[1][-2].endswith('/'+obj)
    assert download.download(PREFIX+'test', tmp_path/'out') == 0
    assert len(calls) == 3


def test_unbounded_stages_finish_crossed_checkpoints_without_extra_collection(tmp_path, monkeypatch):
    from hulhe_escher import scaling_experiment as stages
    config = tmp_path/'config.json'; write_json(config, {})
    calls = []
    def child(command, *a, **kwargs):
        calls.append(command)
        assert kwargs['timeout'] is None
        return dict(returncode=0)
    def publish(training, root, label):
        training.mkdir(exist_ok=True)
        write_json(training/'metrics_000001.json', dict(iteration=1, nodes=10,
            trajectories=2, learner_seconds=33*3600, policy_fit_seconds=1,
            persistence_seconds=1, collection_and_overhead_seconds=1, policy_replay={}))
        return dict(active_seconds=33*3600, outer_iteration=1,
            metrics=dict(policy_validation=dict(group_sampling='objective_mass', policy_sampling_seed=[7, 1])))
    monkeypatch.setattr(stages, 'run_child', child)
    monkeypatch.setattr(stages, 'publish_policy', publish)
    result = stages.train_stages(tmp_path, config, seed=7, wall_seconds=None,
        checkpoint_hours=(4, 8, 14, 20, 26, 32))
    training = [row for row in calls if 'hulhe_escher.train' in row]
    assert len(training) == 1 and len(calls) == 7
    assert result['actual_active_seconds'] == 33*3600
    assert all(row['active_seconds'] == 33*3600 for row in result['checkpoints'].values())
    assert not result['checkpoints']['P4']['shared_iteration_with_previous']
    assert all(result['checkpoints'][name]['shared_iteration_with_previous'] for name in ('P8','P14','P20','P26','P32'))


def test_unbounded_collect_has_no_worker_timeout(tmp_path):
    from hulhe_escher.learning_evaluate import collect
    timeouts = []
    class Pending:
        def __init__(self, tasks):
            self.tasks = iter(tasks)
        def next(self, timeout=None):
            timeouts.append(timeout)
            _, start, count, _ = next(self.tasks)
            return [{'pair_id': i} for i in range(start, start+count)]
    pool = SimpleNamespace(imap=lambda function, tasks: Pending(tasks))
    rows = collect(pool, count=70, seed=3, matchups=[], path=tmp_path/'pairs.jsonl',
                   deadline=None, workers=2)
    assert [row['pair_id'] for row in rows] == list(range(70))
    assert timeouts and all(timeout is None for timeout in timeouts)


def test_unbounded_panel_completes_frozen_sample_despite_slow_pilot(tmp_path, monkeypatch):
    from hulhe_escher import precision56_evaluate as evaluation
    class Pool:
        def __enter__(self): return self
        def __exit__(self, *args): pass
    monkeypatch.setattr(evaluation.mp, 'get_context', lambda *a: SimpleNamespace(Pool=lambda *a, **k: Pool()))
    calls = []
    def collect(pool, *, count, rows=None, **kwargs):
        assert kwargs['deadline'] is None
        calls.append((count, kwargs['seed']))
        rows = [] if rows is None else rows
        rows.extend({'match': {'mean_bb': i%2, 'adaptations': 0}} for i in range(count))
        return rows
    monkeypatch.setattr(evaluation, 'collect', collect)
    result = evaluation.panel({}, [('match','a','b',1)], {'match':1.}, tmp_path/'panel',
        alpha=.025, seed=3, workers=1, seconds=None, smoke=True)
    assert calls == [(4,3), (8,4)]
    assert result['status'] == 'COMPLETE' and result['completed_groups'] == 8
    assert result['plan']['pilot_excluded'] and result['plan']['sample_not_reduced_for_runtime']
