"""Memory telemetry attributes the peak without weakening the global gate."""
from types import SimpleNamespace
import itertools
import math

import numpy as np
import psutil
import pytest

from hulhe_escher.belief_value_preflight import ResourceProbe


def test_phase_peaks_distinguish_parent_writer_and_child_verifier(monkeypatch):
    memory = dict(parent=100, children=[20, 30], host=400)
    class Process:
        def __init__(self, rss=None):
            self.rss = rss
        def is_running(self):
            return True
        def memory_info(self):
            return SimpleNamespace(rss=memory['parent'] if self.rss is None else self.rss)
        def children(self, recursive=True):
            return [Process(rss) for rss in memory['children']]
    monkeypatch.setattr(psutil, 'Process', Process)
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(total=1000, available=1000-memory['host']))
    probe = ResourceProbe()
    probe.phase('checkpoint_serialize')
    memory.update(parent=300, children=[20, 30], host=600)
    probe.sample()
    probe.phase('checkpoint_verify')
    memory.update(parent=100, children=[20, 30, 400], host=800)
    probe.sample()
    report = probe.report()
    assert report['peak_process_tree_rss_bytes'] == 550
    assert report['peak_host_unavailable_bytes'] == 800
    assert report['phases']['checkpoint_serialize']['peak_parent_rss_bytes'] == 300
    verify = report['phases']['checkpoint_verify']
    assert verify['peak_children_rss_bytes'] == 450
    assert verify['maximum_child_processes'] == 3
    assert verify['samples'] >= 2
    assert report['monitoring_available']


def test_denied_resource_monitor_fails_closed_without_repeated_error_spam(monkeypatch):
    def denied():
        raise psutil.AccessDenied(pid=12)
    monkeypatch.setattr(psutil, 'Process', denied)
    probe = ResourceProbe()
    for _ in range(25):
        probe.sample()
    report = probe.report()
    assert not report['monitoring_available']
    assert len(report['errors']) == 1
    assert report['peak_process_tree_rss_bytes'] == 0


@pytest.mark.parametrize('completion_driven', [False, True])
@pytest.mark.parametrize('memory_ok', [False, True])
def test_preflight_completion_mode_removes_work_timeouts_but_keeps_memory_gate(
        tmp_path, monkeypatch, completion_driven, memory_ok):
    """Exercise orchestration with disposable fake work, never a performance probe."""
    import hulhe_escher.belief_value_preflight as preflight
    import hulhe_escher.belief_value_experiment as experiment
    import hulhe_escher.public_supervision_preflight as native
    from hulhe_escher.belief_value_protocol import specification
    from hulhe_escher.checkpointing import sha256_file
    design = specification(True)
    design.update(completion_driven=completion_driven)
    design['network']['capacity'] = 2
    design['preflight']['max_seconds'] = None if completion_driven else 60
    policy = tmp_path/'policy.pkl'
    policy.write_bytes(b'disposable-test-policy')
    calls, verification = [], []
    clock = itertools.count()
    monkeypatch.setattr(preflight.time, 'monotonic', lambda: 100.+next(clock)*.001)
    monkeypatch.setattr(native, 'native_oracle', lambda: dict(passed=True))
    monkeypatch.setattr(preflight, 'fixtures', lambda: ('river', 'boundary', 'turn'))
    class Learner:
        def __init__(self):
            self.replay = SimpleNamespace(records=[], append=lambda row: None)
        def add(self, pbs, target):
            self.replay.records.append(dict(features=np.zeros(1)))
        def fit(self, *args, deadline=None, **kwargs):
            calls.append(('fit', deadline))
        def state_dict(self):
            return {}
        def save(self, path, metadata):
            path.write_bytes(b'disposable-test-value')
            return dict(sha256=sha256_file(path))
    class Pool:
        def __init__(self, policy, design, workers):
            self.workers = workers
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def map(self, tasks, function, *, deadline):
            calls.append(('pool', deadline))
            for index, task in enumerate(tasks):
                assert task['expires_at'] == deadline
                yield dict(pid=index % self.workers, cpu_seconds=.001)
    class Resources:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def phase(self, name): pass
        def report(self):
            return dict(monitoring_available=True,
                peak_process_tree_rss_bytes=(1 if memory_ok else 51*1024**3),
                peak_host_unavailable_bytes=1)
    def checkpoint(*args, verification_seconds, phase_callback, **kwargs):
        verification.append(verification_seconds)
        return dict(verification=dict(verified=True))
    monkeypatch.setattr(experiment, 'new_learner', lambda *args: Learner())
    monkeypatch.setattr(experiment, 'save_checkpoint', checkpoint)
    monkeypatch.setattr(preflight, 'OrderedWorkerPool', Pool)
    monkeypatch.setattr(preflight, 'ResourceProbe', Resources)
    result = preflight.run(policy, tmp_path/'preflight', design=design,
                           deadline=0. if completion_driven else 500.)
    assert result['passed'] is memory_ok
    assert result['completion_driven'] is completion_driven
    assert result['full_concurrency'] == result['distinct_workers'] == 2
    assert len(calls) > 4
    if completion_driven:
        assert all(deadline == math.inf for _, deadline in calls)
        assert verification == [None]
    else:
        assert all(math.isfinite(deadline) for _, deadline in calls)
        assert 0 < verification[0] < 60
