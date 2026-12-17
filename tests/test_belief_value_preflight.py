"""Memory telemetry attributes the peak without weakening the global gate."""
from types import SimpleNamespace

import psutil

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
