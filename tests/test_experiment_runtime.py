"""Long-running children can complete without an application deadline."""
from types import SimpleNamespace

from hulhe_escher import experiment_runtime as runtime


def test_unbounded_child_survives_large_elapsed_clock(tmp_path, monkeypatch):
    import psutil
    class Child:
        pid = 123
        returncode = None
        polls = 0
        def poll(self):
            self.polls += 1
            if self.polls >= 3:
                self.returncode = 0
            return self.returncode
    child = Child()
    class Process:
        def children(self, recursive=True):
            return []
        def is_running(self):
            return True
        def memory_info(self):
            return SimpleNamespace(rss=1024)
    monkeypatch.setattr(runtime.subprocess, 'Popen', lambda *a, **k: child)
    monkeypatch.setattr(psutil, 'Process', lambda pid: Process())
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(total=4096, available=2048))
    clock = iter([0., 10**8, 10**8+1, 10**8+2])
    monkeypatch.setattr(runtime.time, 'monotonic', lambda: next(clock))
    monkeypatch.setattr(runtime.time, 'sleep', lambda seconds: None)
    monkeypatch.setattr(runtime.os, 'killpg', lambda *a: (_ for _ in ()).throw(AssertionError('Must finish naturally')))
    result = runtime.run_child(['unused'], tmp_path/'child.log', timeout=None)
    assert result['returncode'] == 0 and not result['timed_out']
