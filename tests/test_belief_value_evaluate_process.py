"""Real bounded process trees, balanced dispatch and resumable pending groups."""
import os
import json
import signal
import subprocess
import sys
import time

import pytest

from hulhe_escher.belief_value_evaluate import COMPARISONS, Journal, ProcessGroupRunner, _empty


def _blocked_worker(policy, candidate, assets, identity, tasks, results, deadline):
    os.setsid()
    results.cancel_join_thread()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen([sys.executable, '-c',
        'import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)'])
    results.put(('ready', dict(pid=os.getpid(), child=child.pid)))
    tasks.get()
    time.sleep(60)


def _fast_worker(policy, candidate, assets, identity, tasks, results, deadline):
    os.setsid()
    results.cancel_join_thread()
    results.put(('ready', dict(pid=os.getpid())))
    while time.monotonic() < deadline:
        comparison, group_id = tasks.get()
        row = _empty(comparison, group_id)
        row.update(complete=True, legs=dict(candidate=[1., 1.], control=[-1., -1.]),
                   scores=dict(candidate_bb=1., control_bb=-1.,
                       delta_bb=2. if comparison == COMPARISONS[1] else 1.))
        results.put(('complete', row))


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # Linux can briefly retain an adopted zombie after its group was killed.
    try:
        from pathlib import Path
        return Path(f'/proc/{pid}/stat').read_text().split()[2] != 'Z'
    except FileNotFoundError:
        return True


@pytest.mark.skipif(os.name != 'posix', reason='Process groups require POSIX')
def test_blocked_worker_and_child_killed_under_global_shutdown_deadline(tmp_path):
    journal = Journal(tmp_path, {'test': 1})
    runner = ProcessGroupRunner('', '', '', {}, 1, time.monotonic()+30,
                                worker_target=_blocked_worker)
    child = None
    try:
        kind, ready = runner.results.get(timeout=15)
        assert kind == 'ready'
        child = ready['child']
        assert _alive(child)
        started = time.monotonic()
        result = runner.collect(journal, started+.15)
        assert result['censored_groups'] == 1
        assert len(journal.partial) == 1 and not journal.completed
        runner.close(deadline=started+1.5)
        assert time.monotonic()-started < 2.5
        assert all(not p.is_alive() for p in runner.processes)
        deadline = time.monotonic()+1
        while _alive(child) and time.monotonic() < deadline:
            time.sleep(.02)
        assert not _alive(child)
        runner.close()
    finally:
        runner.close(deadline=time.monotonic()+1)
        journal.close()
        if child and _alive(child):
            os.kill(child, signal.SIGKILL)


@pytest.mark.skipif(os.name != 'posix', reason='Process groups require POSIX')
def test_one_pool_balances_comparisons_and_resume_skips_all_completed_ids(tmp_path):
    identity = {'test': 2}
    journal = Journal(tmp_path, identity)
    for count in (2, 4):
        runner = ProcessGroupRunner('', '', '', {}, 2, time.monotonic()+20,
                                    worker_target=_fast_worker)
        try:
            result = runner.collect(journal, time.monotonic()+10, max_groups_per_comparison=count)
            assert result['error'] is None
            assert set(journal.completed) == {(kind, index) for kind in COMPARISONS for index in range(count)}
            assert not journal.partial
        finally:
            runner.close(deadline=time.monotonic()+2)
            journal.close()
        journal = Journal(tmp_path, identity, resume=True)
    journal.close()


@pytest.mark.skipif(os.name != 'posix', reason='Process groups require POSIX')
def test_frozen_target_completes_pending_holes_without_dispatching_extra_groups(tmp_path):
    identity = dict(evaluation_mode='group_target_with_time_cap', groups_per_comparison=3)
    journal = Journal(tmp_path, identity)
    row = _empty(COMPARISONS[0], 1)
    row.update(complete=True, legs=dict(candidate=[1., 1.], control=[-1., -1.]),
               scores=dict(candidate_bb=1., control_bb=-1., delta_bb=1.))
    journal.append('complete', row)
    journal.append('scheduled', _empty(COMPARISONS[1], 0))
    journal.close()
    journal = Journal(tmp_path, identity, resume=True)
    runner = ProcessGroupRunner('', '', '', identity, 2, time.monotonic()+20,
                                worker_target=_fast_worker)
    try:
        result = runner.collect(journal, time.monotonic()+10, max_groups_per_comparison=3)
        assert result['error'] is None
        assert set(journal.completed) == {(kind, index) for kind in COMPARISONS for index in range(3)}
        assert not journal.partial
        scheduled = [json.loads(line)['value'] for line in journal.path.read_text().splitlines()
                     if json.loads(line)['event'] == 'scheduled']
        assert all(row['group_id'] < 3 for row in scheduled)
        assert not any((row['comparison'], row['group_id']) == (COMPARISONS[0], 1)
                       for row in scheduled)
    finally:
        runner.close(deadline=time.monotonic()+2)
        journal.close()
