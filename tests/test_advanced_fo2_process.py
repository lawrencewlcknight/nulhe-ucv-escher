"""Real worker deadlines and opt-in local Java cleanup, without model downloads.

The Java test substitutes a tiny calling blueprint only at checkpoint loading;
the production initializer, native game, FO2 bridge and termination handler run.
It does not run or alter the advanced-search algorithm.
"""
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import signal
import time
import traceback
from unittest.mock import patch

import pytest

from hulhe_escher.advanced_fo2_evaluate import ProcessGroupRunner


_ready_queue = None


def _initialize_blocking_worker(ready_queue):
    global _ready_queue
    _ready_queue = ready_queue


def _block_after_signalling(seconds):
    """Let the parent establish that the worker is busy before timing it."""
    _ready_queue.put(os.getpid())
    time.sleep(seconds)


def _runner_from_pool(context, *, initializer, initargs):
    runner = ProcessGroupRunner.__new__(ProcessGroupRunner)
    runner.progress = context.Queue()
    runner.pool = context.Pool(1, initializer=initializer,
                               initargs=(*initargs, runner.progress))
    runner.seed, runner.workers, runner.progress_callback = 123, 1, None
    return runner


def _initialize_plain_worker(ready_queue, progress_queue):
    _initialize_blocking_worker(ready_queue)


def test_deadline_stops_a_real_blocked_worker_and_preserves_pending_group():
    context = mp.get_context('spawn')
    ready = context.Queue()
    runner = _runner_from_pool(context, initializer=_initialize_plain_worker,
                               initargs=(ready,))
    workers = list(runner.pool._pool)
    try:
        runner.pool.apply_async(_block_after_signalling, (30.,))
        assert ready.get(timeout=30) == workers[0].pid
        started = time.monotonic()
        result = runner.collect('pilot', 2, deadline=started + .15)
        assert result['rows'] == []
        assert len(result['partial']) == 1  # Bounded dispatch: one worker.
        pending = result['partial'][0]
        assert pending['group_id'] == 0 and pending['phase'] == 'pilot'
        assert pending['progress_unavailable'] and not pending['complete']
        assert pending['legs'] == dict(search=[], baseline=[])
        runner.close()
        assert time.monotonic() - started < 3
        assert all(not worker.is_alive() for worker in workers)
        assert all(worker.exitcode is not None for worker in workers)
        runner.close()  # The exception/finalization path may close it again.
    finally:
        runner.close()
        ready.close()
        ready.join_thread()


class _CallingBlueprint:
    def action_probabilities(self, native):
        assert not hasattr(native, '_native')
        return {action: float(action == 1) for action in native.legal_actions()}


class _CallingSearch:
    def reset_hand(self):
        pass

    def action_probabilities(self, state):
        return _CallingBlueprint().action_probabilities(state._native)

    def diagnostics(self):
        return {}


def _calling_search_factory(game, blueprint, config, seed):
    return _CallingSearch()


def _initialize_local_fo2(assets, ready_queue, progress_queue):
    """Exercise the production worker/Java lifecycle without loading a model."""
    from hulhe_escher import advanced_fo2_evaluate as module
    _initialize_blocking_worker(ready_queue)
    with patch('hulhe_escher.checkpointing.sha256_file', return_value=module.POLICY_SHA256), \
            patch('hulhe_escher.checkpointing.LoadedHULHEPolicy', return_value=_CallingBlueprint()):
        module._initialize('not-loaded-in-lifecycle-test.pkl', assets, {}, progress_queue)


def _play_local_fo2_group():
    from hulhe_escher import advanced_fo2_evaluate as module
    if module._initialisation_error:
        raise RuntimeError(module._initialisation_error)
    game, blueprint, opponent, config, _ = module._context
    row = module.paired_group(game, blueprint, opponent, _calling_search_factory,
        config, seed=905, phase='pilot', group_id=0,
        deadline=time.monotonic() + 20)
    return dict(row=row, java_pid=opponent._process.pid, worker_pid=os.getpid())


def _pid_exists(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.fo2
@pytest.mark.skipif(os.getenv('RUN_FO2_TESTS') != '1',
                    reason='Set RUN_FO2_TESTS=1 to use already cached FO2 assets')
def test_real_fo2_four_hand_smoke_and_worker_termination_reaps_java():
    from hulhe_escher.fo2_setup import DEFAULT_ASSETS, verify_build
    assets = Path(os.getenv('FO2_ASSETS', DEFAULT_ASSETS)).resolve()
    if not (assets/'build.json').is_file() or not shutil.which('java'):
        pytest.skip('A local built FO2 cache and Java are required; no downloads are attempted')
    verify_build(assets)
    context = mp.get_context('spawn')
    ready = context.Queue()
    runner = _runner_from_pool(context, initializer=_initialize_local_fo2,
                               initargs=(str(assets), ready))
    workers = list(runner.pool._pool)
    java_pid = None
    try:
        result = runner.pool.apply_async(_play_local_fo2_group).get(timeout=45)
        row, java_pid = result['row'], result['java_pid']
        assert result['worker_pid'] == workers[0].pid
        assert _pid_exists(java_pid)
        assert row['complete'] and row['opponent_decisions'] > 0
        assert len(row['legs']['search']) == len(row['legs']['baseline']) == 2
        assert row['legs']['search'] == row['legs']['baseline']
        assert row['scores']['delta_bb'] == 0  # Real FO2 preserves arm coupling.

        runner.pool.apply_async(_block_after_signalling, (30.,))
        assert ready.get(timeout=10) == workers[0].pid
        started = time.monotonic()
        pending = runner.collect('confirmatory', 1, deadline=started + .15)
        assert pending['rows'] == [] and len(pending['partial']) == 1
        runner.close()
        assert time.monotonic() - started < 6  # Includes the bridge's 3s kill guard.
        assert all(not worker.is_alive() for worker in workers)
        assert not _pid_exists(java_pid)  # The production SIGTERM handler reaped it.
        runner.close()
    finally:
        runner.close()
        ready.close()
        ready.join_thread()
        # A failed cleanup assertion must not leave a test-owned Java process.
        if java_pid is not None and _pid_exists(java_pid):
            os.kill(java_pid, 9)


def _flood_progress_then_block():
    """Fill the asynchronous feeder while the coordinator deliberately ignores it."""
    from hulhe_escher import advanced_fo2_evaluate as module
    progress = module._context[-1]
    padding = 'x' * (64 * 1024)
    for index in range(128):
        progress.put(dict(group_id=0, phase='pilot', message=index, padding=padding))
    _ready_queue.put(dict(worker_pid=os.getpid(), queued_messages=128,
                         buffered_messages=len(progress._buffer)))
    time.sleep(30)


def _unread_progress_cleanup_process(assets, connection):
    """Isolate a possibly deadlocking close so the pytest parent can kill its tree."""
    os.setsid()
    connection.send(dict(stage='started'))
    context = mp.get_context('spawn')
    ready = context.Queue()
    runner = _runner_from_pool(context, initializer=_initialize_local_fo2,
                               initargs=(assets, ready))
    workers = list(runner.pool._pool)
    try:
        live = runner.pool.apply_async(_play_local_fo2_group).get(timeout=25)
        assert live['row']['complete'] and _pid_exists(live['java_pid'])
        runner.pool.apply_async(_flood_progress_then_block)
        flooded = ready.get(timeout=10)
        assert flooded['worker_pid'] == workers[0].pid
        assert flooded['buffered_messages'] > 0
        assert runner.progress._reader.poll(2)
        # Do not call collect()/get(): progress remains unread during shutdown.
        connection.send(dict(stage='closing', **flooded, java_pid=live['java_pid']))
        started = time.monotonic()
        runner.close()
        elapsed = time.monotonic() - started
        assert elapsed < 6
        assert all(not worker.is_alive() for worker in workers)
        assert not _pid_exists(live['java_pid'])
        connection.send(dict(stage='complete', close_seconds=elapsed))
    except BaseException:
        connection.send(dict(stage='error', traceback=traceback.format_exc()))
    finally:
        # If close deadlocks, the parent watchdog kills this entire process group.
        runner.close()
        ready.close()
        ready.join_thread()
        connection.close()


@pytest.mark.fo2
@pytest.mark.skipif(os.getenv('RUN_FO2_TESTS') != '1',
                    reason='Set RUN_FO2_TESTS=1 to use already cached FO2 assets')
@pytest.mark.skipif(not hasattr(os, 'setsid'), reason='Process-group watchdog requires POSIX')
def test_unread_progress_backlog_cannot_deadlock_worker_and_java_cleanup():
    from hulhe_escher.fo2_setup import DEFAULT_ASSETS, verify_build
    assets = Path(os.getenv('FO2_ASSETS', DEFAULT_ASSETS)).resolve()
    if not (assets/'build.json').is_file() or not shutil.which('java'):
        pytest.skip('A local built FO2 cache and Java are required; no downloads are attempted')
    verify_build(assets)
    context = mp.get_context('spawn')
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_unread_progress_cleanup_process,
                              args=(str(assets), sender))
    process.start()
    sender.close()
    owns_session, completed, last_stage = False, False, 'starting'
    deadline = time.monotonic() + 45
    try:
        while time.monotonic() < deadline:
            if not receiver.poll(min(.1, max(0, deadline-time.monotonic()))):
                if not process.is_alive():
                    pytest.fail(f'Cleanup probe exited before completion: {process.exitcode}, {last_stage}')
                continue
            try:
                message = receiver.recv()
            except EOFError:
                pytest.fail(f'Cleanup probe closed its pipe during {last_stage}')
            last_stage = message['stage']
            if last_stage == 'started':
                owns_session = True
            elif last_stage == 'closing':
                assert message['queued_messages'] == 128
                assert message['buffered_messages'] > 0
                deadline = min(deadline, time.monotonic() + 8)
            elif last_stage == 'error':
                pytest.fail(message['traceback'])
            elif last_stage == 'complete':
                assert message['close_seconds'] < 6
                completed = True
                break
        assert completed, f'Worker/Java cleanup watchdog expired during {last_stage}'
        process.join(timeout=3)
        assert not process.is_alive() and process.exitcode == 0
    finally:
        # The dedicated session contains only this probe, its pool and Java child.
        if owns_session:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif process.is_alive():
            process.kill()
        process.join(timeout=3)
        receiver.close()
