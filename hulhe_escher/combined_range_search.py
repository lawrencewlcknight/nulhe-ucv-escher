"""Resident exact full-public-river sweeps with constant-time bank commits.

Both seats evaluate all 48 public rivers against one frozen profile on turn.
Ordered reductions and blocker-aware 48/44 chance weights reproduce the existing
sweep game. River retains alternating CFR+. Only completed whole rounds publish
new learning; Python views are rebound after each native call to the live bank.
No learned strategy crosses decisions. Trees and native scratch are reused.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np

from .search_beliefs import HANDS
from .parallel_range_search import ParallelRangeSearch
from .range_search import RangeSearchLimit
from .search_beliefs import SearchBudgetExpired

_LIBRARY = None
_COMPILE_LOCK = threading.Lock()


def native_handoff_reserve(remaining_seconds, table_count):
    """Budget metadata publication inside the existing decision deadline.

    Native execution touches contiguous numeric storage while Python node/view
    metadata can become cold or paged out. The measured 6,348-table handoff took
    about 0.5s locally, with further final handoff overhead, so allow a
    conservative count-scaled margin. This is a
    reserved part of the caller allowance, never an extension of that allowance.
    """
    return min(2., max(.1, max(0, table_count)/3072.), max(0., remaining_seconds)*.25)


def _sources():
    # List every native dependency here. This engine is deliberately standalone.
    return (Path(__file__).with_name("combined_kernel.cpp"),)


def _source_hash():
    digest = hashlib.sha256()
    for path in _sources():
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def _library():
    global _LIBRARY
    with _COMPILE_LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            raise RuntimeError("Combined search requires a C++17 compiler")
        flags = ("-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-shared", "-pthread")
        fingerprint = hashlib.sha256((_source_hash() + os.uname().machine + compiler
                                     + repr(flags)).encode()).hexdigest()[:24]
        directory = Path(tempfile.gettempdir()) / "hunl-combined-kernels"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"kernel-{fingerprint}.so"
        if not target.exists():
            fd, temporary = tempfile.mkstemp(prefix="building-", suffix=".so", dir=directory)
            os.close(fd)
            try:
                subprocess.run([compiler, *flags, str(_sources()[0]), "-o", temporary],
                               check=True, capture_output=True, text=True, timeout=120)
                os.replace(temporary, target)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        lib = ctypes.CDLL(str(target))
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        lib.hunl_combined_create.argtypes = [integer] * 4 + [ptr] * 2
        lib.hunl_combined_create.restype = ptr
        for name in ("destroy", "shutdown"):
            method = getattr(lib, "hunl_combined_" + name)
            method.argtypes, method.restype = [ptr], None
        lib.hunl_combined_add_table.argtypes = [ptr, integer, integer, ptr, ptr, ptr]
        lib.hunl_combined_add_table.restype = integer
        lib.hunl_combined_table_data.argtypes = [ptr, integer]
        lib.hunl_combined_table_data.restype = ptr
        lib.hunl_combined_add_plan.argtypes = [ptr, integer] + [ptr] * 9 + [integer] * 2
        lib.hunl_combined_add_plan.restype = integer
        lib.hunl_combined_run.argtypes = [ptr, ptr, integer, integer, ctypes.c_double, ptr, integer, integer]
        lib.hunl_combined_run.restype = integer
        lib.hunl_combined_stats.argtypes = [ptr] * 4 + [ctypes.c_size_t]
        lib.hunl_combined_stats.restype = None
        _LIBRARY = lib
        return lib


def warmup_compiled():
    """Compile before the decision clock; no fallback to a different algorithm."""
    _library()
    return {"compiled_backend": "cpp17_combined_resident_full48",
            "source_sha256": _source_hash(), "native_dependencies": [p.name for p in _sources()],
            "architecture": os.uname().machine,
            "compiler": shutil.which(os.environ.get("CXX", "c++")),
            "parallelism": "adaptive public-node/private-hand tiles on one persistent team; native full-sweep loop",
            "max_threads": 16, "public_cards_per_turn_sweep": 48,
            "commit": "one global live/staging bank flip; no learning-table copies"}


class _NativeOwner:
    """Keep table storage alive through any exported NumPy view, even after close.

    Closing joins compute threads immediately. Freeing storage waits until the
    last table view is released, avoiding large close-time copies and dangling
    arrays retained by callers. No reference to the solver creates a cycle.
    """
    def __init__(self, library, handle):
        self.library, self.handle, self.closed = library, handle, False

    def close(self):
        if not self.closed:
            self.library.hunl_combined_shutdown(self.handle)
            self.closed = True

    def __del__(self):
        if getattr(self, "handle", None):
            self.library.hunl_combined_destroy(self.handle)
            self.handle = None


class CombinedRangeSearch(ParallelRangeSearch):
    """Same sweep game and priors, with resident learning and bank switching.

    The 16 GiB admission bound conservatively includes the Python tables even
    after their payload has moved into native storage. It also reserves native
    thread scratch and accounts for all retained board plans and workspace.
    """
    def __init__(self, game, public_state, reach, oracle, *, seed=0, max_raises=4,
                 max_nodes=2**31 - 1, average_delay=16, deadline=None,
                 future_initialization="uniform", threads=8, batch_size=48,
                 max_memory_bytes=16 * 1024**3, shared_cache=None):
        if type(threads) is not int or not 1 <= threads <= 16:
            raise ValueError("threads must be an integer between 1 and 16")
        if type(batch_size) is not int or batch_size not in (1, 48):
            raise ValueError("Combined search requires batch_size=48 on turn and 1 on river")
        self._native_owner = None
        self._resident_bytes = 0
        self._native_tables = []
        self._native_views = []
        self._synchronized_signature = None
        self._native_sync_seconds = 0.
        self._native_sync_passes = 0
        self._native_handoff_reserve_seconds = 0.
        self._native_ids = {}
        self._native_plans = set()
        self._resident_stats = np.zeros(18, dtype=np.uint64)
        self._resident_boards = np.zeros(53, dtype=np.uint64)
        self._round_result = np.zeros(2, dtype=np.int64)
        self._native_calls = 0
        self._abort_after_card = -1  # 48 injects cancellation after staging, before commit
        self._abort_after_seat = -1  # deterministic cancellation injection for tests
        self.native_library = _library()
        # The control's certificate walker has a serial pool with no OS worker
        # threads. Learning uses only the bounded resident native pool below.
        super().__init__(game, public_state, reach, oracle, seed=seed, max_raises=max_raises,
                         max_nodes=max_nodes, average_delay=average_delay, deadline=deadline,
                         future_initialization=future_initialization, threads=1, batch_size=1,
                         max_memory_bytes=max_memory_bytes, shared_cache=shared_cache)
        try:
            self.threads = threads
            if self.street == 2 and batch_size != 48:
                raise ValueError("Combined turn search must enumerate all 48 public rivers")
            self.batch_size = 48 if self.street == 2 else 1
            self._canonical_cards = np.asarray(sorted(self.board_counts) if self.street == 2 else [52], dtype=np.int32)
            self._fixed_reserve = (32 + 10 * threads) * 1024**2
            self._admit(3 * len(HANDS) * 8 + 65536)
            own = np.ascontiguousarray(self.kernels[self.board].valid, dtype=np.float64)
            handle = self.native_library.hunl_combined_create(
                threads, len(HANDS), self.street, average_delay, own.ctypes.data, self.reach.ctypes.data)
            if not handle:
                raise RuntimeError("Unable to create resident native solver")
            self._native_owner = _NativeOwner(self.native_library, handle)
            self._refresh_native()
            self._admit(0)
        except BaseException:
            self.close()
            raise

    @property
    def _handle(self):
        return self._native_owner.handle

    def _admit(self, extra):
        return super()._admit(int(extra) + self._resident_bytes)

    def _refresh_native(self, *, synchronize=False):
        if self._native_owner is None:
            return
        self.native_library.hunl_combined_stats(self._handle, self._resident_stats.ctypes.data,
            self._resident_boards.ctypes.data, None, 0)
        self._resident_bytes = int(self._resident_stats[3])
        if not synchronize:
            return
        rounds, bank = int(self._resident_stats[0]), int(self._resident_stats[11])
        signature = (rounds, bank, len(self._native_tables))
        if signature == self._synchronized_signature:
            return
        started = time.monotonic()
        self.iterations = rounds
        average_rounds = max(0, rounds-self.average_delay)
        # Every registered table participates in each completed full sweep or
        # alternating river round. Reuse the two pre-created view pairs; avoid
        # thousands of ndarray allocations at the final decision deadline.
        for node, banks in zip(self._native_tables, self._native_views):
            node.regrets, node.strategy_sum = banks[bank]
            node.sweeps, node.average_sweeps = rounds, average_rounds
        if self.street == 2:
            self.board_counts = {card: int(self._resident_boards[card]) for card in self.board_counts}
            self.sample_draw_counts = dict(self.board_counts)
            self.public_samples = int(sum(self.board_counts.values()))
        self._synchronized_signature = signature
        self._native_sync_passes += 1
        self._native_sync_seconds += time.monotonic()-started

    def _register(self, card):
        """Upload each immutable plan and each shared table exactly once."""
        native_card = 52 if card is None else card
        if native_card in self._native_plans:
            return
        started = time.monotonic()
        try:
            packed = self._pack(card)
            missing = [(node, offset) for node, offset in packed["slots"]
                       if node.context not in self._native_ids]
            # Worst-case plan tiles (six per node), vectors, and workspace grow
            # before we query their actual resident byte count. Admission also
            # covers vector growth's temporary old/new overlap.
            estimate = (sum(6 * node.default.nbytes + 1024 for node, _ in missing)
                        + 2 * 3 * len(packed["nodes"]) * len(HANDS) * 8
                        + len(packed["nodes"]) * 1024 + 65536)
            self._admit(estimate)
            for node, _ in missing:
                self._check()
                identifier = self.native_library.hunl_combined_add_table(self._handle,
                    len(node.actions), node.player, node.default.ctypes.data,
                    node.regrets.ctypes.data, node.strategy_sum.ctypes.data)
                if identifier < 0:
                    raise RangeSearchLimit("Native information-set allocation failed")
                pointer = self.native_library.hunl_combined_table_data(self._handle, identifier)
                buffer = (ctypes.c_double * (6 * node.default.size)).from_address(pointer)
                buffer._native_owner = self._native_owner
                rows = np.ctypeslib.as_array(buffer).reshape(6, *node.default.shape)
                banks = ((rows[1], rows[2]), (rows[4], rows[5]))
                node.default = rows[0]
                node.regrets, node.strategy_sum = banks[int(self._resident_stats[11])]
                self._native_ids[node.context] = identifier
                self._native_tables.append(node)
                self._native_views.append(banks)
            table_at_offset = {offset: self._native_ids[node.context] for node, offset in packed["slots"]}
            ids = np.asarray([table_at_offset[int(n[5])] if n[0] == 1 else -1
                              for n in packed["nodes"]], dtype=np.int32)
            self._check()
            arrays = [packed[name] for name in ("nodes", "children", "cards", "groups", "ranks",
                                               "valid", "order", "starts")]
            result = self.native_library.hunl_combined_add_plan(self._handle, native_card,
                *(a.ctypes.data for a in arrays), ids.ctypes.data, len(packed["nodes"]), packed["depths"])
            if result:
                raise RangeSearchLimit("Native public-plan allocation failed")
            self._native_plans.add(native_card)
        except MemoryError as exc:
            # Python view/container allocation can fail after native storage was
            # created. Stats writes are capacity bounded; shut down this solver
            # rather than trying to resume with incompletely tracked tables.
            self._native_owner.close()
            ParallelRangeSearch.close(self)
            raise RangeSearchLimit("Native table registration exceeded available memory") from exc
        finally:
            self._refresh_native()
            self.tree_preparation_seconds += time.monotonic() - started
        self._admit(0)

    def _run_native(self, iterations):
        """Return status and completed full rounds; publish no partial sweep."""
        self._check()
        remaining = max(0., self.deadline-time.monotonic()) if self.deadline is not None else 86400.
        reserve = native_handoff_reserve(remaining, len(self._native_tables)) if self.deadline is not None else 0.
        seconds = max(0., remaining-reserve)
        self._native_handoff_reserve_seconds += reserve
        self._native_calls += 1
        started = time.monotonic()
        try:
            status = self.native_library.hunl_combined_run(
                self._handle, self._canonical_cards.ctypes.data, len(self._canonical_cards),
                iterations, seconds, self._round_result.ctypes.data,
                self._abort_after_seat, self._abort_after_card)
            return status, int(self._round_result[0]), int(self._round_result[1])
        finally:
            self.traversal_seconds += time.monotonic() - started
            self._refresh_native(synchronize=True)

    def advance(self, iterations, deadline=None):
        if type(iterations) is not int or iterations < 0 or iterations > 2**31 - 1:
            raise ValueError("iterations must be a nonnegative int32")
        if self._closed:
            raise RuntimeError("Solver is closed")
        if deadline is not None:
            self.deadline = deadline
        self.last_stop = "iteration_budget"
        if not iterations:
            return self.diagnostics()
        try:
            # All public plans belong to every turn update. Build once before
            # native learning; deadlines and memory admission cover setup too.
            for card in self._canonical_cards:
                self._register(None if card == 52 else int(card))
            status, _, missing = self._run_native(iterations)
            if status == 1:
                raise SearchBudgetExpired()
            if status == 4:
                raise FloatingPointError("Nonfinite native staged update")
            if status:
                raise RuntimeError(f"Combined native learning failed: status={status}, missing={missing}")
        except (SearchBudgetExpired, RangeSearchLimit, FloatingPointError) as exc:
            self.last_stop = ("deadline" if isinstance(exc, SearchBudgetExpired) else
                              "structural_limit" if isinstance(exc, RangeSearchLimit) else "nonfinite_update")
        finally:
            self._refresh_native(synchronize=True)
        return self.diagnostics()

    def close(self):
        owner = getattr(self, "_native_owner", None)
        if owner is not None:
            self._refresh_native(synchronize=True)
            owner.close()
        super().close()

    def diagnostics(self):
        result = super().diagnostics()
        self._refresh_native()
        result.update({"solver": "combined_full_range_cfr_plus" if self.street == 3
                                 else "combined_full48_linear_cfr",
            "compiled_backend": "cpp17_combined_resident_full48",
            "native_peak_active_workers": int(self._resident_stats[1]),
            "native_worker_tasks": int(self._resident_stats[2]),
            "native_resident_bytes": self._resident_bytes,
            "native_table_allocations": int(self._resident_stats[4]),
            "native_workspace_allocations": int(self._resident_stats[5]),
            "native_pool_dispatches": int(self._resident_stats[6]),
            "native_forward_and_matching_seconds": int(self._resident_stats[7]) / 1e9,
            "native_backward_and_staging_seconds": int(self._resident_stats[8]) / 1e9,
            "native_commit_seconds": int(self._resident_stats[9]) / 1e9,
            "native_main_thread_wait_seconds": int(self._resident_stats[10]) / 1e9,
            "native_learning_calls": self._native_calls,
            "native_sync_seconds": self._native_sync_seconds,
            "native_sync_passes": self._native_sync_passes,
            "native_handoff_reserve_seconds": self._native_handoff_reserve_seconds,
            "native_handoff_policy": "inside caller deadline: min(2s, max(0.1s, tables/3072), remaining/4)",
            "native_cached_plans": len(self._native_plans),
            "native_learning_tables": len(self._native_tables),
            "native_round_loop": True,
            "native_live_bank": "B" if self._resident_stats[11] else "A",
            "native_bank_commits": self.iterations,
            "native_commit_copy_bytes": 0,
            "native_staging_seconds": int(self._resident_stats[12]) / 1e9,
            "native_serial_dispatches": int(self._resident_stats[17]),
            "completed_full_sweeps": self.iterations if self.street == 2 else 0,
            "completed_card_evaluations": 48 * self.iterations if self.street == 2 else 0,
            "completed_seat_evaluations": 96 * self.iterations if self.street == 2 else 0,
            "full_sweep_attempts": int(self._resident_stats[13]) if self.street == 2 else 0,
            "card_work_started": int(self._resident_stats[14]) if self.street == 2 else 0,
            "card_work_finished": int(self._resident_stats[15]) if self.street == 2 else 0,
            "seat_work_finished": int(self._resident_stats[16]) if self.street == 2 else 0,
            "aborted_full_sweeps": max(0, int(self._resident_stats[13]) - self.iterations) if self.street == 2 else 0,
            "staging_storage": "resident alternate bank; one global pointer-selection commit",
            "reduction_order": "ascending public card; both seats frozen; mean over 48",
            "coverage_unit": "completed full 48-card frozen-profile rounds" if self.street == 2 else "complete alternating CFR+ rounds",
            "memory_accounting": "Python tables plus native resident capacity plus conservative thread/object reserves"})
        return result
