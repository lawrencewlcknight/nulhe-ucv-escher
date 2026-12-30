"""Separate, source-pinned C++ library for discounted turn updates only."""
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

_LIBRARY = None
_COMPILE_LOCK = threading.Lock()


def _sources():
    # List every native dependency here. This engine is deliberately standalone.
    return (Path(__file__).with_name("range_dcfr_kernel.cpp"),)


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
        directory = Path(tempfile.gettempdir()) / "hulhe-range-dcfr-kernels"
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
        lib.hunl_combined_set_dcfr.argtypes = [ptr]
        lib.hunl_combined_set_dcfr.restype = integer
        lib.hunl_combined_stats.argtypes = [ptr] * 4 + [ctypes.c_size_t]
        lib.hunl_combined_stats.restype = None
        _LIBRARY = lib
        return lib
