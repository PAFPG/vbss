from __future__ import annotations

import ctypes

phase2_worker_memory_bytes = 512 * 1024 * 1024
phase2_memory_reserve_bytes = 512 * 1024 * 1024


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32),
        ("memory_load", ctypes.c_uint32),
        ("total_phys", ctypes.c_uint64),
        ("avail_phys", ctypes.c_uint64),
        ("total_page_file", ctypes.c_uint64),
        ("avail_page_file", ctypes.c_uint64),
        ("total_virtual", ctypes.c_uint64),
        ("avail_virtual", ctypes.c_uint64),
        ("avail_extended_virtual", ctypes.c_uint64),
    ]


def _available_memory_bytes() -> int:
    status = _MemoryStatus()
    status.length = ctypes.sizeof(status)
    memory_status = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
    memory_status.argtypes = [ctypes.POINTER(_MemoryStatus)]
    memory_status.restype = ctypes.c_int
    if not memory_status(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return min(status.avail_phys, status.avail_page_file)


def phase2_worker_count(total_items: int, *, cpu_count: int, label: str, enabled: bool = True) -> int:
    if not enabled or total_items == 0:
        return 1
    available_bytes = _available_memory_bytes()
    memory_workers = max(1, (available_bytes - phase2_memory_reserve_bytes) // phase2_worker_memory_bytes)
    workers = max(1, min(total_items, cpu_count, 12, memory_workers))
    execution = "in-process" if workers == 1 else "process pool"
    print(
        f"\nPhase 2 workers ({label}): {workers} ({execution}); "
        f"available memory: {available_bytes / (1024**3):.2f} GiB; "
        "reserve: 512 MiB; budget: 512 MiB/worker",
        flush=True,
    )
    return workers
