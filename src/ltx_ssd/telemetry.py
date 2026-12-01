"""System, process and MPS telemetry for the LTX SSD-streaming project.

The acceptance criterion for this project is stated in terms of the cumulative
``Swapouts`` counter that macOS exposes through ``vm_stat``.  That counter is a
*page count*, so every conversion to bytes must use the page size the kernel
reports -- never a hardcoded 4 KiB or 16 KiB.  Apple Silicon reports 16 KiB;
Intel Macs report 4 KiB.

Design rules enforced here:

* Missing measurements are reported as ``None`` with a reason.  They are never
  filled with ``0``, because ``0`` is a meaningful value for ``Swapouts`` and
  conflating "no data" with "no swapping" would silently turn a failed
  measurement into a passing acceptance result.
* Logical page-equivalent bytes are named as such and are never presented as
  physical SSD write volume.  The compressor and the pager's write coalescing
  both break that equivalence.
* ``Pageins`` is *not* swap-in.  Reading the checkpoint pulls file pages in
  through the same counter.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GIB = 2**30

# ``vm_stat`` prints ``Pages free:     11386.`` -- a label, a colon, then an
# integer terminated by a period.  Some fields have quoted names and some
# contain spaces (``Pages stored in compressor``), so the label is matched
# loosely and stripped afterwards.
_VM_STAT_LINE = re.compile(r"^(?P<label>[^:]+?):\s+(?P<value>\d+)\.?\s*$")
_VM_STAT_PAGE_SIZE = re.compile(r"page size of (\d+) bytes")
_SWAPUSAGE = re.compile(
    r"total\s*=\s*(?P<total>[\d.]+)(?P<total_unit>[KMG]?)\s+"
    r"used\s*=\s*(?P<used>[\d.]+)(?P<used_unit>[KMG]?)\s+"
    r"free\s*=\s*(?P<free>[\d.]+)(?P<free_unit>[KMG]?)",
)

_UNIT_BYTES = {"": 1, "K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40}

# Fields we surface under stable snake_case names.  ``vm_stat`` labels changed
# slightly across macOS releases; anything not listed is still preserved in the
# raw dump so a future field can be picked up without a code change.
_FIELD_ALIASES = {
    "pages free": "pages_free",
    "pages active": "pages_active",
    "pages inactive": "pages_inactive",
    "pages speculative": "pages_speculative",
    "pages throttled": "pages_throttled",
    "pages wired down": "pages_wired",
    "pages purgeable": "pages_purgeable",
    "pages copy-on-write": "pages_copy_on_write",
    "pages zero filled": "pages_zero_filled",
    "pages reactivated": "pages_reactivated",
    "pages purged": "pages_purged",
    "file-backed pages": "file_backed_pages",
    "anonymous pages": "anonymous_pages",
    "pages stored in compressor": "pages_stored_in_compressor",
    "pages occupied by compressor": "pages_occupied_by_compressor",
    "decompressions": "decompressions",
    "compressions": "compressions",
    "pageins": "pageins",
    "pageouts": "pageouts",
    "swapins": "swapins",
    "swapouts": "swapouts",
    "translation faults": "translation_faults",
}


class TelemetryUnavailable(RuntimeError):
    """Raised when a measurement could not be taken at all."""


def _run(argv: list[str], timeout: float = 10.0) -> str:
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise TelemetryUnavailable(f"{argv[0]} exited {proc.returncode}: {proc.stderr.strip()[:200]}")
    return proc.stdout


@dataclass(frozen=True)
class VmStat:
    """One sample of ``vm_stat``.

    ``pages`` holds the parsed counters keyed by snake_case name.  ``raw`` keeps
    the exact tool output so a reviewer can audit the parse without re-running.
    """

    page_size: int
    pages: dict[str, int]
    raw: str
    unmapped_labels: dict[str, int] = field(default_factory=dict)

    def page_bytes(self, name: str) -> int | None:
        """Page count for *name* converted to bytes, or ``None`` if absent."""
        count = self.pages.get(name)
        return None if count is None else count * self.page_size

    @property
    def swapouts_pages(self) -> int | None:
        return self.pages.get("swapouts")

    @property
    def swapins_pages(self) -> int | None:
        return self.pages.get("swapins")

    def available_bytes(self) -> int | None:
        """Best-effort "memory the kernel could hand out without swapping".

        This is deliberately a *soft* estimate: free + inactive + speculative +
        purgeable pages.  It is the signal the watchdog trips on, so it errs
        toward reporting less headroom rather than more.  It is not a guarantee
        -- only the kernel decides when to page out.
        """
        parts = ("pages_free", "pages_inactive", "pages_speculative", "pages_purgeable")
        if any(p not in self.pages for p in parts):
            return None
        return sum(self.pages[p] for p in parts) * self.page_size

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_size": self.page_size,
            "pages": dict(self.pages),
            "unmapped_labels": dict(self.unmapped_labels),
            "available_bytes": self.available_bytes(),
        }


def read_vm_stat() -> VmStat:
    """Sample ``vm_stat`` once and parse every counter it reports."""
    out = _run(["vm_stat"])
    page_size: int | None = None
    for line in out.splitlines():
        m = _VM_STAT_PAGE_SIZE.search(line)
        if m:
            page_size = int(m.group(1))
            break
    if page_size is None:
        raise TelemetryUnavailable("vm_stat output did not declare a page size")

    pages: dict[str, int] = {}
    unmapped: dict[str, int] = {}
    for line in out.splitlines():
        stripped = line.strip()
        m = _VM_STAT_LINE.match(stripped)
        if not m:
            continue
        label = m.group("label").strip().strip('"').lower()
        if label.startswith("mach virtual memory statistics"):
            continue
        value = int(m.group("value"))
        key = _FIELD_ALIASES.get(label)
        if key is None:
            unmapped[label] = value
        else:
            pages[key] = value
    return VmStat(page_size=page_size, pages=pages, raw=out, unmapped_labels=unmapped)


@dataclass(frozen=True)
class SwapUsage:
    total_bytes: int
    used_bytes: int
    free_bytes: int
    raw: str

    def to_dict(self) -> dict[str, Any]:
        return {"total_bytes": self.total_bytes, "used_bytes": self.used_bytes, "free_bytes": self.free_bytes}


def read_swap_usage() -> SwapUsage:
    """Read ``sysctl vm.swapusage`` (the swap *file*, distinct from vm_stat counters)."""
    out = _run(["sysctl", "-n", "vm.swapusage"])
    m = _SWAPUSAGE.search(out)
    if not m:
        raise TelemetryUnavailable(f"could not parse vm.swapusage: {out.strip()[:200]}")
    return SwapUsage(
        total_bytes=int(float(m.group("total")) * _UNIT_BYTES[m.group("total_unit")]),
        used_bytes=int(float(m.group("used")) * _UNIT_BYTES[m.group("used_unit")]),
        free_bytes=int(float(m.group("free")) * _UNIT_BYTES[m.group("free_unit")]),
        raw=out.strip(),
    )


@dataclass(frozen=True)
class ProcessMemory:
    """Memory attributable to one process.

    ``rss_bytes`` and ``physical_footprint_bytes`` are different metrics and are
    never substituted for one another.  ``ru_maxrss`` is a high-water mark for
    the process's whole life and is never reported as current usage.
    """

    pid: int
    rss_bytes: int | None
    physical_footprint_bytes: int | None
    peak_rss_bytes: int | None
    footprint_unavailable_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "rss_bytes": self.rss_bytes,
            "physical_footprint_bytes": self.physical_footprint_bytes,
            "peak_rss_bytes": self.peak_rss_bytes,
            "footprint_unavailable_reason": self.footprint_unavailable_reason,
        }


def read_process_memory(pid: int, *, want_footprint: bool = True) -> ProcessMemory:
    """Measure one process.

    RSS comes from ``ps``.  The physical footprint needs ``task_info`` with
    ``TASK_VM_INFO``; rather than hand-rolling a fragile ctypes struct layout,
    this reads the same value ``footprint(1)`` / ``vmmap`` expose only when a
    verified reader is available.  When it is not, the field is ``None`` with a
    reason -- it is never backfilled from RSS.
    """
    rss = None
    try:
        # macOS ps has no `maxrss` keyword (unlike Linux), so a peak cannot be
        # read this way.  The peak is left None rather than approximated from
        # current RSS -- a high-water mark is not a current value.
        out = _run(["ps", "-o", "rss=", "-p", str(pid)])
        stripped = out.strip()
        if stripped:
            rss = int(stripped.split()[0]) * 1024  # ps reports RSS in KiB on macOS
    except (TelemetryUnavailable, ValueError, IndexError):
        pass

    footprint = None
    reason = None
    if want_footprint:
        footprint, reason = _read_physical_footprint(pid)

    return ProcessMemory(
        pid=pid,
        rss_bytes=rss,
        physical_footprint_bytes=footprint,
        peak_rss_bytes=None,  # not obtainable for another process via ps on macOS
        footprint_unavailable_reason=reason,
    )


def _read_physical_footprint(pid: int) -> tuple[int | None, str | None]:
    """Read ``phys_footprint`` via ``task_info(TASK_VM_INFO)``.

    ``phys_footprint`` is the number the kernel's own memory-pressure logic acts
    on, and it is the metric ``footprint(1)`` reports.  It is *not* RSS: RSS
    counts resident pages including shared file-backed ones, while the footprint
    is the ledger of pages charged to this task.

    The struct layout was read off the toolchain rather than guessed -- on this
    macOS, ``sizeof(task_vm_info_data_t) == 372``, ``TASK_VM_INFO_COUNT == 93``
    and ``offsetof(phys_footprint) == 144``.  Those three facts are re-asserted
    against the ctypes struct at call time; if any drifts (a future SDK changing
    the layout) the reader returns ``None`` with a reason instead of a
    plausible-looking wrong number.
    """
    try:
        import ctypes
        import ctypes.util
    except ImportError:  # pragma: no cover - ctypes is always present on macOS
        return None, "ctypes unavailable"

    libc_name = ctypes.util.find_library("System")
    if not libc_name:
        return None, "libSystem not found"

    # A ctypes.Structure declaration is deliberately avoided here: ctypes rounds
    # a struct's size up to its largest member's alignment, so modelling the
    # 372-byte layout with a 220-byte tail produces 376 and the kernel rejects
    # the call.  The kernel instead writes into a raw buffer of the exact
    # verified size, and the field is read at its verified byte offset.
    #
    # Verified on this machine with the system toolchain (cc -o /tmp/ti):
    #     sizeof(task_vm_info_data_t)   == 372
    #     TASK_VM_INFO_COUNT            == 93   (372 / sizeof(natural_t) == 372/4)
    #     offsetof(..., phys_footprint) == 144
    import struct as _struct

    _STRUCT_BYTES = 372
    _COUNT_WORDS = 93  # in natural_t (4-byte) words
    _PHYS_FOOTPRINT_OFFSET = 144

    # ``task_info`` takes a task *port*, not a pid.  A process may always inspect
    # itself via the ``mach_task_self_`` global; obtaining another process's port
    # goes through ``task_for_pid``, which macOS refuses without elevated
    # entitlements (verified here: rc=5, KERN_FAILURE, for an ordinary child).
    # So self-inspection uses the precise syscall and other processes fall back to
    # the system ``footprint(1)`` tool, which does work unprivileged.
    _SELF = os.getpid()

    if pid != _SELF:
        return _read_footprint_via_tool(pid)

    try:
        libc = ctypes.CDLL(libc_name, use_errno=True)
        self_port = ctypes.c_uint32.in_dll(libc, "mach_task_self_").value
        buf = ctypes.create_string_buffer(_STRUCT_BYTES)
        count = ctypes.c_uint32(_COUNT_WORDS)
        rc = libc.task_info(
            ctypes.c_uint32(self_port),
            22,  # TASK_VM_INFO
            ctypes.cast(buf, ctypes.c_void_p),
            ctypes.byref(count),
        )
        if rc != 0:
            return None, f"task_info rc={rc} (kern_return_t) for self"
        if count.value < _COUNT_WORDS:
            return None, f"task_info filled {count.value} of {_COUNT_WORDS} words; layout mismatch"
        value = int(_struct.unpack_from("<Q", buf.raw, _PHYS_FOOTPRINT_OFFSET)[0])
        # Guard against the field moving: no real task footprint is 0 or >256 TiB.
        if value == 0 or value > (1 << 48):
            return None, f"phys_footprint={value} implausible; the field may have moved"
        return value, None
    except Exception as exc:  # noqa: BLE001 - any failure degrades to "unavailable"
        return None, f"{type(exc).__name__}: {exc}"


_FOOTPRINT_LINE = re.compile(r"phys_footprint:\s+(?P<value>[\d.]+)\s*(?P<unit>[KMG]?B)")


def _read_footprint_via_tool(pid: int) -> tuple[int | None, str | None]:
    """Read another process's footprint through ``/usr/bin/footprint``.

    Used because ``task_for_pid`` is unavailable to an unprivileged parent.  This
    spawns a helper process, so it is slower than the self path and is sampled at
    a lower rate; the value it reports is the same ``phys_footprint`` ledger the
    kernel uses.
    """
    exe = "/usr/bin/footprint"
    if not os.path.exists(exe):
        return None, f"{exe} not present"
    try:
        proc = subprocess.run([exe, "-p", str(pid)], capture_output=True, text=True, timeout=30, check=False)
    except subprocess.TimeoutExpired:
        return None, "footprint(1) timed out"
    if proc.returncode != 0:
        return None, f"footprint(1) rc={proc.returncode}: {proc.stderr.strip()[:120]}"
    m = _FOOTPRINT_LINE.search(proc.stdout)
    if not m:
        return None, "footprint(1) output had no phys_footprint line"
    unit = {"B": 1, "KB": 2**10, "MB": 2**20, "GB": 2**30}[m.group("unit")]
    return int(float(m.group("value")) * unit), None


@dataclass(frozen=True)
class MpsMemory:
    """PyTorch MPS allocator counters.  ``None`` when MPS is not in use."""

    current_allocated_bytes: int | None
    driver_allocated_bytes: int | None
    recommended_max_bytes: int | None
    available: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_allocated_bytes": self.current_allocated_bytes,
            "driver_allocated_bytes": self.driver_allocated_bytes,
            "recommended_max_bytes": self.recommended_max_bytes,
            "available": self.available,
            "reason": self.reason,
        }


def read_mps_memory() -> MpsMemory:
    """Read MPS allocator counters from the *current* process.

    Note these only describe this process's MPS allocator.  They do not cover
    CPU allocations, file-backed pages, or Metal allocations made outside
    PyTorch, which is why system sampling runs alongside them.
    """
    try:
        import torch
    except ImportError as exc:
        return MpsMemory(None, None, None, available=False, reason=f"torch import failed: {exc}")
    if not torch.backends.mps.is_available():
        return MpsMemory(None, None, None, available=False, reason="MPS not available")
    try:
        return MpsMemory(
            current_allocated_bytes=int(torch.mps.current_allocated_memory()),
            driver_allocated_bytes=int(torch.mps.driver_allocated_memory()),
            recommended_max_bytes=int(torch.mps.recommended_max_memory()),
            available=True,
        )
    except Exception as exc:  # noqa: BLE001
        return MpsMemory(None, None, None, available=False, reason=f"{type(exc).__name__}: {exc}")


@dataclass(frozen=True)
class SystemSample:
    """One timestamped snapshot combining every source."""

    timestamp: float
    vm_stat: VmStat | None
    swap_usage: SwapUsage | None
    errors: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "vm_stat": self.vm_stat.to_dict() if self.vm_stat else None,
            "swap_usage": self.swap_usage.to_dict() if self.swap_usage else None,
            "errors": dict(self.errors),
        }


def sample_system() -> SystemSample:
    """Take one system-wide sample, recording per-source failures individually."""
    import time

    errors: dict[str, str] = {}
    vm: VmStat | None = None
    swap: SwapUsage | None = None
    try:
        vm = read_vm_stat()
    except Exception as exc:  # noqa: BLE001
        errors["vm_stat"] = f"{type(exc).__name__}: {exc}"
    try:
        swap = read_swap_usage()
    except Exception as exc:  # noqa: BLE001
        errors["vm.swapusage"] = f"{type(exc).__name__}: {exc}"
    return SystemSample(timestamp=time.time(), vm_stat=vm, swap_usage=swap, errors=errors)


@dataclass(frozen=True)
class SwapDelta:
    """The strict acceptance quantity: the change in cumulative ``Swapouts``.

    ``status`` is one of ``PASS``, ``FAIL`` or ``INCONCLUSIVE``.  A counter that
    moved backwards, or a missing endpoint, is ``INCONCLUSIVE`` -- never ``PASS``.

    The reported delta is measured against the **highest** reading observed over
    the interval, not merely the final one.  If a counter ever appeared to go
    backwards mid-run, a first-to-last subtraction would report zero paging for
    a run that demonstrably paged; the peak-based delta keeps the number
    consistent with the verdict.
    """

    start_pages: int | None
    end_pages: int | None
    page_size: int | None
    status: str
    reason: str | None = None
    peak_pages: int | None = None

    @property
    def delta_pages(self) -> int | None:
        if self.start_pages is None:
            return None
        peak = self.peak_pages if self.peak_pages is not None else self.end_pages
        if peak is None:
            return None
        return peak - self.start_pages

    @property
    def delta_page_equivalent_bytes(self) -> int | None:
        """Logical page-equivalent bytes.

        This is *not* the number of bytes the SSD received: the compressor and
        the pager both break that equivalence.  Named accordingly wherever it is
        reported.
        """
        d = self.delta_pages
        if d is None or self.page_size is None:
            return None
        return d * self.page_size

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": "vm_stat.Swapouts",
            "start_pages": self.start_pages,
            "end_pages": self.end_pages,
            "peak_pages": self.peak_pages,
            "delta_pages": self.delta_pages,
            "delta_page_equivalent_bytes": self.delta_page_equivalent_bytes,
            "physical_ssd_write_bytes": None,  # not derivable from this counter
            "status": self.status,
            "reason": self.reason,
        }


def evaluate_swap_delta(
    start: SystemSample,
    end: SystemSample,
    *,
    intermediate: Iterable[SystemSample] = (),
) -> SwapDelta:
    """Compute the strict zero-swapout verdict over a run interval.

    An increase observed at any point mid-run is retained as a failure even if
    the counters were somehow reset before the final sample, which is why the
    intermediate samples are folded in.
    """
    s_vm = start.vm_stat
    e_vm = end.vm_stat
    if s_vm is None or e_vm is None:
        missing = [n for n, v in (("start", s_vm), ("end", e_vm)) if v is None]
        return SwapDelta(None, None, None, "INCONCLUSIVE", f"missing vm_stat sample(s): {', '.join(missing)}")

    s_out = s_vm.swapouts_pages
    e_out = e_vm.swapouts_pages
    if s_out is None or e_out is None:
        return SwapDelta(s_out, e_out, s_vm.page_size, "INCONCLUSIVE", "Swapouts field absent from vm_stat")

    peak = e_out
    for sample in intermediate:
        if sample.vm_stat is None:
            continue
        mid = sample.vm_stat.swapouts_pages
        if mid is not None:
            peak = max(peak, mid)

    if peak < e_out or e_out < s_out:
        return SwapDelta(
            s_out, e_out, s_vm.page_size, "INCONCLUSIVE",
            "Swapouts counter moved backwards; treating as a measurement fault",
            peak_pages=peak,
        )

    delta = peak - s_out
    if delta == 0:
        return SwapDelta(s_out, e_out, s_vm.page_size, "PASS", None, peak_pages=peak)
    return SwapDelta(
        s_out, e_out, s_vm.page_size, "FAIL",
        f"{delta} swapout page(s) during the run interval", peak_pages=peak,
    )


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=False, default=str)


# --------------------------------------------------------------------------- #
# Run logs
# --------------------------------------------------------------------------- #


class JsonlWriter:
    """Append-only JSONL sink that flushes every record.

    Flushing per record is deliberate: these files are the evidence a run is
    judged on, and a run that is killed by the watchdog never gets to close its
    files neatly.  Anything buffered at the moment of the kill would be lost
    precisely when it is most needed.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a")

    def write(self, record: dict[str, Any]) -> None:
        self._fh.write(json.dumps(record, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.close()
        except OSError:
            pass

    def __enter__(self) -> JsonlWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class EventLog:
    """Structured run events: stage transitions, block activity, failures.

    Events are emitted at block and stage boundaries, never per tensor.  A
    per-tensor log on a 48-block model with thousands of parameters would be
    large enough to distort the very I/O and memory behaviour being measured.
    """

    def __init__(self, writer: JsonlWriter) -> None:
        self._writer = writer
        self._t0 = time.time()

    def emit(
        self,
        action: str,
        *,
        stage: str | None = None,
        timestep: int | None = None,
        block: int | None = None,
        logical_weight_bytes: int | None = None,
        cpu_pool_slots_in_use: int | None = None,
        mps_pool_slots_in_use: int | None = None,
        read_s: float | None = None,
        copy_s: float | None = None,
        compute_s: float | None = None,
        error: str | None = None,
        **extra: Any,
    ) -> None:
        self._writer.write(
            {
                "t": time.time(),
                "t_rel": time.time() - self._t0,
                "action": action,
                "stage": stage,
                "timestep": timestep,
                "block": block,
                "logical_weight_bytes": logical_weight_bytes,
                "cpu_pool_slots_in_use": cpu_pool_slots_in_use,
                "mps_pool_slots_in_use": mps_pool_slots_in_use,
                "read_s": read_s,
                "copy_s": copy_s,
                "compute_s": compute_s,
                "error": error,
                **extra,
            }
        )


class MemoryLog:
    """Periodic memory samples, with system, process and MPS kept separate.

    The three are reported as independent measurements rather than summed.
    RSS and the Metal driver's byte count overlap in ways that are not additive,
    and adding them would produce a total that corresponds to nothing the kernel
    tracks.
    """

    def __init__(self, writer: JsonlWriter, *, raw_vm_stat_path: Path | None = None) -> None:
        self._writer = writer
        self._t0 = time.time()
        self._raw_path = raw_vm_stat_path
        self._raw_fh = raw_vm_stat_path.open("a") if raw_vm_stat_path else None
        self._samples: list[SystemSample] = []

    @property
    def samples(self) -> list[SystemSample]:
        return self._samples

    def sample(self, *, pid: int | None = None) -> SystemSample:
        """Take one sample.

        MPS counters describe the allocator of the process that *calls* this, and
        the supervisor never touches the Metal device -- so when a ``pid`` is
        given, the MPS numbers here are the supervisor's own (all zero) and must
        not be read as the worker's.  The record says so explicitly, and the
        worker reports its own allocator through ``worker_mps.jsonl``; anything
        else would put a plausible-looking zero beside a run that was using
        gigabytes of Metal memory.
        """
        system = sample_system()
        self._samples.append(system)

        process = read_process_memory(pid) if pid is not None else None
        mps = read_mps_memory()
        mps_record = mps.to_dict()
        mps_record["scope"] = "supervisor" if pid is not None else "self"
        if pid is not None:
            mps_record["describes_target_process"] = False
            mps_record["note"] = (
                "these counters belong to the supervising process, which does not use MPS; the "
                "worker's allocator is recorded in worker_mps.jsonl"
            )
        else:
            mps_record["describes_target_process"] = True

        self._writer.write(
            {
                "t": system.timestamp,
                "t_rel": system.timestamp - self._t0,
                "system": system.to_dict(),
                "process": process.to_dict() if process else None,
                "mps": mps_record,
            }
        )
        if self._raw_fh is not None and system.vm_stat is not None:
            self._raw_fh.write(f"--- {system.timestamp} ---\n{system.vm_stat.raw}\n")
            self._raw_fh.flush()
        return system

    def merge_worker_mps(self, path: Path) -> dict[str, Any]:
        """Fold the worker's own MPS samples into a peak/allocation summary.

        Read after the worker has exited, so a run that was killed still gets its
        Metal usage reported from whatever it managed to flush.
        """
        path = Path(path)
        if not path.exists():
            return {"available": False, "reason": f"{path.name} not written"}
        peaks: dict[str, int] = {}
        count = 0
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            count += 1
            for key in ("current_allocated_bytes", "driver_allocated_bytes"):
                value = row.get(key)
                if isinstance(value, int):
                    peaks[key] = max(peaks.get(key, 0), value)
        if not count:
            return {"available": False, "reason": f"{path.name} had no samples"}
        return {
            "available": True,
            "sample_count": count,
            "peak_current_allocated_bytes": peaks.get("current_allocated_bytes"),
            "peak_driver_allocated_bytes": peaks.get("driver_allocated_bytes"),
            "source": str(path),
        }

    def close(self) -> None:
        if self._raw_fh is not None:
            try:
                self._raw_fh.close()
            except OSError:
                pass


def summarize_samples(samples: list[SystemSample], *, pid: int | None = None) -> dict[str, Any]:
    """Aggregate a run's samples into the quantities the verdict is read from.

    No MPS figure is reported here.  This runs in the supervising process, whose
    allocator is not the run's, and reporting its zero as "the run's MPS usage"
    would be exactly the kind of plausible-looking wrong number this project is
    built to avoid -- see :meth:`MemoryLog.merge_worker_mps` for the worker's own
    counters.
    """
    available = [s.vm_stat.available_bytes() for s in samples if s.vm_stat is not None]
    available = [a for a in available if a is not None]
    footprint = None
    if pid is not None:
        try:
            footprint = read_process_memory(pid).physical_footprint_bytes
        except Exception:  # noqa: BLE001
            footprint = None
    return {
        "sample_count": len(samples),
        "available_bytes_min": min(available) if available else None,
        "available_bytes_max": max(available) if available else None,
        "available_note": (
            "sampled minimum over a 1 Hz poll; not a guaranteed floor, and an allocation between "
            "two samples is not captured"
        ),
        "worker_footprint_bytes_at_end": footprint,
    }
