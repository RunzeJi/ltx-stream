"""Attribute a memory peak to the code that was running when it happened.

A footprint trace says *that* memory grew; it cannot say which stage grew it.
Phase markers only help where they were placed, and the pipeline call is one
long function.  Sampling the interpreter's own call stack at each new high-water
mark answers the question directly: whatever frame was on top when the footprint
climbed is what allocated.

The sampler runs in a daemon thread and never raises into the workload -- a
diagnostic that perturbs or kills the thing it measures is worse than none, so
every failure path here is swallowed and reported as a missing sample.

This is observation only.  It allocates nothing on the measured thread and does
not synchronise with it.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field

GIB = 2**30

# Frames that are plumbing rather than the workload.  Kept separate so the
# reported chain starts at the first frame that names real work.
_NOISE = {
    "runpy.py", "threading.py", "stack_sampler.py", "telemetry.py",
    "memory_guard.py", "runner.py", "worker.py", "<string>", "cli.py",
}


@dataclass
class StackSample:
    t_rel: float
    footprint_bytes: int
    chain: list[str]

    def to_dict(self) -> dict:
        return {"t_rel": round(self.t_rel, 3), "footprint_gib": round(self.footprint_bytes / GIB, 3), "chain": self.chain}


@dataclass
class StackSampler:
    """Record the call stack at every new footprint high-water mark.

    Args:
        interval_s: Sampling period.  Short enough to catch a stage that lasts a
            second, long enough not to starve the MPS-bound main thread.
        min_delta_bytes: Only record when the footprint advanced by at least
            this much, so the log stays one line per meaningful allocation
            rather than one per tick.
    """

    interval_s: float = 0.25
    min_delta_bytes: int = 256 * 2**20
    samples: list[StackSample] = field(default_factory=list)
    errors: int = 0
    _stop: threading.Event | None = None
    _thread: threading.Thread | None = None

    def start(self) -> StackSampler:
        import os

        from ltx_ssd.telemetry import read_process_memory

        self._stop = threading.Event()
        t0 = time.time()

        def loop() -> None:
            peak = 0
            while not self._stop.is_set():
                try:
                    fp = read_process_memory(os.getpid()).physical_footprint_bytes
                    if fp is None:
                        self.errors += 1
                    elif fp - peak >= self.min_delta_bytes:
                        peak = fp
                        self.samples.append(
                            StackSample(t_rel=time.time() - t0, footprint_bytes=fp, chain=_main_chain())
                        )
                except Exception:  # noqa: BLE001 - never kill the workload
                    self.errors += 1
                time.sleep(self.interval_s)

        self._thread = threading.Thread(target=loop, daemon=True, name="stack-sampler")
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def report(self, top: int = 24) -> list[str]:
        lines = []
        for s in self.samples[-top:]:
            lines.append(f"  {s.t_rel:7.2f}s {s.footprint_bytes / GIB:7.3f} GiB  {' <- '.join(s.chain[:6])}")
        return lines


def _main_chain(limit: int = 8) -> list[str]:
    """The main thread's stack, innermost first, as ``file:function``.

    ``sys._current_frames()`` is read without stopping the thread, so the stack
    may be mid-mutation.  A malformed read is reported as ``<unreadable>`` rather
    than raising: this runs inside a sampler thread whose exception would be
    invisible.
    """
    try:
        frame = sys._current_frames().get(threading.main_thread().ident)
    except Exception:  # noqa: BLE001
        return ["<unreadable>"]
    if frame is None:
        return ["<no-main-frame>"]

    chain: list[str] = []
    try:
        while frame is not None and len(chain) < limit:
            code = frame.f_code
            name = code.co_filename.rsplit("/", 1)[-1]
            if name not in _NOISE:
                chain.append(f"{name}:{code.co_name}")
            frame = frame.f_back
    except Exception:  # noqa: BLE001
        chain.append("<unreadable>")
    return chain or ["<all-frames-filtered>"]
