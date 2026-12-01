"""Memory budget guard and the low-memory watchdog.

Two distinct mechanisms live here, with different jobs:

``MemoryGuard``
    Compares observed usage against the pre-flight memory plan at defined
    checkpoints (before model build, before a block, between denoise steps).
    It answers "are we still inside the budget we committed to?".

``SwapWatchdog``
    A last-resort circuit breaker.  It samples system-wide available memory and
    kills the worker when headroom collapses, so the machine never reaches the
    point where the kernel starts writing anonymous pages to swap to keep up.
    It answers "is the system about to start paging us out?".

Neither can undo an allocation that already happened, and neither can intercept
an individual kernel or allocator call -- they only observe and then abort.
That limitation is a documented property of this design, not a bug to be
engineered away: macOS makes no promise that an application can pin its own
writes out of the swap file.

The watchdog deliberately does **not** attempt to disable swap, purge the
system, adjust VM settings, or signal other people's processes.  It kills only
the process it was asked to supervise.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ltx_ssd.telemetry import SystemSample, sample_system

GIB = 2**30

DEFAULT_AVAILABLE_FLOOR_BYTES = 4 * GIB
DEFAULT_POLL_INTERVAL_S = 1.0
DEFAULT_GRACE_PERIOD_S = 10.0


@dataclass(frozen=True)
class WatchdogEvent:
    """One decision point, logged whether or not it tripped."""

    timestamp: float
    available_bytes: int | None
    threshold_bytes: int
    swapouts_pages: int | None
    action: str  # "ok" | "trip" | "measurement_unavailable" | "start" | "stop"
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "available_bytes": self.available_bytes,
            "available_gib": None if self.available_bytes is None else round(self.available_bytes / GIB, 3),
            "threshold_bytes": self.threshold_bytes,
            "threshold_gib": round(self.threshold_bytes / GIB, 3),
            "swapouts_pages": self.swapouts_pages,
            "action": self.action,
            "detail": self.detail,
        }


class WatchdogTripped(RuntimeError):
    """Raised in the supervising process after the worker has been killed."""

    def __init__(self, event: WatchdogEvent) -> None:
        super().__init__(
            f"watchdog tripped at {event.available_bytes} available bytes "
            f"(floor {event.threshold_bytes}); {event.detail or ''}"
        )
        self.event = event


class SwapWatchdog:
    """Kill a target process when system-wide available memory falls below a floor.

    Args:
        pid: Process to supervise.  Only this process is ever signalled.
        floor_bytes: Trip threshold on *available* memory (free + inactive +
            speculative + purgeable).  Default 4 GiB; see the note in config.py on what this margin does and does not mean.
        poll_interval_s: Sampling period.
        grace_period_s: Time allowed between SIGTERM and SIGKILL.
        on_event: Optional sink for every decision point (used to write
            ``memory.jsonl``).  Called from the sampling thread.
        clock: Injectable time source, for tests.
    """

    def __init__(
        self,
        pid: int,
        *,
        floor_bytes: int = DEFAULT_AVAILABLE_FLOOR_BYTES,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        grace_period_s: float = DEFAULT_GRACE_PERIOD_S,
        on_event: Callable[[WatchdogEvent], None] | None = None,
        sampler: Callable[[], SystemSample] = sample_system,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.pid = pid
        self.floor_bytes = floor_bytes
        self.poll_interval_s = poll_interval_s
        self.grace_period_s = grace_period_s
        self._on_event = on_event
        self._sampler = sampler
        self._clock = clock
        self.events: list[WatchdogEvent] = []
        self.tripped = False

    def _emit(self, event: WatchdogEvent) -> None:
        self.events.append(event)
        if self._on_event is not None:
            self._on_event(event)

    def check_once(self) -> WatchdogEvent:
        """Sample once and decide.  Exposed so tests can drive it deterministically."""
        sample = self._sampler()
        vm = sample.vm_stat
        swapouts = None if vm is None else vm.swapouts_pages
        available = None if vm is None else vm.available_bytes()

        if available is None:
            # A failed measurement must never be mistaken for "plenty of memory"
            # and must never be mistaken for "about to swap" either.  Record it
            # and keep supervising; the run is marked INCONCLUSIVE downstream.
            event = WatchdogEvent(
                timestamp=time.time(),
                available_bytes=None,
                threshold_bytes=self.floor_bytes,
                swapouts_pages=swapouts,
                action="measurement_unavailable",
                detail="; ".join(f"{k}: {v}" for k, v in sample.errors.items()) or "vm_stat unreadable",
            )
            self._emit(event)
            return event

        if available < self.floor_bytes:
            event = WatchdogEvent(
                timestamp=time.time(),
                available_bytes=available,
                threshold_bytes=self.floor_bytes,
                swapouts_pages=swapouts,
                action="trip",
                detail=f"available memory below floor; killing pid {self.pid}",
            )
            self._emit(event)
            self.tripped = True
            return event

        event = WatchdogEvent(
            timestamp=time.time(),
            available_bytes=available,
            threshold_bytes=self.floor_bytes,
            swapouts_pages=swapouts,
            action="ok",
        )
        self._emit(event)
        return event

    def run(self) -> WatchdogEvent:
        """Supervise until the target exits or the floor is breached.

        Returns the tripping event, or an ``ok`` event if the target exited on
        its own.  Raises nothing: the caller inspects ``tripped``.
        """
        self._emit(
            WatchdogEvent(
                timestamp=time.time(),
                available_bytes=None,
                threshold_bytes=self.floor_bytes,
                swapouts_pages=None,
                action="start",
                detail=f"supervising pid {self.pid}, floor {self.floor_bytes / GIB:.2f} GiB",
            )
        )
        while True:
            if not _process_alive(self.pid):
                event = WatchdogEvent(
                    timestamp=time.time(),
                    available_bytes=None,
                    threshold_bytes=self.floor_bytes,
                    swapouts_pages=None,
                    action="stop",
                    detail=f"pid {self.pid} exited on its own",
                )
                self._emit(event)
                return event

            event = self.check_once()
            if event.action == "trip":
                self.terminate_target()
                return event

            time.sleep(self.poll_interval_s)

    def terminate_target(self) -> None:
        """SIGTERM the target, then SIGKILL after the grace period.

        Only ``self.pid`` is ever signalled.  The point is to stop the workload
        before the kernel resorts to paging it out, so the kill is deliberately
        immediate rather than cooperative.
        """
        try:
            os.kill(self.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        deadline = self._clock() + self.grace_period_s
        while self._clock() < deadline:
            if not _process_alive(self.pid):
                return
            time.sleep(0.1)
        try:
            os.kill(self.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        # SIGKILL cannot be caught or ignored, so the process is already doomed.
        # The wait below is a bounded confirmation, never an unbounded one: an
        # orphaned-but-unreaped child remains in the process table as a zombie,
        # where ``os.kill(pid, 0)`` keeps succeeding.  Looping on that signal
        # would hang the watchdog forever on exactly the path it exists to make
        # reliable.
        self._confirm_terminated(timeout_s=2.0)

    def _confirm_terminated(self, timeout_s: float) -> None:
        deadline = self._clock() + timeout_s
        while self._clock() < deadline:
            if not _process_alive(self.pid):
                return
            time.sleep(0.1)


def _process_alive(pid: int) -> bool:
    """Whether *pid* is a running process.

    A zombie is reported as **not** alive: it holds no memory and runs no code,
    so a supervisor waiting on it would wait forever.  Zombies are only
    distinguishable via ``ps`` state, which is slower than ``os.kill``, so the
    cheap probe runs first and the state check only confirms a positive.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return not _is_zombie(pid)


def _is_zombie(pid: int) -> bool:
    # ``ps`` is used rather than ``os.waitpid`` on purpose: waitpid *reaps* the
    # child, which would consume its exit status before the supervisor can read
    # it -- ``worker.wait()`` would then report success for a worker that had in
    # fact crashed.  Reading the state is side-effect free.
    try:
        proc = subprocess.run(
            ["ps", "-o", "state=", "-p", str(pid)],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    state = proc.stdout.strip()
    return bool(state) and state.startswith("Z")


@dataclass
class GuardCheck:
    timestamp: float
    checkpoint: str
    observed_bytes: int | None
    budget_bytes: int | None
    ok: bool
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "checkpoint": self.checkpoint,
            "observed_bytes": self.observed_bytes,
            "budget_bytes": self.budget_bytes,
            "ok": self.ok,
            "detail": self.detail,
        }


@dataclass
class MemoryGuard:
    """Compare observed memory against the committed plan at named checkpoints.

    Args:
        budget_bytes: The plan's ceiling for the quantity being checked.
        escalate: Called when a check fails, before raising.  Used by the worker
            to flush telemetry and request cancellation rather than dying with a
            bare traceback.
        hard: When False a breach is recorded but does not raise.  Used for
            observation-only checkpoints.
    """

    budget_bytes: int | None
    escalate: Callable[[GuardCheck], None] | None = None
    hard: bool = True
    checks: list[GuardCheck] = field(default_factory=list)

    def check(self, checkpoint: str, observed_bytes: int | None, detail: str | None = None) -> GuardCheck:
        if self.budget_bytes is None or observed_bytes is None:
            check = GuardCheck(
                timestamp=time.time(),
                checkpoint=checkpoint,
                observed_bytes=observed_bytes,
                budget_bytes=self.budget_bytes,
                ok=False,
                detail=detail or "measurement or budget unavailable; cannot assert",
            )
        else:
            ok = observed_bytes <= self.budget_bytes
            check = GuardCheck(
                timestamp=time.time(),
                checkpoint=checkpoint,
                observed_bytes=observed_bytes,
                budget_bytes=self.budget_bytes,
                ok=ok,
                detail=detail if ok else f"over budget by {observed_bytes - self.budget_bytes} bytes",
            )
        self.checks.append(check)
        if not check.ok and self.hard:
            if self.escalate is not None:
                self.escalate(check)
            raise MemoryBudgetExceeded(check)
        return check


class MemoryBudgetExceeded(RuntimeError):
    def __init__(self, check: GuardCheck) -> None:
        super().__init__(f"[{check.checkpoint}] {check.detail}")
        self.check = check


def spawn_watchdog_process(
    target_pid: int,
    *,
    floor_bytes: int,
    poll_interval_s: float,
    events_path: Path,
    log_path: Path,
    python_exe: str | None = None,
) -> subprocess.Popen[bytes]:
    """Start the watchdog as a separate lightweight process.

    Running it out-of-process matters: the supervisor must stay responsive and
    must not hold any model allocations.  This interpreter never imports torch.
    """
    exe = python_exe or sys.executable
    cmd = [
        exe, "-m", "ltx_ssd.watchdog_main",
        "--pid", str(target_pid),
        "--floor-bytes", str(floor_bytes),
        "--poll-interval", str(poll_interval_s),
        "--events", str(events_path),
        "--log", str(log_path),
    ]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m ltx_ssd.watchdog_main``."""
    import argparse

    parser = argparse.ArgumentParser(description="Kill a process when available memory collapses.")
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--floor-bytes", type=int, default=DEFAULT_AVAILABLE_FLOOR_BYTES)
    parser.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL_S)
    parser.add_argument("--events", type=Path, default=None, help="JSONL sink for every decision point")
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args(argv)

    sink = args.events.open("a") if args.events else None
    logfh = args.log.open("a") if args.log else None

    def on_event(event: WatchdogEvent) -> None:
        line = json.dumps(event.to_dict())
        if sink is not None:
            sink.write(line + "\n")
            sink.flush()
        if logfh is not None and event.action != "ok":
            logfh.write(line + "\n")
            logfh.flush()

    watchdog = SwapWatchdog(
        args.pid,
        floor_bytes=args.floor_bytes,
        poll_interval_s=args.poll_interval,
        on_event=on_event,
    )
    event = watchdog.run()
    return 1 if event.action == "trip" else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
