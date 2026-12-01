"""Tests for the memory guard and the low-memory watchdog.

The watchdog is a circuit breaker that kills the inference worker when the
machine runs out of headroom, so the decisive test is that it really terminates
a live process -- not that its arithmetic is plausible.

The spec forbids manufacturing real memory pressure to exercise this.  Instead
the sampler is injected: the watchdog is driven with synthetic ``vm_stat``
samples while supervising a real, idle child process.  That exercises the whole
path (decide -> signal -> reap) without pushing the machine anywhere near swap.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time

import pytest

from ltx_ssd import memory_guard
from ltx_ssd.memory_guard import (
    DEFAULT_AVAILABLE_FLOOR_BYTES,
    MemoryBudgetExceeded,
    MemoryGuard,
    SwapWatchdog,
    WatchdogEvent,
)
from ltx_ssd.telemetry import SystemSample, VmStat

GIB = 2**30
PAGE = 16384


def sample_with_available(available_bytes: int, page_size: int = PAGE) -> SystemSample:
    """Build a synthetic sample whose ``available_bytes()`` equals the target."""
    pages = available_bytes // page_size
    return SystemSample(
        timestamp=0.0,
        vm_stat=VmStat(
            page_size=page_size,
            pages={
                "pages_free": pages,
                "pages_inactive": 0,
                "pages_speculative": 0,
                "pages_purgeable": 0,
                "swapouts": 0,
            },
            raw="",
        ),
        swap_usage=None,
    )


def unreadable_sample() -> SystemSample:
    return SystemSample(timestamp=0.0, vm_stat=None, swap_usage=None, errors={"vm_stat": "injected failure"})


def spawn_idle_child() -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-c", "import time\nwhile True: time.sleep(0.05)\n"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


class TestWatchdogDecision:
    def test_above_floor_is_ok(self) -> None:
        wd = SwapWatchdog(pid=os.getpid(), floor_bytes=5 * GIB, sampler=lambda: sample_with_available(8 * GIB))
        event = wd.check_once()
        assert event.action == "ok"
        assert not wd.tripped

    def test_below_floor_trips(self) -> None:
        wd = SwapWatchdog(pid=os.getpid(), floor_bytes=5 * GIB, sampler=lambda: sample_with_available(4 * GIB))
        event = wd.check_once()
        assert event.action == "trip"
        assert wd.tripped
        assert event.available_bytes == 4 * GIB

    def test_exactly_at_floor_does_not_trip(self) -> None:
        wd = SwapWatchdog(pid=os.getpid(), floor_bytes=5 * GIB, sampler=lambda: sample_with_available(5 * GIB))
        assert wd.check_once().action == "ok"

    def test_unreadable_measurement_never_trips(self) -> None:
        """A failed measurement must not be mistaken for catastrophic pressure."""
        wd = SwapWatchdog(pid=os.getpid(), floor_bytes=5 * GIB, sampler=unreadable_sample)
        event = wd.check_once()
        assert event.action == "measurement_unavailable"
        assert not wd.tripped
        assert "injected failure" in (event.detail or "")

    def test_default_floor(self) -> None:
        assert DEFAULT_AVAILABLE_FLOOR_BYTES == 4 * GIB

    def test_every_decision_is_emitted_for_audit(self) -> None:
        seen: list[WatchdogEvent] = []
        wd = SwapWatchdog(
            pid=os.getpid(), floor_bytes=5 * GIB, sampler=lambda: sample_with_available(9 * GIB), on_event=seen.append
        )
        wd.check_once()
        wd.check_once()
        assert [e.action for e in seen] == ["ok", "ok"]


class TestWatchdogKillsRealProcess:
    def test_trip_terminates_the_supervised_process(self) -> None:
        child = spawn_idle_child()
        try:
            wd = SwapWatchdog(
                pid=child.pid,
                floor_bytes=5 * GIB,
                poll_interval_s=0.05,
                grace_period_s=2.0,
                sampler=lambda: sample_with_available(1 * GIB),
            )
            event = wd.run()
            assert event.action == "trip"
            child.wait(timeout=10)
            assert child.returncode is not None, "the supervised process must actually be reaped"
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()

    def test_healthy_process_is_left_running_until_it_exits(self) -> None:
        """The watchdog must not kill a process that has plenty of headroom."""
        child = subprocess.Popen(
            [sys.executable, "-c", "import time\ntime.sleep(1.5)\n"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        wd = SwapWatchdog(
            pid=child.pid,
            floor_bytes=5 * GIB,
            poll_interval_s=0.05,
            sampler=lambda: sample_with_available(12 * GIB),
        )
        event = wd.run()
        assert event.action == "stop", "the watchdog should observe a natural exit, not force one"
        assert not wd.tripped
        child.wait(timeout=10)
        assert child.returncode == 0

    def test_only_the_supervised_pid_is_signalled(self) -> None:
        """A bystander process must be untouched by a trip."""
        bystander = spawn_idle_child()
        target = spawn_idle_child()
        try:
            wd = SwapWatchdog(
                pid=target.pid,
                floor_bytes=5 * GIB,
                poll_interval_s=0.05,
                grace_period_s=2.0,
                sampler=lambda: sample_with_available(1 * GIB),
            )
            wd.run()
            target.wait(timeout=10)
            time.sleep(0.2)
            assert bystander.poll() is None, "watchdog must never signal a process it was not asked to supervise"
        finally:
            for p in (bystander, target):
                if p.poll() is None:
                    p.kill()
                    p.wait()

    def test_event_log_is_json_serialisable(self, tmp_path) -> None:
        """The events written to disk must round-trip, since they are the audit trail."""
        events_path = tmp_path / "watchdog.jsonl"
        child = spawn_idle_child()
        try:
            with events_path.open("w") as fh:
                wd = SwapWatchdog(
                    pid=child.pid,
                    floor_bytes=5 * GIB,
                    poll_interval_s=0.05,
                    grace_period_s=2.0,
                    sampler=lambda: sample_with_available(1 * GIB),
                    on_event=lambda e: fh.write(json.dumps(e.to_dict()) + "\n"),
                )
                wd.run()
            child.wait(timeout=10)
            rows = [json.loads(line) for line in events_path.read_text().splitlines()]
            assert any(r["action"] == "trip" for r in rows)
            trip = next(r for r in rows if r["action"] == "trip")
            assert trip["available_gib"] == 1.0
            assert trip["threshold_gib"] == 5.0
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


class TestMemoryGuard:
    def test_under_budget_passes(self) -> None:
        guard = MemoryGuard(budget_bytes=10 * GIB)
        check = guard.check("before_block", 8 * GIB)
        assert check.ok

    def test_over_budget_raises_and_escalates(self) -> None:
        escalated = []
        guard = MemoryGuard(budget_bytes=10 * GIB, escalate=escalated.append)
        with pytest.raises(MemoryBudgetExceeded):
            guard.check("before_block", 11 * GIB)
        assert len(escalated) == 1
        assert "over budget" in (escalated[0].detail or "")

    def test_unmeasurable_is_not_a_silent_pass(self) -> None:
        """Fail closed: a hard guard that cannot measure must refuse to proceed.

        The alternative -- treating "no reading" as "within budget" -- is exactly
        how a run that is actually swapping gets reported as a clean pass.
        """
        guard = MemoryGuard(budget_bytes=10 * GIB)
        with pytest.raises(MemoryBudgetExceeded):
            guard.check("before_block", None)
        assert not guard.checks[-1].ok
        assert "cannot assert" in (guard.checks[-1].detail or "")

    def test_unmeasurable_recorded_without_raising_in_observation_mode(self) -> None:
        guard = MemoryGuard(budget_bytes=10 * GIB, hard=False)
        check = guard.check("before_block", None)
        assert not check.ok
        assert "cannot assert" in (check.detail or "")

    def test_observation_only_mode_records_without_raising(self) -> None:
        guard = MemoryGuard(budget_bytes=1 * GIB, hard=False)
        check = guard.check("sample", 4 * GIB)
        assert not check.ok
        assert len(guard.checks) == 1

    def test_all_checks_are_retained(self) -> None:
        guard = MemoryGuard(budget_bytes=10 * GIB)
        for i in range(3):
            guard.check(f"step_{i}", i * GIB)
        assert len(guard.checks) == 3
        assert [c.checkpoint for c in guard.checks] == ["step_0", "step_1", "step_2"]


class TestWatchdogCliEntryPoint:
    def test_module_runs_and_kills_when_floor_breached_for_real_system(self) -> None:
        """Drive the real CLI with an artificially enormous floor.

        Setting the floor above total physical memory makes every real sample
        trip, so the CLI's process supervision, signalling and exit code are all
        exercised against genuine telemetry -- with no need to induce pressure.
        """
        child = spawn_idle_child()
        try:
            proc = subprocess.run(
                [
                    sys.executable, "-m", "ltx_ssd.watchdog_main",
                    "--pid", str(child.pid),
                    "--floor-bytes", str(1024 * GIB),  # larger than any real machine
                    "--poll-interval", "0.1",
                ],
                capture_output=True,
                text=True,
                timeout=60,
                env={**os.environ, "PYTHONPATH": str(memory_guard.__file__).split("/src/")[0] + "/src"},
            )
            assert proc.returncode == 1, f"tripping should exit 1; stderr={proc.stderr[:300]}"
            child.wait(timeout=10)
            assert child.returncode is not None
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
