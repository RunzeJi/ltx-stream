"""Supervisor: pre-flight, watchdog, worker lifecycle and the run verdict.

The supervisor is a separate, deliberately light process.  It does not import
torch and does not hold model allocations, because its job is to stay responsive
and to keep measuring while the worker is under memory pressure -- a supervisor
that shares the worker's address space could be starved out exactly when it is
needed.

Responsibilities, in order:

1. Run pre-flight: patch present, disk source selected, budget not already
   exceeded, checkpoint complete, required components present.
2. Configure the MPS allocator limit *in the worker*, not here, so this process
   never touches the Metal device.
3. Start the watchdog as a third process with a hard floor on available memory.
   It kills the worker -- never anything else -- if headroom collapses.
4. Sample system telemetry for the whole interval and keep every raw reading.
5. Compute the run verdict from the recorded counters.  A run that could not be
   measured is ``INCONCLUSIVE``, never ``PASS``.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ltx_ssd.checkpoint_inspector import build_manifest, require_components
from ltx_ssd.config import RunConfig, load_config
from ltx_ssd.memory_guard import (
    DEFAULT_AVAILABLE_FLOOR_BYTES,
    DEFAULT_POLL_INTERVAL_S,
    SwapWatchdog,
    WatchdogEvent,
)
from ltx_ssd.memory_plan import build_plan
from ltx_ssd.telemetry import (
    EventLog,
    JsonlWriter,
    MemoryLog,
    evaluate_swap_delta,
    read_process_memory,
    summarize_samples,
)
from ltx_ssd.upstream_adapter import (
    UpstreamIncompatible,
    assert_disk_source,
    describe_plan,
    mps_watermark_conflicts,
)

GIB = 2**30

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT = PROJECT_ROOT / "upstream"


@dataclass
class Preflight:
    ok: bool = True
    checks: list[dict[str, Any]] = field(default_factory=list)
    manifest: Any = None
    plan: Any = None

    def add(self, name: str, ok: bool, detail: str, *, required: bool = True) -> Preflight:
        """Record a check. Only a failed *required* check fails pre-flight.

        ``required=False`` is for artefacts a given stage does not consume: the
        ``load`` stage never touches the text encoder, so a half-downloaded
        Gemma directory should be reported without blocking it. Their status is
        still recorded, because a run that later needs them must not appear to
        have been cleared for them.
        """
        self.checks.append({"check": name, "ok": ok, "detail": detail, "required": required})
        if not ok and required:
            self.ok = False
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": self.checks,
            "failed": [c["check"] for c in self.checks if not c["ok"] and c["required"]],
            "not_required_for_stage": [c["check"] for c in self.checks if not c["required"]],
        }


def check_text_encoder_dir(path: Path) -> tuple[bool, str]:
    """Verify a HuggingFace-style text-encoder directory is complete.

    Checking only that the directory exists is not enough: a download in progress
    leaves a directory that looks present while its shards are short.  The shard
    sizes are authoritative in ``model.safetensors.index.json``, so they are read
    and compared against what is on disk -- the same reasoning as the checkpoint
    completeness check, applied to the encoder.
    """
    if not path.exists():
        return False, f"{path} does not exist"
    if path.is_file():
        return True, f"{path} (single-file form; completeness is verified at load time)"

    required = ("config.json", "tokenizer.json", "tokenizer_config.json")
    missing = [name for name in required if not (path / name).exists()]
    if missing:
        return False, f"{path} is missing {missing}"

    index = path / "model.safetensors.index.json"
    if index.exists():
        try:
            weight_map = json.loads(index.read_text())["weight_map"]
        except (json.JSONDecodeError, KeyError) as exc:
            return False, f"{index.name} is unreadable: {exc}"
        shards = sorted(set(weight_map.values()))
    else:
        shards = sorted(p.name for p in path.glob("*.safetensors"))
    if not shards:
        return False, f"{path} contains no .safetensors shards"

    short: list[str] = []
    for shard in shards:
        shard_path = path / shard
        if not shard_path.exists():
            short.append(f"{shard} (absent)")
            continue
        try:
            from ltx_ssd.checkpoint_inspector import inspect_file as _inspect

            _inspect(shard_path)
        except Exception as exc:  # noqa: BLE001 - any parse failure means unusable
            short.append(f"{shard} ({type(exc).__name__}: {str(exc)[:80]})")
    if short:
        return False, f"{path}: {len(short)} of {len(shards)} shard(s) not complete: {'; '.join(short[:3])}"
    return True, f"{path} ({len(shards)} shard(s), all complete)"


def run_preflight(config: RunConfig, *, allow_partial: bool = False, stage: str = "generate") -> Preflight:
    """Validate everything that can be known before allocating a single weight.

    Args:
        stage: Which worker stage this pre-flight is clearing the way for.  The
            Gemma text encoder and the spatial upsampler are only *required* by
            the full pipeline, so for ``verify`` and ``load`` their state is
            reported without blocking -- while still being recorded, so a run
            that later needs them cannot look as though it were cleared for them.
    """
    pf = Preflight()
    needs_full_pipeline = stage == "generate"

    # 1. upstream patch present
    try:
        info = describe_plan(config, block_count=0 if not config.model.checkpoint_paths else 1)
        pf.add("upstream_patch", True, f"prefetch_depth parameter present (versions: {info['upstream']})")
    except UpstreamIncompatible as exc:
        # block_count=1 is expected to trip the disk-source assertion; only the
        # patch check is being exercised here.
        if "RAM source" in str(exc):
            pf.add("upstream_patch", True, "prefetch_depth parameter present")
        else:
            pf.add("upstream_patch", False, str(exc))

    # 2. checkpoint present and complete
    paths = [Path(p) for p in config.model.checkpoint_paths]
    for p in paths:
        if not p.exists():
            pf.add("checkpoint_exists", False, f"{p} does not exist")
    if not pf.ok:
        return pf

    try:
        manifest = build_manifest(
            paths, target_dtype=config.model.target_dtype, allow_partial=allow_partial
        )
    except Exception as exc:  # noqa: BLE001 - any parse failure is a pre-flight failure
        pf.add("checkpoint_parses", False, f"{type(exc).__name__}: {exc}")
        return pf
    pf.manifest = manifest
    pf.add("checkpoint_parses", True, f"{len(manifest.blocks)} transformer blocks")

    incomplete = [f.path.name for f in manifest.files if f.truncated]
    pf.add(
        "checkpoint_complete",
        not incomplete,
        "all files complete" if not incomplete else f"still downloading / truncated: {', '.join(incomplete)}",
    )

    # 3. disk source genuinely selected
    if not manifest.blocks:
        pf.add("disk_source", False, "no transformer blocks found; nothing to stream")
        return pf
    try:
        assert_disk_source(
            type("P", (), {
                "source": config.streaming.source,
                "cpu_slots": config.streaming.cpu_slots,
                "prefetch_depth": config.streaming.prefetch_depth,
            })(),
            len(manifest.blocks),
        )
        pf.add(
            "disk_source",
            True,
            f"disk streaming selected (cpu_slots={config.streaming.cpu_slots} < blocks={len(manifest.blocks)})",
        )
    except UpstreamIncompatible as exc:
        pf.add("disk_source", False, str(exc))

    # 4. required components for the configured variant
    components = require_components(manifest)
    needed = ["video_vae_decoder", "video_vae_encoder", "audio_vae"] if config.model.variant == "distilled" else []
    missing = [c for c in needed if not components.get(c)]
    pf.add(
        "components_present",
        not missing,
        f"present: {[k for k, v in components.items() if v]}" if not missing else f"missing: {missing}",
    )

    # 5. budget
    plan = build_plan(config, manifest)
    pf.plan = plan
    pf.add(
        "budget_floor",
        not plan.rejections,
        "denoising weight floor fits the target"
        if not plan.rejections
        else "; ".join(plan.rejections),
    )

    # 6. text encoder
    te = config.model.text_encoder_path
    if te is None:
        pf.add(
            "text_encoder",
            False,
            "model.text_encoder_path is null; text encoding cannot run",
            required=needs_full_pipeline,
        )
    else:
        ok, detail = check_text_encoder_dir(Path(te))
        pf.add("text_encoder", ok, detail, required=needs_full_pipeline)

    # 7. upsampler, required by the two-stage distilled pipeline
    if config.model.variant == "distilled":
        up = config.model.spatial_upsampler_path
        if up is None:
            pf.add(
                "spatial_upsampler",
                False,
                "model.spatial_upsampler_path is null, but the two-stage distilled pipeline requires it",
                required=needs_full_pipeline,
            )
        elif not Path(up).exists():
            pf.add("spatial_upsampler", False, f"{up} does not exist", required=needs_full_pipeline)
        else:
            pf.add("spatial_upsampler", True, str(up), required=needs_full_pipeline)

    # 8. conflicting MPS environment
    conflicts = mps_watermark_conflicts()
    pf.add("mps_env", not conflicts, "no conflicting MPS environment variables" if not conflicts else "; ".join(conflicts))

    return pf


def read_test_log(path: Path) -> dict[str, Any] | None:
    """Summarise a pytest log for the ``cpu_unit_tests`` scope.

    Read rather than re-run: the supervisor is meant to stay light, and a test
    suite executed inside the process that is measuring memory would perturb the
    measurement it is taking.
    """
    if not path.exists():
        return None

    # pytest prints its summary either bare ("118 passed in 5.34s", under -q) or
    # wrapped in "=" rules. Match the counts rather than the decoration, and take
    # the last match so an earlier partial run cannot mask the final result.
    summary = re.compile(r"\b(\d+) (passed|failed|error|errors|skipped|xfailed|xpassed)\b")
    text = path.read_text()
    for line in reversed(text.splitlines()):
        counts = {kind: int(n) for n, kind in summary.findall(line)}
        if not counts:
            continue
        failed = counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0)
        passed = counts.get("passed", 0)
        if failed:
            status = "FAIL"
        elif passed:
            status = "PASS"
        else:
            status = "UNVERIFIED"
        return {"status": status, "detail": line.strip().strip("= "), "evidence": [str(path)]}
    return {"status": "INCONCLUSIVE", "detail": f"{path} had no pytest summary line", "evidence": [str(path)]}


@dataclass
class RunResult:
    run_dir: Path
    exit_code: int | None
    watchdog_tripped: bool
    cancelled: bool
    swap: dict[str, Any]
    started_at: float
    ended_at: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_dir": str(self.run_dir),
            "exit_code": self.exit_code,
            "watchdog_tripped": self.watchdog_tripped,
            "cancelled": self.cancelled,
            "swap": self.swap,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "wall_s": self.ended_at - self.started_at,
            "error": self.error,
        }


class RunSupervisor:
    """Owns one worker process and the measurements taken over its lifetime."""

    def __init__(
        self,
        config: RunConfig,
        run_dir: Path,
        *,
        worker_argv: list[str] | None = None,
        stage: str = "load",
        tests_log: Path | None = None,
    ) -> None:
        self.config = config
        self.stage = stage
        self.tests_log = tests_log
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._worker_argv = worker_argv
        self._process: subprocess.Popen[bytes] | None = None
        self._watchdog: SwapWatchdog | None = None
        self._watchdog_events: list[WatchdogEvent] = []
        self._sampler_thread: threading.Thread | None = None
        self._stop_sampling = threading.Event()
        self._cancel = threading.Event()
        self._memory_log: MemoryLog | None = None
        self._event_log: EventLog | None = None
        self._first_sample = None
        self._last_sample = None
        self._error: str | None = None

    # -- worker command -----------------------------------------------------

    def write_run_artifacts(self, preflight: Preflight | None = None) -> None:
        """Write the report set a run is expected to carry.

        `validate-run` requires these to be present, and it is right to: a run
        whose environment and budget were not recorded cannot be reviewed later.
        Writing them here rather than expecting the caller to have run the CLI
        commands first means the contract holds however the run was started.
        """
        environment = self.run_dir / "environment.json"
        if not environment.exists():
            from ltx_ssd.probe import run_probe, write_report

            try:
                write_report(
                    run_probe(upstream_repo=UPSTREAM_ROOT, storage_paths=[PROJECT_ROOT, Path(self.config.model.checkpoint_paths[0]).parent]),
                    environment,
                )
            except Exception as exc:  # noqa: BLE001 - a missing probe must not stop the run
                environment.write_text(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2) + "\n")

        plan_path = self.run_dir / "memory_plan.json"
        if not plan_path.exists() and preflight is not None and preflight.plan is not None:
            payload = preflight.plan.to_dict()
            payload["config"] = self.config.to_dict()
            if preflight.manifest is not None:
                manifest_path = self.run_dir / "checkpoint_manifest.json"
                manifest_path.write_text(json.dumps(preflight.manifest.to_dict(), indent=2, default=str) + "\n")
            plan_path.write_text(json.dumps(payload, indent=2, default=str) + "\n")

    def write_resolved_config(self) -> Path:
        """Materialise the config the worker will actually read.

        The run directory is the record of the run, so the exact configuration
        that produced it belongs inside it -- copying it here rather than
        pointing at the caller's file means the run stays reproducible after that
        file is edited or deleted.  Resolution annotations (``_resolved``) are
        carried through so the model version and component set that were
        discovered are part of the record.
        """
        path = self.run_dir / "resolved_config.json"
        payload = self.config.to_dict()
        payload["_run"] = {
            "supervisor_started_at": time.time(),
            "argv": list(sys.argv),
            "cwd": os.getcwd(),
        }
        path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
        return path

    def _scope_entries(self) -> dict[str, Any]:
        """Scopes the supervisor can establish from artefacts on disk."""
        entries: dict[str, Any] = {}
        tests = read_test_log(self.tests_log) if self.tests_log else None
        if tests is not None:
            entries["cpu_unit_tests"] = tests
        entries["mps_block_tests"] = {
            "status": "UNVERIFIED",
            "detail": "block-level correctness tests are not implemented (stage P4)",
        }
        entries["real_weight_e2e"] = {
            "status": "UNVERIFIED",
            "detail": "full generation is not implemented (stages P5-P6); no video was produced",
        }
        entries["comfyui_node"] = {
            "status": "UNVERIFIED",
            "detail": "optional stage P7, not implemented",
        }
        return entries

    def worker_command(self) -> list[str]:
        if self._worker_argv is not None:
            return self._worker_argv
        return [
            sys.executable, "-m", "ltx_ssd.worker",
            "--config", str(self.run_dir / "resolved_config.json"),
            "--run-dir", str(self.run_dir),
        ]

    # -- cancellation -------------------------------------------------------

    def cancel(self, reason: str = "cancelled by request") -> None:
        """Request cancellation; the worker stops at its next safe boundary."""
        self._error = self._error or reason
        self._cancel.set()
        if self._process is not None and self._process.poll() is None:
            self._process.send_signal(signal.SIGTERM)

    def _install_signal_handlers(self) -> dict[int, Any]:
        """Turn SIGINT/SIGTERM into a cancellation so the finally-block runs."""
        previous: dict[int, Any] = {}

        def handler(signum: int, _frame: Any) -> None:  # noqa: ANN401
            self.cancel(f"received signal {signum}")

        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, handler)
        return previous

    # -- telemetry ----------------------------------------------------------

    def _sampling_loop(self, interval: float) -> None:
        while not self._stop_sampling.wait(interval):
            try:
                sample = self._memory_log.sample(pid=self._process.pid if self._process else None)
                if self._first_sample is None:
                    self._first_sample = sample
                self._last_sample = sample
            except Exception as exc:  # noqa: BLE001 - sampling must never kill the run
                self._event_log.emit("telemetry_error", error=f"{type(exc).__name__}: {exc}")

    # -- main ---------------------------------------------------------------

    def run(self) -> RunResult:
        started = time.time()
        self.write_resolved_config()
        events_path = self.run_dir / "events.jsonl"
        memory_path = self.run_dir / "memory.jsonl"
        raw_vm_stat = self.run_dir / "raw_vm_stat.txt" if self.config.monitoring.save_raw_vm_stat else None
        watchdog_path = self.run_dir / "watchdog.jsonl"

        events_writer = JsonlWriter(events_path)
        memory_writer = JsonlWriter(memory_path)
        self._event_log = EventLog(events_writer)
        self._memory_log = MemoryLog(memory_writer, raw_vm_stat_path=raw_vm_stat)

        previous_handlers = self._install_signal_handlers()
        watchdog_tripped = False
        exit_code: int | None = None

        # The interval the verdict is computed over starts *before* the worker is
        # spawned, so any paging caused by starting it is inside the window.
        self._first_sample = self._memory_log.sample()
        self._last_sample = self._first_sample

        try:
            self._event_log.emit("run_start", stage="supervisor")
            self._process = subprocess.Popen(
                self.worker_command(),
                stdout=(self.run_dir / "worker.stdout").open("wb"),
                stderr=(self.run_dir / "worker.stderr").open("wb"),
                env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")},
            )
            self._event_log.emit("worker_spawned", stage="supervisor", detail_pid=self._process.pid)

            self._sampler_thread = threading.Thread(
                target=self._sampling_loop, args=(self.config.monitoring.sample_interval_s,), daemon=True
            )
            self._sampler_thread.start()

            if self.config.memory.watchdog_enabled:
                self._watchdog = SwapWatchdog(
                    self._process.pid,
                    floor_bytes=self.config.memory.watchdog_floor_bytes
                    if self.config.memory.watchdog_floor_bytes
                    else DEFAULT_AVAILABLE_FLOOR_BYTES,
                    poll_interval_s=self.config.memory.watchdog_poll_interval_s or DEFAULT_POLL_INTERVAL_S,
                    grace_period_s=self.config.memory.watchdog_grace_period_s,
                    on_event=self._watchdog_events.append,
                )
                threading.Thread(target=self._watchdog.run, daemon=True).start()

            exit_code = self._process.wait()
            self._event_log.emit("worker_exited", stage="supervisor", exit_code=exit_code)
        finally:
            self._stop_sampling.set()
            if self._sampler_thread is not None:
                self._sampler_thread.join(timeout=5)
            if self._process is not None and self._process.poll() is None:
                # The worker outlived its welcome: cancel and reap.
                self.cancel("worker did not exit after the run finished")
                try:
                    self._process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=10)
            watchdog_tripped = bool(self._watchdog and self._watchdog.tripped)
            self._last_sample = self._memory_log.sample()
            self._event_log.emit(
                "run_end", stage="supervisor", watchdog_tripped=watchdog_tripped, cancelled=self._cancel.is_set()
            )
            memory_writer.close()
            events_writer.close()
            self._memory_log.close()
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)

        if watchdog_path.exists() is False:
            with watchdog_path.open("w") as fh:
                for event in self._watchdog_events:
                    fh.write(json.dumps(event.to_dict()) + "\n")

        samples = self._memory_log.samples
        delta = evaluate_swap_delta(
            self._first_sample or samples[0],
            self._last_sample or samples[-1],
            intermediate=samples,
        )

        result = RunResult(
            run_dir=self.run_dir,
            exit_code=exit_code,
            watchdog_tripped=watchdog_tripped,
            cancelled=self._cancel.is_set(),
            swap=delta.to_dict(),
            started_at=started,
            ended_at=time.time(),
            error=self._error,
        )

        summary = {
            "config": self.config.to_dict(),
            "result": result.to_dict(),
            "swap_verdict": delta.status,
            "monitoring": {
                **summarize_samples(samples),
                "worker_mps": self._memory_log.merge_worker_mps(self.run_dir / "worker_mps.jsonl"),
                "watchdog_events": [e.to_dict() for e in self._watchdog_events if e.action != "ok"],
                "watchdog_enabled": self.config.memory.watchdog_enabled,
            },
            "scopes": self._scope_entries(),
        }
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
        return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Supervise one streaming run.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--tests-log", default=None,
                        help="pytest log whose summary is recorded as the cpu_unit_tests scope")
    parser.add_argument("--stage", default="generate",
                        help="worker stage this pre-flight clears the way for; "
                             "only 'generate' requires the text encoder and upsampler")
    args = parser.parse_args(argv)

    config = load_config(Path(args.config))
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    pf = run_preflight(config, allow_partial=args.allow_partial, stage=args.stage)
    (run_dir / "preflight.json").write_text(json.dumps(pf.to_dict(), indent=2) + "\n")
    RunSupervisor(config, run_dir, stage=args.stage).write_run_artifacts(pf)
    if not pf.ok:
        print("pre-flight FAILED:", file=sys.stderr)
        for c in pf.checks:
            if not c["ok"]:
                print(f"  - {c['check']}: {c['detail']}", file=sys.stderr)
        return 2
    print("pre-flight OK")
    if args.preflight_only:
        return 0

    supervisor = RunSupervisor(
        config,
        run_dir,
        stage=args.stage,
        tests_log=Path(args.tests_log) if args.tests_log else (PROJECT_ROOT / "reports" / "pytest.log"),
    )
    result = supervisor.run()
    print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.exit_code == 0 and result.swap["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
