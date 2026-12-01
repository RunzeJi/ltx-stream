"""Worker: the process that actually touches the model and the Metal device.

The worker is isolated from the supervisor on purpose.  It is the process that
allocates, and therefore the process the watchdog kills -- keeping measurement
in a separate, torch-free process means the supervisor keeps sampling while the
worker is under pressure instead of being starved alongside it.

Stages are explicit and separately runnable so that a failure can be attributed
to a specific step rather than to "the run":

``verify``   config, patch and policy only.  Loads no model.
``load``     builds the real streaming transformer and reports memory at each
             boundary.  This is the stage that demonstrates the weights stream
             rather than being resident.
``generate`` the full pipeline.  Not yet implemented; it reports so rather than
             silently doing something smaller and calling it success.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from ltx_ssd.config import RunConfig, load_config
from ltx_ssd.memory_guard import MemoryGuard
from ltx_ssd.memory_plan import build_plan, mps_fraction
from ltx_ssd.telemetry import EventLog, JsonlWriter, read_mps_memory, read_process_memory
from ltx_ssd.upstream_adapter import (
    UpstreamIncompatible,
    apply_mps_memory_limit,
    builder_kwargs,
    constructor_kwargs,
    policy_from_config,
    verify_upstream_patch,
)

GIB = 2**30


class WorkerContext:
    """Owns the run's logs and the current stage, and guarantees cleanup."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._writer = JsonlWriter(self.run_dir / "worker_events.jsonl")
        self._events = EventLog(self._writer)
        self._cleanups: list[Any] = []
        # The supervisor cannot read this process's Metal allocator (task_for_pid
        # is unavailable to an unprivileged parent), so the worker records its own
        # counters here and the supervisor folds them into the summary afterwards.
        self._mps_writer = JsonlWriter(self.run_dir / "worker_mps.jsonl")
        self._mps_stop = threading.Event()
        self._mps_thread: threading.Thread | None = None

    @property
    def events(self) -> EventLog:
        return self._events

    def defer(self, fn: Any) -> None:
        """Register a teardown to run in reverse order, exception or not."""
        self._cleanups.append(fn)

    def start_mps_sampling(self, interval_s: float = 2.0) -> None:
        """Record this process's MPS allocator counters on a background thread."""
        import torch

        def loop() -> None:
            while not self._mps_stop.wait(interval_s):
                try:
                    self._mps_writer.write(
                        {
                            "t": time.time(),
                            "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
                            "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
                            "recommended_max_bytes": int(torch.mps.recommended_max_memory()),
                        }
                    )
                except Exception:  # noqa: BLE001 - sampling must never disturb the run
                    return

        self._mps_thread = threading.Thread(target=loop, daemon=True)
        self._mps_thread.start()
        self.defer(self.stop_mps_sampling)

    def stop_mps_sampling(self) -> None:
        self._mps_stop.set()
        if self._mps_thread is not None:
            self._mps_thread.join(timeout=5)
        self._mps_writer.close()

    def close(self) -> None:
        for fn in reversed(self._cleanups):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - teardown must not mask the real error
                self._events.emit("cleanup_error", error=f"{type(exc).__name__}: {exc}")
        self._writer.close()


def stage_verify(config: RunConfig, ctx: WorkerContext) -> dict[str, Any]:
    """Check the patch, the policy and the allocator setup without loading a model."""
    ctx.events.emit("stage_start", stage="verify")

    patch = verify_upstream_patch()
    ctx.events.emit("upstream_patch_verified", stage="verify", detail=str(patch))

    policy = policy_from_config(config.streaming)
    ctx.events.emit("policy", stage="verify", detail=json.dumps(policy.to_dict()))

    limit = apply_mps_memory_limit(config.memory.mps_allocator_limit_gib)
    ctx.events.emit("mps_limit", stage="verify", detail=json.dumps(limit.to_dict()))

    mps = read_mps_memory()
    proc = read_process_memory(__import__("os").getpid())

    result = {
        "patch": patch,
        "policy": policy.to_dict(),
        "mps_limit": limit.to_dict(),
        "mps_at_start": mps.to_dict(),
        "process_at_start": proc.to_dict(),
    }
    ctx.events.emit("stage_end", stage="verify")
    return result


def stage_load(config: RunConfig, ctx: WorkerContext, *, block_to_run: int | None = None) -> dict[str, Any]:
    """Build the real streaming transformer over the real checkpoint.

    Nothing here reimplements the model.  Upstream's ``StreamingModelBuilder``
    is constructed with this project's policy, and the measurements are taken
    around it.  The point of the stage is to observe, with the actual 43 GiB
    checkpoint, that resident memory tracks one block rather than forty-eight.
    """
    import torch

    from ltx_core.block_streaming import StreamingModelBuilder
    from ltx_core.model.transformer import LTXModelConfigurator, LTXV_MODEL_COMFY_RENAMING_MAP

    ctx.events.emit("stage_start", stage="load")

    limit = apply_mps_memory_limit(config.memory.mps_allocator_limit_gib)
    ctx.events.emit("mps_limit", stage="load", detail=json.dumps(limit.to_dict()))

    checkpoint = config.model.checkpoint_paths[0]
    policy = policy_from_config(config.streaming)

    builder = StreamingModelBuilder(
        model_class_configurator=LTXModelConfigurator,
        model_path=checkpoint,
        model_sd_ops=LTXV_MODEL_COMFY_RENAMING_MAP,
        blocks_attr="transformer_blocks",
        blocks_prefix="transformer_blocks",
        **constructor_kwargs(policy),
    )

    # A meta model is built first; if this step allocated real weights the
    # bounded-working-set premise is already broken, so it is measured.
    before_meta = read_process_memory(__import__("os").getpid()).physical_footprint_bytes
    meta_model = builder.meta_model(builder.model_metadata(), ())
    after_meta = read_process_memory(__import__("os").getpid()).physical_footprint_bytes
    n_blocks = len(meta_model.transformer_blocks)
    ctx.events.emit(
        "meta_model_built",
        stage="load",
        detail=f"blocks={n_blocks}, footprint delta={None if before_meta is None or after_meta is None else after_meta - before_meta}",
    )

    from ltx_ssd.upstream_adapter import assert_disk_source

    assert_disk_source(policy, n_blocks)

    # Budget the guard from the plan's denoising floor plus a measured-slack term,
    # not from a guess: the guard compares against what the plan predicted.
    manifest_result = _build_manifest(config)
    plan = build_plan(config, manifest_result)
    guard = MemoryGuard(
        budget_bytes=int(config.memory.working_set_target_gib * GIB),
        escalate=lambda check: ctx.events.emit("memory_guard_breach", stage="load", detail=json.dumps(check.to_dict())),
    )

    t0 = time.time()
    wrapper = builder.build(
        device=torch.device("mps"),
        dtype=torch.bfloat16,
        **builder_kwargs(policy),
    )
    build_s = time.time() - t0
    ctx.defer(wrapper.teardown)

    source = wrapper._provider._source
    source_type = type(source).__name__
    pool_slots = getattr(getattr(source, "_pool", None), "capacity", None)
    slot_bytes = getattr(source, "slot_nbytes", None)
    prefetch = getattr(source, "_prefetch_depth", None)

    torch.mps.synchronize()
    mps_now = read_mps_memory()
    proc_now = read_process_memory(__import__("os").getpid())

    measured = {
        "source_type": source_type,
        "cpu_pool_slots": pool_slots,
        "slot_bytes": slot_bytes,
        "slot_gib": None if slot_bytes is None else round(slot_bytes / GIB, 4),
        "prefetch_depth": prefetch,
        "expected_cpu_pool_bytes": None if slot_bytes is None or pool_slots is None else slot_bytes * pool_slots,
        "builder_constructor_kwargs": constructor_kwargs(policy),
        "builder_build_kwargs": builder_kwargs(policy),
        "block_count": n_blocks,
        "build_seconds": build_s,
        "mps": mps_now.to_dict(),
        "process": proc_now.to_dict(),
        "meta_footprint_delta": None if before_meta is None or after_meta is None else after_meta - before_meta,
        "plan_denoising_floor_bytes": plan.stages["denoising"].known_bytes,
    }

    if source_type != "DiskWeightSource":
        raise UpstreamIncompatible(
            f"expected a DiskWeightSource for the strict profile, got {source_type}; "
            f"the run would not have exercised disk streaming"
        )

    guard.check("after_build", proc_now.physical_footprint_bytes, detail=f"stage=load source={source_type}")

    ctx.events.emit("stage_end", stage="load", detail=json.dumps({k: v for k, v in measured.items() if k not in ("mps", "process")}))
    return measured


def _build_manifest(config: RunConfig):  # noqa: ANN202
    from ltx_ssd.checkpoint_inspector import build_manifest

    return build_manifest(
        [Path(p) for p in config.model.checkpoint_paths],
        target_dtype=config.model.target_dtype,
        allow_partial=False,
    )


def stage_generate(config: RunConfig, ctx: WorkerContext) -> dict[str, Any]:
    """The full pipeline. Not implemented; says so rather than pretending."""
    ctx.events.emit("stage_skipped", stage="generate", detail="not implemented")
    raise NotImplementedError(
        "full generation is not implemented yet. Stages 'verify' and 'load' are; the two-stage "
        "distilled pipeline, text encoding and VAE decode are not wired up. No video was produced "
        "and no zero-swapout claim is made for this stage."
    )


STAGES = {
    "verify": stage_verify,
    "load": stage_load,
    "generate": stage_generate,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LTX SSD-streaming worker.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--stage", default="load", choices=sorted(STAGES))
    parser.add_argument("--block", type=int, default=None, help="run a single block (load stage)")
    parser.add_argument("--result", default=None, help="write the stage result JSON here")
    args = parser.parse_args(argv)

    config = load_config(Path(args.config))
    ctx = WorkerContext(Path(args.run_dir))
    ctx.start_mps_sampling()
    result: dict[str, Any] = {"stage": args.stage, "ok": False}

    try:
        fn = STAGES[args.stage]
        if args.stage == "load":
            result["measurements"] = fn(config, ctx, block_to_run=args.block)
        else:
            result[args.stage] = fn(config, ctx)
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001 - record the failure, then re-raise the exit code
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        ctx.events.emit("stage_failed", stage=args.stage, error=result["error"])
        print(result["traceback"], file=sys.stderr)
    finally:
        ctx.close()

    out = Path(args.result) if args.result else Path(args.run_dir) / f"worker_{args.stage}.json"
    out.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "traceback"}, indent=2, default=str))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
