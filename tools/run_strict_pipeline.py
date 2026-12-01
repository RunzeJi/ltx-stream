#!/usr/bin/env python3
"""Generate a video with the strict streaming policy, in-process.

Unlike the CLI path, this constructs the pipeline itself so the bounded working
set reaches every streamed component: the Gemma text encoder, the
EmbeddingsProcessor's two connectors, and the transformer.  The CLI exposes no
way to set those, and on a 24 GiB machine the difference is the whole margin.

Run under the project supervisor, which supplies the watchdog and the swapout
verdict.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

MODELS = Path(os.environ.get("LTX_MODELS_DIR", Path(__file__).resolve().parents[1] / "models")).expanduser().resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, default=MODELS, help="Model root; defaults to LTX_MODELS_DIR or ./models")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--prompt", default="A small red toy car moves slowly across a wooden table.")
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num-frames", type=int, default=49)
    parser.add_argument("--frame-rate", type=float, default=24.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-slots", type=int, default=1)
    parser.add_argument("--gpu-slots", type=int, default=1)
    parser.add_argument("--prefetch", type=int, default=0)
    parser.add_argument("--mps-limit-gib", type=float, default=None)
    args = parser.parse_args(argv)
    models = args.models_dir.expanduser().resolve()

    if args.height % 64 or args.width % 64:
        raise SystemExit(f"two-stage needs height and width divisible by 64, got {args.height}x{args.width}")
    if (args.num_frames - 1) % 8:
        raise SystemExit(f"frames must be 8k+1, got {args.num_frames}")

    import torch
    from ltx_core.block_streaming import StreamingPolicy
    from ltx_pipelines.distilled import DistilledPipeline
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.types import OffloadMode

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    output = run_dir / "out.mp4"

    def phase(name: str) -> None:
        """Print a marker so memory.jsonl samples can be attributed to a phase.

        The supervisor samples at 1 Hz from a different process, so the only way
        to say *which* step owns a peak is to timestamp the steps in the same
        clock.  Wall-clock seconds are what memory.jsonl records.
        """
        import os
        import time

        from ltx_ssd.telemetry import read_process_memory, read_vm_stat

        pm = read_process_memory(os.getpid())
        vm = read_vm_stat()
        fp = (pm.physical_footprint_bytes or 0) / 2**30
        av = (vm.available_bytes() if vm else 0) / 2**30
        print(f"[phase] {name:<34} t={time.time():.3f} footprint={fp:7.3f} available={av:7.3f}", flush=True)

    # Optional diagnostic: record the call stack at each new footprint high-water
    # mark.  A watchdog trip sends SIGTERM, so the report is flushed from the
    # handler as well as on the normal path -- otherwise the one run whose stack
    # matters most is the one that never writes it.
    sampler = None
    if os.environ.get("LTX_STACK_SAMPLER") == "1":
        import signal

        from ltx_ssd.stack_sampler import StackSampler

        sampler = StackSampler().start()
        report_path = run_dir / "stack_samples.json"

        def _dump_and_die(signum, _frame):  # noqa: ANN001
            import json

            sampler.stop()
            report_path.write_text(
                json.dumps(
                    {"signal": signum, "errors": sampler.errors,
                     "samples": [s.to_dict() for s in sampler.samples]},
                    indent=2,
                )
                + "\n"
            )
            print("".join("\n" + line for line in sampler.report()), flush=True)
            raise SystemExit(143)

        signal.signal(signal.SIGTERM, _dump_and_die)
        print("[stack-sampler] enabled", flush=True)

    # Distinguishes two explanations for a climbing footprint that look identical
    # from the outside: pool slots never returned (cache/free drift), versus the
    # MPS caching allocator holding freed blocks (driver memory climbs while the
    # pool's own accounting stays flat).  They need opposite fixes.
    if os.environ.get("LTX_POOL_TRACE") == "1":
        import time as _time

        import torch as _torch
        from ltx_core.block_streaming.provider import WeightsProvider

        _orig_get = WeightsProvider.get
        _calls = {"n": 0}

        def _traced_get(self, idx):  # noqa: ANN001, ANN202
            before = _torch.mps.current_allocated_memory() / 2**30
            out = _orig_get(self, idx)
            after = _torch.mps.current_allocated_memory() / 2**30
            _calls["n"] += 1
            free = getattr(self._pool, "_free", None)
            try:
                slot = self._source.block_layout(idx)
                from ltx_core.block_streaming.utils import layout_nbytes

                slot_gib = layout_nbytes(slot) / 2**30
            except Exception:  # noqa: BLE001
                slot_gib = float("nan")
            print(
                f"[pool] call={_calls['n']:3d} blk={idx:3d} cache={len(self._cache):2d} "
                f"free={len(free) if free is not None else -1:2d} cap={self._pool.capacity} "
                f"slot={slot_gib:6.3f} in_get={after - before:+7.3f} "
                f"mps_cur={after:7.3f} mps_drv={_torch.mps.driver_allocated_memory() / 2**30:7.3f} "
                f"t={_time.time():.3f}",
                flush=True,
            )
            return out

        WeightsProvider.get = _traced_get
        print("[pool-trace] enabled", flush=True)

    if args.mps_limit_gib:
        recommended = torch.mps.recommended_max_memory()
        fraction = min(1.0, args.mps_limit_gib * 2**30 / recommended)
        torch.mps.set_per_process_memory_fraction(fraction)
        print(f"MPS limit {args.mps_limit_gib} GiB -> fraction {fraction:.4f}", flush=True)

    policy = StreamingPolicy(cpu_slots=args.cpu_slots, gpu_slots=args.gpu_slots, prefetch_depth=args.prefetch)
    print(f"streaming policy: {policy.describe()}", flush=True)

    model_paths = ModelPaths.from_monolith(
        checkpoint_path=str(models / "LTX-2.3" / "ltx-2.3-22b-distilled-1.1.safetensors"),
        gemma_root=str(models / "gemma-3-12b-it-qat-q4_0-unquantized"),
    )
    phase("before DistilledPipeline()")
    pipeline = DistilledPipeline(
        model_paths=model_paths,
        spatial_upsampler_path=str(models / "LTX-2.3" / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"),
        loras=(),
        offload_mode=OffloadMode.DISK,
        streaming_policy=policy,
    )
    phase("after DistilledPipeline()")
    print("pipeline constructed", flush=True)

    # The pipeline builds a graph unless inference mode is active, and a retained
    # graph pins every streamed block's activations: measured at +0.348 GiB per
    # layer, unbounded, which is what pushed this run into the watchdog.  The
    # upstream CLI is protected because ``@torch.inference_mode()`` sits on its
    # ``main()``; constructing the pipeline directly -- as this tool does -- does
    # not inherit that, so it has to be established here.
    phase("before pipeline() call")
    with torch.inference_mode():
        # Self-check rather than a test: the failure mode is invisible from the
        # outside (the run simply needs ~14 GiB more than it should), so it must
        # fail loudly at the point where the invariant is established.  A unit
        # test would only cover this file's source text, not whether the process
        # actually had grad off when it ran.
        if torch.is_grad_enabled():
            raise SystemExit(
                "refusing to call the pipeline with grad enabled: every streamed block would "
                "retain its activations (+0.348 GiB per layer, measured), and the run would be "
                "killed by the watchdog rather than reporting the real cause."
            )
        result = pipeline(
            prompt=args.prompt,
            seed=args.seed,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            frame_rate=args.frame_rate,
            images=[],
        )
        phase("after pipeline() call")
        print(f"generated {result.num_frames} frames", flush=True)

        from ltx_pipelines.distilled import encode_video, get_video_chunks_number

        # Encoding stays inside the block: ``result.video`` is an inference
        # tensor, and any autograd-tracked use of one raises rather than
        # silently degrading.  Leaving this call outside re-enables grad and
        # fails on the tensors the block just produced.
        phase("before encode_video()")
        encode_video(
            video=result.video,
            fps=args.frame_rate,
            audio=result.audio,
            output_path=str(output),
            video_chunks_number=get_video_chunks_number(result.num_frames, result.tiling_config),
        )
        phase("after encode_video()")
    print(f"wrote {output} ({output.stat().st_size} bytes)" if output.exists() else "no file", flush=True)

    if sampler is not None:
        sampler.stop()
        (run_dir / "stack_samples.json").write_text(
            json.dumps(
                {"signal": None, "errors": sampler.errors,
                 "samples": [s.to_dict() for s in sampler.samples]},
                indent=2,
            )
            + "\n"
        )
        print("".join("\n" + line for line in sampler.report()), flush=True)

    return 0 if output.exists() else 1


if __name__ == "__main__":
    raise SystemExit(main())
