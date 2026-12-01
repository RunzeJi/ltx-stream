#!/usr/bin/env python3
"""Generate one short video with upstream's DistilledPipeline, under supervision.

This runs **upstream's own CLI**, not this project's pipeline assembly, because
this project's ``generate`` stage is not implemented yet.  What it validates is
the model stack end to end: text encoding, both distilled denoising stages, the
spatial upsampler and the VAE decode, producing a real file.

It is wrapped in this project's supervisor so the run still gets the watchdog,
system telemetry and a strict swapout verdict.  Note the memory configuration:
upstream's ``--offload disk`` uses its own defaults (``DISK_CPU_SLOTS = 2`` plus
a prefetch depth of 2, so a four-slot CPU pool), **not** the strict
one-slot/zero-prefetch profile.  A video produced this way is evidence that the
model runs; it is not the strict-profile acceptance run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ltx_ssd.config import RunConfig, strict_profile_dict  # noqa: E402
from ltx_ssd.runner import RunSupervisor  # noqa: E402

MODELS = Path(os.environ.get("LTX_MODELS_DIR", Path(__file__).resolve().parents[1] / "models")).expanduser().resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, default=MODELS, help="Model root; defaults to LTX_MODELS_DIR or ./models")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--prompt", default="A small red toy car moves slowly across a wooden table.")
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num-frames", type=int, default=49)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--watchdog-floor-gib", type=float, default=5.0)
    args = parser.parse_args(argv)
    models = args.models_dir.expanduser().resolve()

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    output = run_dir / "out.mp4"

    # Two-stage pipelines require multiples of 64; frames must satisfy
    # (frames - 1) % 8 == 0.  Checked here so a bad argument fails immediately
    # rather than after the text encoder has loaded.
    if args.height % 64 or args.width % 64:
        raise SystemExit(f"two-stage needs height and width divisible by 64, got {args.height}x{args.width}")
    if (args.num_frames - 1) % 8:
        raise SystemExit(f"frames must be 8k+1, got {args.num_frames}")

    profile = strict_profile_dict()
    config = RunConfig.from_dict(profile)
    # Override only what this run needs; the streaming fields are unused because
    # the worker here is upstream's CLI, and are left at the strict values so the
    # record is not misleading about what upstream actually did.
    config.memory.watchdog_available_floor_gib = args.watchdog_floor_gib
    config.memory.watchdog_enabled = True
    config.monitoring.sample_interval_s = 1.0

    worker = [
        sys.executable, "-m", "ltx_pipelines.distilled",
        "--distilled-checkpoint-path", str(models / "LTX-2.3" / "ltx-2.3-22b-distilled-1.1.safetensors"),
        "--gemma-root", str(models / "gemma-3-12b-it-qat-q4_0-unquantized"),
        "--spatial-upsampler-path", str(models / "LTX-2.3" / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"),
        "--prompt", args.prompt,
        "--output-path", str(output),
        "--height", str(args.height),
        "--width", str(args.width),
        "--num-frames", str(args.num_frames),
        "--seed", str(args.seed),
        "--offload", "disk",
    ]

    (run_dir / "worker_command.json").write_text(json.dumps(worker, indent=2) + "\n")
    print("worker command:")
    for part in worker:
        print("   ", part)

    supervisor = RunSupervisor(config, run_dir, worker_argv=worker, stage="generate", tests_log=None)
    result = supervisor.run()
    print(json.dumps(result.to_dict(), indent=2))
    if output.exists():
        print(f"\nvideo: {output} ({output.stat().st_size} bytes)")
    else:
        print("\nno video produced")
    return 0 if result.exit_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
