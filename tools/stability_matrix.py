#!/usr/bin/env python3
"""Run a matrix of generations sequentially and report the verdicts together.

Sequential on purpose: every run allocates a bounded but large working set, and
two at once would double it and destroy the measurement the runs exist to make.
Each case goes through the same supervisor as a one-off run, so the watchdog,
the telemetry and the swap verdict are identical to the P5/P6 runs -- a matrix
entry that passed here means the same thing it meant there.

One case failing must not stop the rest: the interesting question is usually
whether a failure is specific to a length or a prompt, and that cannot be
answered if the run after the first failure never happens.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GIB = 2**30


@dataclass
class Case:
    name: str
    prompt: str
    frames: int
    height: int = 320
    width: int = 512
    seed: int = 42
    notes: str = ""
    result: dict = field(default_factory=dict)


# ~4 s and ~6 s at 24 fps; both are 8k+1 as the two-stage pipeline requires.
CASES: list[Case] = [
    Case(
        name="long-97",
        prompt="A pot of water boils on a stove, steam rising steadily.",
        frames=97,
        notes="2x the validated length; tests sequence scaling",
    ),
    Case(
        name="long-145",
        prompt="A golden retriever runs through tall grass at sunset.",
        frames=145,
        notes="3x length, different subject and lighting",
    ),
    Case(
        name="portrait-97",
        prompt="A cat watches rain run down a window pane.",
        frames=97,
        height=512,
        width=320,
        notes="transposed aspect ratio at 2x length",
    ),
]


def run_case(case: Case, floor_gib: float) -> dict:
    run_dir = PROJECT_ROOT / "runs" / case.name
    subprocess.run(["rm", "-rf", str(run_dir)], check=False)
    run_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, str(PROJECT_ROOT / "tools" / "supervise_strict_run.py"),
        "--run-dir", str(run_dir),
        "--floor-gib", str(floor_gib),
        "--prompt", case.prompt,
        "--num-frames", str(case.frames),
        "--height", str(case.height),
        "--width", str(case.width),
        "--seed", str(case.seed),
    ]
    print(f"\n=== {case.name}: {case.width}x{case.height}, {case.frames} frames ===", flush=True)
    print(f"    prompt: {case.prompt!r}", flush=True)

    started = time.time()
    with (run_dir / "driver.log").open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    elapsed = time.time() - started

    out = run_dir / "out.mp4"
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    result = summary.get("result", {})
    swap = result.get("swap", {}) or {}
    monitoring = summary.get("monitoring", {}) or {}

    # The summary records the footprint at exit, not the peak: a run that frees
    # everything before it finishes would look tiny.  The high-water mark has to
    # come from the sampled series.
    peak_footprint = None
    memory_path = run_dir / "memory.jsonl"
    if memory_path.exists():
        for line in memory_path.read_text().splitlines():
            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                continue
            fp = (sample.get("process") or {}).get("physical_footprint_bytes")
            if fp is not None and (peak_footprint is None or fp > peak_footprint):
                peak_footprint = fp

    row = {
        "name": case.name,
        "prompt": case.prompt,
        "frames": case.frames,
        "size": f"{case.width}x{case.height}",
        "elapsed_s": round(elapsed, 1),
        "driver_rc": proc.returncode,
        "exit_code": result.get("exit_code"),
        "watchdog_tripped": result.get("watchdog_tripped"),
        "swap_status": swap.get("status"),
        "swap_start": swap.get("start_pages"),
        "swap_end": swap.get("end_pages"),
        "swap_delta": swap.get("delta_pages"),
        "peak_footprint_gib": (
            None if peak_footprint is None else round(peak_footprint / GIB, 3)
        ),
        "min_available_gib": (
            None if monitoring.get("available_bytes_min") is None
            else round(monitoring["available_bytes_min"] / GIB, 3)
        ),
        "video_bytes": out.stat().st_size if out.exists() else None,
        "notes": case.notes,
    }
    print(
        f"    -> rc={row['driver_rc']} video={row['video_bytes']} bytes "
        f"swap={row['swap_status']} (delta {row['swap_delta']}) "
        f"peak={row['peak_footprint_gib']} GiB min_avail={row['min_available_gib']} GiB  "
        f"{row['elapsed_s']}s",
        flush=True,
    )
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--floor-gib", type=float, default=4.0)
    parser.add_argument("--only", default=None, help="run a single case by name")
    args = parser.parse_args(argv)

    cases = [c for c in CASES if args.only is None or c.name == args.only]
    if not cases:
        raise SystemExit(f"no case named {args.only!r}; known: {[c.name for c in CASES]}")

    rows = [run_case(c, args.floor_gib) for c in cases]

    out_path = PROJECT_ROOT / "reports" / "stability_matrix.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"cases": rows}, indent=2) + "\n")

    print("\n=== summary ===", flush=True)
    header = (
        f"{'case':<14} {'size':<9} {'frames':>6} {'video':>8} {'swap':>6} {'delta':>6} "
        f"{'peak':>7} {'minAvail':>9} {'secs':>7}"
    )
    print(header, flush=True)
    for r in rows:
        print(
            f"{r['name']:<14} {r['size']:<9} {r['frames']:>6} "
            f"{str(r['video_bytes'] or '-'):>8} {str(r['swap_status']):>6} "
            f"{str(r['swap_delta']):>6} {str(r['peak_footprint_gib']):>7} "
            f"{str(r['min_available_gib']):>9} {r['elapsed_s']:>7}",
            flush=True,
        )

    failed = [r for r in rows if not r["video_bytes"] or r["swap_status"] != "PASS"]
    print(f"\n{len(rows) - len(failed)}/{len(rows)} passed", flush=True)
    print(f"wrote {out_path}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
