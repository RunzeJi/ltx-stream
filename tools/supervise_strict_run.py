#!/usr/bin/env python3
"""Supervise tools/run_strict_pipeline.py: watchdog, telemetry, swapout verdict."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ltx_ssd.config import RunConfig, strict_profile_dict
from ltx_ssd.runner import RunSupervisor

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)
ap.add_argument("--floor-gib", type=float, default=4.0)
# Every other flag belongs to the worker.  Forwarding them verbatim means the
# generation parameters cannot drift between what was asked for and what ran:
# re-declaring them here would silently drop any flag this parser forgot.
a, worker_args = ap.parse_known_args()

cfg = RunConfig.from_dict(strict_profile_dict())
cfg.memory.watchdog_available_floor_gib = a.floor_gib
cfg.memory.watchdog_enabled = True

worker = [
    sys.executable, str(ROOT / "tools" / "run_strict_pipeline.py"),
    "--run-dir", a.run_dir, *worker_args,
]
res = RunSupervisor(cfg, Path(a.run_dir), worker_argv=worker, stage="generate", tests_log=None).run()
print(json.dumps(res.to_dict(), indent=2))
sys.exit(0 if res.exit_code == 0 and not res.watchdog_tripped else 1)
