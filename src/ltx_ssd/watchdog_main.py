"""Standalone entry point for the low-memory watchdog.

Kept as its own module so it can be launched with ``python -m ltx_ssd.watchdog_main``
in a process that never imports torch, keeping the watchdog's own footprint at a
few megabytes.
"""

from __future__ import annotations

from ltx_ssd.memory_guard import main

if __name__ == "__main__":
    raise SystemExit(main())
