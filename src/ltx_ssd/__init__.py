"""Bounded SSD weight-streaming inference for LTX distilled on Apple Silicon.

This package is a thin, auditable layer on top of the upstream LTX-2
implementation (``ltx-core`` / ``ltx-pipelines``).  It does not reimplement the
model: it configures upstream's existing disk-streaming path down to a strictly
bounded working set, measures what actually happens, and refuses to report
success it did not observe.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
