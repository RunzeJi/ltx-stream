"""The narrow seam between this project and upstream LTX-2.

Everything here exists to make one specific configuration true and to *prove* it
is true, rather than to reimplement any part of the model:

* upstream is used as-is, with one small patch (``patches/0001-*.patch``) that
  exposes the disk source's read-ahead depth.  The patch defaults to the previous
  behaviour, so it changes nothing for other callers.  That the patch is present
  is verified at import time -- a silently unpatched install would run with two
  extra streamed blocks of pinned memory and a prefetch nobody asked for, and
  the resulting numbers would look plausible while describing a different
  configuration.

* the disk weight source is selected *explicitly* and asserted, not inferred
  from a slot count.  Upstream chooses the RAM source whenever
  ``cpu_slots_count >= number_of_blocks``, so a small test model would quietly
  take the fully-pinned path and "pass" a streaming test it never ran.  The
  assertion turns that into a failure.

* the MPS allocator limit is derived from Apple's recommended working set, which
  is the quantity ``set_per_process_memory_fraction`` is actually relative to.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ltx_ssd.config import RunConfig, StreamingConfig

GIB = 2**30


class UpstreamIncompatible(RuntimeError):
    """The installed upstream package does not match what this project expects."""


def upstream_versions() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        import ltx_core
    except ImportError as exc:
        raise UpstreamIncompatible(f"ltx_core is not importable: {exc}") from exc
    out["ltx_core"] = getattr(ltx_core, "__version__", None)
    try:
        import ltx_pipelines

        out["ltx_pipelines"] = getattr(ltx_pipelines, "__version__", None)
    except ImportError:
        out["ltx_pipelines"] = None
    return out


def verify_upstream_patch() -> dict[str, Any]:
    """Confirm the pinned upstream carries the read-ahead parameter.

    Raises rather than warns: an unpatched builder would silently use a read-ahead
    depth of 2 and a CPU pool of ``cpu_slots + 2`` slots, so every memory figure
    this project reports would describe a configuration the user did not ask for.
    """
    try:
        from ltx_core.block_streaming.builder import _PREFETCH_DEPTH, StreamingModelBuilder
    except ImportError as exc:
        raise UpstreamIncompatible(f"cannot import the streaming builder: {exc}") from exc

    import inspect

    params = inspect.signature(StreamingModelBuilder.__init__).parameters
    if "prefetch_depth" not in params:
        raise UpstreamIncompatible(
            "the installed ltx_core does not accept prefetch_depth on StreamingModelBuilder. "
            "Apply patches/0001-expose-prefetch-depth.patch to the pinned checkout "
            "(see docs/upstream_audit.md). Without it the disk source reads two blocks ahead "
            "and pins cpu_slots+2 buffers, which is not the bounded configuration this project "
            "reports on."
        )
    if params["prefetch_depth"].default is not None:
        raise UpstreamIncompatible(
            "prefetch_depth has a non-None default; upstream's original behaviour is no longer the "
            "default for existing callers. Re-check the patch against the pinned commit."
        )
    return {
        "patched": True,
        "module_default_prefetch_depth": _PREFETCH_DEPTH,
        "param_default": params["prefetch_depth"].default,
    }


@dataclass(frozen=True)
class StreamingPolicy:
    """The bounded-working-set parameters handed to upstream's builder."""

    source: str
    cpu_slots: int
    mps_slots: int
    prefetch_depth: int

    @property
    def cpu_pool_capacity(self) -> int:
        return self.cpu_slots + self.prefetch_depth

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "cpu_slots": self.cpu_slots,
            "mps_slots": self.mps_slots,
            "prefetch_depth": self.prefetch_depth,
            "cpu_pool_capacity": self.cpu_pool_capacity,
        }


def policy_from_config(streaming: StreamingConfig) -> StreamingPolicy:
    return StreamingPolicy(
        source=streaming.source,
        cpu_slots=streaming.cpu_slots,
        mps_slots=streaming.mps_slots,
        prefetch_depth=streaming.prefetch_depth,
    )


def assert_disk_source(policy: StreamingPolicy, block_count: int) -> None:
    """Refuse a configuration that upstream would resolve to the RAM source.

    Upstream's rule is ``cpu_slots_count >= len(blocks)`` -> fully pinned.  With
    a fixture of a few blocks and the strict profile's single slot that is easy
    to trip, and the failure mode is silent: the model loads, the test passes,
    and disk streaming was never exercised.
    """
    if policy.source != "disk":
        raise UpstreamIncompatible(f"streaming.source is {policy.source!r}; this project only implements 'disk'")
    if block_count <= 0:
        raise UpstreamIncompatible("block_count must be positive to select a weight source")
    if policy.cpu_slots >= block_count:
        raise UpstreamIncompatible(
            f"cpu_slots={policy.cpu_slots} >= block_count={block_count}: upstream would choose the "
            f"fully-pinned RAM source, not disk streaming. Reduce cpu_slots below the block count, or "
            f"increase the number of blocks in the test fixture."
        )


def builder_kwargs(policy: StreamingPolicy) -> dict[str, int]:
    """Keyword arguments to pass through to the upstream builder's ``build``.

    ``prefetch_depth`` is a constructor argument, not a ``build`` argument; it is
    returned separately by :func:`constructor_kwargs`.
    """
    return {"cpu_slots_count": policy.cpu_slots, "gpu_slots_count": policy.mps_slots}


def constructor_kwargs(policy: StreamingPolicy) -> dict[str, int]:
    return {"cpu_slots_count": policy.cpu_slots, "prefetch_depth": policy.prefetch_depth}


@dataclass(frozen=True)
class MpsLimit:
    configured_bytes: int
    recommended_bytes: int
    fraction: float
    applied: bool
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "configured_bytes": self.configured_bytes,
            "configured_gib": round(self.configured_bytes / GIB, 3),
            "recommended_bytes": self.recommended_bytes,
            "recommended_gib": round(self.recommended_bytes / GIB, 3),
            "fraction": self.fraction,
            "applied": self.applied,
            "detail": self.detail,
            "note": (
                "the fraction is relative to Apple's recommended working set, not to physical RAM; "
                "it does not bound CPU allocations, file-backed pages, or Metal allocations made "
                "outside PyTorch"
            ),
        }


def apply_mps_memory_limit(limit_gib: float, *, apply: bool = True) -> MpsLimit:
    """Set this process's MPS allocator limit from Apple's recommended working set.

    The result is reported whether or not it was applied, so a dry run still
    records what the limit would have been.
    """
    import torch

    if not torch.backends.mps.is_available():
        return MpsLimit(0, 0, 0.0, applied=False, detail="MPS not available")

    recommended = int(torch.mps.recommended_max_memory())
    configured = int(limit_gib * GIB)
    fraction = min(1.0, configured / recommended) if recommended > 0 else 0.0

    detail = None
    if configured > recommended:
        detail = (
            f"configured limit {configured / GIB:.2f} GiB exceeds the recommended working set "
            f"{recommended / GIB:.2f} GiB; the fraction is clamped to 1.0"
        )

    if apply:
        torch.mps.set_per_process_memory_fraction(fraction)

    return MpsLimit(
        configured_bytes=configured,
        recommended_bytes=recommended,
        fraction=fraction,
        applied=apply,
        detail=detail,
    )


def mps_watermark_conflicts() -> list[str]:
    """Report environment variables that would fight the configured allocator limit."""
    import os

    conflicts: list[str] = []
    for name in ("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_MPS_LOW_WATERMARK_RATIO"):
        value = os.environ.get(name)
        if value:
            conflicts.append(
                f"{name}={value} is set in the environment and will be combined with "
                f"set_per_process_memory_fraction; the effective policy is the stricter of the two."
            )
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"):
        conflicts.append(
            "PYTORCH_ENABLE_MPS_FALLBACK is set: unsupported operators would run on the CPU without "
            "failing, so the measured memory profile would not be the one being reported."
        )
    return conflicts


def describe_plan(config: RunConfig, block_count: int) -> dict[str, Any]:
    """A single dict combining the patch state and the policy, for the run log."""
    patch = verify_upstream_patch()
    policy = policy_from_config(config.streaming)
    assert_disk_source(policy, block_count)
    return {
        "upstream": upstream_versions(),
        "patch": patch,
        "policy": policy.to_dict(),
        "builder_constructor_kwargs": constructor_kwargs(policy),
        "builder_build_kwargs": builder_kwargs(policy),
        "watermark_conflicts": mps_watermark_conflicts(),
    }
