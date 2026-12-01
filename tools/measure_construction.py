#!/usr/bin/env python3
"""Attribute the pipeline's resident memory to the component that holds it.

The strict run dies during *construction*, before a single denoising step, so
"the denoising activations are too big" cannot be the explanation.  What is left
is the set of components ``DistilledPipeline.__init__`` builds eagerly and never
releases, plus whatever transient the build itself needs.

Reading the code cannot separate those two.  This builds the real pipeline and
then walks it, summing the storage actually reachable from each top-level
component.  ``meta`` tensors are counted as zero: the streaming builder leaves
unmaterialised parameters on the meta device, and counting their nominal
``numel`` would report the very 34 GiB the design exists to avoid holding.
"""

from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

GIB = 2**30
MODELS = Path(os.environ.get("LTX_MODELS_DIR", Path(__file__).resolve().parents[1] / "models")).expanduser().resolve()


def footprint() -> int | None:
    from ltx_ssd.telemetry import read_process_memory

    return read_process_memory(os.getpid()).physical_footprint_bytes


def available() -> int | None:
    from ltx_ssd.telemetry import read_vm_stat

    vm = read_vm_stat()
    return None if vm is None else vm.available_bytes()


def line(label: str) -> dict:
    fp, av = footprint(), available()
    row = {"label": label, "footprint_bytes": fp, "available_bytes": av}
    print(
        f"  {label:44} footprint={(fp or 0) / GIB:7.3f}  available={(av or 0) / GIB:7.3f} GiB",
        flush=True,
    )
    return row


def real_bytes(obj) -> int:
    """Storage actually backed by memory, skipping meta tensors.

    A meta tensor has the right shape and dtype but no storage; its ``numel()``
    is the parameter count, not a memory cost.  Treating it as resident would
    make the streaming path look like it holds the full checkpoint.
    """
    import torch

    total = 0
    seen: set[int] = set()

    def visit(t) -> None:
        nonlocal total
        if id(t) in seen:
            return
        seen.add(id(t))
        if t.is_meta or t.device.type == "meta":
            return
        total += t.numel() * t.element_size()

    def walk(o, depth: int = 0) -> None:
        if depth > 8:
            return
        if isinstance(o, torch.Tensor):
            visit(o)
            return
        if isinstance(o, dict):
            for v in o.values():
                walk(v, depth + 1)
            return
        if isinstance(o, (list, tuple, set)):
            for v in o:
                walk(v, depth + 1)
            return
        if isinstance(o, torch.nn.Module):
            for p in o.parameters(recurse=True):
                visit(p)
            for b in o.buffers(recurse=True):
                visit(b)
            return

    walk(obj)
    return total


def main() -> int:
    import torch
    from ltx_core.block_streaming import StreamingPolicy
    from ltx_pipelines.distilled import DistilledPipeline
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.types import OffloadMode

    rows: list[dict] = []
    print("=== construction memory attribution ===", flush=True)
    rows.append(line("start"))

    policy = StreamingPolicy(cpu_slots=1, gpu_slots=1, prefetch_depth=0)
    model_paths = ModelPaths.from_monolith(
        checkpoint_path=str(MODELS / "LTX-2.3" / "ltx-2.3-22b-distilled-1.1.safetensors"),
        gemma_root=str(MODELS / "gemma-3-12b-it-qat-q4_0-unquantized"),
    )

    pipeline = DistilledPipeline(
        model_paths=model_paths,
        spatial_upsampler_path=str(MODELS / "LTX-2.3" / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"),
        loras=(),
        offload_mode=OffloadMode.DISK,
        streaming_policy=policy,
    )
    rows.append(line("after DistilledPipeline.__init__"))

    gc.collect()
    torch.mps.synchronize()
    rows.append(line("after gc + sync"))

    print("\n=== resident storage per component ===", flush=True)
    components: list[dict] = []
    total = 0
    for name, child in vars(pipeline).items():
        if name.startswith("_"):
            continue
        try:
            nbytes = real_bytes(child)
        except Exception as exc:  # noqa: BLE001
            print(f"  {name:44} <failed: {type(exc).__name__}>", flush=True)
            continue
        if nbytes == 0:
            continue
        total += nbytes
        components.append({"name": name, "type": type(child).__name__, "bytes": nbytes})
        print(f"  {name:44} {nbytes / GIB:7.3f} GiB  ({type(child).__name__})", flush=True)
    components.sort(key=lambda c: -c["bytes"])
    print(f"  {'SUM of named components':44} {total / GIB:7.3f} GiB", flush=True)

    # Anything the attribute walk missed: the gap between the sum above and the
    # process footprint is interpreter, torch, MPS allocator and build transient.
    fp_after = footprint() or 0
    print(f"  {'process footprint':44} {fp_after / GIB:7.3f} GiB", flush=True)
    print(f"  {'unattributed (footprint - sum)':44} {(fp_after - total) / GIB:7.3f} GiB", flush=True)

    out = PROJECT_ROOT / "reports" / "construction_attribution.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "rows": rows,
                "components": components,
                "component_sum_bytes": total,
                "footprint_bytes": fp_after,
                "unattributed_bytes": fp_after - total,
                "policy": policy.describe(),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nwrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
