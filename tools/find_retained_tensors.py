#!/usr/bin/env python3
"""Find what still holds memory after a streamed model is disposed.

Builds the Gemma text encoder through the same path the pipeline uses, disposes
it exactly as ``_streaming_model`` does, then walks the live object graph for
tensors that are still allocated and reports who refers to them.

The question this answers is concrete: after dispose + empty_device_cache, ~2 GiB
of device allocation and ~3 GiB of footprint survive.  Either something still
references large tensors, or the memory is allocator bookkeeping that no
reference explains.  Those two have very different fixes, and reading the code
cannot tell them apart.
"""

from __future__ import annotations

import gc
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

GIB = 2**30
MODELS = Path(os.environ.get("LTX_MODELS_DIR", Path(__file__).resolve().parents[1] / "models")).expanduser().resolve()
GEMMA = MODELS / "gemma-3-12b-it-qat-q4_0-unquantized"
MIN_TENSOR_BYTES = 8 * 2**20  # 8 MiB


def stats(label: str) -> dict:
    import torch

    from ltx_ssd.telemetry import read_process_memory, read_vm_stat

    fp = read_process_memory(os.getpid()).physical_footprint_bytes
    avail = read_vm_stat().available_bytes()
    row = {
        "label": label,
        "footprint_bytes": fp,
        "available_bytes": avail,
        "mps_current_bytes": int(torch.mps.current_allocated_memory()),
        "mps_driver_bytes": int(torch.mps.driver_allocated_memory()),
    }
    print(
        f"  {label:34} footprint={fp / GIB:6.3f}  mps_current={row['mps_current_bytes'] / GIB:6.3f}  "
        f"mps_driver={row['mps_driver_bytes'] / GIB:6.3f}  avail={avail / GIB:6.3f} GiB",
        flush=True,
    )
    return row


def scan_live_tensors(top: int = 12) -> list[dict]:
    """Report large live tensors, grouped, with the type of object holding them."""
    import torch

    gc.collect()
    holders: Counter = Counter()
    groups: dict[tuple, int] = defaultdict(int)
    counts: Counter = Counter()
    biggest: list[tuple[int, str]] = []

    for obj in gc.get_objects():
        try:
            if not torch.is_tensor(obj):
                continue
            nbytes = obj.numel() * obj.element_size()
        except Exception:  # noqa: BLE001 - a hostile __getattr__ must not stop the scan
            continue
        if nbytes < MIN_TENSOR_BYTES:
            continue
        groups[(tuple(obj.shape), str(obj.dtype), str(obj.device))] += nbytes
        counts[(tuple(obj.shape), str(obj.dtype), str(obj.device))] += 1

        # Who holds it?  The first referrer that is not a container type usually
        # names the owner (a module, a dict in a provider, a closure cell).
        holder = "?"
        try:
            for ref in gc.get_referrers(obj):
                t = type(ref).__name__
                if t in ("list", "dict", "tuple", "cell", "getset_descriptor"):
                    continue
                holder = t
                break
        except Exception:  # noqa: BLE001
            pass
        holders[holder] += nbytes
        biggest.append((nbytes, f"{holder} holds {tuple(obj.shape)} {obj.dtype} on {obj.device}"))

    biggest.sort(reverse=True)
    print(f"\n  live tensors >= {MIN_TENSOR_BYTES / 2**20:.0f} MiB: "
          f"{sum(counts.values())} instances, {sum(groups.values()) / GIB:.3f} GiB total", flush=True)
    print("  held by:", flush=True)
    for holder, nbytes in holders.most_common(8):
        print(f"    {nbytes / GIB:8.3f} GiB  {holder}", flush=True)
    print("  largest individual:", flush=True)
    for nbytes, desc in biggest[:top]:
        print(f"    {nbytes / GIB:8.3f} GiB  {desc}", flush=True)
    return [{"holder": h, "bytes": b} for h, b in holders.most_common(8)]


def main() -> int:
    import torch

    from ltx_core.block_streaming import StreamingModelBuilder, StreamingPolicy
    from ltx_core.devices import cleanup_accelerator_memory
    from ltx_core.text_encoders.gemma.encoders.encoder_configurator import (
        GemmaTextEncoderConfigurator,
        get_gemma_ops,
    )
    from ltx_core.text_encoders.gemma.gemma_assets import resolve_gemma_weight_paths

    rows: list[dict] = []
    print("=== retained-memory investigation ===", flush=True)
    rows.append(stats("start", ))

    policy = StreamingPolicy(cpu_slots=1, gpu_slots=1, prefetch_depth=0)
    gemma_sd_ops, gemma_module_ops = get_gemma_ops(str(GEMMA))
    builder = StreamingModelBuilder(
        model_path=resolve_gemma_weight_paths(str(GEMMA)),
        model_class_configurator=GemmaTextEncoderConfigurator.with_gemma_model_path(str(GEMMA)),
        model_sd_ops=gemma_sd_ops,
        module_ops=gemma_module_ops,
        blocks_attr="model.model.language_model.layers",
        blocks_prefix="model.model.language_model.layers",
        cpu_slots_count=policy.cpu_slots,
        prefetch_depth=policy.prefetch_depth,
    )
    wrapped = builder.build(
        device=torch.device("mps"), dtype=torch.bfloat16,
        cpu_slots_count=policy.cpu_slots, gpu_slots_count=policy.gpu_slots,
    )
    rows.append(stats("after build()"))

    with torch.inference_mode():
        encoded = wrapped.encode(["A small red toy car moves slowly across a wooden table."])
    rows.append(stats("after encode()"))

    # --- dispose exactly as the pipeline does --------------------------------
    wrapped.teardown()
    wrapped.dispose()
    rows.append(stats("after teardown+dispose"))

    del wrapped, builder, encoded
    gc.collect()
    rows.append(stats("after del + gc"))

    cleanup_accelerator_memory()
    rows.append(stats("after cleanup_accelerator_memory"))

    print("\n=== what is still alive ===", flush=True)
    holders = scan_live_tensors()

    # A second dispose pass on nothing should be a no-op; if memory drops again,
    # the first pass missed something reachable only from a different root.
    gc.collect()
    torch.mps.synchronize()
    torch.mps.empty_cache()
    rows.append(stats("after second empty_cache"))

    out = PROJECT_ROOT / "reports" / "retained_tensors.json"
    out.write_text(json.dumps({"rows": rows, "holders": holders}, indent=2) + "\n")
    print(f"\nwrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
