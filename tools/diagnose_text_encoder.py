#!/usr/bin/env python3
"""Measure where the text-encoding stage's memory actually goes.

Bounded on purpose: this builds the Gemma streaming encoder, measures at each
boundary, encodes one short prompt, disposes, and measures again.  It does *not*
build the embeddings processor -- that is the step whose ~5.9 GiB resident
allocation pushed the machine into swap, and it is not needed to answer the
question here.

The question is narrow: after the text encoder's context manager exits, which
claimed to run ``teardown()`` + ``dispose()`` + ``cleanup_memory()``, how many of
its bytes actually came back?  The earlier full run showed a 7.22 -> 4.26 GiB
drop, so roughly three gigabytes were retained.

Run under the project supervisor so the watchdog is present.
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
GEMMA = MODELS / "gemma-3-12b-it-qat-q4_0-unquantized"


def footprint() -> int | None:
    from ltx_ssd.telemetry import read_process_memory

    return read_process_memory(os.getpid()).physical_footprint_bytes


def mps_bytes() -> tuple[int, int]:
    import torch

    return (
        int(torch.mps.current_allocated_memory()),
        int(torch.mps.driver_allocated_memory()),
    )


def available() -> int | None:
    from ltx_ssd.telemetry import read_vm_stat

    return read_vm_stat().available_bytes()


def report(label: str, marks: list[dict]) -> None:
    fp = footprint()
    av = available()
    cur, drv = mps_bytes()
    marks.append(
        {"step": label, "footprint_bytes": fp, "available_bytes": av,
         "mps_current_bytes": cur, "mps_driver_bytes": drv}
    )
    print(
        f"  {label:40} footprint={0 if fp is None else fp / GIB:7.3f}  "
        f"avail={0 if av is None else av / GIB:7.3f}  mps_drv={drv / GIB:7.3f} GiB",
        flush=True,
    )


def main() -> int:
    import torch

    from ltx_core.block_streaming import StreamingModelBuilder
    from ltx_core.text_encoders.gemma.encoders.encoder_configurator import (
        GemmaTextEncoderConfigurator,
        get_gemma_ops,
    )
    from ltx_core.text_encoders.gemma.gemma_assets import resolve_gemma_weight_paths
    from ltx_pipelines.utils.blocks import _streaming_model

    marks: list[dict] = []
    print("=== text-encoder memory profile ===", flush=True)
    report("start", marks)

    gemma_sd_ops, gemma_module_ops = get_gemma_ops(str(GEMMA))
    weight_paths = resolve_gemma_weight_paths(str(GEMMA))
    print(f"weight shards: {len(weight_paths)}", flush=True)

    builder = StreamingModelBuilder(
        model_path=weight_paths,
        model_class_configurator=GemmaTextEncoderConfigurator.with_gemma_model_path(str(GEMMA)),
        model_sd_ops=gemma_sd_ops,
        module_ops=gemma_module_ops,
        blocks_attr="model.model.language_model.layers",
        blocks_prefix="model.model.language_model.layers",
        # The strict policy: one block in flight, nothing read ahead.
        cpu_slots_count=1,
        prefetch_depth=0,
    )
    report("builder constructed (no weights yet)", marks)

    # Replicate _streaming_model's body so the teardown sequence can be measured
    # step by step rather than only at the end.
    wrapped = builder.build(device=torch.device("mps"), dtype=torch.bfloat16, cpu_slots_count=1, gpu_slots_count=1)
    report("after build()", marks)

    source = wrapped._provider._source
    print(
        f"  -> source={type(source).__name__} cpu_slots={getattr(source, '_pool').capacity} "
        f"prefetch={source._prefetch_depth} slot={source.slot_nbytes / GIB:.4f} GiB",
        flush=True,
    )

    prompt = "A small red toy car moves slowly across a wooden table."
    encoded = None
    try:
        with torch.inference_mode():
            encoded = wrapped.encode([prompt])
        report("after encode()", marks)
        if encoded:
            hidden_tuple, mask = encoded[0]
            total = sum(t.numel() * t.element_size() for t in hidden_tuple)
            print(
                f"  -> encode() returned {len(hidden_tuple)} hidden-state tensors "
                f"({tuple(hidden_tuple[0].shape)} {hidden_tuple[0].dtype}), "
                f"holding {total / GIB:.3f} GiB; mask {tuple(mask.shape)}",
                flush=True,
            )
    except Exception as exc:  # noqa: BLE001
        print(f"  encode failed: {type(exc).__name__}: {exc}", flush=True)

    # --- the teardown sequence, split so each step's effect is visible ---------
    wrapped.teardown()
    report("after teardown()", marks)

    wrapped.dispose()
    report("after dispose()", marks)

    del wrapped, builder, source
    gc.collect()
    report("after del + gc.collect()", marks)

    from ltx_core.devices import synchronize_device
    from ltx_pipelines.utils.helpers import cleanup_memory

    synchronize_device()
    gc.collect()   # the pool buffers must be unreachable before the allocator is asked to release
    cleanup_memory()
    gc.collect()
    report("after cleanup_memory() + gc", marks)

    # Is the encoder's output holding anything alive?  Free it last so its
    # contribution is separable from the model's.
    if encoded is not None:
        del encoded
        gc.collect()
        report("after releasing encode() output", marks)

    print("\n=== retained bytes attributable to each phase ===", flush=True)
    base = marks[0]["footprint_bytes"] or 0
    prev = None
    for m in marks:
        fp = m["footprint_bytes"] or 0
        delta = "" if prev is None else f"  delta {+(fp - prev) / GIB:+.3f} GiB"
        print(f"  {m['step']:44} {fp / GIB:7.3f} GiB{delta}", flush=True)
        prev = fp
    print(f"\n  net retained vs start: {(prev - base) / GIB:+.3f} GiB", flush=True)

    out = PROJECT_ROOT / "reports" / "diagnose_text_encoder.json"
    out.write_text(json.dumps({"marks": marks, "gemma_path": str(GEMMA)}, indent=2) + "\n")
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
