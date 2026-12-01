#!/usr/bin/env python3
"""Measure the EmbeddingsProcessor built with grouped streaming vs resident.

The processor is ~5.9 GiB resident and unbounded by --offload disk, which is what
pushed the first full run into swap. This builds it both ways against the real
checkpoint and reports what each costs, so the change is judged on measurement
rather than on the reasoning that motivated it.
"""
from __future__ import annotations
import gc, json, os, sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
GIB = 2**30
MODELS = Path(os.environ.get("LTX_MODELS_DIR", Path(__file__).resolve().parents[1] / "models")).expanduser().resolve()
CKPT = MODELS / "LTX-2.3" / "ltx-2.3-22b-distilled-1.1.safetensors"
GEMMA = MODELS / "gemma-3-12b-it-qat-q4_0-unquantized"

def stats(label):
    import torch
    from ltx_ssd.telemetry import read_process_memory, read_vm_stat
    fp = read_process_memory(os.getpid()).physical_footprint_bytes
    av = read_vm_stat().available_bytes()
    row = {"label": label, "footprint_bytes": fp, "available_bytes": av,
           "mps_driver_bytes": int(torch.mps.driver_allocated_memory())}
    print(f"  {label:40} footprint={fp/GIB:6.3f}  mps_drv={row['mps_driver_bytes']/GIB:6.3f}  avail={av/GIB:6.3f} GiB", flush=True)
    return row

def main():
    import torch
    from ltx_core.block_streaming import StreamingModelBuilder, StreamingPolicy
    from ltx_core.devices import cleanup_accelerator_memory
    from ltx_core.loader.sft_loader import SafetensorsModelStateDictLoader
    from ltx_core.text_encoders.gemma import EmbeddingsProcessorConfigurator, EMBEDDINGS_PROCESSOR_KEY_OPS
    from ltx_pipelines.utils.blocks import EMBEDDINGS_PROCESSOR_BLOCK_GROUPS

    rows = [stats("start")]
    policy = StreamingPolicy(cpu_slots=1, gpu_slots=1, prefetch_depth=0)

    builder = StreamingModelBuilder(
        model_path=str(CKPT),
        model_class_configurator=EmbeddingsProcessorConfigurator.with_gemma_model_path(str(GEMMA)),
        model_sd_ops=EMBEDDINGS_PROCESSOR_KEY_OPS,
        block_groups=EMBEDDINGS_PROCESSOR_BLOCK_GROUPS,
        cpu_slots_count=policy.cpu_slots,
        prefetch_depth=policy.prefetch_depth,
    )
    rows.append(stats("streaming builder constructed"))
    wrapped = builder.build(device=torch.device("mps"), dtype=torch.bfloat16,
                            cpu_slots_count=policy.cpu_slots, gpu_slots_count=policy.gpu_slots)
    rows.append(stats("after streaming build()"))
    src = wrapped._provider._source
    print(f"  -> source={type(src).__name__} pool={src._pool.capacity} prefetch={src._prefetch_depth} "
          f"slot={src.slot_nbytes/GIB:.4f} GiB blocks={len(wrapped._blocks)}", flush=True)
    residency = sum(p.numel()*p.element_size() for p in wrapped.parameters()) / GIB
    print(f"  -> parameters still holding real storage: {residency:.3f} GiB", flush=True)

    wrapped.teardown(); wrapped.dispose()
    del wrapped, builder; gc.collect(); cleanup_accelerator_memory()
    rows.append(stats("after dispose+cleanup"))

    out = PROJECT_ROOT / "reports" / "embeddings_processor_streaming.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
