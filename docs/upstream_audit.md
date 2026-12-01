> Historical development record. Raw local evidence is excluded from publication.
> For current setup, supported paths and limitations, see [README](../README.md).

# Upstream audit

Everything in this document was read or executed on this machine. Where a claim
comes from running code rather than reading it, that is stated.

## Pinned revision

| | |
|---|---|
| Repository | `https://github.com/Lightricks/LTX-2` |
| Commit | `a95ab856bf29407b6b066ede0abe1846050db56c` |
| Committed | 2026-08-26 13:46:59 +03:00 |
| Subject | `Automated PR - 2026-08-25` |
| Working tree | clean before our patch; one patched file after (below) |
| Local path | `upstream/` (sibling of this project) |

`main` is a moving target. The commit above is the only revision any result in
this repository refers to. `python -m ltx_ssd probe` re-reads it from git and
records it, along with whether the tree is dirty, into `reports/environment.json`.

## Environment actually used

Recorded by `probe` into `reports/environment.json`:

| | |
|---|---|
| Machine | Mac16,11 (Mac mini), Apple M4 Pro, 12 cores |
| Memory | 25,769,803,776 bytes = 24.0 GiB |
| OS | macOS 26.4.1, build 25E253 |
| Page size | 16384 |
| Python | 3.12.11 (venv on the NVMe volume) |
| torch | 2.14.0, MPS available |
| transformers | 5.14.1 |
| safetensors | 0.8.0 |
| mps-sdpa | 0.2.0 (installed) |
| `torch.mps.recommended_max_memory()` | 19,069,665,280 bytes = 17.76 GiB |

`PYTORCH_ENABLE_MPS_FALLBACK` and both MPS watermark variables are **unset**;
the probe records this and warns if any of them appears.

### Why torch 2.14 and not the 2.7 that was already installed

`packages/ltx-core/pyproject.toml` declares `mps-sdpa>=0.2.0` for
`sys_platform == 'darwin' and platform_machine == 'arm64'`, describes it as
"Apple's fused MPSGraph SDPA, the AUTOMATIC attention backend on MPS", and notes
it "Requires torch>=2.11". The resolver therefore forks torch above 2.11 on
macOS. The pre-existing interpreter had torch 2.7.0, which is below that floor.
The project venv was created separately; the user's existing environments were
not modified.

## What upstream already provides

The premise of this project is that upstream's existing disk-streaming path is
reused rather than reimplemented. That was checked file by file.

| Area | File | What it does |
|---|---|---|
| Builder | `block_streaming/builder.py` | `StreamingModelBuilder`; meta-model construction, source selection, pool sizing |
| Disk read | `block_streaming/disk.py` | `DiskTensorReader`, `DiskBlockReader`, `LoraSource` |
| CPU source | `block_streaming/source.py` | `DiskWeightSource`, `PinnedWeightSource` |
| I/O worker | `block_streaming/block_fetcher.py` | `BlockFetcher` background thread, error propagation, drain |
| MPS supply | `block_streaming/provider.py` | `WeightsProvider`, H2D copy, LoRA fusion, LRU eviction |
| Buffer pool | `block_streaming/pool.py`, `utils.py` | pre-allocated slots, heterogeneous layouts, 16-byte alignment |
| Sync | `block_streaming/stream_sync.py` | `MpsStreamSync`, `CudaStreamSync`, `SynchronousStreamSync` |
| Wrapper | `block_streaming/wrapper.py` | pre/post hooks, weight views, `teardown()` |
| Registry | `loader/registry.py` | `ModelRegistry(cache_models=True, cache_weights=False)` is the streaming builder's default |
| Pipeline stages | `ltx-pipelines/src/ltx_pipelines/utils/blocks.py` | `PromptEncoder`, `DiffusionStage`, `VideoUpsampler`, `VideoDecoder`, `AudioDecoder` |
| Distilled pipeline | `ltx_pipelines/distilled.py` | two stages, `DISTILLED_SIGMAS`, `STAGE_2_DISTILLED_SIGMAS` |

Upstream's own documentation for the disk mode, in
`ltx-pipelines/src/ltx_pipelines/utils/types.py:168-170`, states:

> `DISK`: Weights read from disk on demand through a small CPU buffer, then
> streamed to GPU. Every pass re-reads from disk. Lowest memory: ~5 GB RAM +
> ~5 GB VRAM.

This is the mode the project targets. `--offload disk` already exists on the
CLI (`utils/args.py:653-667`), with `OffloadMode` = `none | cpu | disk`
(`utils/types.py:160-175`).

## Three upstream details that decide the design

### 1. The default is not one block

```python
# block_streaming/builder.py
DISK_CPU_SLOTS = 2
_DEFAULT_GPU_SLOTS = 2
_PREFETCH_DEPTH = 2          # line 53
...
cpu_pool = BufferPool(
    slot_nbytes,
    cpu_slots_count + prefetch_depth,   # <- pool capacity, not cpu_slots
    ...
)
```

The disk source's CPU pool holds `cpu_slots + prefetch_depth` slots. At the
defaults that is 4 slots; with our single-slot profile and an unpatched builder
it would still be `1 + 2 = 3`, i.e. 2.16 GiB of pinned CPU for a 0.72 GiB block
instead of 0.72 GiB. `prefetch_depth` was not exposed on the builder at all.

### 2. Source selection is inferred from a slot count

```python
if cpu_slots_count >= len(blocks):
    # fully-pinned RAM source
else:
    # disk source
```

A fixture with one block and the strict profile's one CPU slot lands in the
first branch. The model loads, everything appears to work, and disk streaming
was never exercised. `ltx_ssd.upstream_adapter.assert_disk_source` makes that a
hard error, and `tests/test_disk_source_selection.py` asserts the class of the
source actually produced by a real build, rather than re-deriving the branch.

### 3. Attention is not inspectable by backend name

`stream_sync.py` documents that MPS has no user-facing streams, and
`post_hook` releases a block once its forward has been *enqueued*, not completed
-- on MPS the single implicit queue is what makes that safe.

`torch.nn.attention.sdpa_kernel` is a *preference* context, so entering it
successfully does not prove the named backend ran. Rather than label backends
"available" on that basis, the probe measures the thing that matters:

```
ATTENTION PROBE (heads=32, head_dim=128, seq=16384, cap=3.0 GiB)
  a materialised bf16 score tensor would need 16.00 GiB
  RESULT: COMPLETED, driver_allocated = 1.000 GiB
```

Run under a hard 3 GiB allocator cap, where a materialised score matrix cannot
fit. It completed, so **the MPS attention path does not materialise the
seq x seq score matrix**. This is why the plan treats activations as a bounded
term rather than the dominant risk; it is also why the probe reports a
measurement instead of a backend name.

## The one change made to upstream

`patches/0001-expose-prefetch-depth.patch` -- `patches/` contains the diff,
applied to `upstream/` at the commit above.

| | |
|---|---|
| Files touched | 1 (`block_streaming/builder.py`) |
| Lines | +18 / -2 |
| New parameter | `StreamingModelBuilder(..., prefetch_depth: int \| None = None)` |
| Default | `None` -> falls back to `_PREFETCH_DEPTH`, i.e. previous behaviour |

It exposes the read-ahead depth so the strict profile can set it to 0, and
nothing else. Existing callers see no change: `_PREFETCH_DEPTH` is untouched and
the parameter defaults to `None`. Both directions are covered by tests --
`test_pinned_checkout_carries_the_read_ahead_parameter` and
`test_upstream_default_still_prefetches_when_not_specified`.

`ltx_ssd.upstream_adapter.verify_upstream_patch()` runs before any build and
raises `UpstreamIncompatible` if the installed `ltx_core` lacks the parameter.
An unpatched install would otherwise run with a depth-2 read-ahead and a 3-slot
pool while every figure this project reports described a 1-slot pool.

## What the checkpoint actually contains

Read from the safetensors header only; no weight payload was read.

`ltx-2.3-22b-distilled-1.1.safetensors`, `model_version: 2.3.0`:

| | |
|---|---|
| Declared size | 46,149,345,334 bytes = 42.98 GiB |
| Tensors | 5,947 |
| dtypes | BF16 (5,657), F32 (290) |
| Transformer blocks | 48, each **0.7205 GiB** |
| Block total | 34.582 GiB |
| Non-block total | 8.397 GiB |
| Largest single block | 0.7205 GiB -- this is the streaming slot size |

Non-block components, which drive the per-stage plan:

| GiB | Component |
|---|---|
| 3.755 | `embeddings_connector` (owned by `EmbeddingsProcessor`, **not** the transformer) |
| 2.153 | `text_embedding_projection` |
| 0.758 | `vae.decoder` |
| 0.594 | `vae.encoder` |
| 0.482 | transformer non-block (patchify / proj_out) |
| 0.315 | transformer adaln / scale-shift tables |
| 0.240 | vocoder |
| 0.099 | audio VAE |

Because the embeddings connector belongs to the text-encoding stage, the
denoising stage's resident weight cost is `0.7205 (MPS slot) + 0.7205 (CPU
slot) + 0.482 + 0.315 = 2.237 GiB`, and text encoding is the heaviest weight
stage at 5.909 GiB. Charging the connector to denoising -- the intuitive
reading, since its keys are prefixed `model.diffusion_model.` -- would
overstate denoising by 3.8 GiB.

### A note on FP8, since an FP8 checkpoint was on hand

The user's existing `ltx-2.3-22b-dev-fp8.safetensors` was inspected before this
one was downloaded. Its key layout is identical to the official file
(8,940 keys vs 5,948; the difference is exactly 1,496 x 2 `weight_scale` /
`input_scale` scalar siblings), so it is a legitimate quantization of the same
model rather than a different format.

It is nonetheless not usable on this path, for a measured reason:

```
probe: fp8_storage_on_mps -> RuntimeError: Undefined type Float8_e4m3fn
```

torch 2.14's MPS backend does not support FP8 even as a *storage* dtype, so FP8
weights cannot be carried on the device and must be dequantized on the CPU
first. Upstream's `fp8-cast` policy is the opposite operation (bf16 -> fp8), and
its streaming path is restricted to bf16 or `fp8-cast` fuse rules
(`utils/blocks.py:381-388`). Dequantizing this file is therefore a separate,
explicitly verifiable piece of work rather than a configuration flag, which is
why `model.quantization` is rejected outright in `config.py`.

The FP8 file lived on a USB volume that detached from the machine partway
through this audit, so its figures above come from the header read taken while
it was mounted.

## Deliberately not done

* MLX, exo, RDMA, multi-machine, PyTorch forks, Metal kernel rewrites.
* Disabling swap, `purge`, SIP changes, or `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0`.
* Enabling `PYTORCH_ENABLE_MPS_FALLBACK`. Running unsupported operators on the
  CPU silently would change both the speed and the memory profile being
  measured.
* Loading a full model into CPU RAM and moving it to MPS layer by layer. That
  does not reduce unified-memory pressure; it relocates it.
