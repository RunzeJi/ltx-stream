> Historical development record. Raw local evidence is excluded from publication.
> For current setup, supported paths and limitations, see [README](../README.md).

# Progress record

Short entries, one per stage: what changed, what was run, where the evidence is,
what the result was, and what is blocking.  Entries are appended, not rewritten,
so the record shows what was believed at the time.

---

## P0 — environment, versions, upstream audit

**Changed:** created the project venv (torch 2.14.0 + `mps-sdpa` 0.2.0, separate
from the user's existing environments); pinned upstream to
`a95ab856bf29407b6b066ede0abe1846050db56c`; wrote `probe.py`,
`checkpoint_inspector.py`, `memory_plan.py`, `telemetry.py`.

**Run:** `python -m ltx_ssd.cli probe --output reports/environment.json`.

**Evidence:** `reports/environment.json`, `docs/upstream_audit.md`.

**Result:** machine is Mac16,11 / M4 Pro / 25,769,803,776 bytes / macOS 26.4.1.
`torch.mps.recommended_max_memory()` = 17.76 GiB, so the configured 12 GiB
allocator limit is a fraction of 0.6757. `PYTORCH_ENABLE_MPS_FALLBACK` and both
MPS watermark variables are unset.

Two capability findings that changed the plan:

- **MPS has no FP8 support at all** — not even as a storage dtype
  (`RuntimeError: Undefined type Float8_e4m3fn` on torch 2.14). The user's
  existing `ltx-2.3-22b-dev-fp8.safetensors` therefore cannot run on this path
  without an explicit CPU-side dequantization step.
- **The MPS attention path does not materialise the seq x seq score matrix.**
  At heads=32, head_dim=128, seq=16384 a materialised bf16 score tensor needs
  16.00 GiB; the call completes under a hard 3 GiB allocator cap using 1.000 GiB.
  This is why activations are treated as a bounded term rather than the
  dominant risk.

**Blocking:** none.

---

## P1 — checkpoint metadata and budget

**Changed:** checkpoint inspector with bounded, validated header parsing
(header-size cap, offset/arity/shape/dtype validation, cross-shard duplicate
detection, no pickle, read-only); memory plan with itemised per-stage budgets.

**Run:** `inspect` and `plan` against
`ltx-2.3-22b-distilled-1.1.safetensors` (42.98 GiB, `model_version` 2.3.0).

**Evidence:** `reports/checkpoint_manifest.json`, `reports/block_sizes.csv`,
`reports/memory_plan.json`.

**Result:** 48 transformer blocks, **each exactly 0.7205 GiB** — this is the
streaming slot size. Blocks total 34.582 GiB; non-block 8.397 GiB. Resident
weight cost per stage:

| Stage | Known bytes |
|---|---|
| text_encoding | 5.909 GiB |
| denoising | 2.237 GiB |
| video_decode | 0.758 GiB |
| audio | 0.340 GiB |

One correction was made during this stage: the `embeddings_connector`
(3.755 GiB) is owned by `EmbeddingsProcessor`, not the transformer, so it belongs
to text encoding. Charging it to denoising — the intuitive reading, since its
keys are prefixed `model.diffusion_model.` — would have overstated denoising by
3.8 GiB. Verified against
`text_encoders/gemma/encoders/encoder_configurator.py`, which maps those keys
onto the processor.

**Blocking:** none.

---

## P2 — telemetry, guard, watchdog, supervisor

**Changed:** `telemetry.py` (vm_stat with the page size read from the tool's
header; swap metrics; RSS and `phys_footprint` via two paths; MPS counters;
JSONL run logs), `memory_guard.py` (budget guard and `SwapWatchdog`),
`runner.py` (supervisor), `report.py` (per-scope validation).

**Run:** `python -m pytest tests/` — **118 tests**.

**Evidence:** `tests/`, `reports/pytest.log`.

**Result:** three defects were found by testing rather than by review:

1. `while _process_alive(pid)` after SIGKILL looped forever. An unreaped child
   stays in the process table as a zombie, where `os.kill(pid, 0)` keeps
   succeeding — so the watchdog hung on exactly the path it exists to make
   reliable. Fixed with a bounded confirmation and a zombie-aware liveness
   check, and covered by a test.
2. The reported swap delta used `end - start`, so a run whose counter rose and
   was reset mid-run reported `delta_pages: 0` beside `status: FAIL`. The delta
   is now measured against the peak observed over the interval.
3. `MemoryGuard` treated an unmeasurable checkpoint as failing, which is correct
   (fail closed), but the tests had asserted it passed. The tests were wrong.

The `phys_footprint` reader needed two corrections, both established by
measurement rather than assumption: `sizeof(task_vm_info_data_t)` is 372, not the
416 the first ctypes struct produced (ctypes pads to the largest member's
alignment, and the kernel rejected the call); and `task_info` takes a *task
port*, so self-inspection uses `mach_task_self_` while other processes go
through `/usr/bin/footprint`, since `task_for_pid` returns `KERN_FAILURE` for an
ordinary child. Cross-checked against `footprint(1)`: 326.0 MiB measured,
326 MB reported.

The watchdog is verified to actually terminate a live process, with the real
CLI, and to signal only the process it supervises.

**Blocking:** none.

---

## P3 — bounded streaming over the real weights

**Changed:** `worker.py` (`verify` and `load` stages), `upstream_adapter.py`,
`patches/0001-expose-prefetch-depth.patch`.

**Run:** `python -m ltx_ssd.worker --stage load` over the real 42.98 GiB
checkpoint.

**Evidence:** `reports/load_stdout.log`, `runs/smoke/worker_events.jsonl`.

**Result:** upstream's `StreamingModelBuilder` built the real model with the
strict policy:

| | |
|---|---|
| Source selected | `DiskWeightSource` |
| CPU pool slots / prefetch | 1 / 0 |
| Slot | 773,390,720 bytes = 0.7203 GiB |
| Expected CPU pool bytes | 773,390,720 — one slot, not three |
| MPS driver allocated | 1.539 GiB |
| Process footprint | 1.077 GiB |
| Meta-model delta | 14.7 MiB |
| Swapouts / Swapins | 0 → 0 |

The meta-model delta is the check that lazy construction is genuinely lazy: a
builder that had materialised weights before streaming them would show tens of
gigabytes here.

The one upstream change is 18 added and 2 removed lines in a single file, and
both directions are tested: the strict profile gets depth 0 and a one-slot pool,
and omitting the parameter still gives upstream's depth 2 and a three-slot pool.

**Blocking:** none.

---

## P4–P6 — not started

`test-block` and `generate` are declared in the CLI and report that they are
unimplemented rather than doing something smaller and calling it success. No
video has been produced and no end-to-end zero-swapout claim is made.

The pieces that remain: a synthetic-fixture streaming/reference correctness
test; wiring the two-stage distilled pipeline (which needs the spatial upsampler,
already downloaded); the Gemma text encoder (downloading); VAE decode with
bounded frame iteration.

---

## External events

- The USB volume holding the user's pre-existing
  `ltx-2.3-22b-dev-fp8.safetensors` detached from the machine partway through
  P0. Nothing in this project wrote to that volume; the header read taken while
  it was mounted is what the audit reports. The file's own figures are unaffected.
- Downloads were redirected to the configured model storage directory, which is a PCIe-attached
  NVMe device rather than the USB enclosure originally used. Weights are re-read
  on every denoising pass, so the transport matters for this workload.

---

## P5 — first end-to-end attempt, and what it revealed

**Run:** upstream's own `ltx_pipelines.distilled` CLI under this project's
supervisor, `--offload disk`, 320x512, 49 frames (2.04 s), seed 42.

**Evidence:** `runs/video-001/` (events, memory, raw vm_stat, watchdog log,
worker stderr), `reports/video_run.log`.

**Result: FAIL, no video, watchdog tripped.**

| | |
|---|---|
| Watchdog | tripped at 3.46 GiB available, killed the worker |
| `vm_stat` Swapouts | 0 -> 16 pages (256 KiB) |
| Peak process footprint | 12.00 GiB |
| MPS allocator | **0.00 GiB throughout — the failure was entirely CPU-side** |

The machine has 24 GiB physical but only ~14.4 GiB available (3.3 GiB wired,
3.9 GiB active before anything runs), so the working budget is ~14 GiB, not 24.

The run died while building the **EmbeddingsProcessor**. `blocks.py:753` builds
it with a plain (non-streaming) `Builder`, so `--offload disk` does not bound it
at all: ~5.9 GiB resident (video connector 3.0, audio connector 0.75, text
projection 2.15).

### Text-encoder memory profile, measured

`tools/diagnose_text_encoder.py`, run under the watchdog:

| step | footprint | mps driver |
|---|---|---|
| start | 0.35 GiB | 0.00 |
| after `build()` | 3.48 | 3.51 |
| after `encode()` | 7.20 | 4.55 |
| after `teardown()` | 7.19 | 4.55 |
| after `dispose()` | 4.53 | 1.89 |
| after `cleanup_memory()` | 3.23 | 1.04 |

`teardown()` releases ~10 MB and no device memory. `dispose()` is what actually
frees the weights (2.66 GiB). The buffer pools are released only when the
wrapper's reference chain is collected — `WeightsProvider.cleanup()` returned
slots to the free list but kept the pool, and the free list holds the views that
keep the allocation alive.

### Patch 0002, and what it bought

`patches/0002-release-pools-and-bound-text-encoder.patch` (227 lines, 6 files):

- `StreamingPolicy` in ltx-core (`cpu_slots` / `gpu_slots` / `prefetch_depth`)
- `BufferPool.free()`, called from `WeightsProvider.cleanup()` and
  `DiskWeightSource.cleanup()` so pools are released at teardown rather than at
  some later GC
- `_streaming_model` takes an optional policy and passes the slot counts through
- `PromptEncoder` takes the same policy and uses it for the streamed text encoder

Re-measured with the strict policy (1 slot, no read-ahead):

| | before | after |
|---|---|---|
| peak at `encode()` | 7.20 GiB | **5.98 GiB** |
| available at that peak | 6.04 GiB | **6.42 GiB** |

**A 1.22 GiB reduction, from the pool sizing.** The `_pool.free()` change is
correct but showed no measurable benefit on its own — the explicit release is
defensive, not a win, and is recorded as such rather than credited.

### Not sufficient

The fix does not make the pipeline fit. The EmbeddingsProcessor's ~5.9 GiB is
still unbounded, so the projected peak is ~11 GiB against ~14.4 GiB available —
under the 5 GiB floor, and the run would trip the watchdog again. Bounding that
component is the remaining work.

### The real blocker: a retained autograd graph

Every strict run up to `video-009` died during **pipeline construction or the
first streamed component**, with the footprint climbing ~1 GiB/s without
plateau. Two measurements separated the plausible causes:

| hypothesis | measurement | verdict |
|---|---|---|
| pool slots never returned | `cache=1 free=0 cap=1` held for 23 blocks | **ruled out** |
| `carve_buffer` copying | it only builds views (utils.py:205) | **ruled out** |
| the fetch path allocating | `in_get=+0.000` on every call | **ruled out** |
| retained activations per layer | +0.348 GiB **between** calls, exactly | **confirmed** |

`tools/run_strict_pipeline.py` constructs `DistilledPipeline` directly instead of
going through the CLI. `@torch.inference_mode()` sits on `main()` in
`distilled.py:324` — the CLI entry point — so a directly-constructed pipeline
never inherits it and runs **with grad enabled**. Every streamed Gemma layer
retained ~0.348 GiB of graph-pinned activations; at 48 layers that is ~16.7 GiB,
which is what the watchdog was actually tripping on.

Fixed by wrapping the call in `torch.inference_mode()` in the worker. Measured
effect on `torch.mps.current_allocated_memory()`:

| block fetched | before fix | after fix |
|---|---|---|
| 2 | 0.780 GiB | 0.449 GiB |
| 8 | 2.867 GiB | 0.543 GiB |
| 24 | ~8.0 GiB (linear, unbounded) | 0.793 GiB |

`mps driver` went from +1 GiB per three blocks to flat at 3.677 GiB.

This was a defect in this project's harness, not upstream: the upstream CLI is
correct, and only the direct-construction path was exposed.

**Lesson recorded:** the 13 GiB "peak" reported for `video-004`/`video-005` was
this leak, not a structural requirement of the model. Earlier conclusions that
the machine could not fit the pipeline were drawn from leaked memory and are
superseded.

### End-to-end result

`runs/video-010`, 320x512, 49 frames, `--floor-gib 4.0`:

| | video-005 (leak) | video-010 (fixed) |
|---|---|---|
| Peak process footprint | 13.000 GiB | **3.973 GiB** |
| Minimum available | 3.958 GiB (tripped) | **6.105 GiB** |
| Watchdog | tripped | **never tripped** |
| `vm_stat` Swapouts delta | 0 | **0 (PASS)** |
| Pipeline | died building Gemma layer ~23 | **`generated 49 frames`** |

Stage 1 and stage 2 denoising, the spatial upsample and both VAE decodes all
completed. The transformer streamed 592 block fetches at a flat
`mps_cur = 0.789 GiB` — one 0.720 GiB slot plus overhead, which is the bounded
working set the design called for.

The run then failed in `encode_video()`:

```
RuntimeError: Inference tensors cannot be saved for backward.
```

That is a consequence of the fix, not a new fault: `result.video` is an inference
tensor, and calling `encode_video` *outside* the block re-enables grad. Encoding
now runs inside the same `torch.inference_mode()` block.

**Context for the earlier failures:** three runs (`video-002/003/004`) and the
4 GiB floor change were spent tuning a watchdog against a leak, and the floor
was never the binding constraint. The measurement that actually located it was
sampling the call stack at each new footprint high-water mark
(`tools/run_strict_pipeline.py`, `LTX_STACK_SAMPLER=1`) — the footprint trace
alone could not distinguish "needs more memory" from "leaks memory", and those
call for opposite responses.

### First video produced — `runs/video-011`

![frames](video-011-frames.png)

h264, 512x320, 24 fps, **49 frames (2.04 s)**, plus AAC audio (2.01 s,
96 frames). The clip shows the prompted scene — a red toy car crossing a wooden
table — with coherent motion across the 2 seconds.

| | |
|---|---|
| Exit code | 0 |
| Watchdog | never tripped |
| Peak footprint | 4.096 GiB |
| Minimum available | **5.777 GiB** — never near the 4 GiB floor |
| `vm_stat` Swapouts delta | **16 pages (256 KiB) — FAILS the criterion** |

**The acceptance criterion is not met by this run.** `Swapouts` moved 0 -> 16
during the run, and the criterion is a delta of exactly zero.

The evidence says it was not pressure from this workload: the increment happened
at `t_rel = 109.4 s` when **available was 7.42 GiB**, the process peaked at
4.096 GiB, and the run's own minimum available was 5.777 GiB. A workload that
never came within 1.7 GiB of its floor did not force 256 KiB of paging. macOS
also performs proactive paging of its own. But "probably a system process" is an
explanation, not a measurement, and the criterion is stated as a raw delta —
so `video-011` is recorded as a failure and a re-run is the arbiter.

### `runs/video-012` — PASS

Same workload, same seed, no monitors or background jobs of mine attached.

| | |
|---|---|
| Exit code | 0 |
| Watchdog | never tripped |
| Peak footprint | 4.020 GiB |
| Minimum available | 5.464 GiB |
| **`vm_stat` Swapouts** | **16 -> 16, delta 0 across all 405 samples — PASS** |
| Output | `out.mp4`, 157,985 bytes |

The counter did not move once in 405 one-second samples: the swap in
`video-011` was not caused by this workload. Both runs produced **byte-identical**
output (`sha256 fe47c88f…`), so the result is deterministic at seed 42.

**Careful reading of the criterion:** it is a *system-wide* `vm_stat` delta, not
a per-process one, so it also counts paging done by anything else on the machine.
That makes it a demanding test — and the reason `video-011` failed it while
running an identical workload. The per-process signal that the workload itself
stayed clear of the edge is the minimum-available figure: 5.46 GiB against a
4 GiB floor, with the process never exceeding 4.02 GiB of footprint.

### Stability matrix — `reports/stability_matrix.json`

![matrix](stability-matrix-frames.png)

Three runs, sequential, each through the same supervisor and floor as the
validated run. `tools/stability_matrix.py`.

| case | size | frames | output | swap | peak | min avail | wall |
|---|---|---|---|---|---|---|---|
| `long-97` | 512x320 | 97 (4.04 s) | 219,513 B | PASS, delta 0 | 7.23 GiB | 5.64 GiB | 454 s |
| `long-145` | 512x320 | 145 (6.04 s) | 940,755 B | PASS, delta 0 | 7.22 GiB | 5.63 GiB | 474 s |
| `portrait-97` | 320x512 | 97 (4.04 s) | 271,911 B | PASS, delta 0 | 7.82 GiB | 5.63 GiB | 456 s |

**3/3 passed; `Swapouts` delta was 0 in every run.**

Two findings worth keeping:

- **Memory plateaus with length.** 97 and 145 frames both peak at ~7.2 GiB, and
  wall time rose only 4% for 50% more frames. The 49 -> 97 step (4.02 -> 7.23
  GiB) is a one-time cost, not a trend: the VAE decode is tiled, so the working
  set is set by the largest chunk rather than by total frame count. This is the
  property the design was for, now measured rather than assumed.
- **Wall time is streaming-bound, not compute-bound.** 49 -> 145 frames (3x the
  output) is 430 s -> 474 s, because the cost is dominated by the fixed
  11 denoising steps x 48 streamed blocks, not by frame count.

Portrait costs ~0.6 GiB more than landscape at the same pixel count and frame
count (7.82 vs 7.23 GiB). The cause was not investigated; the tiling geometry
differs with aspect ratio and would be the place to look. Recorded as an
observation, not an explanation.

### Resolution sweep

All at 97 frames, same prompt, same supervisor and floor.

| resolution | pixels | peak | min avail | swap | output |
|---|---|---|---|---|---|
| 320x512 | 163,840 (1.0x) | 7.23 GiB | 5.64 GiB | PASS, delta 0 | 219,513 B |
| 640x384 | 245,760 (1.5x) | 7.22 GiB | 5.57 GiB | PASS, delta 0 | 332,113 B |
| 1024x576 (16:9) | 589,824 (3.6x) | 7.94 GiB | 5.26 GiB | **FAIL, 728 pages** | 714,266 B |

**640x384 is the safe step up.** It produced a valid 640x384 clip at a peak
identical to 320x512 — the 1.5x pixel increase cost nothing measurable.

**1024x576 is the boundary, and it fails the hard rule.** It ran to completion
and produced a valid 16:9 clip, but wrote 728 pages (11.6 MB) to swap. The
increment landed at `t_rel = 319.7 s` with **7.117 GiB still available** — it is
not a memory-exhaustion event, and the watchdog never came close to tripping
(minimum available 5.26 GiB against a 4 GiB floor).

Whether that is reproducible is **not known**. `video-011` and `video-012` were
the identical workload and recorded 16 pages and 0 pages respectively, so this
criterion has real run-to-run variance and a single observation does not
establish a boundary. A retry was started and then cancelled before it reached
`t = 319 s`, so it produced no evidence either way, and its directory was
removed rather than left as a misleading "PASS".

**Reading of the three results together:** peak footprint is far less sensitive
to resolution than expected (1.5x pixels: no change; 3.6x pixels: +0.7 GiB) and
is dominated by something structural. The swap outcome is not explained by the
peak at all — the only run that swapped had 7.1 GiB available when it did.

### Upstream defect found

`WeightsProvider.get` acquires the GPU pool slot before calling
`DiskWeightSource.get(idx)`, which can raise, and never returns the slot on that
path. One failed read permanently shortens the pool and the run cannot recover —
a realistic event for a workload that re-reads 168 GiB per video. Pinned by
`test_gpu_slot_is_not_leaked_by_a_read_error` as a strict `xfail`, so a fix
upstream will be noticed rather than silently absorbed.
