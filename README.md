# ltx-stream

Bounded SSD weight-streaming inference for LTX-2.3 distilled on Apple Silicon.
Transformer blocks move through reusable CPU and MPS buffers rather than loading
the entire model into memory. A supervisor records memory and system swap
counters and can stop the worker when available memory falls below a floor.

## Scope and status

- Streams Gemma, both embeddings connectors, and the diffusion transformer.
- Includes a two-stage generation harness with chunked video decoding.
- Synthetic CPU tests compare streamed output with ordinarily loaded weights.
- Historical local runs produced short videos; raw runs and machine records
  are excluded from this source-only distribution. They are not independently
  reproducible evidence in this repository.
- Real-weight block parity on MPS remains unverified. One known disk-read error
  path leaks a device slot and is marked as an expected failure in the tests.
- LTX-2.5, GGUF, INT8 ConvRot, NVFP4 and a pruned VAE are not integrated into
  this project's launcher. The underlying upstream code has broader features;
  their presence does not establish compatibility with this strict profile.

Correctness and measured memory behavior take precedence over speed claims.
The watchdog is a heuristic margin, not a guarantee that macOS never swaps.

## Setup

Requires Apple Silicon macOS, Git, and `uv`. Setup installs into `.venv` by
default and checks out upstream at a pinned revision:

```bash
./tools/setup_env.sh
```

`LTX_VENV_DIR` overrides the environment location. The script does not replace
an existing upstream checkout at another revision or discard incompatible edits.
It applies **only** `patches/0004-complete-working-tree.patch`, the cumulative
patch against `a95ab856bf29407b6b066ede0abe1846050db56c`. Patches 0001–0003
are historical incremental records and must not be applied on top of 0004.

## Models and paths

No weights are included. Obtain the following separately, following each
model's license and access conditions:

```text
models/
  LTX-2.3/
    ltx-2.3-22b-distilled-1.1.safetensors
    ltx-2.3-spatial-upscaler-x2-1.1.safetensors
  gemma-3-12b-it-qat-q4_0-unquantized/
    ...model shards, tokenizer and config files...
```

Tools default to the repository's `models/`. Set `LTX_MODELS_DIR` to use another
location. Download and generation tools also accept `--models-dir`.

The optional resumable downloader writes beneath this configured directory:

```bash
.venv/bin/python tools/download_models.py --only ltx
.venv/bin/python tools/download_models.py --only gemma
```

These downloads are large. Inspect model sizes and available disk space first.

## Generate under supervision

```bash
.venv/bin/python tools/supervise_strict_run.py \
  --run-dir runs/example --floor-gib 4.0 \
  --height 320 --width 512 --num-frames 49 --seed 42 \
  --prompt "A small red toy car moves slowly across a wooden table."
```

The worker uses one CPU slot, one device slot and zero prefetch by default.
One transformer block occupies approximately 0.72 GiB. CPU pool capacity is
`cpu_slots + prefetch_depth`; staging slots do not retain a subset of weights
across denoising passes. More slots do not by themselves establish fewer reads.

Output and telemetry are written to the run directory. Inspect `summary.json`
and its swap verdict even if the process exits successfully: the strict launcher
currently checks worker exit and watchdog state rather than the swap verdict.
The `abort_on_swapout_delta` config flag is not yet enforced. The main CLI's
`generate` and `test-block` commands remain stubs; use the tool above for videos.

`vm_stat` swap counters are system-wide. They do not identify which process
caused paging, and logical weight bytes are not physical SSD-read measurements.
The default 8+3 denoising passes access approximately 380 GiB of transformer
payload logically; the filesystem cache can change physical storage traffic.

## Inspect and test

```bash
export PYTHONPATH=src
.venv/bin/python -m ltx_ssd.cli probe --output reports/environment.json
.venv/bin/python -m ltx_ssd.cli inspect \
  --config configs/mac24g_strict.example.json \
  --checkpoint models/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors \
  --output reports/checkpoint_manifest.json
.venv/bin/python -m pytest -q
```

The example JSON config contains no machine paths. When using the config-driven
supervisor, supply the actual model/component paths before running it.
Diagnostic tools load real models and should be run under the memory supervisor.

## Privacy and publication

`.gitignore` excludes models, environments, upstream checkout, local configs,
credentials, raw measurements, generated media and caches. Runtime reports may
contain absolute paths and host details, so review them before sharing separately.

Before committing or uploading, review the index and run:

```bash
git diff --cached --stat
python3 tools/check_publish.py
```

The checker scans staged content without printing matched values. It is a
heuristic check, not a guarantee that every possible secret has been detected.
See `NOTICE` for upstream attribution and model-distribution boundaries.
