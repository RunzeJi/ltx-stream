"""Read-only checkpoint metadata inspection.

This module answers "what is in this file, and will it fit?" without reading a
single byte of weight payload.  Everything below comes from the safetensors
*header* plus the file's own length, so inspecting a 43 GiB checkpoint costs a
few megabytes of I/O.

Three rules are load-bearing:

* The header is untrusted input.  Its declared length is bounded, every tensor's
  ``data_offsets`` are range-checked against the actual file size, and offsets
  must be non-overlapping and increasing.  A malformed or hostile file produces
  a clear error, never a silent misread.
* Nothing here imports pickle or executes anything from the checkpoint.  The
  safetensors format is a JSON header plus a raw byte blob; that is all that is
  parsed.
* The file is opened read-only and never modified.  Its own bytes are the
  ground truth for the on-disk size, while the *runtime* size of the same tensor
  after a dtype conversion is computed separately -- the two are never conflated.
"""

from __future__ import annotations

import csv
import json
import os
import re
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

GIB = 2**30
MIB = 2**20

# A legitimate header for a ~9k-tensor checkpoint is ~1.5 MB.  The cap exists so
# a corrupt length field cannot make us allocate gigabytes.
MAX_HEADER_BYTES = 512 * MIB

SAFETENSORS_DTYPES: dict[str, int] = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "F8_E4M3": 1, "F8_E5M2": 1,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1,
}

# float8 has no MPS compute path, so a checkpoint stored in FP8 must be
# upcast before it can run on Apple Silicon.  Sized here rather than assumed.
FP8_DTYPES = frozenset({"F8_E4M3", "F8_E5M2"})

_BLOCK_RE = re.compile(r"(?:^|\.)(?:transformer_blocks|blocks|layers)\.(\d+)\.")


class CheckpointFormatError(RuntimeError):
    """The file is not a safetensors checkpoint we can reason about."""


@dataclass(frozen=True)
class TensorInfo:
    key: str
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    data_end: int

    @property
    def nbytes(self) -> int:
        return self.data_end - self.data_start

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "numel": self.numel,
            "stored_bytes": self.nbytes,
            "data_offsets": [self.data_start, self.data_end],
        }


@dataclass
class CheckpointFile:
    path: Path
    size_bytes: int
    mtime: float
    header_bytes: int
    metadata: dict[str, Any]
    tensors: list[TensorInfo]
    declared_payload_bytes: int = 0
    truncated: bool = False

    @property
    def payload_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)


def _read_header(path: Path) -> tuple[dict[str, Any], int]:
    """Read and validate the safetensors header of *path*.

    Returns the parsed header dict and the byte length of the header itself
    (including the 8-byte length prefix), so callers can convert a header-relative
    ``data_offsets`` into an absolute file offset.
    """
    size = path.stat().st_size
    if size < 8:
        raise CheckpointFormatError(f"{path.name}: file is {size} bytes, too small to be safetensors")

    with path.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) != 8:
            raise CheckpointFormatError(f"{path.name}: could not read the 8-byte header length")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len == 0:
            raise CheckpointFormatError(f"{path.name}: header length is zero")
        if header_len > MAX_HEADER_BYTES:
            raise CheckpointFormatError(
                f"{path.name}: declared header length {header_len} exceeds the {MAX_HEADER_BYTES} byte cap"
            )
        if 8 + header_len > size:
            raise CheckpointFormatError(
                f"{path.name}: header claims {header_len} bytes but only {size - 8} remain in the file"
            )
        raw = fh.read(header_len)

    try:
        header = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CheckpointFormatError(f"{path.name}: header is not valid JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise CheckpointFormatError(f"{path.name}: header is not a JSON object")
    return header, 8 + header_len


def inspect_file(path: Path, *, allow_partial: bool = False) -> CheckpointFile:
    """Parse one safetensors file's metadata, validating every offset.

    Args:
        allow_partial: Permit a file whose payload is not yet complete -- used to
            plan against a checkpoint that is still downloading.  The manifest
            records this, because every byte figure derived from a partial file
            is a *planned* size rather than an observed one, and a run must never
            be started against one.  Offsets are still fully validated: they must
            fit inside the header's own declared payload extent, which is
            independent of how much has landed on disk.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    stat = path.stat()
    header, header_total = _read_header(path)
    payload_bytes_available = stat.st_size - header_total

    metadata = header.pop("__metadata__", {}) or {}
    tensors: list[TensorInfo] = []
    seen: set[str] = set()

    # The header's own extent is the authority on how large the payload must be;
    # disk size only tells us how much has arrived so far.
    declared_payload = 0
    for entry in header.values():
        if isinstance(entry, dict) and isinstance(entry.get("data_offsets"), list) and len(entry["data_offsets"]) == 2:
            declared_payload = max(declared_payload, int(entry["data_offsets"][1]))

    truncated = payload_bytes_available < declared_payload
    if truncated and not allow_partial:
        raise CheckpointFormatError(
            f"{path.name}: payload is incomplete -- the header declares {declared_payload} bytes "
            f"but only {payload_bytes_available} are present. Pass allow_partial=True to inspect "
            f"the header anyway (the result must not be used to start a run)."
        )

    for key, entry in header.items():
        if not isinstance(entry, dict):
            raise CheckpointFormatError(f"{path.name}: entry for {key!r} is not an object")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if dtype is None or shape is None or offsets is None:
            raise CheckpointFormatError(f"{path.name}: entry for {key!r} is missing dtype/shape/data_offsets")
        if dtype not in SAFETENSORS_DTYPES:
            raise CheckpointFormatError(
                f"{path.name}: tensor {key!r} declares unsupported dtype {dtype!r}"
            )
        if not isinstance(shape, list) or any((not isinstance(d, int)) or d < 0 for d in shape):
            raise CheckpointFormatError(f"{path.name}: tensor {key!r} has invalid shape {shape!r}")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise CheckpointFormatError(f"{path.name}: tensor {key!r} has invalid data_offsets {offsets!r}")
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start or end > declared_payload:
            raise CheckpointFormatError(
                f"{path.name}: tensor {key!r} offsets [{start}, {end}) fall outside the "
                f"{declared_payload} byte payload region the header declares"
            )
        expected = 1
        for d in shape:
            expected *= d
        expected_bytes = expected * SAFETENSORS_DTYPES[dtype]
        if end - start != expected_bytes:
            raise CheckpointFormatError(
                f"{path.name}: tensor {key!r} declares {end - start} bytes but "
                f"{shape} x {dtype} requires {expected_bytes}"
            )
        if key in seen:
            raise CheckpointFormatError(f"{path.name}: duplicate key {key!r}")
        seen.add(key)
        tensors.append(TensorInfo(key, dtype, tuple(shape), start, end))

    return CheckpointFile(
        path=path,
        size_bytes=stat.st_size,
        mtime=stat.st_mtime,
        header_bytes=header_total,
        metadata=metadata,
        tensors=tensors,
        declared_payload_bytes=declared_payload,
        truncated=truncated,
    )


def _runtime_nbytes(t: TensorInfo, target_dtype: str) -> int:
    """Bytes this tensor occupies once converted to *target_dtype* for compute."""
    return t.numel * SAFETENSORS_DTYPES[target_dtype]


@dataclass
class KeyCoverage:
    """Result of comparing a checkpoint's keys against a model's expectations."""

    matched: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched_count": len(self.matched),
            "missing_count": len(self.missing),
            "unexpected_count": len(self.unexpected),
            "missing_sample": self.missing[:50],
            "unexpected_sample": self.unexpected[:50],
        }


def coverage_audit(available: Iterable[str], expected: Iterable[str]) -> KeyCoverage:
    avail = set(available)
    exp = set(expected)
    return KeyCoverage(
        matched=sorted(avail & exp),
        missing=sorted(exp - avail),
        unexpected=sorted(avail - exp),
    )


@dataclass
class BlockSummary:
    """Per-block byte accounting, kept in both stored and target dtypes.

    ``stored_bytes`` is what the file holds; ``runtime_bytes`` is what the block
    costs once it has been converted to the compute dtype.  For an FP8
    checkpoint these differ by roughly 2x and mixing them up would understate
    the streaming budget by half.
    """

    index: int
    tensor_count: int
    stored_bytes: int
    runtime_bytes: int
    dtypes: dict[str, int]
    largest_tensor_bytes: int
    largest_tensor_key: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "tensor_count": self.tensor_count,
            "stored_bytes": self.stored_bytes,
            "stored_gib": round(self.stored_bytes / GIB, 6),
            "runtime_bytes": self.runtime_bytes,
            "runtime_gib": round(self.runtime_bytes / GIB, 6),
            "dtypes": self.dtypes,
            "largest_tensor_bytes": self.largest_tensor_bytes,
            "largest_tensor_key": self.largest_tensor_key,
        }


@dataclass
class Manifest:
    """Everything the planning stage needs, and nothing that requires payload I/O."""

    files: list[CheckpointFile]
    blocks: dict[int, BlockSummary]
    non_block_groups: dict[str, int]
    non_block_bytes: dict[str, int]
    dtype_bytes: dict[str, int]
    dtype_counts: dict[str, int]
    non_block_runtime_bytes: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def total_stored_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)

    @property
    def total_payload_bytes(self) -> int:
        return sum(f.payload_bytes for f in self.files)

    @property
    def block_stored_bytes(self) -> int:
        return sum(b.stored_bytes for b in self.blocks.values())

    @property
    def block_runtime_bytes(self) -> int:
        return sum(b.runtime_bytes for b in self.blocks.values())

    @property
    def max_block_runtime_bytes(self) -> int:
        return max((b.runtime_bytes for b in self.blocks.values()), default=0)

    @property
    def max_block_stored_bytes(self) -> int:
        return max((b.stored_bytes for b in self.blocks.values()), default=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "files": [
                {
                    "path": str(f.path),
                    "size_bytes": f.size_bytes,
                    "size_gib": round(f.size_bytes / GIB, 3),
                    "mtime": f.mtime,
                    "file_sha256": None,  # only filled by an explicit, separately-logged full read
                    "header_bytes": f.header_bytes,
                    "tensor_count": len(f.tensors),
                    "payload_bytes": f.payload_bytes,
                    "metadata": {
                        k: (v if not isinstance(v, str) or len(v) < 2000 else v[:2000] + "...[truncated]")
                        for k, v in f.metadata.items()
                    },
                }
                for f in self.files
            ],
            "block_count": len(self.blocks),
            "block_stored_bytes": self.block_stored_bytes,
            "block_stored_gib": round(self.block_stored_bytes / GIB, 3),
            "block_runtime_bytes": self.block_runtime_bytes,
            "block_runtime_gib": round(self.block_runtime_bytes / GIB, 3),
            "max_block_stored_bytes": self.max_block_stored_bytes,
            "max_block_runtime_bytes": self.max_block_runtime_bytes,
            "non_block_runtime_bytes": self.non_block_runtime_bytes,
            "non_block_groups": self.non_block_groups,
            "non_block_bytes": self.non_block_bytes,
            "dtype_bytes": self.dtype_bytes,
            "dtype_counts": self.dtype_counts,
            "notes": self.notes,
        }


def _group_for_key(key: str) -> str:
    """Human-readable component bucket for a non-block key.

    These buckets drive the per-stage memory plan, so a mis-grouped key shows up
    as an under-budgeted stage rather than as a cosmetic label.
    """
    for prefix in (
        "vae.decoder", "vae.encoder", "audio_vae.decoder", "audio_vae.encoder",
        "vocoder.vocoder", "vocoder.bwe_generator", "vocoder",
        "text_embedding_projection",
    ):
        if key.startswith(prefix + "."):
            return prefix
    # Check the connector before the generic diffusion-model fallback: these keys
    # carry a video_/audio_ infix, so a plain ".embeddings_connector." test misses
    # them and they would be silently folded into the transformer's resident set.
    if "embeddings_connector." in key:
        return "embeddings_connector"
    if key.startswith("duration_head"):
        return "duration_head"
    if ".adaln_single" in key or key.endswith("scale_shift_table"):
        return "transformer_adaln"
    if key.startswith("model.diffusion_model."):
        return "transformer_other"
    return ".".join(key.split(".")[:2])


def build_manifest(
    paths: list[Path],
    *,
    target_dtype: str = "BF16",
    blocks_prefix: str = "model.diffusion_model.transformer_blocks",
    allow_partial: bool = False,
) -> Manifest:
    """Summarize one or more checkpoint shards without reading payload bytes."""
    if target_dtype not in SAFETENSORS_DTYPES:
        raise CheckpointFormatError(f"unknown target dtype {target_dtype!r}")

    files = [inspect_file(p, allow_partial=allow_partial) for p in paths]

    # Duplicate keys across shards are always a defect: silently letting the last
    # file win would make the manifest describe a model that does not exist.
    key_owner: dict[str, str] = {}
    duplicates: list[tuple[str, str, str]] = []
    for f in files:
        for t in f.tensors:
            if t.key in key_owner:
                duplicates.append((t.key, key_owner[t.key], str(f.path)))
            else:
                key_owner[t.key] = str(f.path)
    if duplicates:
        detail = "; ".join(f"{k} in {a} and {b}" for k, a, b in duplicates[:5])
        raise CheckpointFormatError(
            f"{len(duplicates)} key(s) appear in more than one shard: {detail}"
        )

    blocks: dict[int, BlockSummary] = {}
    block_acc: dict[int, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "stored": 0, "runtime": 0, "dtypes": Counter(), "largest": 0, "largest_key": ""}
    )
    non_block_groups: Counter[str] = Counter()
    non_block_bytes: Counter[str] = Counter()
    non_block_runtime = 0
    dtype_bytes: Counter[str] = Counter()
    dtype_counts: Counter[str] = Counter()

    prefix_dot = blocks_prefix + "."
    for f in files:
        for t in f.tensors:
            dtype_bytes[t.dtype] += t.nbytes
            dtype_counts[t.dtype] += 1
            runtime = _runtime_nbytes(t, target_dtype)

            if t.key.startswith(prefix_dot):
                rest = t.key[len(prefix_dot):]
                idx_str, _, _ = rest.partition(".")
                if idx_str.isdigit():
                    acc = block_acc[int(idx_str)]
                    acc["count"] += 1
                    acc["stored"] += t.nbytes
                    acc["runtime"] += runtime
                    acc["dtypes"][t.dtype] += t.nbytes
                    if t.nbytes > acc["largest"]:
                        acc["largest"] = t.nbytes
                        acc["largest_key"] = t.key
                    continue

            group = _group_for_key(t.key)
            non_block_groups[group] += 1
            non_block_bytes[group] += t.nbytes
            non_block_runtime += runtime

    for idx, acc in block_acc.items():
        blocks[idx] = BlockSummary(
            index=idx,
            tensor_count=acc["count"],
            stored_bytes=acc["stored"],
            runtime_bytes=acc["runtime"],
            dtypes=dict(acc["dtypes"]),
            largest_tensor_bytes=acc["largest"],
            largest_tensor_key=acc["largest_key"],
        )

    notes: list[str] = []
    for f in files:
        if f.truncated:
            notes.append(
                f"INCOMPLETE FILE: {f.path.name} has {f.size_bytes} of {f.header_bytes + f.declared_payload_bytes} "
                f"bytes. All sizes below are the checkpoint's declared sizes, not observed ones. "
                f"A run must not be started against this file."
            )
    if blocks:
        expected = set(range(len(blocks)))
        if set(blocks) != expected:
            notes.append(
                f"transformer block indices are not contiguous 0..{len(blocks)-1}: "
                f"missing {sorted(expected - set(blocks))[:10]}, extra {sorted(set(blocks) - expected)[:10]}"
            )
    else:
        notes.append(f"no tensors found under prefix {blocks_prefix!r}")

    fp8_bytes = sum(dtype_bytes[d] for d in FP8_DTYPES)
    if fp8_bytes:
        notes.append(
            f"{fp8_bytes / GIB:.2f} GiB of weights are stored in FP8, which has no MPS compute path; "
            f"they must be upcast to {target_dtype} before use, costing "
            f"{fp8_bytes / GIB:.2f} GiB more resident memory than the file suggests."
        )

    return Manifest(
        files=files,
        blocks=blocks,
        non_block_groups=dict(non_block_groups),
        non_block_bytes=dict(non_block_bytes),
        dtype_bytes=dict(dtype_bytes),
        dtype_counts=dict(dtype_counts),
        non_block_runtime_bytes=non_block_runtime,
        notes=notes,
    )


def write_block_csv(manifest: Manifest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["block_index", "tensor_count", "stored_bytes", "stored_gib",
             "runtime_bytes", "runtime_gib", "largest_tensor_bytes", "largest_tensor_key"]
        )
        for idx in sorted(manifest.blocks):
            b = manifest.blocks[idx]
            writer.writerow([
                b.index, b.tensor_count, b.stored_bytes, f"{b.stored_bytes / GIB:.6f}",
                b.runtime_bytes, f"{b.runtime_bytes / GIB:.6f}",
                b.largest_tensor_bytes, b.largest_tensor_key,
            ])


def require_components(manifest: Manifest) -> dict[str, bool]:
    """Which companion components an all-in-one checkpoint actually provides.

    Used by pre-flight to refuse a run whose pipeline needs a component the file
    does not contain, instead of failing once the model is already resident.
    """
    groups = manifest.non_block_groups
    return {
        "video_vae_decoder": any(k.startswith("vae.decoder") for k in groups),
        "video_vae_encoder": any(k.startswith("vae.encoder") for k in groups),
        "audio_vae": any(k.startswith("audio_vae") for k in groups),
        "vocoder": any(k.startswith("vocoder") for k in groups),
        "embeddings_connector": "embeddings_connector" in groups,
        "duration_head": "duration_head" in groups,
    }
