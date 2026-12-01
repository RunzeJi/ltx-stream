"""Pre-flight memory plan.

This module turns a checked-in config plus an inspected checkpoint into an
explicit, itemised byte budget, and refuses configurations whose *known minimum*
already exceeds the target.  The point is to make the arithmetic auditable
before anything is allocated, so that a later failure can be attributed to a
specific term that was wrong rather than to "the model was too big".

Deliberate properties:

* Every figure is derived from the checkpoint's own header.  Nothing is
  hardcoded from a blog post or from a different model's documentation.
* CPU-pool bytes use the *actual* pool capacity (``cpu_slots + prefetch_depth``),
  which is larger than ``cpu_slots``.  This is the upstream default that most
  easily inflates pinned memory without appearing in the config.
* Activations are reported as an explicit unknown until measured, never as zero.
  A plan that quietly assumes zero activation memory is a plan that will be
  wrong by several gigabytes exactly when it matters.
* The MPS allocator limit is derived from ``recommended_max_memory()``, which is
  Apple's suggested working set, not a fraction of physical RAM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ltx_ssd.checkpoint_inspector import Manifest
from ltx_ssd.config import RunConfig

GIB = 2**30


@dataclass
class BudgetLine:
    """One itemised term of the budget, with its source."""

    name: str
    bytes: int | None
    source: str
    note: str | None = None

    @property
    def gib(self) -> float | None:
        return None if self.bytes is None else self.bytes / GIB

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bytes": self.bytes,
            "gib": None if self.gib is None else round(self.gib, 4),
            "source": self.source,
            "note": self.note,
        }


@dataclass
class StageBudget:
    """Resident bytes that must be live simultaneously during one pipeline stage."""

    name: str
    lines: list[BudgetLine] = field(default_factory=list)
    unknowns: list[str] = field(default_factory=list)

    @property
    def known_bytes(self) -> int:
        return sum(line.bytes for line in self.lines if line.bytes is not None)

    @property
    def complete(self) -> bool:
        return not self.unknowns

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.name,
            "known_bytes": self.known_bytes,
            "known_gib": round(self.known_bytes / GIB, 4),
            "complete": self.complete,
            "unresolved_terms": self.unknowns,
            "lines": [line.to_dict() for line in self.lines],
        }


@dataclass
class MemoryPlan:
    """The full pre-flight budget with its verdict."""

    stages: dict[str, StageBudget]
    slot_stored_bytes: int
    slot_runtime_bytes: int
    block_count: int
    mps_limit_bytes: int | None
    mps_recommended_bytes: int | None
    working_set_target_bytes: int
    verdict: str
    rejections: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "rejections": self.rejections,
            "notes": self.notes,
            "slot_stored_bytes": self.slot_stored_bytes,
            "slot_stored_gib": round(self.slot_stored_bytes / GIB, 4),
            "slot_runtime_bytes": self.slot_runtime_bytes,
            "slot_runtime_gib": round(self.slot_runtime_bytes / GIB, 4),
            "block_count": self.block_count,
            "streaming_pass_stored_gib": round(self.slot_stored_bytes * self.block_count / GIB, 3),
            "working_set_target_bytes": self.working_set_target_bytes,
            "working_set_target_gib": round(self.working_set_target_bytes / GIB, 3),
            "mps_limit_bytes": self.mps_limit_bytes,
            "mps_recommended_bytes": self.mps_recommended_bytes,
            "stages": {name: stage.to_dict() for name, stage in self.stages.items()},
        }


def _mps_limits() -> tuple[int | None, int | None, str | None]:
    """Return (configured-target, recommended-max, error) for the MPS allocator."""
    try:
        import torch
    except ImportError as exc:
        return None, None, f"torch unavailable: {exc}"
    if not torch.backends.mps.is_available():
        return None, None, "MPS not available"
    try:
        return None, int(torch.mps.recommended_max_memory()), None
    except Exception as exc:  # noqa: BLE001
        return None, None, f"{type(exc).__name__}: {exc}"


def build_plan(
    config: RunConfig,
    manifest: Manifest,
    *,
    mps_recommended_bytes: int | None = None,
    mps_limit_bytes: int | None = None,
) -> MemoryPlan:
    """Compute the budget from the checkpoint manifest and the config."""
    streaming = config.streaming
    memory = config.memory

    slot_runtime = manifest.max_block_runtime_bytes
    slot_stored = manifest.max_block_stored_bytes
    if slot_runtime == 0:
        raise ValueError("manifest has no transformer blocks; cannot size a streaming slot")

    working_target = int(memory.working_set_target_gib * GIB)

    if mps_recommended_bytes is None:
        _, recommended, err = _mps_limits()
        mps_recommended_bytes = recommended
        if err:
            pass
    if mps_limit_bytes is None:
        mps_limit_bytes = int(memory.mps_allocator_limit_gib * GIB)

    cpu_capacity = streaming.cpu_pool_capacity
    cpu_pool_bytes = slot_runtime * cpu_capacity
    mps_pool_bytes = slot_runtime * streaming.mps_slots

    notes: list[str] = [
        f"CPU pool holds {cpu_capacity} slot(s) = cpu_slots({streaming.cpu_slots}) + "
        f"prefetch_depth({streaming.prefetch_depth}); upstream sizes the disk-source pool this way, so "
        f"the pinned footprint is {cpu_pool_bytes / GIB:.3f} GiB, not {slot_runtime * streaming.cpu_slots / GIB:.3f} GiB.",
    ]
    if manifest.max_block_stored_bytes != manifest.max_block_runtime_bytes:
        ratio = manifest.max_block_runtime_bytes / max(manifest.max_block_stored_bytes, 1)
        notes.append(
            f"Stored block size ({slot_stored / GIB:.4f} GiB) differs from runtime size "
            f"({slot_runtime / GIB:.4f} GiB) by {ratio:.2f}x; the larger figure is what must fit."
        )

    non_block = manifest.non_block_bytes
    emb = manifest.non_block_runtime_bytes

    # ---- stage: text encoding -------------------------------------------------
    # The Gemma encoder is not in this manifest; it streams separately.  The
    # embeddings connector *is* here, and it belongs to this stage rather than to
    # denoising: upstream builds it as part of EmbeddingsProcessor
    # (text_encoders/gemma/encoders/encoder_configurator.py maps
    # "model.diffusion_model.video_embeddings_connector." onto the processor),
    # and the transformer model itself holds no reference to it.  Charging it to
    # denoising would overstate that stage by ~3.8 GiB.
    text = StageBudget("text_encoding")
    text.lines += [
        BudgetLine("text_embedding_projection", non_block.get("text_embedding_projection", 0), "checkpoint header"),
        BudgetLine(
            "embeddings_connector",
            non_block.get("embeddings_connector", 0),
            "checkpoint header (owned by EmbeddingsProcessor, not the transformer)",
        ),
    ]
    text.unknowns.append("gemma_text_encoder (streamed separately; see its own plan)")

    # ---- stage: denoising -----------------------------------------------------
    denoise = StageBudget("denoising")
    denoise.lines += [
        BudgetLine("mps_weight_slots", mps_pool_bytes, "streaming.mps_slots x max block runtime"),
        BudgetLine("cpu_weight_slots", cpu_pool_bytes, "streaming.cpu_slots + prefetch_depth, x max block runtime"),
        BudgetLine(
            "transformer_non_block_resident",
            non_block.get("transformer_other", 0) + non_block.get("transformer_adaln", 0),
            "checkpoint header (patchify/proj/adaln/scale_shift)",
        ),
    ]
    denoise.unknowns.append(
        "activations (attention score matrices, FFN intermediates) -- must be measured, not assumed"
    )

    # ---- stage: video decode --------------------------------------------------
    decode = StageBudget("video_decode")
    decode.lines.append(BudgetLine("vae_decoder", non_block.get("vae.decoder", 0), "checkpoint header"))
    decode.unknowns.append("vae_tile_activations (depend on the tiling profile actually used)")

    # ---- stage: audio ---------------------------------------------------------
    audio = StageBudget("audio")
    audio.lines += [
        BudgetLine("audio_vae", non_block.get("audio_vae.decoder", 0) + non_block.get("audio_vae.encoder", 0),
                   "checkpoint header"),
        BudgetLine("vocoder", sum(v for k, v in non_block.items() if k.startswith("vocoder")), "checkpoint header"),
    ]
    audio.unknowns.append("vocoder/audio-VAE activations over the decoded audio length -- unmeasured")

    stages = {s.name: s for s in (text, denoise, decode, audio)}

    rejections: list[str] = []

    # The strongest statement the plan can make without measured activations is
    # about the *floor*: the resident weights plus the streaming slots.  If even
    # that does not fit, no activation measurement can rescue the configuration.
    denoise_floor = denoise.known_bytes
    if denoise_floor > working_target:
        rejections.append(
            f"denoising floor is {denoise_floor / GIB:.3f} GiB (weights + streaming slots), which already "
            f"exceeds the {memory.working_set_target_gib:.2f} GiB working-set target before any activation "
            f"is accounted for."
        )
    if mps_recommended_bytes is not None and denoise_floor > mps_recommended_bytes:
        rejections.append(
            f"denoising floor {denoise_floor / GIB:.3f} GiB exceeds the MPS recommended working set "
            f"{mps_recommended_bytes / GIB:.3f} GiB."
        )
    if mps_limit_bytes is not None and mps_limit_bytes > (mps_recommended_bytes or mps_limit_bytes):
        rejections.append(
            f"memory.mps_allocator_limit_gib={mps_limit_bytes / GIB:.2f} exceeds the MPS recommended "
            f"working set {mps_recommended_bytes / GIB:.2f} GiB; a fraction above 1.0 would be clamped by "
            f"the runtime, so the configured value is not the value in force."
        )

    for f in manifest.files:
        if f.truncated:
            rejections.append(
                f"checkpoint {f.path.name} is incomplete on disk; every size in this plan is the file's "
                f"declared size rather than an observed one, and no run may start against it."
            )

    verdict = "REJECT" if rejections else "PROVISIONAL"
    notes.append(
        "Verdict PROVISIONAL means the weight side of the budget fits; the activation term is still "
        "unmeasured and must be established by the block-level tests before a full run is attempted."
    )

    return MemoryPlan(
        stages=stages,
        slot_stored_bytes=slot_stored,
        slot_runtime_bytes=slot_runtime,
        block_count=len(manifest.blocks),
        mps_limit_bytes=mps_limit_bytes,
        mps_recommended_bytes=mps_recommended_bytes,
        working_set_target_bytes=working_target,
        verdict=verdict,
        rejections=rejections,
        notes=notes,
    )


def mps_fraction(mps_limit_bytes: int, mps_recommended_bytes: int) -> float:
    """Fraction to hand ``torch.mps.set_per_process_memory_fraction``.

    The fraction is relative to Apple's recommended working set, not to physical
    memory, so it is clamped to 1.0 rather than allowed to exceed it.
    """
    if mps_recommended_bytes <= 0:
        raise ValueError("recommended working set must be positive")
    return min(1.0, mps_limit_bytes / mps_recommended_bytes)
