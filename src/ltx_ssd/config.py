"""Run configuration: schema, validation and the low-memory profile.

Two properties matter more than convenience here:

* ``null`` in a config file means "resolve this at pre-flight from the actual
  model", never "pass null through to the model".  Resolution happens once and
  is written to ``resolved_config.json`` so a run can be reproduced from what was
  actually used rather than from what was requested.
* Unsupported values fail loudly at load time.  ``group_blocks`` above 1 is a
  real example: the streaming path can express it, this project has not verified
  it, and quietly accepting the number would produce a run whose memory profile
  nobody has measured.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

GIB = 2**30

SCHEMA_VERSION = 1


class ConfigError(ValueError):
    """The configuration is internally inconsistent or unsupported."""


@dataclass
class ModelConfig:
    version: str = "auto"
    variant: str = "distilled"
    checkpoint_paths: list[str] = field(default_factory=list)
    text_encoder_path: str | None = None
    video_vae_path: str | None = None
    audio_vae_path: str | None = None
    spatial_upsampler_path: str | None = None
    loras: list[dict[str, Any]] = field(default_factory=list)
    dtype_policy: Literal["checkpoint", "bfloat16", "float16"] = "checkpoint"
    quantization: str | None = None
    target_dtype: str = "BF16"

    def validate(self) -> None:
        if not self.checkpoint_paths:
            raise ConfigError(
                "model.checkpoint_paths is empty. Pre-flight cannot guess a checkpoint: set it to the "
                "LTX-2.3 safetensors path, or run `inspect` first to see what is available."
            )
        if self.variant not in ("distilled", "dev"):
            raise ConfigError(f"model.variant {self.variant!r} is not one of 'distilled', 'dev'")
        if self.quantization is not None:
            raise ConfigError(
                f"model.quantization={self.quantization!r} is not supported on this path. Block streaming "
                "in this project runs BF16 only; an FP8 checkpoint must be dequantized as a separate, "
                "explicitly verified task rather than requested through this field."
            )
        if self.target_dtype not in ("BF16", "F16"):
            raise ConfigError(f"model.target_dtype {self.target_dtype!r} is not 'BF16' or 'F16'")


@dataclass
class StreamingConfig:
    source: Literal["disk", "ram"] = "disk"
    unit: Literal["transformer_block"] = "transformer_block"
    group_blocks: int = 1
    cpu_slots: int = 1
    mps_slots: int = 1
    prefetch_depth: int = 0
    sync_policy: Literal["conservative", "upstream"] = "conservative"
    cache_full_weights: bool = False

    def validate(self) -> None:
        if self.group_blocks != 1:
            raise ConfigError(
                f"streaming.group_blocks={self.group_blocks} is not implemented. Only 1 is supported: "
                "grouping several blocks per slot changes both the slot size and the reuse barrier, and "
                "this project has not measured that configuration. Refusing rather than implying support."
            )
        if self.cpu_slots < 1:
            raise ConfigError(f"streaming.cpu_slots must be >= 1, got {self.cpu_slots}")
        if self.mps_slots < 1:
            raise ConfigError(f"streaming.mps_slots must be >= 1, got {self.mps_slots}")
        if self.prefetch_depth < 0:
            raise ConfigError(f"streaming.prefetch_depth must be >= 0, got {self.prefetch_depth}")
        if self.unit != "transformer_block":
            raise ConfigError(f"streaming.unit {self.unit!r} is not supported; only 'transformer_block'")
        if self.cache_full_weights:
            raise ConfigError(
                "streaming.cache_full_weights=true contradicts the bounded-working-set goal: it would "
                "let the registry retain full weights. Set it to false."
            )

    @property
    def cpu_pool_capacity(self) -> int:
        """Actual CPU pool slot count, which is *not* ``cpu_slots`` alone.

        Upstream sizes the disk-source pool as ``cpu_slots + prefetch_depth``, so
        the resident CPU bytes are that product times the slot size. Reporting
        ``cpu_slots`` as the pool size would understate pinned memory by the
        prefetch term.
        """
        return self.cpu_slots + self.prefetch_depth


@dataclass
class MemoryConfig:
    working_set_target_gib: float = 16.0
    mps_allocator_limit_gib: float = 12.0
    strict_no_swap: bool = True
    abort_on_swapout_delta: bool = True
    watchdog_enabled: bool = True
    # Trip threshold on *available* memory (free + inactive + speculative +
    # purgeable).  This is a heuristic margin, not a measurement: it is a proxy
    # for "the kernel is about to start paging us out", and it is deliberately
    # conservative rather than tight.  It is NOT the acceptance criterion -- a
    # run passes on the recorded Swapouts delta being zero, and lowering this
    # number does not make a run use less memory.  Measured on this machine, a
    # run that reached 4.7 GiB available had written no swap at all, which is
    # what makes 4.0 defensible rather than merely convenient.
    watchdog_available_floor_gib: float = 4.0
    watchdog_poll_interval_s: float = 1.0
    watchdog_grace_period_s: float = 10.0

    def validate(self) -> None:
        if self.working_set_target_gib <= 0:
            raise ConfigError("memory.working_set_target_gib must be positive")
        if self.mps_allocator_limit_gib <= 0:
            raise ConfigError("memory.mps_allocator_limit_gib must be positive")
        if self.watchdog_available_floor_gib <= 0:
            raise ConfigError("memory.watchdog_available_floor_gib must be positive")
        if self.watchdog_poll_interval_s <= 0:
            raise ConfigError("memory.watchdog_poll_interval_s must be positive")

    @property
    def watchdog_floor_bytes(self) -> int:
        return int(self.watchdog_available_floor_gib * GIB)


@dataclass
class GenerationConfig:
    batch_size: int = 1
    seed: int = 42
    prompt: str = "A small red toy car moves slowly across a wooden table."
    height: int | None = None
    width: int | None = None
    num_frames: int | None = None
    frame_rate: float | None = None
    enhance_prompt: bool = False
    generated_keyframes: int = 0

    def validate(self) -> None:
        if self.batch_size != 1:
            raise ConfigError(
                f"generation.batch_size={self.batch_size} is not supported; this project has only measured "
                "batch size 1, and larger batches multiply the activation peak."
            )
        for name in ("height", "width", "num_frames"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ConfigError(f"generation.{name} must be positive or null, got {value}")
        if self.enhance_prompt:
            raise ConfigError(
                "generation.enhance_prompt=true would load a second text encoder, which changes the memory "
                "plan materially. Not supported in this profile."
            )


@dataclass
class RuntimeConfig:
    compile: bool = False
    allow_cpu_fallback: bool = False
    allow_activation_spill: bool = False
    max_concurrent_jobs: int = 1

    def validate(self) -> None:
        if self.compile:
            raise ConfigError("runtime.compile=true is not supported on this path")
        if self.allow_cpu_fallback:
            raise ConfigError(
                "runtime.allow_cpu_fallback=true is not supported. Silently running unsupported operators "
                "on the CPU would move the model off MPS without saying so; if a specific operator needs a "
                "CPU fallback it must be listed, measured and verified as its own change."
            )
        if self.allow_activation_spill:
            raise ConfigError("runtime.allow_activation_spill=true is not supported in this version")
        if self.max_concurrent_jobs != 1:
            raise ConfigError(
                f"runtime.max_concurrent_jobs={self.max_concurrent_jobs} is not supported; a second "
                "concurrent job would duplicate the resident model."
            )


@dataclass
class MonitoringConfig:
    sample_interval_s: float = 1.0
    events: str = "block_and_stage"
    save_raw_vm_stat: bool = True

    def validate(self) -> None:
        if self.sample_interval_s <= 0:
            raise ConfigError("monitoring.sample_interval_s must be positive")


@dataclass
class RunConfig:
    schema_version: int = SCHEMA_VERSION
    device: str = "mps"
    model: ModelConfig = field(default_factory=ModelConfig)
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ConfigError(
                f"schema_version {self.schema_version} is not supported (expected {SCHEMA_VERSION}); "
                "refusing to guess how to read a config written for a different schema"
            )
        if self.device != "mps":
            raise ConfigError(f"device {self.device!r} is not supported; this project targets 'mps'")
        for section in (self.model, self.streaming, self.memory, self.generation, self.runtime, self.monitoring):
            section.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        known = {f for f in cls.__dataclass_fields__}
        # Keys prefixed with "_" are annotation-only: `resolve` writes what it
        # discovered into the file so a run records the model version and
        # component set it actually resolved, and that record must not make the
        # file unloadable by the worker that consumes it. Any other unknown key
        # is a typo or a schema drift and is still rejected.
        unknown = {k for k in data if k not in known and not k.startswith("_")}
        if unknown:
            raise ConfigError(f"unknown top-level config keys: {sorted(unknown)}")
        return cls(
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            device=data.get("device", "mps"),
            model=ModelConfig(**data.get("model", {})),
            streaming=StreamingConfig(**data.get("streaming", {})),
            memory=MemoryConfig(**data.get("memory", {})),
            generation=GenerationConfig(**data.get("generation", {})),
            runtime=RuntimeConfig(**data.get("runtime", {})),
            monitoring=MonitoringConfig(**data.get("monitoring", {})),
        )


@dataclass
class PreflightResult:
    """Outcome of validating a config against the machine and the checkpoint."""

    ok: bool
    checks: list[dict[str, Any]] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str) -> PreflightResult:
        self.checks.append({"check": name, "ok": ok, "detail": detail})
        if not ok:
            self.ok = False
        return self

    @property
    def failures(self) -> list[dict[str, Any]]:
        return [c for c in self.checks if not c["ok"]]

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "checks": self.checks, "failure_count": len(self.failures)}


def load_config(
    path: Path,
    *,
    checkpoint_paths: list[str] | None = None,
) -> RunConfig:
    """Load and validate a run configuration from JSON.

    Args:
        checkpoint_paths: Command-line checkpoint override.  It is applied
            *before* validation so that a profile shipping with an empty
            ``model.checkpoint_paths`` -- the default, since a config file cannot
            know where a given machine keeps its weights -- can still be used
            with ``--checkpoint`` on the command line.  Validating first and
            overriding afterwards would reject exactly that combination.
    """
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config not found: {path}")
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path}: not valid JSON: {exc}") from exc
    if checkpoint_paths:
        data.setdefault("model", {})["checkpoint_paths"] = list(checkpoint_paths)
    config = RunConfig.from_dict(data)
    config.validate()
    return config


def dump_config(config: RunConfig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config.to_dict(), indent=2) + "\n")


def strict_profile_dict() -> dict[str, Any]:
    """The strict low-memory profile: one block, one slot each, no prefetch."""
    return {
        "schema_version": SCHEMA_VERSION,
        "device": "mps",
        "model": {
            "version": "auto",
            "variant": "distilled",
            "checkpoint_paths": [],
            "text_encoder_path": None,
            "video_vae_path": None,
            "audio_vae_path": None,
            "spatial_upsampler_path": None,
            "loras": [],
            "dtype_policy": "checkpoint",
            "quantization": None,
            "target_dtype": "BF16",
        },
        "streaming": {
            "source": "disk",
            "unit": "transformer_block",
            "group_blocks": 1,
            "cpu_slots": 1,
            "mps_slots": 1,
            "prefetch_depth": 0,
            "sync_policy": "conservative",
            "cache_full_weights": False,
        },
        "memory": {
            "working_set_target_gib": 16.0,
            "mps_allocator_limit_gib": 12.0,
            "strict_no_swap": True,
            "abort_on_swapout_delta": True,
            "watchdog_enabled": True,
            "watchdog_available_floor_gib": 4.0,
            "watchdog_poll_interval_s": 1.0,
            "watchdog_grace_period_s": 10.0,
        },
        "generation": {
            "batch_size": 1,
            "seed": 42,
            "prompt": "A small red toy car moves slowly across a wooden table.",
            "height": None,
            "width": None,
            "num_frames": None,
            "frame_rate": None,
            "enhance_prompt": False,
            "generated_keyframes": 0,
        },
        "runtime": {
            "compile": False,
            "allow_cpu_fallback": False,
            "allow_activation_spill": False,
            "max_concurrent_jobs": 1,
        },
        "monitoring": {"sample_interval_s": 1.0, "events": "block_and_stage", "save_raw_vm_stat": True},
    }
