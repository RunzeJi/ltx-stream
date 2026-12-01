"""Tests for configuration validation and the memory plan.

Config validation is where unsupported requests are turned into errors instead of
being quietly approximated.  Each rejection below exists because the alternative
is a run whose memory profile nobody has measured being reported as if it had
been.
"""

from __future__ import annotations

import json

import pytest

from ltx_ssd.config import (
    ConfigError,
    MemoryConfig,
    RunConfig,
    StreamingConfig,
    load_config,
    strict_profile_dict,
)
from ltx_ssd.memory_plan import build_plan


def valid_profile() -> dict:
    """The strict profile with a checkpoint set.

    The shipped template deliberately has no checkpoint path -- a config file
    cannot know where a given machine keeps its weights -- so `validate()` is
    expected to reject the bare template. Tests that are about some *other*
    rejection need this so they fail for the reason they are testing rather than
    for the missing path.
    """
    data = strict_profile_dict()
    data["model"]["checkpoint_paths"] = ["/tmp/checkpoint.safetensors"]
    return data


class TestStrictProfile:
    def test_template_requires_a_checkpoint_path(self) -> None:
        """The shipped template has no checkpoint, and says so rather than guessing."""
        with pytest.raises(ConfigError, match="checkpoint_paths is empty"):
            RunConfig.from_dict(strict_profile_dict()).validate()

    def test_profile_with_a_checkpoint_is_valid(self) -> None:
        RunConfig.from_dict(valid_profile()).validate()

    def test_strict_defaults(self) -> None:
        cfg = RunConfig.from_dict(strict_profile_dict())
        assert cfg.streaming.source == "disk"
        assert cfg.streaming.cpu_slots == 1
        assert cfg.streaming.mps_slots == 1
        assert cfg.streaming.prefetch_depth == 0
        assert cfg.streaming.group_blocks == 1
        assert cfg.streaming.cache_full_weights is False
        assert cfg.runtime.allow_cpu_fallback is False
        assert cfg.memory.strict_no_swap is True

    def test_watchdog_floor_default(self) -> None:
        """A heuristic margin, recorded here so a change to it is deliberate."""
        cfg = RunConfig.from_dict(strict_profile_dict())
        assert cfg.memory.watchdog_available_floor_gib == 4.0
        assert cfg.memory.watchdog_floor_bytes == 4 * 2**30


class TestRejections:
    def test_group_blocks_above_one_is_rejected(self) -> None:
        cfg = RunConfig.from_dict(valid_profile())
        cfg.streaming.group_blocks = 2
        with pytest.raises(ConfigError, match="group_blocks"):
            cfg.validate()

    def test_quantization_is_rejected(self) -> None:
        cfg = RunConfig.from_dict(valid_profile())
        cfg.model.quantization = "fp8-cast"
        with pytest.raises(ConfigError, match="quantization"):
            cfg.validate()

    def test_batch_size_above_one_is_rejected(self) -> None:
        cfg = RunConfig.from_dict(valid_profile())
        cfg.generation.batch_size = 2
        with pytest.raises(ConfigError, match="batch_size"):
            cfg.validate()

    def test_cpu_fallback_is_rejected(self) -> None:
        cfg = RunConfig.from_dict(valid_profile())
        cfg.runtime.allow_cpu_fallback = True
        with pytest.raises(ConfigError, match="cpu_fallback"):
            cfg.validate()

    def test_activation_spill_is_rejected(self) -> None:
        cfg = RunConfig.from_dict(valid_profile())
        cfg.runtime.allow_activation_spill = True
        with pytest.raises(ConfigError):
            cfg.validate()

    def test_cache_full_weights_is_rejected(self) -> None:
        cfg = RunConfig.from_dict(valid_profile())
        cfg.streaming.cache_full_weights = True
        with pytest.raises(ConfigError, match="cache_full_weights"):
            cfg.validate()

    def test_concurrent_jobs_above_one_is_rejected(self) -> None:
        cfg = RunConfig.from_dict(valid_profile())
        cfg.runtime.max_concurrent_jobs = 2
        with pytest.raises(ConfigError, match="max_concurrent_jobs"):
            cfg.validate()

    def test_prompt_enhancement_is_rejected(self) -> None:
        cfg = RunConfig.from_dict(valid_profile())
        cfg.generation.enhance_prompt = True
        with pytest.raises(ConfigError, match="enhance_prompt"):
            cfg.validate()

    def test_empty_checkpoints_is_rejected(self) -> None:
        cfg = RunConfig.from_dict(strict_profile_dict())
        with pytest.raises(ConfigError, match="checkpoint_paths is empty"):
            cfg.validate()

    def test_wrong_schema_version_is_rejected(self) -> None:
        data = valid_profile()
        data["schema_version"] = 99
        with pytest.raises(ConfigError, match="schema_version"):
            RunConfig.from_dict(data).validate()

    def test_unknown_top_level_key_is_rejected(self) -> None:
        data = valid_profile()
        data["surprise"] = 1
        with pytest.raises(ConfigError, match="unknown top-level"):
            RunConfig.from_dict(data)

    def test_underscore_keys_are_treated_as_annotations(self) -> None:
        """`resolve` writes its findings into the file; that must stay loadable."""
        data = valid_profile()
        data["_resolved"] = {"block_count": 48}
        RunConfig.from_dict(data).validate()



class TestCliOverride:
    def test_checkpoint_override_is_applied_before_validation(self, tmp_path) -> None:
        """A shipped profile has no checkpoint path; --checkpoint must satisfy it."""
        p = tmp_path / "c.json"
        p.write_text(json.dumps(strict_profile_dict()))
        with pytest.raises(ConfigError):
            load_config(p)
        cfg = load_config(p, checkpoint_paths=["/tmp/fake.safetensors"])
        assert cfg.model.checkpoint_paths == ["/tmp/fake.safetensors"]


class TestPoolCapacity:
    def test_pool_capacity_includes_prefetch(self) -> None:
        assert StreamingConfig(cpu_slots=1, prefetch_depth=0).cpu_pool_capacity == 1
        assert StreamingConfig(cpu_slots=1, prefetch_depth=2).cpu_pool_capacity == 3

    def test_negative_prefetch_is_rejected(self) -> None:
        with pytest.raises(ConfigError, match="prefetch_depth"):
            StreamingConfig(prefetch_depth=-1).validate()

    def test_zero_slots_are_rejected(self) -> None:
        with pytest.raises(ConfigError, match="cpu_slots"):
            StreamingConfig(cpu_slots=0).validate()
        with pytest.raises(ConfigError, match="mps_slots"):
            StreamingConfig(mps_slots=0).validate()


class TestMemoryPlan:
    @staticmethod
    def _manifest(tmp_path, n_blocks: int = 4):  # noqa: ANN001, ANN205
        import torch
        from safetensors.torch import save_file

        from ltx_ssd.checkpoint_inspector import build_manifest

        tensors = {}
        for i in range(n_blocks):
            tensors[f"model.diffusion_model.transformer_blocks.{i}.w"] = torch.zeros(
                256, 256, dtype=torch.bfloat16
            )
        tensors["vae.decoder.w"] = torch.zeros(128, 128, dtype=torch.bfloat16)
        tensors["model.diffusion_model.video_embeddings_connector.w"] = torch.zeros(
            128, 128, dtype=torch.bfloat16
        )
        p = tmp_path / "m.safetensors"
        save_file(tensors, str(p))
        return build_manifest([p])

    def test_slot_is_the_largest_block(self, tmp_path) -> None:
        manifest = self._manifest(tmp_path)
        cfg = RunConfig.from_dict({**strict_profile_dict(), "model": {**strict_profile_dict()["model"],
                                                                     "checkpoint_paths": ["x"]}})
        plan = build_plan(cfg, manifest)
        assert plan.slot_runtime_bytes == manifest.max_block_runtime_bytes
        assert plan.block_count == 4

    def test_cpu_pool_bytes_use_capacity_not_slot_count(self, tmp_path) -> None:
        """cpu_slots + prefetch_depth, not cpu_slots alone."""
        manifest = self._manifest(tmp_path)
        base = strict_profile_dict()
        base["model"]["checkpoint_paths"] = ["x"]
        base["_unused"] = None
        cfg = RunConfig.from_dict({k: v for k, v in base.items() if not k.startswith("_")})
        cfg.streaming.prefetch_depth = 2
        plan = build_plan(cfg, manifest)
        cpu_line = next(line for line in plan.stages["denoising"].lines if line.name == "cpu_weight_slots")
        assert cpu_line.bytes == manifest.max_block_runtime_bytes * 3

    def test_denoising_excludes_the_embeddings_connector(self, tmp_path) -> None:
        manifest = self._manifest(tmp_path)
        base = strict_profile_dict()
        base["model"]["checkpoint_paths"] = ["x"]
        cfg = RunConfig.from_dict(base)
        plan = build_plan(cfg, manifest)
        names = [line.name for line in plan.stages["denoising"].lines]
        assert "embeddings_connector" not in names
        assert "embeddings_connector" in [line.name for line in plan.stages["text_encoding"].lines]

    def test_activations_are_never_assumed_zero(self, tmp_path) -> None:
        manifest = self._manifest(tmp_path)
        base = strict_profile_dict()
        base["model"]["checkpoint_paths"] = ["x"]
        cfg = RunConfig.from_dict(base)
        plan = build_plan(cfg, manifest)
        for stage in plan.stages.values():
            assert stage.unknowns, f"stage {stage.name} claims to be fully accounted for"
        assert plan.verdict == "PROVISIONAL"

    def test_incomplete_checkpoint_rejects_the_plan(self, tmp_path) -> None:
        import torch
        from safetensors.torch import save_file

        from ltx_ssd.checkpoint_inspector import build_manifest

        tensors = {"model.diffusion_model.transformer_blocks.0.w": torch.zeros(2048, dtype=torch.bfloat16)}
        p = tmp_path / "t.safetensors"
        save_file(tensors, str(p))
        data = p.read_bytes()
        p.write_bytes(data[: len(data) - 1024])
        manifest = build_manifest([p], allow_partial=True)
        base = strict_profile_dict()
        base["model"]["checkpoint_paths"] = [str(p)]
        cfg = RunConfig.from_dict(base)
        plan = build_plan(cfg, manifest)
        assert plan.verdict == "REJECT"
        assert any("incomplete" in r for r in plan.rejections)
