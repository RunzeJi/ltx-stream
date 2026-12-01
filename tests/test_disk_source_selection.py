"""Tests that the strict profile really selects disk streaming.

Upstream picks the fully-pinned RAM source whenever
``cpu_slots_count >= number_of_blocks``.  With the strict profile's single CPU
slot that only happens for fixtures with one block -- which is exactly the kind
of fixture a first pass at this test would use.  The model would load, the
assertions would pass, and disk streaming would never have run.

These tests pin that behaviour down in both directions: the guard must reject a
degenerate configuration, and a real builder must actually produce a
``DiskWeightSource``.
"""

from __future__ import annotations

import pytest

from ltx_ssd.config import StreamingConfig
from ltx_ssd.upstream_adapter import (
    StreamingPolicy,
    UpstreamIncompatible,
    assert_disk_source,
    builder_kwargs,
    constructor_kwargs,
    policy_from_config,
    verify_upstream_patch,
)

BLOCKS = 48


class TestPolicy:
    def test_policy_mirrors_config(self) -> None:
        policy = policy_from_config(StreamingConfig())
        assert policy.source == "disk"
        assert policy.cpu_slots == 1
        assert policy.mps_slots == 1
        assert policy.prefetch_depth == 0

    def test_cpu_pool_capacity_includes_prefetch(self) -> None:
        """The pool is cpu_slots + prefetch_depth, not cpu_slots."""
        policy = StreamingPolicy("disk", cpu_slots=1, mps_slots=1, prefetch_depth=2)
        assert policy.cpu_pool_capacity == 3
        assert constructor_kwargs(policy) == {"cpu_slots_count": 1, "prefetch_depth": 2}

    def test_build_kwargs_carry_slot_counts(self) -> None:
        policy = StreamingPolicy("disk", cpu_slots=1, mps_slots=1, prefetch_depth=0)
        assert builder_kwargs(policy) == {"cpu_slots_count": 1, "gpu_slots_count": 1}


class TestDiskSourceAssertion:
    def test_strict_profile_over_48_blocks_is_disk(self) -> None:
        assert_disk_source(policy_from_config(StreamingConfig()), BLOCKS)

    def test_single_block_fixture_is_rejected(self) -> None:
        """The trap: a one-block fixture with the strict profile's single slot.

        Upstream's rule is ``cpu_slots_count >= len(blocks)``, so one slot over
        one block selects the fully-pinned source. This is the shape a first
        attempt at a streaming test naturally reaches for, and it would pass
        without ever touching the disk path.
        """
        with pytest.raises(UpstreamIncompatible, match="RAM source"):
            assert_disk_source(policy_from_config(StreamingConfig()), 1)

    def test_two_blocks_with_one_slot_is_still_disk(self) -> None:
        """One slot over two blocks is below the threshold, so disk is selected."""
        assert_disk_source(policy_from_config(StreamingConfig()), 2)

    def test_equal_slots_and_blocks_is_rejected(self) -> None:
        policy = StreamingPolicy("disk", cpu_slots=4, mps_slots=1, prefetch_depth=0)
        with pytest.raises(UpstreamIncompatible, match="RAM source"):
            assert_disk_source(policy, 4)

    def test_one_fewer_slot_than_blocks_is_accepted(self) -> None:
        policy = StreamingPolicy("disk", cpu_slots=3, mps_slots=1, prefetch_depth=0)
        assert_disk_source(policy, 4)

    def test_non_disk_source_is_rejected(self) -> None:
        policy = StreamingPolicy("ram", cpu_slots=1, mps_slots=1, prefetch_depth=0)
        with pytest.raises(UpstreamIncompatible, match="only implements 'disk'"):
            assert_disk_source(policy, BLOCKS)

    def test_zero_blocks_is_rejected(self) -> None:
        with pytest.raises(UpstreamIncompatible, match="block_count must be positive"):
            assert_disk_source(policy_from_config(StreamingConfig()), 0)


class TestUpstreamPatchPresence:
    def test_pinned_checkout_carries_the_read_ahead_parameter(self) -> None:
        info = verify_upstream_patch()
        assert info["patched"] is True
        assert info["param_default"] is None, "the parameter must default to upstream behaviour"
        assert info["module_default_prefetch_depth"] == 2, "the module constant must be untouched"

    def test_missing_parameter_is_an_error_not_a_warning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An unpatched install must fail loudly, not run with depth 2."""
        import inspect

        from ltx_ssd import upstream_adapter

        class UnpatchedBuilder:
            def __init__(self, model_class_configurator, model_path, cpu_slots_count=None) -> None:  # noqa: ANN001
                pass

        monkeypatch.setattr(upstream_adapter, "verify_upstream_patch", upstream_adapter.verify_upstream_patch)
        # Re-run the real check against a stand-in whose signature lacks the parameter.
        from ltx_core.block_streaming import builder as upstream_builder

        monkeypatch.setattr(upstream_builder, "StreamingModelBuilder", UnpatchedBuilder)
        with pytest.raises(UpstreamIncompatible, match="does not accept prefetch_depth"):
            verify_upstream_patch()
        assert "prefetch_depth" not in inspect.signature(UnpatchedBuilder.__init__).parameters


class TestMpsLimit:
    def test_fraction_is_relative_to_recommended_not_physical(self) -> None:
        from ltx_ssd.memory_plan import mps_fraction

        # 12 GiB against a 17.76 GiB recommended working set.
        fraction = mps_fraction(12 * 2**30, int(17.76 * 2**30))
        assert fraction == pytest.approx(12 / 17.76, rel=1e-3)
        assert fraction < 1.0

    def test_fraction_is_clamped_to_one(self) -> None:
        from ltx_ssd.memory_plan import mps_fraction

        assert mps_fraction(64 * 2**30, 16 * 2**30) == 1.0

    def test_zero_recommended_is_rejected(self) -> None:
        from ltx_ssd.memory_plan import mps_fraction

        with pytest.raises(ValueError, match="must be positive"):
            mps_fraction(1, 0)


class TestRealBuilderSourceSelection:
    """Build a real upstream streaming model over a synthetic checkpoint.

    This is the end-to-end proof that the strict profile produces a
    ``DiskWeightSource`` and not a ``PinnedWeightSource``, exercised through
    upstream's own construction path rather than by re-deriving its branching.
    """

    @staticmethod
    def _make_checkpoint(tmp_path, n_blocks: int = 3, dim: int = 8):  # noqa: ANN001, ANN205
        import torch
        from safetensors.torch import save_file
        from torch import nn

        class Block(nn.Module):
            def __init__(self, dim: int) -> None:
                super().__init__()
                self.linear = nn.Linear(dim, dim, bias=False)

            def forward(self, x):  # noqa: ANN001, ANN202
                return self.linear(x)

        class Tiny(nn.Module):
            """Configured exactly the way upstream's configurator would build it."""

            def __init__(self, dim: int, blocks: int) -> None:
                super().__init__()
                self.transformer_blocks = nn.ModuleList([Block(dim) for _ in range(blocks)])
                self.num_blocks = blocks

            @classmethod
            def from_metadata(cls, metadata: dict) -> Tiny:  # noqa: ANN001
                # Upstream calls this inside `with torch.device("meta")`, so the
                # parameters are created on the meta device for free.
                return cls(dim, n_blocks)

        tensors = {}
        for i in range(n_blocks):
            # Distinct values per block so stale weights could not pass unnoticed.
            tensors[f"model.diffusion_model.transformer_blocks.{i}.linear.weight"] = torch.full(
                (dim, dim), float(i + 1)
            )
        path = tmp_path / "tiny.safetensors"
        save_file(tensors, str(path))
        return Tiny, path, dim, n_blocks

    def test_disk_source_is_selected_for_strict_profile(self, tmp_path) -> None:  # noqa: ANN001
        torch = pytest.importorskip("torch")
        import ltx_core.block_streaming.builder as ub
        from ltx_core.block_streaming.source import DiskWeightSource
        from ltx_core.model.transformer import LTXV_MODEL_COMFY_RENAMING_MAP

        configurator, ckpt, dim, n_blocks = self._make_checkpoint(tmp_path, n_blocks=3)

        builder = ub.StreamingModelBuilder(
            model_class_configurator=configurator,
            model_path=str(ckpt),
            # The same key remapping production uses; without it the
            # "model.diffusion_model." prefix would not be stripped and no block
            # key would match, which is a different failure than the one under test.
            model_sd_ops=LTXV_MODEL_COMFY_RENAMING_MAP,
            blocks_attr="transformer_blocks",
            blocks_prefix="transformer_blocks",
            cpu_slots_count=1,
            prefetch_depth=0,
        )
        # Upstream reads the model config out of checkpoint metadata; the tiny
        # fixture has none, and from_metadata ignores it anyway.
        builder.model_metadata = lambda: {"config": {}}  # type: ignore[method-assign]

        wrapper = builder.build(device=torch.device("cpu"), dtype=torch.bfloat16)
        try:
            source = wrapper._provider._source
            assert isinstance(source, DiskWeightSource), (
                f"expected a DiskWeightSource, got {type(source).__name__}; the strict profile must "
                f"not silently load every block into RAM"
            )
            assert source._prefetch_depth == 0, "the strict profile must not read ahead"
            assert source._pool.capacity == 1, "cpu_slots=1 with prefetch=0 must yield a one-slot pool"
        finally:
            wrapper.teardown()

    def test_upstream_default_still_prefetches_when_not_specified(self, tmp_path) -> None:  # noqa: ANN001
        """The patch must not change behaviour for callers that do not opt in."""
        torch = pytest.importorskip("torch")
        import ltx_core.block_streaming.builder as ub
        from ltx_core.block_streaming.source import DiskWeightSource
        from ltx_core.model.transformer import LTXV_MODEL_COMFY_RENAMING_MAP

        configurator, ckpt, dim, n_blocks = self._make_checkpoint(tmp_path, n_blocks=3)

        builder = ub.StreamingModelBuilder(
            model_class_configurator=configurator,
            model_path=str(ckpt),
            model_sd_ops=LTXV_MODEL_COMFY_RENAMING_MAP,
            blocks_attr="transformer_blocks",
            blocks_prefix="transformer_blocks",
            cpu_slots_count=1,
            # prefetch_depth deliberately omitted
        )
        builder.model_metadata = lambda: {"config": {}}  # type: ignore[method-assign]

        wrapper = builder.build(device=torch.device("cpu"), dtype=torch.bfloat16)
        try:
            source = wrapper._provider._source
            assert isinstance(source, DiskWeightSource)
            assert source._prefetch_depth == 2, "omitting the parameter must keep upstream's depth of 2"
            assert source._pool.capacity == 3, "upstream sizes the pool as cpu_slots + prefetch_depth"
        finally:
            wrapper.teardown()
