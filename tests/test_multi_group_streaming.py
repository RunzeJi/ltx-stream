"""Streaming a model whose blocks live in more than one module list.

The EmbeddingsProcessor is the motivating case: its video and audio connectors
are separate ``nn.ModuleList``s, and each is far too large to hold resident, so
streaming only one of them leaves most of the memory unbounded.

The failure this guards against is quiet.  A global block index has to be
translated back into the owning group's *local* index to build the checkpoint
key; if that translation is off, the reader fetches a different block's weights
and the model still runs, producing plausible output.  Every block here
therefore carries distinct values, and the comparison is bit-exact against a
reference computed the ordinary way.
"""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

pytest.importorskip("ltx_core")

from ltx_core.block_streaming import StreamingModelBuilder  # noqa: E402
from ltx_core.block_streaming.source import DiskWeightSource  # noqa: E402
from ltx_core.block_streaming.utils import BlockGroup, resolve_groups  # noqa: E402

DIM = 16
VIDEO_BLOCKS = 3
AUDIO_BLOCKS = 2
TOTAL = VIDEO_BLOCKS + AUDIO_BLOCKS


class Block(nn.Module):
    def __init__(self, dim: int, tag: float) -> None:
        super().__init__()
        self.tag = tag  # not a parameter; identifies the block in failures
        self.linear = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.linear(x)


class TwoConnectorModel(nn.Module):
    """Mimics the EmbeddingsProcessor's shape: two parallel block lists."""

    def __init__(self, dim: int, n_video: int, n_audio: int) -> None:
        super().__init__()
        self.video_connector = nn.Module()
        self.video_connector.transformer_1d_blocks = nn.ModuleList(
            [Block(dim, float(i + 1)) for i in range(n_video)]
        )
        self.audio_connector = nn.Module()
        self.audio_connector.transformer_1d_blocks = nn.ModuleList(
            [Block(dim, float(100 + i)) for i in range(n_audio)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.video_connector.transformer_1d_blocks:
            x = block(x)
        for block in self.audio_connector.transformer_1d_blocks:
            x = block(x)
        return x

    @classmethod
    def from_metadata(cls, metadata: dict):  # noqa: ANN001, ANN206
        return cls(DIM, VIDEO_BLOCKS, AUDIO_BLOCKS)


GROUPS = (
    BlockGroup("video_connector.transformer_1d_blocks", "video_connector.transformer_1d_blocks"),
    BlockGroup("audio_connector.transformer_1d_blocks", "audio_connector.transformer_1d_blocks"),
)


def make_checkpoint(tmp_path, dim: int = DIM):
    """Distinct weights per block, with values that make a mix-up obvious."""
    g = torch.Generator().manual_seed(7)
    tensors: dict[str, torch.Tensor] = {}
    for i in range(VIDEO_BLOCKS):
        scale = float(i + 1)
        tensors[f"{GROUPS[0].prefix}.{i}.linear.weight"] = (
            torch.randn(dim, dim, generator=g) * 0.1 * scale
        ).to(torch.bfloat16)
        tensors[f"{GROUPS[0].prefix}.{i}.linear.bias"] = torch.full((dim,), scale, dtype=torch.bfloat16)
    for i in range(AUDIO_BLOCKS):
        scale = float(100 + i)
        tensors[f"{GROUPS[1].prefix}.{i}.linear.weight"] = (
            torch.randn(dim, dim, generator=g) * 0.1 * scale
        ).to(torch.bfloat16)
        tensors[f"{GROUPS[1].prefix}.{i}.linear.bias"] = torch.full((dim,), scale, dtype=torch.bfloat16)
    path = tmp_path / "two_connector.safetensors"
    save_file(tensors, str(path))
    return path


def reference_output(ckpt, x: torch.Tensor):
    model = TwoConnectorModel(DIM, VIDEO_BLOCKS, AUDIO_BLOCKS).to(torch.bfloat16)
    model.load_state_dict(load_file(str(ckpt)), strict=True)
    model.eval()
    with torch.inference_mode():
        out = model(x)
    return out.clone()


def build_grouped(ckpt, *, cpu_slots: int = 1, gpu_slots: int = 1, prefetch: int = 0):
    builder = StreamingModelBuilder(
        model_class_configurator=TwoConnectorModel,
        model_path=str(ckpt),
        blocks_attr="",          # deliberately empty: the groups carry the paths
        blocks_prefix="",        # ditto
        block_groups=GROUPS,
        cpu_slots_count=cpu_slots,
        prefetch_depth=prefetch,
    )
    builder.model_metadata = lambda: {"config": {}}  # type: ignore[method-assign]
    return builder, builder.build(
        device=torch.device("cpu"), dtype=torch.bfloat16,
        cpu_slots_count=cpu_slots, gpu_slots_count=gpu_slots,
    )


class TestGroupResolution:
    def test_global_indexing_follows_group_order(self) -> None:
        model = TwoConnectorModel(DIM, VIDEO_BLOCKS, AUDIO_BLOCKS)
        blocks, owner = resolve_groups(model, GROUPS)
        assert len(blocks) == TOTAL
        assert owner[0] == (GROUPS[0], 0)
        assert owner[VIDEO_BLOCKS - 1] == (GROUPS[0], VIDEO_BLOCKS - 1)
        assert owner[VIDEO_BLOCKS] == (GROUPS[1], 0), "the second group must continue the index space"
        assert owner[TOTAL - 1] == (GROUPS[1], AUDIO_BLOCKS - 1)

    def test_blocks_are_the_actual_model_blocks(self) -> None:
        model = TwoConnectorModel(DIM, VIDEO_BLOCKS, AUDIO_BLOCKS)
        blocks, _ = resolve_groups(model, GROUPS)
        assert blocks[0] is model.video_connector.transformer_1d_blocks[0]
        assert blocks[VIDEO_BLOCKS] is model.audio_connector.transformer_1d_blocks[0]

    def test_empty_groups_is_rejected(self) -> None:
        model = TwoConnectorModel(DIM, VIDEO_BLOCKS, AUDIO_BLOCKS)
        with pytest.raises(ValueError, match="at least one group"):
            resolve_groups(model, ())

    def test_missing_attr_is_reported(self) -> None:
        model = TwoConnectorModel(DIM, VIDEO_BLOCKS, AUDIO_BLOCKS)
        with pytest.raises(AttributeError):
            resolve_groups(model, (BlockGroup("nope.blocks", "nope.blocks"),))


class TestGroupedStreaming:
    def test_output_matches_reference_exactly(self, tmp_path) -> None:
        ckpt = make_checkpoint(tmp_path)
        x = torch.randn(2, DIM, dtype=torch.bfloat16)
        expected = reference_output(ckpt, x)

        _builder, wrapper = build_grouped(ckpt)
        try:
            with torch.inference_mode():
                got = wrapper(x)
        finally:
            wrapper.teardown()

        assert torch.equal(got, expected), (
            "grouped streaming diverged from the reference; max abs diff "
            f"{(got.float() - expected.float()).abs().max().item()}"
        )

    def test_every_block_from_both_groups_is_visited(self, tmp_path) -> None:
        """Each group member must be updated with distinct weights and used."""
        ckpt = make_checkpoint(tmp_path)
        _builder, wrapper = build_grouped(ckpt)
        seen: list[int] = []
        try:
            for idx, block in enumerate(wrapper._blocks):
                block.register_forward_pre_hook(lambda _m, _a, i=idx: seen.append(i))
            with torch.inference_mode():
                wrapper(torch.randn(2, DIM, dtype=torch.bfloat16))
        finally:
            wrapper.teardown()
        assert seen == list(range(TOTAL)), f"expected every block in order, saw {seen}"

    def test_weights_come_from_the_right_group(self, tmp_path) -> None:
        """The decisive check: an off-by-one in local indexing is silent otherwise.

        Global block 3 is the first block of the *second* group, whose biases are
        >= 100.  If the reader used the global index as the local one it would
        fetch ``...audio_connector...3`` instead of ``...0`` -- a different block,
        not an error.
        """
        ckpt = make_checkpoint(tmp_path)
        _builder, wrapper = build_grouped(ckpt, gpu_slots=1)
        try:
            # Drive one block at a time so each slot's contents can be inspected
            # while it is resident, before the pool recycles it.
            x = torch.randn(2, DIM, dtype=torch.bfloat16)
            with torch.inference_mode():
                first_audio = wrapper._blocks[VIDEO_BLOCKS]
                first_audio(x)
                bias = first_audio.linear.bias
                assert torch.allclose(bias.float(), torch.full((DIM,), 100.0), atol=0.5), (
                    f"global block {VIDEO_BLOCKS} loaded bias {bias.float()[0].item()}, expected 100.0 "
                    f"(audio group's first block) -- the local index was not applied"
                )
        finally:
            wrapper.teardown()

    def test_repeated_passes_are_stable(self, tmp_path) -> None:
        ckpt = make_checkpoint(tmp_path)
        x = torch.randn(2, DIM, dtype=torch.bfloat16)
        expected = reference_output(ckpt, x)
        _builder, wrapper = build_grouped(ckpt)
        try:
            with torch.inference_mode():
                outputs = [wrapper(x) for _ in range(3)]
        finally:
            wrapper.teardown()
        for i, out in enumerate(outputs):
            assert torch.equal(out, expected), f"pass {i} diverged"

    def test_single_slot_pool_serves_both_groups(self, tmp_path) -> None:
        ckpt = make_checkpoint(tmp_path)
        _builder, wrapper = build_grouped(ckpt, cpu_slots=1, gpu_slots=1, prefetch=0)
        try:
            source = wrapper._provider._source
            assert isinstance(source, DiskWeightSource)
            assert source._pool.capacity == 1
            # The slot must fit the largest block across *both* groups, not just
            # the first one, or the second group's read would overrun the buffer.
            largest_element_count = max(
                wrapper._blocks[i].linear.weight.numel() + wrapper._blocks[i].linear.bias.numel()
                for i in range(TOTAL)
            )
            assert source.slot_nbytes >= largest_element_count * 2, (
                "the pool slot is smaller than a block in one of the groups"
            )
            with torch.inference_mode():
                wrapper(torch.randn(2, DIM, dtype=torch.bfloat16))
        finally:
            wrapper.teardown()


class TestBackwardCompatibility:
    def test_single_group_path_still_uses_blocks_attr(self, tmp_path) -> None:
        """Without block_groups nothing about the old path changes."""
        ckpt = make_checkpoint(tmp_path)
        builder = StreamingModelBuilder(
            model_class_configurator=TwoConnectorModel,
            model_path=str(ckpt),
            blocks_attr="video_connector.transformer_1d_blocks",
            blocks_prefix="video_connector.transformer_1d_blocks",
            cpu_slots_count=1,
            prefetch_depth=0,
        )
        builder.model_metadata = lambda: {"config": {}}  # type: ignore[method-assign]
        wrapper = builder.build(device=torch.device("cpu"), dtype=torch.bfloat16, cpu_slots_count=1, gpu_slots_count=1)
        try:
            source = wrapper._provider._source
            assert source._pool.capacity == 1
            assert len(wrapper._blocks) == VIDEO_BLOCKS, "only the named list should be streamed"
        finally:
            wrapper.teardown()
