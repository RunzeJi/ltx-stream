"""Streaming vs reference correctness on a synthetic model (stage P4).

The point of this test is that a streamed block must produce *bit-identical*
output to the same block evaluated with its weights loaded normally.  Two
properties make it meaningful rather than decorative:

* **Every block holds different values.**  If they did not, a stale buffer, a
  mis-indexed slot or an off-by-one in the reuse barrier would all produce the
  correct answer, and the test would pass on a broken implementation.
* **The reference is computed and released first.**  On a 24 GiB machine the
  reference and the streamed model cannot be held at once, so the comparison is
  against a saved result, not a simultaneously-resident twin.

Multi-pass traversal is included because the interesting failure mode of a slot
pool is not the first pass -- it is the second, when a slot is recycled before
the compute that read it has finished.
"""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

pytest.importorskip("ltx_core")

from ltx_core.block_streaming import StreamingModelBuilder  # noqa: E402
from ltx_core.block_streaming.source import DiskWeightSource  # noqa: E402
from ltx_core.model.transformer import LTXV_MODEL_COMFY_RENAMING_MAP  # noqa: E402

DIM = 16
N_BLOCKS = 5


class Block(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # A residual so block order and weight identity both affect the output.
        return x + self.linear(x)


class TinyStack(nn.Module):
    def __init__(self, dim: int, blocks: int) -> None:
        super().__init__()
        self.transformer_blocks = nn.ModuleList([Block(dim) for _ in range(blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.transformer_blocks:
            x = block(x)
        return x


def make_checkpoint(tmp_path, n_blocks: int = N_BLOCKS, dim: int = DIM, seed: int = 0):
    """A checkpoint whose every block is distinguishable from every other."""
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for i in range(n_blocks):
        # Scale by (i+1) so a block read from the wrong slot is visibly wrong,
        # not merely slightly off.
        tensors[f"model.diffusion_model.transformer_blocks.{i}.linear.weight"] = (
            torch.randn(dim, dim, generator=g, dtype=torch.float32) * 0.1 * (i + 1)
        ).to(torch.bfloat16)
        tensors[f"model.diffusion_model.transformer_blocks.{i}.linear.bias"] = (
            torch.full((dim,), float(i + 1) * 0.5, dtype=torch.float32)
        ).to(torch.bfloat16)
    path = tmp_path / "stack.safetensors"
    save_file(tensors, str(path))
    return path


def reference_output(ckpt_path, x: torch.Tensor, n_blocks: int = N_BLOCKS, dim: int = DIM):
    """Evaluate the stack with weights loaded the ordinary way, then release it.

    The model is built and run inside this function so the caller never holds a
    second copy alongside the streamed one.

    The model is cast to bfloat16 *before* the state dict is loaded.  A default
    float32 model would silently upcast the checkpoint on load and then compute
    in float32, which is not the configuration being compared: the streamed path
    runs in bfloat16, and comparing against a float32 reference would either
    fail on a dtype mismatch or measure the wrong quantity.
    """
    from safetensors.torch import load_file

    sd = load_file(str(ckpt_path))
    model = TinyStack(dim, n_blocks).to(torch.bfloat16)
    model.load_state_dict(
        {
            k.replace("model.diffusion_model.", ""): v
            for k, v in sd.items()
        },
        strict=True,
    )
    model.eval()
    assert next(model.parameters()).dtype == torch.bfloat16
    with torch.inference_mode():
        out = model(x)
    return out.clone()


def build_streamed(ckpt_path, *, cpu_slots: int = 1, gpu_slots: int = 1, prefetch: int = 0, n_blocks: int = N_BLOCKS, dim: int = DIM):
    class Configurator:
        @classmethod
        def from_metadata(cls, metadata: dict):  # noqa: ANN001
            # Upstream builds this inside `with torch.device("meta")`.
            return TinyStack(dim, n_blocks)

    builder = StreamingModelBuilder(
        model_class_configurator=Configurator,
        model_path=str(ckpt_path),
        model_sd_ops=LTXV_MODEL_COMFY_RENAMING_MAP,
        blocks_attr="transformer_blocks",
        blocks_prefix="transformer_blocks",
        cpu_slots_count=cpu_slots,
        prefetch_depth=prefetch,
    )
    builder.model_metadata = lambda: {"config": {}}  # type: ignore[method-assign]
    return builder, builder.build(device=torch.device("cpu"), dtype=torch.bfloat16, cpu_slots_count=cpu_slots, gpu_slots_count=gpu_slots)


class TestStreamingMatchesReference:
    def test_single_pass_is_bit_identical(self, tmp_path) -> None:
        ckpt = make_checkpoint(tmp_path)
        x = torch.randn(2, DIM, dtype=torch.bfloat16)

        expected = reference_output(ckpt, x)

        builder, wrapper = build_streamed(ckpt)
        try:
            with torch.inference_mode():
                got = wrapper(x)
        finally:
            wrapper.teardown()

        assert got.shape == expected.shape
        assert torch.equal(got, expected), (
            f"streamed output differs from reference; max abs diff "
            f"{(got.float() - expected.float()).abs().max().item()}"
        )

    def test_repeated_passes_are_stable(self, tmp_path) -> None:
        """The second pass is where a premature slot reuse shows up."""
        ckpt = make_checkpoint(tmp_path)
        x = torch.randn(2, DIM, dtype=torch.bfloat16)
        expected = reference_output(ckpt, x)

        builder, wrapper = build_streamed(ckpt)
        try:
            with torch.inference_mode():
                outputs = [wrapper(x) for _ in range(4)]
        finally:
            wrapper.teardown()

        for i, out in enumerate(outputs):
            assert torch.equal(out, expected), f"pass {i} diverged from the reference"
        # Each pass must produce an identical result, not merely a correct one.
        for i in range(1, len(outputs)):
            assert torch.equal(outputs[i], outputs[0]), f"pass {i} differs from pass 0"

    def test_distinct_weights_are_actually_distinct(self, tmp_path) -> None:
        """Guard the guard: identical blocks would make the tests above vacuous."""
        from safetensors.torch import load_file

        sd = load_file(str(make_checkpoint(tmp_path)))
        w0 = sd["model.diffusion_model.transformer_blocks.0.linear.weight"]
        w1 = sd["model.diffusion_model.transformer_blocks.1.linear.weight"]
        assert not torch.equal(w0, w1), "the fixture must give each block different weights"


class TestSourceAndPoolInvariants:
    def test_strict_profile_yields_one_slot_and_no_prefetch(self, tmp_path) -> None:
        ckpt = make_checkpoint(tmp_path)
        builder, wrapper = build_streamed(ckpt, cpu_slots=1, gpu_slots=1, prefetch=0)
        try:
            source = wrapper._provider._source
            assert isinstance(source, DiskWeightSource)
            assert source._prefetch_depth == 0
            assert source._pool.capacity == 1
            assert source.slot_nbytes > 0
        finally:
            wrapper.teardown()

    def test_prefetch_three_widens_the_cpu_pool(self, tmp_path) -> None:
        """cpu_slots + prefetch_depth, which is the term that inflates pinned memory."""
        ckpt = make_checkpoint(tmp_path)
        builder, wrapper = build_streamed(ckpt, cpu_slots=1, gpu_slots=1, prefetch=3)
        try:
            source = wrapper._provider._source
            assert source._prefetch_depth == 3
            assert source._pool.capacity == 4
        finally:
            wrapper.teardown()

    def test_blocks_are_released_between_passes(self, tmp_path) -> None:
        """No slot may stay checked out once a pass has finished."""
        ckpt = make_checkpoint(tmp_path)
        x = torch.randn(2, DIM, dtype=torch.bfloat16)
        builder, wrapper = build_streamed(ckpt, cpu_slots=1, gpu_slots=1, prefetch=0)
        try:
            source = wrapper._provider._source
            with torch.inference_mode():
                wrapper(x)
            assert source._in_flight == {}, f"blocks still checked out after the forward: {source._in_flight}"
            assert source._scheduled == {}, f"reads still scheduled after the forward: {source._scheduled}"
            assert len(source._pool._free) == source._pool.capacity, "every slot should be free again"
        finally:
            wrapper.teardown()

    def test_teardown_releases_the_reader_and_pool(self, tmp_path) -> None:
        ckpt = make_checkpoint(tmp_path)
        builder, wrapper = build_streamed(ckpt)
        source = wrapper._provider._source
        wrapper.teardown()
        assert source._in_flight == {}
        assert source._scheduled == {}
        assert not source._fetcher._worker.is_alive(), "the I/O worker thread must be joined on teardown"

    def test_second_build_after_teardown_works(self, tmp_path) -> None:
        """A run must be repeatable in the same process without residual state."""
        ckpt = make_checkpoint(tmp_path)
        x = torch.randn(2, DIM, dtype=torch.bfloat16)
        expected = reference_output(ckpt, x)

        for attempt in range(2):
            builder, wrapper = build_streamed(ckpt)
            try:
                with torch.inference_mode():
                    got = wrapper(x)
                assert torch.equal(got, expected), f"attempt {attempt} diverged"
            finally:
                wrapper.teardown()


class TestReadErrors:
    """How the streamed path behaves when a disk read fails.

    A transient read error is a realistic event for a workload that re-reads
    168 GiB from disk per video, so this behaviour is part of the design, not an
    edge case.
    """

    @staticmethod
    def _fail_reads_once(wrapper, times: int = 1):  # noqa: ANN001, ANN205
        """Replace the reader's ``read_into`` so the next *times* calls raise."""
        reader = wrapper._provider._source._fetcher._reader
        original = reader.read_into
        state = {"left": times}

        def flaky(target, idx):  # noqa: ANN001, ANN202
            if state["left"] > 0:
                state["left"] -= 1
                raise OSError("injected read failure")
            return original(target, idx)

        reader.read_into = flaky  # type: ignore[method-assign]
        return reader, original

    def test_read_error_surfaces_rather_than_being_swallowed(self, tmp_path) -> None:
        ckpt = make_checkpoint(tmp_path)
        builder, wrapper = build_streamed(ckpt, cpu_slots=1, gpu_slots=1, prefetch=0)
        try:
            reader, original = self._fail_reads_once(wrapper)
            try:
                with pytest.raises(OSError, match="injected read failure"):
                    wrapper(torch.randn(2, DIM, dtype=torch.bfloat16))
            finally:
                reader.read_into = original  # type: ignore[method-assign]
        finally:
            wrapper.teardown()

    def test_cpu_side_slot_is_returned_after_a_read_error(self, tmp_path) -> None:
        """Upstream's DiskWeightSource does release the CPU slot it scheduled."""
        ckpt = make_checkpoint(tmp_path)
        builder, wrapper = build_streamed(ckpt, cpu_slots=1, gpu_slots=1, prefetch=0)
        source = wrapper._provider._source
        try:
            reader, original = self._fail_reads_once(wrapper)
            try:
                with pytest.raises(OSError):
                    wrapper(torch.randn(2, DIM, dtype=torch.bfloat16))
            finally:
                reader.read_into = original  # type: ignore[method-assign]
            assert source._in_flight == {}
            assert source._scheduled == {}
            assert len(source._pool._free) == source._pool.capacity
        finally:
            wrapper.teardown()

    @pytest.mark.xfail(
        reason="upstream defect: WeightsProvider.get acquires the GPU pool slot before "
               "DiskWeightSource.get(idx), which can raise, and does not return the slot on that "
               "path. After one I/O error the pool is permanently short by one slot and the run "
               "cannot recover. Remove this marker once upstream releases the slot in a finally block.",
        strict=True,
    )
    def test_gpu_slot_is_not_leaked_by_a_read_error(self, tmp_path) -> None:
        ckpt = make_checkpoint(tmp_path)
        builder, wrapper = build_streamed(ckpt, cpu_slots=1, gpu_slots=1, prefetch=0)
        gpu_pool = wrapper._provider._pool
        try:
            reader, original = self._fail_reads_once(wrapper)
            try:
                with pytest.raises(OSError):
                    wrapper(torch.randn(2, DIM, dtype=torch.bfloat16))
            finally:
                reader.read_into = original  # type: ignore[method-assign]

            assert len(gpu_pool._free) == gpu_pool.capacity, (
                f"{gpu_pool.capacity - len(gpu_pool._free)} GPU slot(s) leaked; "
                f"the run can no longer make progress"
            )
            # And the run must be able to continue over a healthy reader.
            out = wrapper(torch.randn(2, DIM, dtype=torch.bfloat16))
            assert torch.isfinite(out.float()).all()
        finally:
            wrapper.teardown()

    def test_leak_is_exactly_one_slot_per_failed_read(self, tmp_path) -> None:
        """Pin down the mechanism so a partial upstream fix is noticed.

        The leak is not a one-off: the shortfall equals the number of failed
        reads, which is what makes it unbounded over a long run.
        """
        ckpt = make_checkpoint(tmp_path)
        builder, wrapper = build_streamed(ckpt, cpu_slots=1, gpu_slots=2, prefetch=0)
        gpu_pool = wrapper._provider._pool
        try:
            assert len(gpu_pool._free) == 2
            reader, original = self._fail_reads_once(wrapper, times=1)
            try:
                with pytest.raises(OSError):
                    wrapper(torch.randn(2, DIM, dtype=torch.bfloat16))
            finally:
                reader.read_into = original  # type: ignore[method-assign]
            assert len(gpu_pool._free) == 1, "one failed read should account for exactly one lost slot"
        finally:
            wrapper.teardown()
