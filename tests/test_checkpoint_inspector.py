"""Tests for the read-only checkpoint inspector.

The inspector is the only thing standing between an untrusted file and every
byte figure the plan is built from, so the malformed-input cases matter as much
as the happy path.  Each test asserts a *specific* rejection rather than merely
that something raised, because "it errored" would also be satisfied by a bug in
the reader.
"""

from __future__ import annotations

import json
import struct

import pytest
import torch
from safetensors.torch import save_file

from ltx_ssd.checkpoint_inspector import (
    CheckpointFormatError,
    build_manifest,
    coverage_audit,
    inspect_file,
    require_components,
    write_block_csv,
)

GIB = 2**30


def write_safetensors(path, tensors: dict, metadata: dict | None = None):  # noqa: ANN001, ANN202
    save_file(tensors, str(path), metadata=metadata)
    return path


def block_tensors(n_blocks: int, dim: int = 16, *, prefix: str = "model.diffusion_model.transformer_blocks"):
    out = {}
    for i in range(n_blocks):
        out[f"{prefix}.{i}.attn.to_q.weight"] = torch.full((dim, dim), float(i + 1), dtype=torch.bfloat16)
        out[f"{prefix}.{i}.attn.to_q.bias"] = torch.zeros(dim, dtype=torch.bfloat16)
    return out


class TestHappyPath:
    def test_reads_metadata_and_tensors(self, tmp_path) -> None:
        p = write_safetensors(
            tmp_path / "a.safetensors",
            {"w": torch.zeros(4, 4, dtype=torch.bfloat16)},
            metadata={"model_version": "2.3.0", "config": "{}"},
        )
        f = inspect_file(p)
        assert f.metadata["model_version"] == "2.3.0"
        assert len(f.tensors) == 1
        assert f.tensors[0].nbytes == 4 * 4 * 2
        assert not f.truncated

    def test_blocks_are_grouped_and_sized(self, tmp_path) -> None:
        p = write_safetensors(tmp_path / "b.safetensors", block_tensors(5))
        m = build_manifest([p])
        assert len(m.blocks) == 5
        assert set(m.blocks) == {0, 1, 2, 3, 4}
        assert all(b.tensor_count == 2 for b in m.blocks.values())

    def test_non_block_keys_are_reported_separately(self, tmp_path) -> None:
        tensors = block_tensors(2)
        tensors["vae.decoder.conv.weight"] = torch.zeros(8, 8, dtype=torch.bfloat16)
        tensors["model.diffusion_model.video_embeddings_connector.proj.weight"] = torch.zeros(8, 8, dtype=torch.bfloat16)
        p = write_safetensors(tmp_path / "c.safetensors", tensors)
        m = build_manifest([p])
        assert m.blocks[0].tensor_count == 2
        assert "vae.decoder" in m.non_block_groups
        assert "embeddings_connector" in m.non_block_groups

    def test_embeddings_connector_is_not_charged_to_the_transformer(self, tmp_path) -> None:
        """The connector belongs to the text-encoding stage, not denoising."""
        tensors = block_tensors(1)
        tensors["model.diffusion_model.video_embeddings_connector.proj.weight"] = torch.zeros(64, 64, dtype=torch.bfloat16)
        p = write_safetensors(tmp_path / "d.safetensors", tensors)
        m = build_manifest([p])
        assert "transformer_other" not in m.non_block_bytes or "embeddings_connector" in m.non_block_bytes


class TestRuntimeVsStoredSize:
    def test_fp8_runtime_size_is_reported_separately(self, tmp_path) -> None:
        """FP8 stored in one byte must not be planned as if it were one byte of compute."""
        tensors = {
            "model.diffusion_model.transformer_blocks.0.w": torch.zeros(32, 32, dtype=torch.float8_e4m3fn),
        }
        p = write_safetensors(tmp_path / "fp8.safetensors", tensors)
        m = build_manifest([p], target_dtype="BF16")
        b = m.blocks[0]
        assert b.stored_bytes == 32 * 32 * 1
        assert b.runtime_bytes == 32 * 32 * 2
        assert any("FP8" in note for note in m.notes)


class TestMalformedInput:
    def test_truncated_header_is_rejected(self, tmp_path) -> None:
        p = tmp_path / "bad.safetensors"
        p.write_bytes(b"\x00" * 4)
        with pytest.raises(CheckpointFormatError, match="too small"):
            inspect_file(p)

    def test_absurd_header_length_is_capped(self, tmp_path) -> None:
        p = tmp_path / "bad2.safetensors"
        p.write_bytes(struct.pack("<Q", 2**40) + b"{}")
        with pytest.raises(CheckpointFormatError, match="exceeds the"):
            inspect_file(p)

    def test_header_longer_than_file_is_rejected(self, tmp_path) -> None:
        p = tmp_path / "bad3.safetensors"
        p.write_bytes(struct.pack("<Q", 10_000) + b"{}")
        with pytest.raises(CheckpointFormatError, match="only .* remain"):
            inspect_file(p)

    def test_non_json_header_is_rejected(self, tmp_path) -> None:
        p = tmp_path / "bad4.safetensors"
        body = b"not json at all"
        p.write_bytes(struct.pack("<Q", len(body)) + body)
        with pytest.raises(CheckpointFormatError, match="not valid JSON"):
            inspect_file(p)

    def test_offsets_beyond_declared_payload_are_rejected_as_incomplete(self, tmp_path) -> None:
        """An offset past the bytes on disk is caught by the completeness check.

        The declared payload extent is derived from the largest offset in the
        header, so a single oversized offset cannot exceed it -- what it can do
        is exceed the bytes actually present. That is a truncated download, and
        it is reported as such rather than as an out-of-range offset, because
        that is the actionable description.
        """
        p = tmp_path / "bad5.safetensors"
        header = json.dumps({"w": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 999999]}}).encode()
        p.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 32)
        with pytest.raises(CheckpointFormatError, match="incomplete"):
            inspect_file(p)

    def test_negative_offset_is_rejected(self, tmp_path) -> None:
        p = tmp_path / "neg.safetensors"
        header = json.dumps({"w": {"dtype": "BF16", "shape": [4], "data_offsets": [-8, 8]}}).encode()
        p.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 8)
        with pytest.raises(CheckpointFormatError, match="outside the"):
            inspect_file(p)

    def test_inverted_offset_range_is_rejected(self, tmp_path) -> None:
        p = tmp_path / "inv.safetensors"
        header = json.dumps({"w": {"dtype": "BF16", "shape": [4], "data_offsets": [8, 0]}}).encode()
        p.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 8)
        with pytest.raises(CheckpointFormatError, match="outside the"):
            inspect_file(p)

    def test_wrong_offset_arity_is_rejected(self, tmp_path) -> None:
        p = tmp_path / "arity.safetensors"
        header = json.dumps({"w": {"dtype": "BF16", "shape": [4], "data_offsets": [0]}}).encode()
        p.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 8)
        with pytest.raises(CheckpointFormatError, match="invalid data_offsets"):
            inspect_file(p)

    def test_negative_shape_dimension_is_rejected(self, tmp_path) -> None:
        p = tmp_path / "shape.safetensors"
        header = json.dumps({"w": {"dtype": "BF16", "shape": [-4], "data_offsets": [0, 8]}}).encode()
        p.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 8)
        with pytest.raises(CheckpointFormatError, match="invalid shape"):
            inspect_file(p)

    def test_size_mismatch_is_rejected(self, tmp_path) -> None:
        p = tmp_path / "bad6.safetensors"
        header = json.dumps({"w": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 8]}}).encode()
        p.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 8)
        with pytest.raises(CheckpointFormatError, match="requires"):
            inspect_file(p)

    def test_unknown_dtype_is_rejected(self, tmp_path) -> None:
        p = tmp_path / "bad7.safetensors"
        header = json.dumps({"w": {"dtype": "F4_E2M1", "shape": [4], "data_offsets": [0, 2]}}).encode()
        p.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 2)
        with pytest.raises(CheckpointFormatError, match="unsupported dtype"):
            inspect_file(p)

    def test_duplicate_keys_across_shards_are_rejected(self, tmp_path) -> None:
        """The module cannot resolve duplicates within one shard, but must across shards."""
        p1 = write_safetensors(tmp_path / "s1.safetensors", {"model.diffusion_model.transformer_blocks.0.w": torch.zeros(4, dtype=torch.bfloat16)})
        p2 = write_safetensors(tmp_path / "s2.safetensors", {"model.diffusion_model.transformer_blocks.0.w": torch.ones(4, dtype=torch.bfloat16)})
        with pytest.raises(CheckpointFormatError, match="more than one shard"):
            build_manifest([p1, p2])

    def test_incomplete_file_is_rejected_by_default(self, tmp_path) -> None:
        tensors = {"model.diffusion_model.transformer_blocks.0.w": torch.zeros(1024, dtype=torch.bfloat16)}
        p = write_safetensors(tmp_path / "partial.safetensors", tensors)
        data = p.read_bytes()
        p.write_bytes(data[: len(data) - 512])  # lop off the tail of the payload
        with pytest.raises(CheckpointFormatError, match="incomplete"):
            inspect_file(p)

    def test_incomplete_file_can_be_inspected_explicitly_and_is_flagged(self, tmp_path) -> None:
        tensors = {"model.diffusion_model.transformer_blocks.0.w": torch.zeros(1024, dtype=torch.bfloat16)}
        p = write_safetensors(tmp_path / "partial2.safetensors", tensors)
        data = p.read_bytes()
        p.write_bytes(data[: len(data) - 512])
        f = inspect_file(p, allow_partial=True)
        assert f.truncated is True
        m = build_manifest([p], allow_partial=True)
        assert any("INCOMPLETE FILE" in n for n in m.notes)

    def test_missing_file_raises_file_not_found(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            inspect_file(tmp_path / "nope.safetensors")


class TestCoverageAudit:
    def test_reports_missing_unexpected_and_matched(self) -> None:
        cov = coverage_audit(available=["a", "b", "c"], expected=["b", "c", "d"])
        assert cov.matched == ["b", "c"]
        assert cov.missing == ["d"]
        assert cov.unexpected == ["a"]


class TestComponents:
    def test_detects_present_components(self, tmp_path) -> None:
        tensors = block_tensors(1)
        tensors["vae.decoder.c.weight"] = torch.zeros(4, dtype=torch.bfloat16)
        tensors["vae.encoder.c.weight"] = torch.zeros(4, dtype=torch.bfloat16)
        tensors["audio_vae.decoder.c.weight"] = torch.zeros(4, dtype=torch.bfloat16)
        tensors["vocoder.vocoder.c.weight"] = torch.zeros(4, dtype=torch.bfloat16)
        p = write_safetensors(tmp_path / "comp.safetensors", tensors)
        comps = require_components(build_manifest([p]))
        assert comps["video_vae_decoder"] and comps["video_vae_encoder"]
        assert comps["audio_vae"] and comps["vocoder"]


class TestBlockCsv:
    def test_csv_has_a_row_per_block(self, tmp_path) -> None:
        p = write_safetensors(tmp_path / "csv.safetensors", block_tensors(4))
        m = build_manifest([p])
        out = tmp_path / "blocks.csv"
        write_block_csv(m, out)
        lines = out.read_text().strip().splitlines()
        assert len(lines) == 5  # header + 4 blocks
        assert lines[0].startswith("block_index,")
