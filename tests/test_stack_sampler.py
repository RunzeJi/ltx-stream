"""Tests for the peak-attribution stack sampler.

The sampler exists because a footprint trace cannot distinguish "this workload
needs more memory" from "this workload leaks memory", and those two call for
opposite responses.  The thing that makes it useful is that it names the frame
that was executing when memory grew, so the decisive test is that it reports a
real function rather than a plausible-looking but empty chain.

A bad sampler is worse than none: it runs in a thread alongside a workload that
may already be under memory pressure, so it must never raise into the workload
and never allocate on the measured thread.
"""

from __future__ import annotations

import time

from ltx_ssd.stack_sampler import StackSampler, _main_chain


def burn_until(sampler: StackSampler, seconds: float = 1.5) -> list[bytearray]:
    """Allocate in visible steps so the sampler sees a rising footprint."""
    blocks: list[bytearray] = []
    deadline = time.time() + seconds
    while time.time() < deadline:
        blocks.append(bytearray(4 * 2**20))
        time.sleep(0.02)
    return blocks


class TestChainCapture:
    def test_names_the_running_function(self) -> None:
        """The chain must name real work, not just the sampler's own plumbing."""
        chain = _main_chain()
        assert chain, "a sampler that reports no frames is useless"
        assert chain != ["<all-frames-filtered>"], (
            "every frame was filtered as noise; the filter is too aggressive to be useful"
        )

    def test_reports_the_allocating_frame(self) -> None:
        sampler = StackSampler(interval_s=0.02, min_delta_bytes=1).start()
        keep = burn_until(sampler, seconds=1.5)
        sampler.stop()
        assert keep, "the workload allocated nothing; the test proved nothing"
        assert sampler.samples, f"no samples captured (errors={sampler.errors})"
        joined = " ".join(f for s in sampler.samples for f in s.chain)
        assert "burn_until" in joined, (
            f"the allocating frame should appear in the chain; saw {sampler.samples[0].chain}"
        )

    def test_footprint_increases_across_samples(self) -> None:
        sampler = StackSampler(interval_s=0.02, min_delta_bytes=1).start()
        keep = burn_until(sampler, seconds=1.5)
        sampler.stop()
        assert keep
        assert len(sampler.samples) >= 2, "a rising footprint should produce several high-water marks"
        footprints = [s.footprint_bytes for s in sampler.samples]
        assert footprints == sorted(footprints), "samples must be recorded in increasing order"
        assert footprints[-1] > footprints[0]


class TestSamplerSafety:
    def test_stop_is_idempotent_and_terminates(self) -> None:
        sampler = StackSampler(interval_s=0.02).start()
        sampler.stop()
        sampler.stop()  # must not hang or raise

    def test_stop_without_start_is_harmless(self) -> None:
        StackSampler().stop()

    def test_min_delta_suppresses_noise(self) -> None:
        """With a huge threshold nothing qualifies, so the log stays one line per real step."""
        sampler = StackSampler(interval_s=0.02, min_delta_bytes=1 << 60).start()
        burn_until(sampler, seconds=0.4)
        sampler.stop()
        assert sampler.samples == []

    def test_report_is_serialisable(self) -> None:
        """The report is written from a SIGTERM handler, so it must not raise."""
        sampler = StackSampler(interval_s=0.02, min_delta_bytes=1).start()
        burn_until(sampler, seconds=0.6)
        sampler.stop()
        for s in sampler.samples:
            assert isinstance(s.to_dict()["footprint_gib"], float)
            assert isinstance(s.to_dict()["chain"], list)
        assert isinstance(sampler.report(), list)
