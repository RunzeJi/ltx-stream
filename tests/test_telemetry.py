"""Tests for the telemetry layer.

The important properties under test are the ones that decide whether a reported
"zero swapout" result can be trusted:

* the page size comes from the tool's own header, so a 16 KiB machine is never
  scored with a 4 KiB assumption;
* an absent field surfaces as ``None`` and never as ``0``, because ``0`` is a
  meaningful reading for ``Swapouts``;
* a counter that moves backwards, or a missing endpoint, is ``INCONCLUSIVE``
  rather than a silent pass.
"""

from __future__ import annotations

import os
import textwrap

import pytest

from ltx_ssd import telemetry
from ltx_ssd.telemetry import (
    SwapUsage,
    SystemSample,
    VmStat,
    evaluate_swap_delta,
    read_mps_memory,
    read_process_memory,
    read_swap_usage,
    read_vm_stat,
)

# Real ``vm_stat`` output shape, with the page size deliberately 16384 so a
# hardcoded 4096 would produce a detectably wrong byte conversion.
VM_STAT_16K = textwrap.dedent(
    """\
    Mach Virtual Memory Statistics: (page size of 16384 bytes)
    Pages free:                               11386.
    Pages active:                            644010.
    Pages inactive:                          630881.
    Pages speculative:                        14960.
    Pages throttled:                              0.
    Pages wired down:                        229151.
    Pages purgeable:                          18947.
    "Translation faults":                  10842303.
    Pages copy-on-write:                     467940.
    Pages zero filled:                      7981412.
    Pages reactivated:                        74807.
    Pages purged:                            102331.
    File-backed pages:                       490117.
    Anonymous pages:                         799734.
    Pages stored in compressor:               24382.
    Pages occupied by compressor:              7284.
    Decompressions:                            5876.
    Compressions:                             30283.
    Pageins:                                1007178.
    Pageouts:                                  3221.
    Swapins:                                      0.
    Swapouts:                                     0.
    """
)


def _fake_vm_stat(text: str, monkeypatch: pytest.MonkeyPatch) -> VmStat:
    monkeypatch.setattr(telemetry, "_run", lambda argv, timeout=10.0: text)
    return read_vm_stat()


class TestVmStatParsing:
    def test_page_size_read_from_header_not_hardcoded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vm = _fake_vm_stat(VM_STAT_16K, monkeypatch)
        assert vm.page_size == 16384

    def test_page_size_4k_machine_is_honoured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        text = VM_STAT_16K.replace("page size of 16384 bytes", "page size of 4096 bytes")
        vm = _fake_vm_stat(text, monkeypatch)
        assert vm.page_size == 4096
        # Same page counts must yield a quarter of the bytes.
        assert vm.page_bytes("pages_free") == 11386 * 4096

    def test_swap_counters_parsed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vm = _fake_vm_stat(VM_STAT_16K, monkeypatch)
        assert vm.swapouts_pages == 0
        assert vm.swapins_pages == 0
        assert vm.page_bytes("pages_wired") == 229151 * 16384

    def test_quoted_and_spaced_labels_are_matched(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vm = _fake_vm_stat(VM_STAT_16K, monkeypatch)
        assert vm.pages["translation_faults"] == 10842303
        assert vm.pages["pages_stored_in_compressor"] == 24382

    def test_unknown_fields_are_preserved_not_dropped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        text = VM_STAT_16K + "Pages brand new counter:            42.\n"
        vm = _fake_vm_stat(text, monkeypatch)
        assert vm.unmapped_labels == {"pages brand new counter": 42}

    def test_missing_field_is_none_never_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        text = "\n".join(line for line in VM_STAT_16K.splitlines() if not line.startswith("Swapouts"))
        vm = _fake_vm_stat(text, monkeypatch)
        assert vm.swapouts_pages is None, "an absent counter must not be reported as a zero reading"
        assert vm.page_bytes("swapouts") is None

    def test_available_bytes_sums_reclaimable_buckets(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vm = _fake_vm_stat(VM_STAT_16K, monkeypatch)
        expected = (11386 + 630881 + 14960 + 18947) * 16384
        assert vm.available_bytes() == expected

    def test_available_bytes_none_if_a_bucket_is_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        text = "\n".join(line for line in VM_STAT_16K.splitlines() if not line.startswith("Pages purgeable"))
        vm = _fake_vm_stat(text, monkeypatch)
        assert vm.available_bytes() is None

    def test_missing_page_size_header_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(telemetry, "_run", lambda argv, timeout=10.0: "Pages free: 1.\n")
        with pytest.raises(telemetry.TelemetryUnavailable):
            read_vm_stat()


class TestSwapUsage:
    def test_parses_megabyte_units(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            telemetry, "_run", lambda argv, timeout=10.0: "vm.swapusage: total = 2048.00M  used = 12.50M  free = 2035.50M  (encrypted)"
        )
        sw = read_swap_usage()
        assert sw.total_bytes == int(2048.0 * 2**20)
        assert sw.used_bytes == int(12.5 * 2**20)

    def test_unparsable_output_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(telemetry, "_run", lambda argv, timeout=10.0: "vm.swapusage: whatever")
        with pytest.raises(telemetry.TelemetryUnavailable):
            read_swap_usage()


def _sample(swapouts: int | None, *, page_size: int = 16384, available_pages: int = 100_000) -> SystemSample:
    pages = {
        "pages_free": available_pages,
        "pages_inactive": 0,
        "pages_speculative": 0,
        "pages_purgeable": 0,
    }
    if swapouts is not None:
        pages["swapouts"] = swapouts
    return SystemSample(
        timestamp=0.0,
        vm_stat=VmStat(page_size=page_size, pages=pages, raw=""),
        swap_usage=SwapUsage(0, 0, 0, ""),
    )


class TestSwapDeltaVerdict:
    def test_no_change_passes(self) -> None:
        d = evaluate_swap_delta(_sample(0), _sample(0))
        assert d.status == "PASS"
        assert d.delta_pages == 0

    def test_any_increase_fails(self) -> None:
        d = evaluate_swap_delta(_sample(100), _sample(103))
        assert d.status == "FAIL"
        assert d.delta_pages == 3
        assert d.delta_page_equivalent_bytes == 3 * 16384

    def test_intermediate_increase_fails_even_if_end_matches_start(self) -> None:
        """A counter that rose and was reset must not be scored as a pass."""
        d = evaluate_swap_delta(_sample(0), _sample(0), intermediate=[_sample(0), _sample(7)])
        assert d.status == "FAIL", "mid-run swapouts must survive into the verdict"
        assert d.delta_pages == 7

    def test_missing_endpoint_is_inconclusive_not_pass(self) -> None:
        d = evaluate_swap_delta(_sample(0), _sample(None))
        assert d.status == "INCONCLUSIVE"

    def test_missing_vm_stat_is_inconclusive(self) -> None:
        blank = SystemSample(timestamp=0.0, vm_stat=None, swap_usage=None, errors={"vm_stat": "boom"})
        d = evaluate_swap_delta(blank, _sample(0))
        assert d.status == "INCONCLUSIVE"
        assert "start" in (d.reason or "")

    def test_counter_moving_backwards_is_inconclusive(self) -> None:
        d = evaluate_swap_delta(_sample(50), _sample(10))
        assert d.status == "INCONCLUSIVE"
        assert "backwards" in (d.reason or "")

    def test_physical_ssd_bytes_never_claimed(self) -> None:
        d = evaluate_swap_delta(_sample(0), _sample(5))
        assert d.to_dict()["physical_ssd_write_bytes"] is None, (
            "the swapout counter cannot be converted into physical SSD write volume"
        )


class TestProcessMemory:
    def test_self_footprint_available_and_rss_present(self) -> None:
        pm = read_process_memory(os.getpid())
        assert pm.rss_bytes is not None and pm.rss_bytes > 0
        # The self path goes through task_info and should succeed on macOS.
        assert pm.physical_footprint_bytes is not None, pm.footprint_unavailable_reason
        assert pm.footprint_unavailable_reason is None

    def test_peak_rss_is_not_faked_from_current(self) -> None:
        pm = read_process_memory(os.getpid())
        assert pm.peak_rss_bytes is None, "a high-water mark must not be backfilled with the current value"

    def test_nonexistent_pid_degrades_without_raising(self) -> None:
        pm = read_process_memory(999_999_999)
        assert pm.rss_bytes is None
        assert pm.physical_footprint_bytes is None


class TestMpsMemory:
    def test_reports_availability_without_raising(self) -> None:
        m = read_mps_memory()
        assert isinstance(m.available, bool)
        if m.available:
            assert m.recommended_max_bytes and m.recommended_max_bytes > 0
        else:
            assert m.reason
