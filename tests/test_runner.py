"""Integration tests for the supervisor.

These drive the whole supervisor path -- pre-flight, config materialisation,
worker spawn, telemetry sampling, watchdog and verdict -- with a trivial worker
command, so the machinery is exercised without a 43 GiB model.  What they check
is that the supervisor records what happened rather than what was intended.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from ltx_ssd.config import RunConfig, strict_profile_dict
from ltx_ssd.runner import RunSupervisor, check_text_encoder_dir


def make_config(tmp_path: Path, **overrides) -> RunConfig:  # noqa: ANN003
    data = strict_profile_dict()
    data["model"]["checkpoint_paths"] = ["/tmp/fake.safetensors"]
    data["memory"].update(overrides.pop("memory", {}))
    for key, value in overrides.items():
        data[key].update(value)
    return RunConfig.from_dict(data)


def sleeper(seconds: float) -> list[str]:
    return [sys.executable, "-c", f"import time; time.sleep({seconds})"]


class TestResolvedConfig:
    def test_run_directory_records_the_config_that_ran(self, tmp_path: Path) -> None:
        """A run must stay reproducible after the caller's config file changes."""
        cfg = make_config(tmp_path)
        sup = RunSupervisor(cfg, tmp_path / "run", worker_argv=sleeper(0.2))
        sup.run()
        resolved = tmp_path / "run" / "resolved_config.json"
        assert resolved.exists()
        payload = json.loads(resolved.read_text())
        assert payload["streaming"]["cpu_slots"] == 1
        assert payload["streaming"]["prefetch_depth"] == 0
        assert "_run" in payload, "the run directory should record how the run was invoked"

    def test_recorded_config_is_loadable_by_the_worker(self, tmp_path: Path) -> None:
        cfg = make_config(tmp_path)
        sup = RunSupervisor(cfg, tmp_path / "run", worker_argv=sleeper(0.1))
        sup.run()
        reloaded = RunConfig.from_dict(json.loads((tmp_path / "run" / "resolved_config.json").read_text()))
        reloaded.validate()


class TestSupervisorLifecycle:
    def test_successful_worker_gives_a_zero_swap_verdict(self, tmp_path: Path) -> None:
        cfg = make_config(tmp_path, memory={"watchdog_enabled": False})
        result = RunSupervisor(cfg, tmp_path / "run", worker_argv=sleeper(0.3)).run()
        assert result.exit_code == 0
        assert result.watchdog_tripped is False
        assert result.swap["status"] == "PASS", result.swap
        assert result.swap["delta_pages"] == 0

    def test_failing_worker_is_reported_not_hidden(self, tmp_path: Path) -> None:
        cfg = make_config(tmp_path, memory={"watchdog_enabled": False})
        cmd = [sys.executable, "-c", "import sys; sys.exit(7)"]
        result = RunSupervisor(cfg, tmp_path / "run", worker_argv=cmd).run()
        assert result.exit_code == 7

    def test_artifacts_are_written(self, tmp_path: Path) -> None:
        cfg = make_config(tmp_path, memory={"watchdog_enabled": False})
        run_dir = tmp_path / "run"
        RunSupervisor(cfg, run_dir, worker_argv=sleeper(0.3)).run()
        for name in ("events.jsonl", "memory.jsonl", "raw_vm_stat.txt", "summary.json", "resolved_config.json"):
            assert (run_dir / name).exists(), f"{name} missing"

    def test_raw_vm_stat_is_preserved_for_audit(self, tmp_path: Path) -> None:
        cfg = make_config(tmp_path, memory={"watchdog_enabled": False})
        run_dir = tmp_path / "run"
        RunSupervisor(cfg, run_dir, worker_argv=sleeper(0.3)).run()
        raw = (run_dir / "raw_vm_stat.txt").read_text()
        assert "Swapouts" in raw, "the parse cannot be audited without the tool's own output"

    def test_events_record_the_worker_lifetime(self, tmp_path: Path) -> None:
        cfg = make_config(tmp_path, memory={"watchdog_enabled": False})
        run_dir = tmp_path / "run"
        RunSupervisor(cfg, run_dir, worker_argv=sleeper(0.3)).run()
        actions = [json.loads(line)["action"] for line in (run_dir / "events.jsonl").read_text().splitlines() if line]
        assert "run_start" in actions
        assert "worker_spawned" in actions
        assert "worker_exited" in actions
        assert "run_end" in actions

    def test_summary_carries_the_swap_verdict(self, tmp_path: Path) -> None:
        cfg = make_config(tmp_path, memory={"watchdog_enabled": False})
        run_dir = tmp_path / "run"
        RunSupervisor(cfg, run_dir, worker_argv=sleeper(0.3)).run()
        summary = json.loads((run_dir / "summary.json").read_text())
        assert summary["swap_verdict"] in ("PASS", "FAIL", "INCONCLUSIVE")
        assert "monitoring" in summary


class TestWatchdogIntegration:
    def test_watchdog_enabled_records_its_decisions(self, tmp_path: Path) -> None:
        cfg = make_config(tmp_path)  # watchdog on by default, 5 GiB floor
        run_dir = tmp_path / "run"
        result = RunSupervisor(cfg, run_dir, worker_argv=sleeper(0.5)).run()
        assert result.watchdog_tripped is False, "a short idle sleeper should not trip a 5 GiB floor"
        events = [json.loads(line) for line in (run_dir / "watchdog.jsonl").read_text().splitlines() if line]
        assert any(e["action"] in ("start", "stop") for e in events)

    def test_absurd_floor_trips_and_kills_only_the_worker(self, tmp_path: Path) -> None:
        """Drive the real supervisor with a floor no machine can satisfy."""
        cfg = make_config(tmp_path, memory={"watchdog_available_floor_gib": 4096.0})
        run_dir = tmp_path / "run"
        result = RunSupervisor(cfg, run_dir, worker_argv=sleeper(60)).run()
        assert result.watchdog_tripped is True
        events = [json.loads(line) for line in (run_dir / "watchdog.jsonl").read_text().splitlines() if line]
        assert any(e["action"] == "trip" for e in events)
        trip = next(e for e in events if e["action"] == "trip")
        assert trip["threshold_gib"] == 4096.0
        # The supervisor itself must survive to write the verdict.
        assert (run_dir / "summary.json").exists()


class TestTextEncoderCheck:
    def test_missing_directory_is_reported(self, tmp_path: Path) -> None:
        ok, detail = check_text_encoder_dir(tmp_path / "nope")
        assert not ok and "does not exist" in detail

    def test_incomplete_shards_are_detected(self, tmp_path: Path) -> None:
        """A directory mid-download looks present; its shards give it away."""
        import torch
        from safetensors.torch import save_file

        d = tmp_path / "gemma"
        d.mkdir()
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            (d / name).write_text("{}")
        shard = d / "model-00001-of-00001.safetensors"
        save_file({"w": torch.zeros(4096, dtype=torch.bfloat16)}, str(shard))
        data = shard.read_bytes()
        shard.write_bytes(data[: len(data) - 2048])
        ok, detail = check_text_encoder_dir(d)
        assert not ok
        assert "not complete" in detail

    def test_complete_directory_passes(self, tmp_path: Path) -> None:
        import torch
        from safetensors.torch import save_file

        d = tmp_path / "gemma"
        d.mkdir()
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            (d / name).write_text("{}")
        save_file({"w": torch.zeros(64, dtype=torch.bfloat16)}, str(d / "model-00001-of-00001.safetensors"))
        ok, detail = check_text_encoder_dir(d)
        assert ok, detail

    def test_missing_tokenizer_is_detected(self, tmp_path: Path) -> None:
        d = tmp_path / "gemma"
        d.mkdir()
        (d / "config.json").write_text("{}")
        ok, detail = check_text_encoder_dir(d)
        assert not ok and "missing" in detail
