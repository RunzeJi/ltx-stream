"""Run validation and reporting.

The job of this module is to answer "what actually happened?" from recorded
measurements, and to be unable to answer "everything passed" when it was not
measured.  Concretely:

* the presence of an output video is never on its own grounds for a pass;
* a stage that was never run is ``UNVERIFIED``, not silently assumed;
* a stage whose measurements are missing is ``INCONCLUSIVE``, not ``PASS``;
* the four scopes -- CPU unit tests, MPS block tests, real-weight end-to-end and
  the optional ComfyUI node -- carry independent statuses, so one passing scope
  can never stand in for an untested one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ltx_ssd.telemetry import SystemSample, evaluate_swap_delta

GIB = 2**30

PASS = "PASS"
FAIL = "FAIL"
BLOCKED = "BLOCKED"
UNVERIFIED = "UNVERIFIED"
INCONCLUSIVE = "INCONCLUSIVE"

REQUIRED_ARTIFACTS = (
    "environment.json",
    "resolved_config.json",
    "memory_plan.json",
    "events.jsonl",
    "memory.jsonl",
    "summary.json",
)


@dataclass
class ScopeStatus:
    """Status of one verification scope.

    Scopes are intentionally not collapsible into a single verdict.  A green
    unit-test suite says nothing about whether the real checkpoint fits in
    memory, and reporting one overall PASS would hide exactly that gap.
    """

    name: str
    status: str
    detail: str
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.name,
            "status": self.status,
            "detail": self.detail,
            "evidence": self.evidence,
        }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _samples_from_memory_log(rows: list[dict[str, Any]]) -> list[SystemSample]:
    """Rebuild ``SystemSample`` objects from recorded rows.

    The verdict is recomputed from the raw recorded counters rather than read
    from a stored conclusion, so the summary cannot disagree with the evidence.
    """
    from ltx_ssd.telemetry import SwapUsage, VmStat

    out: list[SystemSample] = []
    for row in rows:
        system = row.get("system") or {}
        vm = system.get("vm_stat")
        swap = system.get("swap_usage")
        out.append(
            SystemSample(
                timestamp=row.get("t", 0.0),
                vm_stat=(
                    VmStat(
                        page_size=vm["page_size"],
                        pages=vm.get("pages", {}),
                        raw="",
                        unmapped_labels=vm.get("unmapped_labels", {}),
                    )
                    if vm
                    else None
                ),
                swap_usage=(
                    SwapUsage(
                        swap["total_bytes"], swap["used_bytes"], swap["free_bytes"], ""
                    )
                    if swap
                    else None
                ),
                errors=system.get("errors", {}),
            )
        )
    return out


def validate_run(run_dir: Path, *, as_json: bool = False) -> int:
    """Inspect a run directory and report per-scope status."""
    run_dir = Path(run_dir)
    scopes: list[ScopeStatus] = []
    artifacts: dict[str, str] = {}

    for name in REQUIRED_ARTIFACTS:
        p = run_dir / name
        artifacts[name] = "present" if p.exists() else "MISSING"

    summary: dict[str, Any] = {}
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text())
        except json.JSONDecodeError as exc:
            summary = {"_parse_error": str(exc)}

    # ---- scope: system / zero-swapout ----------------------------------------
    rows = _read_jsonl(run_dir / "memory.jsonl")
    if not rows:
        scopes.append(
            ScopeStatus(
                "system_zero_swapout",
                INCONCLUSIVE,
                "memory.jsonl has no samples; the swapout counter was not observed over the run",
            )
        )
    else:
        samples = _samples_from_memory_log(rows)
        delta = evaluate_swap_delta(samples[0], samples[-1], intermediate=samples[1:-1])
        status = {PASS: PASS, FAIL: FAIL, INCONCLUSIVE: INCONCLUSIVE}[delta.status]
        detail = (
            f"Swapouts {delta.start_pages} -> {delta.end_pages} over {len(samples)} samples "
            f"({delta.delta_pages} page(s), page_size={samples[0].vm_stat.page_size if samples[0].vm_stat else None})"
        )
        if delta.reason:
            detail += f"; {delta.reason}"
        scopes.append(
            ScopeStatus(
                "system_zero_swapout",
                status,
                detail,
                evidence=["memory.jsonl"] + (["raw_vm_stat.txt"] if (run_dir / "raw_vm_stat.txt").exists() else []),
            )
        )
        if (run_dir / "raw_vm_stat.txt").exists() is False:
            scopes.append(
                ScopeStatus(
                    "raw_vm_stat_preserved",
                    INCONCLUSIVE,
                    "raw_vm_stat.txt is absent; the parse cannot be audited against the tool output",
                )
            )

    # ---- scope: output ------------------------------------------------------
    outputs = sorted(run_dir.glob("*.mp4"))
    if not outputs:
        scopes.append(ScopeStatus("video_output", UNVERIFIED, "no .mp4 in the run directory"))
    else:
        sizes = {p.name: p.stat().st_size for p in outputs}
        nonzero = all(s > 0 for s in sizes.values())
        scopes.append(
            ScopeStatus(
                "video_output",
                PASS if nonzero else FAIL,
                f"{len(outputs)} file(s): "
                + ", ".join(f"{n} ({s} bytes)" for n, s in sizes.items())
                + ". A present file is not by itself evidence the pipeline completed; see the stage scopes.",
                evidence=[p.name for p in outputs],
            )
        )

    # ---- scope: stages actually executed ------------------------------------
    events = _read_jsonl(run_dir / "events.jsonl")
    stages_seen = sorted({e.get("stage") for e in events if e.get("stage")})
    if not events:
        scopes.append(
            ScopeStatus("pipeline_stages", UNVERIFIED, "events.jsonl is empty; no stage was recorded")
        )
    else:
        scopes.append(
            ScopeStatus(
                "pipeline_stages",
                PASS,
                f"stages observed: {', '.join(stages_seen) or 'none'}",
                evidence=["events.jsonl"],
            )
        )
        errors = [e for e in events if e.get("error")]
        if errors:
            scopes.append(
                ScopeStatus("runtime_errors", FAIL, f"{len(errors)} event(s) carried an error")
            )

    # ---- scope: artifact completeness ---------------------------------------
    missing = [n for n, s in artifacts.items() if s == "MISSING"]
    scopes.append(
        ScopeStatus(
            "artifact_completeness",
            PASS if not missing else INCONCLUSIVE,
            "all required artifacts present" if not missing else f"missing: {', '.join(missing)}",
            evidence=[f"{n}:{s}" for n, s in artifacts.items()],
        )
    )

    # ---- scopes that only the runner can establish --------------------------
    declared = summary.get("scopes", {})
    for name, default_detail in (
        ("cpu_unit_tests", "not recorded by the runner"),
        ("mps_block_tests", "not run"),
        ("real_weight_e2e", "not run"),
        ("comfyui_node", "not implemented (optional stage P7)"),
    ):
        entry = declared.get(name)
        if isinstance(entry, dict):
            scopes.append(ScopeStatus(name, str(entry.get("status", UNVERIFIED)), str(entry.get("detail", "")), entry.get("evidence", [])))
        else:
            scopes.append(ScopeStatus(name, UNVERIFIED, default_detail))

    verdict = {
        "run_dir": str(run_dir),
        "scopes": [s.to_dict() for s in scopes],
        "artifacts": artifacts,
        "overall": _overall(scopes),
    }

    if as_json:
        print(json.dumps(verdict, indent=2))
    else:
        print(f"run: {run_dir}")
        for s in scopes:
            print(f"  {s.status:14} {s.name:24} {s.detail}")
        print(f"\n  artifacts: " + ", ".join(f"{n}={v}" for n, v in artifacts.items()))
        print(f"  OVERALL: {verdict['overall']}")

    return 0 if verdict["overall"] in (PASS, UNVERIFIED) else 1


def _overall(scopes: list[ScopeStatus]) -> str:
    """Reduce the scopes to one word without overstating anything.

    A FAIL anywhere dominates.  Otherwise the weakest non-pass status wins:
    ``INCONCLUSIVE`` beats ``UNVERIFIED`` beats ``PASS``, because a run that
    could not be measured must never be summarised as a run that passed.
    """
    statuses = {s.status for s in scopes}
    if FAIL in statuses:
        return FAIL
    if INCONCLUSIVE in statuses:
        return INCONCLUSIVE
    if BLOCKED in statuses:
        return BLOCKED
    if UNVERIFIED in statuses:
        return UNVERIFIED
    return PASS
