"""Environment and capability probe (stage P0).

Records what this machine actually is and what PyTorch/MPS actually supports,
without allocating a model.  Every claim in the environment report is something
that was measured on this machine, so a later failure can be attributed to a
capability that was checked rather than assumed.

The operator probes are deliberately tiny.  Their job is to establish which
dtypes and kernels exist at all, not to benchmark anything: a probe that
allocates a realistic working set would consume the very headroom it exists to
characterise.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GIB = 2**30

# Environment variables that silently change MPS behaviour.  These are recorded
# rather than inherited unexamined: a fallback or a watermark left over from
# another project would change both the memory profile and where operators run.
WATCHED_ENV = (
    "PYTORCH_ENABLE_MPS_FALLBACK",
    "PYTORCH_MPS_HIGH_WATERMARK_RATIO",
    "PYTORCH_MPS_LOW_WATERMARK_RATIO",
    "PYTORCH_MPS_PREFER_METAL",
    "PYTORCH_MPS_FAST_MATH",
    "PYTORCH_MPS_HSC_USE_CTYPE",
    "PYTORCH_NO_CUDA_MEMORY_CACHING",
    "OMP_NUM_THREADS",
    "KMP_DUPLICATE_LIB_OK",
    "HF_HOME",
    "HF_HUB_OFFLINE",
    "MPS_SDPA_DISABLE",
)


def _sh(argv: list[str]) -> str | None:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _sysctl(name: str) -> str | None:
    return _sh(["sysctl", "-n", name])


@dataclass
class MachineInfo:
    model: str | None
    chip: str | None
    memsize_bytes: int | None
    ncpu: int | None
    machine: str | None
    os_version: str | None
    os_build: str | None
    python_executable: str
    python_version: str
    python_arch: str
    uptime_s: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "chip": self.chip,
            "memsize_bytes": self.memsize_bytes,
            "memsize_gib": None if self.memsize_bytes is None else round(self.memsize_bytes / GIB, 3),
            "ncpu": self.ncpu,
            "arch": self.machine,
            "os_version": self.os_version,
            "os_build": self.os_build,
            "python_executable": self.python_executable,
            "python_version": self.python_version,
            "python_arch": self.python_arch,
            "uptime_s": self.uptime_s,
        }


def probe_machine() -> MachineInfo:
    memsize = _sysctl("hw.memsize")
    try:
        boot = float(_sysctl("kern.boottime").split("sec = ")[1].split(",")[0])  # type: ignore[union-attr]
        uptime = time.time() - boot
    except (AttributeError, IndexError, ValueError):
        uptime = None
    return MachineInfo(
        model=_sysctl("hw.model"),
        chip=_sysctl("machdep.cpu.brand_string"),
        memsize_bytes=int(memsize) if memsize and memsize.isdigit() else None,
        ncpu=int(_sysctl("hw.ncpu") or 0) or None,
        machine=platform.machine(),
        os_version=platform.mac_ver()[0] or None,
        os_build=_sh(["sw_vers", "-buildVersion"]),
        python_executable=sys.executable,
        python_version=sys.version.split()[0],
        python_arch=platform.machine(),
        uptime_s=uptime,
    )


@dataclass
class StorageInfo:
    path: str
    exists: bool
    filesystem: str | None = None
    total_bytes: int | None = None
    free_bytes: int | None = None
    protocol: str | None = None
    removable: bool | None = None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "exists": self.exists,
            "filesystem": self.filesystem,
            "total_bytes": self.total_bytes,
            "free_bytes": self.free_bytes,
            "free_gib": None if self.free_bytes is None else round(self.free_bytes / GIB, 2),
            "protocol": self.protocol,
            "removable": self.removable,
            "note": self.note,
        }


def probe_storage(path: Path) -> StorageInfo:
    """Describe one volume.

    The transport matters for this project: weights are re-read on every
    denoising pass, so a USB-attached volume and an internal NVMe device are
    very different propositions even when they report the same free space.
    """
    path = Path(path)
    if not path.exists():
        return StorageInfo(str(path), exists=False, note="path does not exist")
    try:
        usage = shutil.disk_usage(path)
        total, free = usage.total, usage.free
    except OSError as exc:
        return StorageInfo(str(path), exists=True, note=f"disk_usage failed: {exc}")

    fs = protocol = None
    dev = _sh(["df", "-n", str(path)])
    if dev:
        lines = dev.splitlines()
        if len(lines) >= 2:
            device = lines[1].split()[0]
            info = _sh(["diskutil", "info", device])
            if info:
                for line in info.splitlines():
                    if "File System Personality:" in line:
                        fs = line.split(":", 1)[1].strip()
                    elif line.startswith("   Protocol:"):
                        protocol = line.split(":", 1)[1].strip()
    return StorageInfo(str(path), exists=True, filesystem=fs, total_bytes=total, free_bytes=free, protocol=protocol)


@dataclass
class OperatorProbe:
    name: str
    ok: bool
    detail: str | None = None
    value: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "detail": self.detail, "value": self.value}


def probe_operators() -> list[OperatorProbe]:
    """Exercise the dtypes and kernels this project depends on, at toy sizes."""
    results: list[OperatorProbe] = []
    try:
        import torch
    except ImportError as exc:
        return [OperatorProbe("import torch", False, str(exc))]

    def record(name: str, fn: Any) -> None:
        try:
            value = fn()
            results.append(OperatorProbe(name, True, value=value))
        except Exception as exc:  # noqa: BLE001 - a failed probe is a finding, not a crash
            results.append(OperatorProbe(name, False, f"{type(exc).__name__}: {exc}"))

    record("mps_available", lambda: torch.backends.mps.is_available())
    record("mps_built", lambda: torch.backends.mps.is_built())

    def bf16_matmul() -> str:
        a = torch.randn(64, 64, dtype=torch.bfloat16, device="mps")
        b = torch.randn(64, 64, dtype=torch.bfloat16, device="mps")
        c = a @ b
        torch.mps.synchronize()
        return f"ok, finite={bool(torch.isfinite(c).all().item())}"

    record("bf16_matmul_mps", bf16_matmul)

    def bf16_layernorm() -> str:
        x = torch.randn(4, 64, dtype=torch.bfloat16, device="mps")
        w = torch.ones(64, dtype=torch.bfloat16, device="mps")
        y = torch.nn.functional.layer_norm(x, (64,), w, None, 1e-6)
        torch.mps.synchronize()
        return f"ok, finite={bool(torch.isfinite(y).all().item())}"

    record("bf16_layer_norm_mps", bf16_layernorm)

    def rms_norm() -> str:
        x = torch.randn(4, 64, dtype=torch.bfloat16, device="mps")
        w = torch.ones(64, dtype=torch.bfloat16, device="mps")
        var = x.pow(2).mean(-1, keepdim=True)
        y = x * torch.rsqrt(var + 1e-6) * w
        torch.mps.synchronize()
        return f"ok, finite={bool(torch.isfinite(y).all().item())}"

    record("bf16_rms_norm_mps", rms_norm)

    def sdpa() -> str:
        q = torch.randn(1, 4, 128, 64, dtype=torch.bfloat16, device="mps")
        out = torch.nn.functional.scaled_dot_product_attention(q, q, q)
        torch.mps.synchronize()
        return f"ok, shape={tuple(out.shape)}"

    record("bf16_sdpa_mps", sdpa)

    def fp8_storage() -> str:
        # float8 has no MPS compute path; only its presence as a storage dtype is
        # checked, because that determines whether an FP8 checkpoint could ever be
        # used without an explicit CPU-side dequantization step.
        t = torch.zeros(4, 4, dtype=torch.float8_e4m3fn, device="mps")
        return f"storage dtype accepted on {t.device}"

    record("fp8_storage_on_mps", fp8_storage)

    def fp8_matmul() -> str:
        a = torch.zeros(8, 8, dtype=torch.float8_e4m3fn, device="mps")
        return str(tuple((a @ a).shape))

    record("fp8_matmul_on_mps", fp8_matmul)

    def fp8_upcast_cpu() -> str:
        w = (torch.randn(64, 64) * 0.05).to(torch.float8_e4m3fn)
        scale = torch.tensor(0.031, dtype=torch.float32)
        dq = (w.to(torch.float32) * scale).to(torch.bfloat16)
        return f"ok, dtype={dq.dtype}, finite={bool(torch.isfinite(dq).all().item())}"

    record("fp8_dequant_on_cpu", fp8_upcast_cpu)

    def mps_events() -> str:
        e = torch.mps.Event()
        e.record()
        e.wait()
        torch.mps.synchronize()
        return "record/wait/synchronize ok"

    record("mps_event_api", mps_events)

    def mps_allocator() -> str:
        cur = torch.mps.current_allocated_memory()
        rec = torch.mps.recommended_max_memory()
        return f"current={cur} recommended={rec}"

    record("mps_allocator_metrics", mps_allocator)

    def mps_memory_fraction_api() -> str:
        # Presence only: actually setting a fraction would change this process's
        # allocator for the remainder of the probe.
        return "available" if hasattr(torch.mps, "set_per_process_memory_fraction") else "missing"

    record("mps_set_memory_fraction_api", mps_memory_fraction_api)

    def attention_memory_scaling() -> str:
        """Measure how SDPA's peak allocation scales with sequence length.

        This is the question that actually matters, and it is deliberately not
        answered by asking which backend *names* are accepted.  ``sdpa_kernel``
        is a *preference* context: entering it and having the call succeed proves
        only that some backend ran, not that the named one did.  A probe that
        reported "FLASH_ATTENTION available" on that basis would overstate what
        this machine can do.

        Instead, peak MPS allocation is measured across a doubling sequence
        length.  Quadratic growth (roughly 4x per doubling) indicates a
        materialised score matrix; linear growth indicates a fused or chunked
        kernel.  The measurement is tiny (batch 1, few heads) so it cannot
        itself perturb the memory it is characterising.
        """
        import gc

        observations: list[str] = []
        previous_peak: int | None = None
        for seq in (512, 1024, 2048):
            gc.collect()
            torch.mps.synchronize()
            torch.mps.empty_cache()
            base = torch.mps.current_allocated_memory()
            q = torch.randn(1, 4, seq, 64, dtype=torch.bfloat16, device="mps")
            out = torch.nn.functional.scaled_dot_product_attention(q, q, q)
            torch.mps.synchronize()
            peak = torch.mps.current_allocated_memory()
            delta = peak - base
            growth = ""
            if previous_peak:
                growth = f", x{delta / previous_peak:.2f} vs previous"
            observations.append(f"seq={seq}: +{delta / 2**20:.1f} MiB{growth}")
            previous_peak = delta
            del q, out
        torch.mps.synchronize()
        torch.mps.empty_cache()
        return "; ".join(observations)

    record("sdpa_peak_scaling_mps", attention_memory_scaling)

    def sdpa_backend_accepted() -> str:
        """Names the backends whose preference context does not raise.

        Reported as *accepted*, never as *used*: see the scaling probe above for
        the measurement that actually distinguishes the implementations.
        """
        from torch.nn.attention import SDPBackend, sdpa_kernel

        accepted = []
        for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH", "CUDNN_ATTENTION"):
            backend = getattr(SDPBackend, name, None)
            if backend is None:
                continue
            try:
                q = torch.randn(1, 2, 16, 8, dtype=torch.bfloat16, device="mps")
                with sdpa_kernel(backend):
                    torch.nn.functional.scaled_dot_product_attention(q, q, q)
                torch.mps.synchronize()
                accepted.append(name)
            except Exception:  # noqa: BLE001 - rejection is the expected negative case
                continue
        return ",".join(accepted) or "none"

    record("sdpa_backend_names_accepted_mps", sdpa_backend_accepted)

    record("sdpa_fused_attention_under_cap", probe_fused_attention_in_subprocess)

    return results


# Configuration for the decisive attention test.  ``num_attention_heads`` and
# ``attention_head_dim`` mirror the transformer config read from the checkpoint,
# so the probe exercises the real shape rather than a convenient one.
ATTENTION_PROBE_SOURCE = '''
import sys, torch
heads, dim, seq, cap_gib = {heads}, {dim}, {seq}, {cap_gib}
torch.mps.set_per_process_memory_fraction(min(1.0, cap_gib * 2**30 / torch.mps.recommended_max_memory()))
needed = heads * seq * seq * 2 / 2**30
q = torch.randn(1, heads, seq, dim, dtype=torch.bfloat16, device="mps")
out = torch.nn.functional.scaled_dot_product_attention(q, q, q)
torch.mps.synchronize()
print(f"COMPLETED|{{needed:.2f}}|{{torch.mps.driver_allocated_memory()/2**30:.3f}}|{{out.shape[2]}}")
'''


def probe_fused_attention_in_subprocess() -> str:
    """Establish whether the MPS attention path materialises the score matrix.

    Run in a child process under a hard allocator cap, because the two possible
    outcomes differ by whether the process survives: at 32 heads and a 16384
    token sequence a materialised bf16 score tensor needs 16 GiB, which cannot
    fit under a 3 GiB cap, while a fused or streaming kernel finishes in about a
    gigabyte.  The cap is what makes the result unambiguous; interpreting a small
    allocation delta in-process would not have been.

    A crash here is contained: the child dies, the probe records the failure, and
    nothing about the parent's allocator is touched.
    """
    heads, dim, seq, cap_gib = 32, 128, 16384, 3.0
    source = ATTENTION_PROBE_SOURCE.format(heads=heads, dim=dim, seq=seq, cap_gib=cap_gib)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", source], capture_output=True, text=True, timeout=600, check=False
        )
    except subprocess.TimeoutExpired:
        return f"timed out at heads={heads} seq={seq} under a {cap_gib} GiB cap"
    stdout = proc.stdout.strip()
    if proc.returncode != 0 or not stdout.startswith("COMPLETED|"):
        tail = (proc.stderr or "").strip().splitlines()[-1:] or [""]
        return (
            f"did not complete at heads={heads} seq={seq} under a {cap_gib} GiB cap "
            f"(rc={proc.returncode}); last error: {tail[0][:200]}. Consistent with a materialised "
            f"score matrix, but also with a cap that is simply too small -- the two are not "
            f"distinguished by this run alone."
        )
    _, needed, used, out_seq = stdout.split("|")
    return (
        f"fused/streaming: heads={heads} seq={seq} completed under a {cap_gib} GiB cap using "
        f"{float(used):.3f} GiB, where a materialised score matrix alone would need {needed} GiB"
    )


def probe_mps_sdpa_package() -> dict[str, Any]:
    """Report the Apple-Silicon-specific attention package upstream depends on.

    Upstream declares ``mps-sdpa`` for darwin/arm64 and treats it as the
    automatic MPS attention backend, so its presence and version are part of the
    environment contract rather than an optional extra.
    """
    info: dict[str, Any] = {"installed": False}
    try:
        import mps_sdpa  # type: ignore[import-not-found]
    except ImportError as exc:
        info["detail"] = str(exc)
        return info
    info["installed"] = True
    info["version"] = getattr(mps_sdpa, "__version__", None)
    info["file"] = getattr(mps_sdpa, "__file__", None)
    return info


def probe_torch() -> dict[str, Any]:
    info: dict[str, Any] = {"available": False}
    try:
        import torch
    except ImportError as exc:
        info["detail"] = str(exc)
        return info
    info.update(
        available=True,
        version=torch.__version__,
        mps_available=torch.backends.mps.is_available(),
        mps_built=torch.backends.mps.is_built(),
        default_dtype=str(torch.get_default_dtype()),
        num_threads=torch.get_num_threads(),
        device_count=torch.mps.device_count() if torch.backends.mps.is_available() else 0,
    )
    if torch.backends.mps.is_available():
        info["recommended_max_memory"] = torch.mps.recommended_max_memory()
        info["recommended_max_memory_gib"] = round(torch.mps.recommended_max_memory() / GIB, 3)
    return info


def probe_upstream(repo: Path) -> dict[str, Any]:
    """Record the exact upstream commit and whether it is dirty."""
    repo = Path(repo)
    if not (repo / ".git").exists():
        return {"path": str(repo), "present": False}
    sha = _sh(["git", "-C", str(repo), "rev-parse", "HEAD"])
    dirty = _sh(["git", "-C", str(repo), "status", "--porcelain"])
    subject = _sh(["git", "-C", str(repo), "log", "-1", "--format=%cI %s"])
    return {
        "path": str(repo),
        "present": True,
        "commit": sha,
        "committed_at_subject": subject,
        "dirty": bool(dirty),
        "dirty_paths": (dirty or "").splitlines()[:50],
    }


def probe_packages() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("torch", "transformers", "safetensors", "numpy", "av", "einops", "tokengrams"):
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            out[name] = None
    try:
        import importlib.metadata as md

        for dist in ("ltx-core", "ltx-pipelines", "mps-sdpa"):
            try:
                out[dist] = md.version(dist)
            except md.PackageNotFoundError:
                out[dist] = None
    except ImportError:  # pragma: no cover
        pass
    return out


@dataclass
class EnvironmentReport:
    machine: MachineInfo
    storage: list[StorageInfo]
    torch: dict[str, Any]
    mps_sdpa: dict[str, Any]
    operators: list[OperatorProbe]
    upstream: dict[str, Any]
    packages: dict[str, Any]
    env: dict[str, str | None]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": time.time(),
            "machine": self.machine.to_dict(),
            "storage": [s.to_dict() for s in self.storage],
            "torch": self.torch,
            "mps_sdpa": self.mps_sdpa,
            "operators": [o.to_dict() for o in self.operators],
            "upstream": self.upstream,
            "packages": self.packages,
            "env": self.env,
            "warnings": self.warnings,
        }


def run_probe(*, upstream_repo: Path, storage_paths: list[Path]) -> EnvironmentReport:
    machine = probe_machine()
    storage = [probe_storage(p) for p in storage_paths]
    torch_info = probe_torch()
    sdpa = probe_mps_sdpa_package()
    operators = probe_operators()
    upstream = probe_upstream(upstream_repo)
    packages = probe_packages()
    env = {name: os.environ.get(name) for name in WATCHED_ENV}

    warnings: list[str] = []
    if torch_info.get("available") and not torch_info.get("mps_available"):
        warnings.append("MPS is not available; hardware-dependent stages are BLOCKED on this machine.")
    if not sdpa.get("installed"):
        warnings.append(
            "mps-sdpa is not installed. Upstream declares it for darwin/arm64 as the automatic MPS "
            "attention backend, so attention behaviour will differ from the supported configuration."
        )
    if env.get("PYTORCH_ENABLE_MPS_FALLBACK"):
        warnings.append(
            f"PYTORCH_ENABLE_MPS_FALLBACK={env['PYTORCH_ENABLE_MPS_FALLBACK']} is set. Unsupported "
            f"operators would run on the CPU without failing, which changes both the speed and the "
            f"memory profile being measured. This project runs with it unset."
        )
    for name in ("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_MPS_LOW_WATERMARK_RATIO"):
        if env.get(name):
            warnings.append(f"{name}={env[name]} is set and will interact with the configured allocator limit.")
    if upstream.get("present") and upstream.get("dirty"):
        warnings.append(
            "the upstream checkout has uncommitted changes; the recorded commit alone does not identify "
            "what ran. Inspect upstream.dirty_paths."
        )
    for s in storage:
        if s.exists and s.free_bytes is not None and s.free_bytes < 10 * GIB:
            warnings.append(f"{s.path} has only {s.free_bytes / GIB:.1f} GiB free.")
        if s.protocol and s.protocol.lower() == "usb":
            warnings.append(
                f"{s.path} is on a USB-attached device. Weights are re-read on every denoising pass, so "
                f"throughput and link stability both matter here."
            )

    return EnvironmentReport(
        machine=machine,
        storage=storage,
        torch=torch_info,
        mps_sdpa=sdpa,
        operators=operators,
        upstream=upstream,
        packages=packages,
        env=env,
        warnings=warnings,
    )


def write_report(report: EnvironmentReport, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, default=str) + "\n")
