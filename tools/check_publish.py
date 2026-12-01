#!/usr/bin/env python3
"""Check the exact Git index for accidental private data before publishing.

Only file names and line numbers are reported, never matching secret values.
This heuristic check complements manual review; it is not a security guarantee.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = {
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"),
    "GitHub credential": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    "provider credential": re.compile(r"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16})\b"),
    "personal absolute path": re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/|/Volumes/[A-Za-z0-9][^\n\"'`]*"),
    "credential in URL": re.compile(r"https?://[^\s/@:]+:[^\s/@]+@"),
    "literal credential": re.compile(r'''(?i)(?:api_key|access_token|auth_token|password|secret_key)\s*[=:]\s*["'][A-Za-z0-9_+/=-]{12,}["']'''),
}
BLOCKED_DIRS = {"upstream", "models", ".venv", "venv", "runs", "reports", "outputs", ".aws", ".ssh", ".codex", ".agents", "__pycache__"}
BLOCKED_SUFFIXES = {".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".mp4", ".wav", ".pem", ".key", ".pyc"}


def check() -> int:
    names = subprocess.check_output(["git", "ls-files", "--cached", "-z"], cwd=ROOT).decode().split("\0")
    count = 0
    failures = []
    for name in filter(None, names):
        p = Path(name)
        count += 1
        if set(p.parts) & BLOCKED_DIRS or p.suffix in BLOCKED_SUFFIXES or p.name.startswith(".env") and p.name != ".env.example":
            failures.append(f"{name}: forbidden publication artifact")
            continue
        data = subprocess.check_output(["git", "show", f":{name}"], cwd=ROOT)
        if len(data) > 2 * 1024 * 1024 or b"\0" in data:
            failures.append(f"{name}: oversized or binary file needs manual exclusion")
            continue
        for number, line in enumerate(data.decode("utf-8").splitlines(), 1):
            for label, rule in RULES.items():
                if rule.search(line):
                    failures.append(f"{name}:{number}: {label}")
    for failure in failures:
        print(failure)
    print(f"Checked {count} staged files; {len(failures)} finding(s).")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(check())
