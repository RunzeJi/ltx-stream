#!/usr/bin/env python3
"""Bounded, resumable ModelScope downloader for the LTX-2.3 SSD-streaming project.

Reads the authoritative file list + byte sizes from the ModelScope API and verifies
every file after transfer. Writes only under DEST_ROOT; never touches the user's
existing checkpoints or any other volume.

Usage:
    python3 tools/download_models.py [--only ltx|gemma]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEST_ROOT = Path(os.environ.get("LTX_MODELS_DIR", Path(__file__).resolve().parents[1] / "models")).expanduser().resolve()
LOG_PATH = Path(__file__).resolve().parent.parent / "reports" / "download.log"

REPOS: dict[str, tuple[str, str]] = {
    # key: (repo id, destination subdirectory)
    "ltx": ("Lightricks/LTX-2.3", "LTX-2.3"),
    "gemma": ("google/gemma-3-12b-it-qat-q4_0-unquantized", "gemma-3-12b-it-qat-q4_0-unquantized"),
}

# Only these files are needed. The Gemma encoder is loaded through
# GemmaAssets.from_root, which requires the tokenizer/processor sidecars, and the
# transformer's two-stage distilled pipeline additionally requires the upsampler.
WANTED: dict[str, set[str] | None] = {
    "ltx": {
        "ltx-2.3-22b-distilled-1.1.safetensors",
        "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
    },
    # None = every file in the repo (Gemma is sharded plus sidecar JSONs).
    "gemma": None,
}

GIB = 2**30


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as fh:
        fh.write(line + "\n")


def list_files(repo: str) -> list[tuple[str, int]]:
    url = f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
    with urllib.request.urlopen(url, timeout=60) as resp:
        payload = json.load(resp)
    if not payload.get("Success"):
        raise RuntimeError(f"ModelScope API error for {repo}: {str(payload)[:300]}")
    return [(f["Path"], int(f.get("Size") or 0)) for f in payload["Data"]["Files"]]


def download(repo: str, path: str, expected: int, dest: Path) -> bool:
    """Fetch one file with resume. Returns True when the final size matches."""
    url = f"https://modelscope.cn/models/{repo}/resolve/master/{path}"
    dest.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, 11):
        have = dest.stat().st_size if dest.exists() else 0
        if have == expected:
            return True
        if have > expected:  # truncated/oversized: restart from scratch
            log(f"  {path}: local {have} > expected {expected}; restarting")
            dest.unlink()
            have = 0

        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, dest.open("ab") as out:
                got = have
                last = time.time()
                while True:
                    chunk = resp.read(1 << 22)  # 4 MiB
                    if not chunk:
                        break
                    out.write(chunk)
                    got += len(chunk)
                    if time.time() - last >= 20:
                        pct = 100.0 * got / expected if expected else 0.0
                        log(f"  {path}: {got/GIB:.2f}/{expected/GIB:.2f} GiB ({pct:.1f}%)")
                        last = time.time()
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            log(f"  {path}: attempt {attempt} failed: {type(exc).__name__}: {exc}")

        if dest.exists() and dest.stat().st_size == expected:
            return True
        log(f"  {path}: attempt {attempt} incomplete, retrying")
        time.sleep(5)

    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, default=DEST_ROOT, help="Model root; defaults to LTX_MODELS_DIR or ./models")
    parser.add_argument("--only", choices=sorted(REPOS), default=None)
    args = parser.parse_args()
    models = args.models_dir.expanduser().resolve()

    log("=== download run started ===")
    keys = [args.only] if args.only else ["ltx", "gemma"]
    failures: list[str] = []

    for key in keys:
        repo, subdir = REPOS[key]
        dest_dir = models / subdir
        try:
            files = list_files(repo)
        except Exception as exc:  # noqa: BLE001 - surface any API failure as a logged error
            log(f"{repo}: cannot list files: {type(exc).__name__}: {exc}")
            failures.append(repo)
            continue

        wanted = WANTED[key]
        todo = [(p, s) for p, s in files if wanted is None or p in wanted]
        total = sum(s for _, s in todo)
        log(f"{repo}: {len(todo)} file(s), {total/GIB:.2f} GiB -> {dest_dir}")

        for path, size in todo:
            target = dest_dir / path
            if target.exists() and target.stat().st_size == size:
                log(f"  {path}: already complete ({size/GIB:.2f} GiB), skipping")
                continue
            log(f"  {path}: downloading ({size/GIB:.2f} GiB)")
            if download(repo, path, size, target):
                log(f"  {path}: OK ({size/GIB:.2f} GiB verified)")
            else:
                log(f"  {path}: FAILED")
                failures.append(path)

    if failures:
        log(f"=== finished WITH FAILURES: {failures} ===")
        return 1
    log("=== download run finished, all files verified ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
