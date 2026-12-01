"""Command line entry points.

Each subcommand is scoped so that it cannot accidentally do more than it says:

* ``probe`` loads no model at all;
* ``inspect`` reads only checkpoint headers;
* ``plan`` builds no weights;
* ``test-block`` never constructs the full transformer;
* ``generate`` refuses to start unless pre-flight passes;
* ``validate-run`` reports status from recorded measurements, and a present MP4
  is never on its own grounds for a pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ltx_ssd import __version__
from ltx_ssd.checkpoint_inspector import build_manifest, require_components, write_block_csv
from ltx_ssd.config import ConfigError, dump_config, load_config, strict_profile_dict
from ltx_ssd.memory_plan import build_plan, mps_fraction
from ltx_ssd.probe import run_probe, write_report
from ltx_ssd.telemetry import json_dumps

GIB = 2**30

DEFAULT_UPSTREAM = Path(__file__).resolve().parents[2] / "upstream"


def _print(obj: Any, *, as_json: bool, out: Path | None = None) -> None:
    text = json_dumps(obj) if as_json else _human(obj)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    print(text)


def _human(obj: Any, indent: int = 0) -> str:
    pad = "  " * indent
    if isinstance(obj, dict):
        return "\n".join(f"{pad}{k}: {_human(v, indent + 1)}" for k, v in obj.items())
    if isinstance(obj, list):
        return "\n".join(f"{pad}- {_human(v, indent + 1)}" for v in obj)
    return str(obj)


# --------------------------------------------------------------------------- #
# probe
# --------------------------------------------------------------------------- #


def cmd_probe(args: argparse.Namespace) -> int:
    storage_paths = [Path(p) for p in (args.storage or [])]
    report = run_probe(upstream_repo=Path(args.upstream), storage_paths=storage_paths)
    payload = report.to_dict()
    _print(payload, as_json=args.json, out=Path(args.output) if args.output else None)
    if args.output:
        print(f"\nwrote {args.output}", file=sys.stderr)
    return 0


# --------------------------------------------------------------------------- #
# inspect
# --------------------------------------------------------------------------- #


def _resolve_checkpoint_paths(args: argparse.Namespace) -> list[Path]:
    if args.checkpoint:
        return [Path(p) for p in args.checkpoint]
    if args.config:
        config = load_config(Path(args.config))
        return [Path(p) for p in config.model.checkpoint_paths]
    raise SystemExit("provide --checkpoint PATH (repeatable) or --config FILE")


def cmd_inspect(args: argparse.Namespace) -> int:
    paths = _resolve_checkpoint_paths(args)
    target_dtype = "BF16"
    if args.config:
        target_dtype = load_config(Path(args.config)).model.target_dtype
    manifest = build_manifest(paths, target_dtype=target_dtype, allow_partial=args.allow_partial)
    payload = manifest.to_dict()
    payload["components_present"] = require_components(manifest)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json_dumps(payload) + "\n")
        print(f"wrote {out}", file=sys.stderr)
    if args.block_csv:
        write_block_csv(manifest, Path(args.block_csv))
        print(f"wrote {args.block_csv}", file=sys.stderr)

    if args.json:
        _print(payload, as_json=True)
        return 0

    print(f"files           : {len(manifest.files)}")
    for f in manifest.files:
        marker = "  [INCOMPLETE]" if f.truncated else ""
        print(f"  {f.path.name}: {f.size_bytes / GIB:.3f} GiB, {len(f.tensors)} tensors{marker}")
        print(f"    model_version: {f.metadata.get('model_version')!r}")
    print(f"blocks          : {len(manifest.blocks)}")
    print(f"  total stored  : {manifest.block_stored_bytes / GIB:.4f} GiB")
    print(f"  total runtime : {manifest.block_runtime_bytes / GIB:.4f} GiB")
    print(f"  max block     : stored {manifest.max_block_stored_bytes / GIB:.4f} GiB"
          f" / runtime {manifest.max_block_runtime_bytes / GIB:.4f} GiB")
    print(f"non-block       : {manifest.non_block_runtime_bytes / GIB:.4f} GiB runtime")
    for group, nbytes in sorted(manifest.non_block_bytes.items(), key=lambda kv: -kv[1]):
        print(f"    {nbytes / GIB:9.4f} GiB  {group}")
    print(f"components      : {payload['components_present']}")
    if manifest.notes:
        print("notes:")
        for note in manifest.notes:
            print(f"  - {note}")
    return 0


# --------------------------------------------------------------------------- #
# plan
# --------------------------------------------------------------------------- #


def cmd_plan(args: argparse.Namespace) -> int:
    from ltx_ssd.config import RunConfig

    if args.config:
        config = load_config(Path(args.config), checkpoint_paths=args.checkpoint)
    else:
        profile = strict_profile_dict()
        if args.checkpoint:
            profile["model"]["checkpoint_paths"] = list(args.checkpoint)
        config = RunConfig.from_dict(profile)
        config.validate()
    paths = [Path(p) for p in config.model.checkpoint_paths]
    if not paths:
        raise SystemExit("no checkpoint paths: pass --checkpoint or set model.checkpoint_paths in the config")

    manifest = build_manifest(
        paths, target_dtype=config.model.target_dtype, allow_partial=args.allow_partial
    )
    plan = build_plan(config, manifest)

    payload = plan.to_dict()
    payload["config"] = config.to_dict()
    payload["mps_fraction"] = (
        None if plan.mps_recommended_bytes is None or plan.mps_limit_bytes is None
        else mps_fraction(plan.mps_limit_bytes, plan.mps_recommended_bytes)
    )
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json_dumps(payload) + "\n")
        print(f"wrote {out}", file=sys.stderr)

    if args.json:
        _print(payload, as_json=True)
        return 1 if plan.verdict == "REJECT" else 0

    print(f"verdict         : {plan.verdict}")
    print(f"slot (stored)   : {plan.slot_stored_bytes / GIB:.4f} GiB")
    print(f"slot (runtime)  : {plan.slot_runtime_bytes / GIB:.4f} GiB")
    print(f"blocks          : {plan.block_count}")
    print(f"one full pass   : {plan.slot_stored_bytes * plan.block_count / GIB:.3f} GiB read from disk")
    print(f"working target  : {plan.working_set_target_bytes / GIB:.2f} GiB")
    if plan.mps_recommended_bytes:
        print(f"mps recommended : {plan.mps_recommended_bytes / GIB:.2f} GiB")
    if plan.mps_limit_bytes and plan.mps_recommended_bytes:
        print(f"mps limit       : {plan.mps_limit_bytes / GIB:.2f} GiB "
              f"(fraction {mps_fraction(plan.mps_limit_bytes, plan.mps_recommended_bytes):.4f})")
    print("\nstages:")
    for name, stage in plan.stages.items():
        flag = "" if stage.complete else "  [activation term unresolved]"
        print(f"  {name}: {stage.known_bytes / GIB:.3f} GiB known{flag}")
    if plan.rejections:
        print("\nREJECTIONS:")
        for r in plan.rejections:
            print(f"  - {r}")
    if plan.notes:
        print("\nnotes:")
        for n in plan.notes:
            print(f"  - {n}")
    return 1 if plan.verdict == "REJECT" else 0


# --------------------------------------------------------------------------- #
# profile scaffolding
# --------------------------------------------------------------------------- #


def cmd_init_profile(args: argparse.Namespace) -> int:
    out = Path(args.output)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; pass --force to overwrite")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(strict_profile_dict(), indent=2) + "\n")
    print(f"wrote {out}")
    return 0


def cmd_resolve(args: argparse.Namespace) -> int:
    """Fill in a config's null fields from a checkpoint and write it back out."""
    config = load_config(Path(args.config), checkpoint_paths=args.checkpoint)
    if not config.model.checkpoint_paths:
        raise SystemExit("config has no model.checkpoint_paths to resolve from; pass --checkpoint")
    manifest = build_manifest(
        [Path(p) for p in config.model.checkpoint_paths],
        target_dtype=config.model.target_dtype,
        allow_partial=args.allow_partial,
    )
    resolved = config.to_dict()
    first = manifest.files[0]
    version = str(first.metadata.get("model_version", "unknown"))
    resolved["model"]["version"] = version
    config_paths = resolved["model"]["checkpoint_paths"]
    if resolved["model"]["video_vae_path"] is None:
        resolved["model"]["video_vae_path"] = config_paths[0]
    if resolved["model"]["audio_vae_path"] is None:
        resolved["model"]["audio_vae_path"] = config_paths[0]
    resolved["_resolved"] = {
        "block_count": len(manifest.blocks),
        "max_block_stored_bytes": manifest.max_block_stored_bytes,
        "max_block_runtime_bytes": manifest.max_block_runtime_bytes,
        "components_present": require_components(manifest),
        "incomplete_files": [str(f.path) for f in manifest.files if f.truncated],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(resolved, indent=2) + "\n")
    print(f"wrote {out} (model_version={version!r})")
    return 0


# --------------------------------------------------------------------------- #
# not-yet-implemented stages
# --------------------------------------------------------------------------- #


def _todo(name: str, stage: str) -> int:
    print(
        f"`{name}` is not implemented yet (planned stage {stage}).\n"
        f"It is listed here so the CLI surface matches what is actually built; "
        f"invoking it does nothing rather than something unverified.",
        file=sys.stderr,
    )
    return 2


def cmd_test_block(args: argparse.Namespace) -> int:
    return _todo("test-block", "P4")


def cmd_generate(args: argparse.Namespace) -> int:
    return _todo("generate", "P5-P6")


def cmd_validate_run(args: argparse.Namespace) -> int:
    from ltx_ssd.report import validate_run

    return validate_run(Path(args.run_dir), as_json=args.json)


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ltx-ssd", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"ltx-ssd {__version__}")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a text summary")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("probe", help="record machine, MPS and operator capabilities (loads no model)")
    p.add_argument("--output", default=None)
    p.add_argument("--upstream", default=str(DEFAULT_UPSTREAM))
    p.add_argument("--storage", action="append", default=None, help="volume to describe (repeatable)")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("inspect", help="read checkpoint headers only (no payload)")
    p.add_argument("--config", default=None)
    p.add_argument("--checkpoint", action="append", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--block-csv", default=None)
    p.add_argument("--allow-partial", action="store_true", help="permit a still-downloading file")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("plan", help="compute the memory budget (builds no weights)")
    p.add_argument("--config", default=None)
    p.add_argument("--checkpoint", action="append", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--allow-partial", action="store_true")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("init-profile", help="write the strict low-memory profile")
    p.add_argument("--output", required=True)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_init_profile)

    p = sub.add_parser("resolve", help="fill a config's null fields from the checkpoint")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", action="append", default=None)
    p.add_argument("--output", required=True)
    p.add_argument("--allow-partial", action="store_true")
    p.set_defaults(func=cmd_resolve)

    p = sub.add_parser("test-block", help="correctness test of one streamed block")
    p.add_argument("--config", required=True)
    p.add_argument("--block", type=int, default=0)
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=cmd_test_block)

    p = sub.add_parser("generate", help="run the full pipeline")
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("validate-run", help="report status from a run's recorded measurements")
    p.add_argument("--run-dir", required=True)
    p.set_defaults(func=cmd_validate_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"not found: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
