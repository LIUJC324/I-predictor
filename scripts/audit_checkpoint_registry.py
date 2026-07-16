#!/usr/bin/env python3
"""Verify all checkpoint profiles, hashes, contracts, and fallback outcomes."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import CheckpointRegistry, CheckpointResolutionError  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        type=Path,
        default=PROJECT_ROOT / "configs" / "checkpoint_registry.yaml",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
    )
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    return parser.parse_args()


def resolve_output_paths(
    *,
    run_id: str | None,
    output_root: Path | None,
    output_json: Path | None,
    output_md: Path | None,
) -> tuple[Path, Path]:
    if bool(run_id) != bool(output_root):
        raise ValueError("--run-id and --output-root must be paired")
    if run_id:
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id) is None:
            raise ValueError("run_id must be one portable path component")
        if output_json is not None or output_md is not None:
            raise ValueError("formal run output paths are fixed; omit output overrides")
        component = output_root.resolve() / run_id / "checkpoint_registry"
        return (
            component / "checkpoint_registry_audit.json",
            component / "checkpoint_registry_audit.md",
        )
    legacy = PROJECT_ROOT / "outputs" / "diagnostics"
    return (
        (output_json or legacy / "checkpoint_registry_audit.json").resolve(),
        (output_md or legacy / "checkpoint_registry_audit.md").resolve(),
    )


def audit_registry(registry: CheckpointRegistry) -> Dict[str, Any]:
    profiles = []
    for profile_id in sorted(registry.profiles):
        try:
            resolved = registry.resolve_profile(profile_id)
            item = {
                "profile_id": profile_id,
                "status": "warning" if resolved.fallback_used else "pass",
                **resolved.to_dict(),
            }
        except CheckpointResolutionError as exc:
            item = {
                "profile_id": profile_id,
                "status": "fail",
                "error": str(exc),
            }
        profiles.append(item)

    statuses = {str(item["status"]) for item in profiles}
    if "fail" in statuses:
        status = "fail"
    elif "warning" in statuses:
        status = "warning"
    else:
        status = "pass"
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "registry": str(registry.registry_path),
        "num_checkpoints": len(registry.checkpoints),
        "num_profiles": len(profiles),
        "profiles": profiles,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Checkpoint 注册表审计",
        "",
        f"- 状态: `{report['status']}`",
        f"- 注册表: `{report['registry']}`",
        f"- Checkpoint 数: `{report['num_checkpoints']}`",
        f"- Profile 数: `{report['num_profiles']}`",
        "",
        "| Profile | 状态 | Checkpoint | 生命周期 | Tracker | Fallback | 说明 |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in report["profiles"]:
        detail = str(item.get("error") or item.get("fallback_reason") or "")
        lines.append(
            f"| {item['profile_id']} | {item['status']} | "
            f"{item.get('checkpoint_id', '-')} | {item.get('lifecycle', '-')} | "
            f"{item.get('tracker_type', '-')} | {item.get('fallback_used', '-')} | {detail} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    output_json, output_md = resolve_output_paths(
        run_id=args.run_id,
        output_root=args.output_root,
        output_json=args.output_json,
        output_md=args.output_md,
    )
    registry = CheckpointRegistry.from_yaml(
        args.registry.resolve(),
        project_root=PROJECT_ROOT,
    )
    report = audit_registry(registry)
    if args.run_id:
        report["run_id"] = args.run_id
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "output_json": str(output_json),
                "output_md": str(output_md),
                "profiles": report["num_profiles"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if report["status"] == "fail":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
