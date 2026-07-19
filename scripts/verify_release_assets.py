#!/usr/bin/env python3
"""Verify ignored/local release assets against a tracked SHA-256 manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KNOWN_SCOPES = {"minimal", "serving_demo", "evaluation", "training", "strict"}
SHA256_RE = re.compile(r"[0-9a-f]{64}")


def infer_project_root(manifest: Path, *, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    resolved = manifest.resolve()
    if resolved.parent.name.lower() == "release":
        return resolved.parent.parent.resolve()
    return Path.cwd().resolve()


def _safe_path(root: Path, logical: object) -> Path:
    if type(logical) is not str or not logical or "\\" in logical or ":" in logical:
        raise ValueError("asset path must be one portable relative POSIX path")
    pure = PurePosixPath(logical)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise ValueError("asset path is absolute or attempts to escape the project root")
    resolved = root.resolve().joinpath(*pure.parts).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("asset path escapes the project root") from exc
    return resolved


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_assets(
    manifest_path: str | Path,
    *,
    project_root: str | Path = PROJECT_ROOT,
    scope: str = "minimal",
) -> dict[str, Any]:
    if scope not in KNOWN_SCOPES:
        raise ValueError(f"unknown release asset scope: {scope}")
    manifest_file = Path(manifest_path).resolve()
    payload = yaml.safe_load(manifest_file.read_text(encoding="utf-8"))
    if (
        type(payload) is not dict
        or set(payload) != {"artifact_kind", "assets", "schema_version"}
        or payload.get("artifact_kind") != "research_prototype_asset_manifest"
        or payload.get("schema_version") != 1
        or type(payload.get("assets")) is not list
    ):
        raise ValueError("release asset manifest schema mismatch")
    root = Path(project_root).resolve()
    selected: list[dict[str, Any]] = []
    ids: set[str] = set()
    for raw in payload["assets"]:
        if type(raw) is not dict or set(raw) != {
            "id", "path", "redistribution", "required_for", "restore", "sha256", "size_bytes"
        }:
            raise ValueError("release asset record schema mismatch")
        asset_id = raw["id"]
        if type(asset_id) is not str or not asset_id or asset_id in ids:
            raise ValueError("release asset IDs must be unique nonempty strings")
        ids.add(asset_id)
        scopes = raw["required_for"]
        if (
            type(scopes) is not list
            or not scopes
            or any(type(item) is not str or item not in KNOWN_SCOPES for item in scopes)
        ):
            raise ValueError(f"release asset required_for scope mismatch: {asset_id}")
        path = _safe_path(root, raw["path"])
        expected_sha = raw["sha256"]
        expected_size = raw["size_bytes"]
        if (
            type(expected_sha) is not str
            or SHA256_RE.fullmatch(expected_sha) is None
            or type(expected_size) is not int
            or expected_size < 0
            or raw["redistribution"] not in {"included", "local_only", "rebuild_only"}
            or type(raw["restore"]) is not dict
        ):
            raise ValueError(f"release asset contract mismatch: {asset_id}")
        if scope not in scopes:
            continue
        record = {
            "id": asset_id,
            "path": raw["path"],
            "expected_sha256": expected_sha,
            "expected_size_bytes": expected_size,
        }
        if not path.is_file():
            record["status"] = "missing"
        elif path.stat().st_size != expected_size:
            record.update({"actual_size_bytes": path.stat().st_size, "status": "size_mismatch"})
        else:
            actual_sha = _sha256(path)
            record.update(
                {
                    "actual_sha256": actual_sha,
                    "actual_size_bytes": path.stat().st_size,
                    "status": "pass" if actual_sha == expected_sha else "hash_mismatch",
                }
            )
        selected.append(record)
    return {
        "artifact_kind": "research_prototype_asset_verification",
        "schema_version": 1,
        "manifest": str(manifest_file),
        "scope": scope,
        "verified": sum(item["status"] == "pass" for item in selected),
        "required": len(selected),
        "status": "pass" if all(item["status"] == "pass" for item in selected) else "fail",
        "assets": selected,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("release/asset_manifest.yaml")
    )
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--scope", choices=sorted(KNOWN_SCOPES), default="minimal")
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    project_root = infer_project_root(args.manifest, explicit=args.project_root)
    report = verify_assets(args.manifest, project_root=project_root, scope=args.scope)
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded, encoding="utf-8", newline="\n")
    print(encoded, end="")
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
