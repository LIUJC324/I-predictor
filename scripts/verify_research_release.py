#!/usr/bin/env python3
"""Verify a built research release bundle as one complete immutable inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any


SHA256_RE = re.compile(r"[0-9a-f]{64}")
MANIFEST_KEYS = {
    "artifact_kind",
    "artifacts",
    "boundary",
    "release_version",
    "run_id",
    "schema_version",
    "source",
    "status",
}


def canonical_json_bytes(payload: object) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_object(root: Path, logical: object) -> Path:
    if type(logical) is not str or not logical or "\\" in logical or ":" in logical:
        raise ValueError("release artifact path must be portable POSIX relative path")
    pure = PurePosixPath(logical)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise ValueError("release artifact path attempts to escape bundle root")
    path = root.joinpath(*pure.parts).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("release artifact path escapes bundle root") from exc
    return path


def verify_release_bundle(manifest_path: str | Path) -> dict[str, Any]:
    manifest_file = Path(manifest_path).resolve()
    root = manifest_file.parent
    raw = manifest_file.read_bytes()
    try:
        manifest = json.loads(
            raw.decode("utf-8"),
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)),
        )
    except Exception as exc:
        raise ValueError(f"release manifest is invalid JSON: {exc}") from exc
    if (
        type(manifest) is not dict
        or set(manifest) != MANIFEST_KEYS
        or canonical_json_bytes(manifest) != raw
        or manifest.get("artifact_kind") != "research_prototype_release_manifest"
        or manifest.get("schema_version") != 1
        or manifest.get("status") != "pass"
        or type(manifest.get("artifacts")) is not dict
    ):
        raise ValueError("release manifest schema or canonical encoding mismatch")
    boundary = manifest.get("boundary")
    if (
        boundary
        != {
            "included": "research_prototype",
            "excluded": ["production_autonomy", "safety_certification"],
        }
    ):
        raise ValueError("release boundary mismatch")
    reports: list[dict[str, Any]] = []
    expected_paths: set[str] = set()
    for logical, record in manifest["artifacts"].items():
        path = _safe_object(root, logical)
        expected_paths.add(logical)
        if (
            type(record) is not dict
            or set(record) != {"sha256", "size_bytes"}
            or type(record.get("sha256")) is not str
            or SHA256_RE.fullmatch(record["sha256"]) is None
            or type(record.get("size_bytes")) is not int
            or record["size_bytes"] < 0
        ):
            raise ValueError(f"release artifact record mismatch: {logical}")
        result = {"path": logical}
        if not path.is_file():
            result["status"] = "missing"
        elif path.stat().st_size != record["size_bytes"]:
            result.update(
                {"actual_size_bytes": path.stat().st_size, "status": "size_mismatch"}
            )
        else:
            actual_sha = _sha256(path)
            result.update(
                {
                    "actual_sha256": actual_sha,
                    "status": "pass" if actual_sha == record["sha256"] else "hash_mismatch",
                }
            )
        reports.append(result)
    actual_paths = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.resolve() != manifest_file
    }
    for logical in sorted(actual_paths - expected_paths):
        reports.append({"path": logical, "status": "unexpected"})
    for logical in sorted(expected_paths - actual_paths):
        if not any(item["path"] == logical for item in reports):
            reports.append({"path": logical, "status": "missing"})
    return {
        "artifact_kind": "research_prototype_release_verification",
        "schema_version": 1,
        "release_version": manifest["release_version"],
        "run_id": manifest["run_id"],
        "status": "pass" if all(item["status"] == "pass" for item in reports) else "fail",
        "verified": sum(item["status"] == "pass" for item in reports),
        "required": len(expected_paths),
        "artifacts": reports,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)
    report = verify_release_bundle(args.manifest)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
