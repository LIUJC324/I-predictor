#!/usr/bin/env python3
"""Build a source archive, wheel, evidence bundle, and terminal release manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
PROFILE_KEYS = {
    "artifact_kind",
    "asset_manifest",
    "boundary",
    "coordinate_frame",
    "default_checkpoint_profile",
    "distribution_name",
    "environment_constraints",
    "evidence",
    "expected_checkpoint_id",
    "feature_contract",
    "idsafe_candidate_state",
    "known_warnings",
    "release_version",
    "schema_version",
}
EVIDENCE_KEYS = {
    "acceptance_report",
    "full_health_check",
    "idsafe_selection_decision",
    "idsafe_selection_evaluation",
    "idsafe_selection_staging",
    "manual_review",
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


def load_release_profile(path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if (
        type(payload) is not dict
        or set(payload) != PROFILE_KEYS
        or payload.get("artifact_kind") != "research_prototype_release_profile"
        or payload.get("schema_version") != 1
        or payload.get("distribution_name") != "i-predictor-research"
        or payload.get("feature_contract") != "legacy_zero_context_v1"
        or payload.get("coordinate_frame") != "pixel"
        or payload.get("idsafe_candidate_state") != "candidate_rejected_m2_blocked"
        or payload.get("boundary")
        != {
            "included": "research_prototype",
            "excluded": ["production_autonomy", "safety_certification"],
        }
        or type(payload.get("known_warnings")) is not list
        or not payload["known_warnings"]
        or type(payload.get("evidence")) is not dict
        or set(payload["evidence"]) != EVIDENCE_KEYS
    ):
        raise ValueError("research release profile schema or boundary mismatch")
    if payload["expected_checkpoint_id"].startswith("public_v2_bytetrack_idsafe_v2_"):
        raise ValueError("rejected idsafe candidate cannot be the default release checkpoint")
    return dict(payload)


def _git(args: list[str]) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def capture_source_state() -> dict[str, Any]:
    revision = _git(["rev-parse", "HEAD"])
    lines = sorted(
        line
        for line in _git(["status", "--porcelain=v1", "--untracked-files=all"]).splitlines()
        if line
    )
    return {
        "git_revision": revision,
        "git_dirty": bool(lines),
        "git_dirty_paths": lines,
        "git_dirty_content_sha256": hashlib.sha256(canonical_json_bytes(lines)).hexdigest(),
    }


def _project_path(logical: object) -> Path:
    if type(logical) is not str or not logical or "\\" in logical or ":" in logical:
        raise ValueError("release profile path must be portable POSIX relative path")
    pure = PurePosixPath(logical)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise ValueError("release profile path escapes project root")
    path = PROJECT_ROOT.joinpath(*pure.parts).resolve()
    path.relative_to(PROJECT_ROOT.resolve())
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inventory(root: Path) -> dict[str, dict[str, int | str]]:
    return {
        path.relative_to(root).as_posix(): {
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "release_manifest.json"
    }


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(payload))


def _copy_metadata(profile_path: Path, profile: Mapping[str, Any], run_root: Path) -> None:
    metadata_root = run_root / "metadata"
    metadata_root.mkdir()
    shutil.copyfile(profile_path, metadata_root / "release_profile.yaml")
    shutil.copyfile(
        _project_path(profile["asset_manifest"]), metadata_root / "asset_manifest.yaml"
    )
    shutil.copyfile(
        _project_path(profile["environment_constraints"]),
        metadata_root / "research_prototype_py311.txt",
    )


def _copy_included_evidence(profile: Mapping[str, Any], run_root: Path) -> None:
    asset_manifest = yaml.safe_load(
        _project_path(profile["asset_manifest"]).read_text(encoding="utf-8")
    )
    for item in asset_manifest["assets"]:
        if item["redistribution"] != "included":
            continue
        source = _project_path(item["path"])
        target = run_root / "evidence" / str(item["id"]) / source.name
        target.parent.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(source, target)


def build_demo_assets(
    *,
    acceptance_path: Path,
    health_path: Path,
    selection_path: Path,
    manual_review_path: Path,
    run_root: Path,
) -> None:
    """Copy the terminal reports and materialize an immediately viewable dashboard."""

    from scripts.generate_research_demo import generate_demo

    audit_root = run_root / "audit"
    audit_root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(acceptance_path, audit_root / "acceptance_report.json")
    shutil.copyfile(health_path, audit_root / "health_check_full.json")
    generate_demo(
        acceptance_path=acceptance_path,
        health_path=health_path,
        selection_path=selection_path,
        manual_review_path=manual_review_path,
        output_dir=run_root / "demo",
    )


def _build_archives(profile: Mapping[str, Any], run_root: Path) -> None:
    version = str(profile["release_version"])
    source_dir = run_root / "source"
    wheel_dir = run_root / "wheel"
    logs = run_root / "logs"
    source_dir.mkdir()
    wheel_dir.mkdir()
    logs.mkdir()
    source_zip = source_dir / f"i-predictor-research-{version}.zip"
    subprocess.run(
        [
            "git",
            "archive",
            "--format=zip",
            f"--prefix=i-predictor-research-{version}/",
            f"--output={source_zip}",
            "HEAD",
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        temp_root = Path(tmp)
        plain_zip = temp_root / "source.zip"
        subprocess.run(
            ["git", "archive", "--format=zip", f"--output={plain_zip}", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
        )
        checkout = temp_root / "checkout"
        checkout.mkdir()
        with zipfile.ZipFile(plain_zip) as archive:
            archive.extractall(checkout)
        env = dict(os.environ)
        env["SOURCE_DATE_EPOCH"] = _git(["show", "-s", "--format=%ct", "HEAD"])
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                str(checkout),
                "--no-deps",
                "--no-build-isolation",
                "--wheel-dir",
                str(wheel_dir),
            ],
            cwd=checkout,
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        (logs / "wheel_stdout.txt").write_text(process.stdout, encoding="utf-8", newline="\n")
        (logs / "wheel_stderr.txt").write_text(process.stderr, encoding="utf-8", newline="\n")
        if process.returncode != 0:
            raise RuntimeError(f"wheel build failed with exit code {process.returncode}")
    wheels = list(wheel_dir.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"expected exactly one wheel, found {len(wheels)}")


def build_release(
    *,
    profile_path: Path,
    output_root: Path,
    run_id: str,
    expected_git_revision: str | None,
    require_clean_source: bool,
) -> Path:
    from scripts.verify_release_assets import verify_assets
    from src.preflight import load_exact_constraints, verify_environment

    if RUN_ID_RE.fullmatch(run_id) is None:
        raise ValueError("run_id must be one portable path component")
    profile_path = profile_path.resolve()
    profile = load_release_profile(profile_path)
    source = capture_source_state()
    if expected_git_revision and source["git_revision"] != expected_git_revision:
        raise RuntimeError("release source revision mismatch")
    if require_clean_source and source["git_dirty"]:
        raise RuntimeError("release build requires a clean source tree")
    pins = load_exact_constraints(_project_path(profile["environment_constraints"]))
    environment = verify_environment(pins=pins)
    if environment["status"] != "pass":
        raise RuntimeError("release environment preflight failed")
    assets = verify_assets(
        _project_path(profile["asset_manifest"]), project_root=PROJECT_ROOT, scope="strict"
    )
    if assets["status"] != "pass":
        raise RuntimeError("strict release asset verification failed")
    run_root = output_root.resolve() / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    _write_json(run_root / "audit/environment_preflight.json", environment)
    _write_json(run_root / "audit/asset_verification.json", assets)
    evidence = profile["evidence"]
    build_demo_assets(
        acceptance_path=_project_path(evidence["acceptance_report"]),
        health_path=_project_path(evidence["full_health_check"]),
        selection_path=_project_path(evidence["idsafe_selection_decision"]),
        manual_review_path=_project_path(evidence["manual_review"]),
        run_root=run_root,
    )
    _copy_metadata(profile_path, profile, run_root)
    _copy_included_evidence(profile, run_root)
    _build_archives(profile, run_root)
    manifest = {
        "artifact_kind": "research_prototype_release_manifest",
        "artifacts": _inventory(run_root),
        "boundary": profile["boundary"],
        "release_version": str(profile["release_version"]),
        "run_id": run_id,
        "schema_version": 1,
        "source": source,
        "status": "pass",
    }
    manifest_path = run_root / "release_manifest.json"
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    from scripts.verify_research_release import verify_release_bundle

    verified = verify_release_bundle(manifest_path)
    if verified["status"] != "pass":
        raise RuntimeError("new release bundle did not verify")
    return manifest_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release-profile", type=Path, default=PROJECT_ROOT / "release/release_profile.yaml"
    )
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs/releases")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--expected-git-revision")
    parser.add_argument("--require-clean-source", action="store_true")
    args = parser.parse_args(argv)
    manifest = build_release(
        profile_path=args.release_profile,
        output_root=args.output_root,
        run_id=args.run_id,
        expected_git_revision=args.expected_git_revision,
        require_clean_source=args.require_clean_source,
    )
    print(json.dumps({"manifest": str(manifest), "status": "pass"}, indent=2))


if __name__ == "__main__":
    main()
