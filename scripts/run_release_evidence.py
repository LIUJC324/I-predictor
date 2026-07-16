#!/usr/bin/env python3
"""Create and seal one same-run idsafe release-evidence namespace."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMPTY_DIRTY_SHA256 = hashlib.sha256(b"[]\n").hexdigest()
PORTABLE_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
AUTHORITY_ARTIFACT_PATHS = {
    "pack_comparison": "pack_comparison/pack_comparison.json",
    "selection_pack_view": "pack_comparison/selection_pack_view.json",
    "formal_split_audit": "formal_split_audit/split_audit.json",
    "selection_evaluation": "idsafe_evaluation/selection_evaluation_manifest.json",
    "selection_decision": "selection/selection_decision.json",
    "checkpoint_registry_audit": "checkpoint_registry/checkpoint_registry_audit.json",
    "final_test_data_audit": "final_test/final_test_data_audit.json",
    "final_test_regression": "final_test/final_test_regression_report.json",
    "serving_regression": "serving_regression/serving_regression_report.json",
    "stream_stability": "stream_stability/stream_stability_report.json",
    "multistream_stability": "multistream_stability/multistream_stability_report.json",
    "smoke": "smoke/smoke_test_summary.json",
    "health": "health/health_check.json",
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


def _strict_json(path: Path) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key in {path}: {key}")
            result[key] = value
        return result

    def invalid_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON value in {path}: {value}")

    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=pairs,
        parse_constant=invalid_constant,
    )
    if type(value) is not dict:
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _portable_run_id(run_id: str) -> str:
    if type(run_id) is not str or PORTABLE_COMPONENT.fullmatch(run_id) is None:
        raise ValueError("run_id must be one portable path component")
    return run_id


def resolve_run_root(output_root: Path, run_id: str) -> Path:
    return output_root.resolve() / _portable_run_id(run_id)


def _source_payload(paths: list[str]) -> bytes:
    return canonical_json_bytes(sorted(paths))


def capture_source_state(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty_paths = sorted(
        line
        for line in subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        if line
    )
    return {
        "git_revision": revision,
        "git_dirty": bool(dirty_paths),
        "git_dirty_paths": dirty_paths,
        "git_dirty_content_sha256": hashlib.sha256(
            _source_payload(dirty_paths)
        ).hexdigest(),
    }


def capture_environment() -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for name in ("torch", "numpy", "ultralytics", "lap"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": ".".join(str(value) for value in sys.version_info[:3]),
        "python_implementation": sys.implementation.name,
        "packages": packages,
    }


def _validate_clean_source(source: Mapping[str, Any], expected_revision: str | None = None) -> None:
    required = {
        "git_revision",
        "git_dirty",
        "git_dirty_paths",
        "git_dirty_content_sha256",
    }
    if set(source) != required:
        raise ValueError("source-state keys mismatch")
    if (
        source["git_dirty"] is not False
        or source["git_dirty_paths"] != []
        or source["git_dirty_content_sha256"] != EMPTY_DIRTY_SHA256
    ):
        raise RuntimeError("release evidence requires a clean source tree")
    revision = source["git_revision"]
    if type(revision) is not str or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("source git_revision must be a lowercase 40-hex commit")
    if expected_revision is not None and revision != expected_revision:
        raise RuntimeError("release evidence source revision mismatch")


def _write_exclusive(path: Path, payload: object) -> None:
    raw = canonical_json_bytes(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "wb") as fp:
        fp.write(raw)
        fp.flush()
        os.fsync(fp.fileno())
    if path.read_bytes() != raw:
        raise RuntimeError(f"immutable artifact verification failed: {path}")


def initialize_run(
    *,
    output_root: Path,
    run_id: str,
    mode: str,
    source_state: Mapping[str, Any] | None = None,
    expected_git_revision: str | None = None,
) -> dict[str, Any]:
    if mode not in {"selection_staging", "authority"}:
        raise ValueError("mode must be selection_staging or authority")
    source = dict(source_state or capture_source_state())
    _validate_clean_source(source, expected_git_revision)
    run_root = resolve_run_root(output_root, run_id)
    run_root.mkdir(parents=True, exist_ok=False)
    context = {
        "artifact_kind": "idsafe_release_run_context",
        "environment": capture_environment(),
        "mode": mode,
        "run_id": run_id,
        "schema_version": 1,
        "source": source,
    }
    _write_exclusive(run_root / "run_context.json", context)
    return context


def assert_run_open(run_root: Path) -> None:
    if (run_root / "run_manifest.json").exists():
        raise FileExistsError(f"release run is already closed: {run_root}")


def run_child(
    *,
    output_root: Path,
    run_id: str,
    component: str,
    argv: list[str],
    expected_outputs: Mapping[str, str],
    require_output_run_id: bool = True,
) -> dict[str, Any]:
    run_root = resolve_run_root(output_root, run_id)
    assert_run_open(run_root)
    _portable_run_id(component)
    if (run_root / component).exists():
        raise FileExistsError(f"release component already exists: {component}")
    run_flags = [index for index, value in enumerate(argv) if value == "--run-id"]
    root_flags = [index for index, value in enumerate(argv) if value == "--output-root"]
    if (
        len(run_flags) != 1
        or run_flags[0] + 1 >= len(argv)
        or argv[run_flags[0] + 1] != run_id
        or len(root_flags) != 1
        or root_flags[0] + 1 >= len(argv)
        or Path(argv[root_flags[0] + 1]).resolve() != output_root.resolve()
    ):
        raise ValueError("every child must receive the same --run-id and --output-root")
    normalized_outputs: dict[str, Path] = {}
    for name, logical in expected_outputs.items():
        path = (run_root / logical).resolve()
        try:
            relative = path.relative_to(run_root.resolve())
        except ValueError as exc:
            raise ValueError(f"child output escapes run root: {logical}") from exc
        if not relative.parts or relative.parts[0] != component:
            raise ValueError(f"child output is outside component {component}: {logical}")
        normalized_outputs[name] = path
    log_root = run_root / "orchestrator" / "children" / component
    log_root.mkdir(parents=True, exist_ok=False)
    started_at = datetime.now(timezone.utc).isoformat()
    process = subprocess.run(
        argv,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    ended_at = datetime.now(timezone.utc).isoformat()
    (log_root / "stdout.txt").write_text(process.stdout, encoding="utf-8")
    (log_root / "stderr.txt").write_text(process.stderr, encoding="utf-8")
    output_records: dict[str, dict[str, Any]] = {}
    failure: str | None = None
    if process.returncode != 0:
        failure = f"child exit code {process.returncode}"
    else:
        for name, path in normalized_outputs.items():
            if not path.is_file():
                failure = f"missing expected output: {path}"
                break
            try:
                payload = _strict_json(path)
            except Exception as exc:
                failure = f"invalid expected output {path}: {exc}"
                break
            if require_output_run_id and payload.get("run_id") != run_id:
                failure = f"mixed run_id in expected output: {path}"
                break
            output_records[name] = _artifact_record(run_root, path)
    result = {
        "argv": argv,
        "component": component,
        "ended_at": ended_at,
        "exit_code": process.returncode,
        "outputs": output_records,
        "run_id": run_id,
        "started_at": started_at,
        "status": "pass" if failure is None else "fail",
        "stderr": _artifact_record(run_root, log_root / "stderr.txt"),
        "stdout": _artifact_record(run_root, log_root / "stdout.txt"),
    }
    if failure is not None:
        result["failure"] = failure
    _write_exclusive(log_root / "run_result.json", result)
    if failure is not None:
        raise RuntimeError(failure)
    return result


def _artifact_record(run_root: Path, path: Path) -> dict[str, Any]:
    resolved_root = run_root.resolve()
    resolved = path.resolve()
    try:
        logical = resolved.relative_to(resolved_root).as_posix()
    except ValueError as exc:
        raise ValueError(f"artifact is outside run root: {path}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {
        "logical_path": logical,
        "sha256": _sha256(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def seal_selection_staging(
    *,
    output_root: Path,
    run_id: str,
    expected_git_revision: str,
) -> dict[str, Any]:
    run_root = resolve_run_root(output_root, run_id)
    assert_run_open(run_root)
    context_path = run_root / "run_context.json"
    context = _strict_json(context_path)
    if (
        context.get("artifact_kind") != "idsafe_release_run_context"
        or context.get("mode") != "selection_staging"
        or context.get("run_id") != run_id
        or context.get("schema_version") != 1
    ):
        raise ValueError("selection staging run_context mismatch")
    source = dict(context.get("source") or {})
    _validate_clean_source(source, expected_git_revision)
    current = capture_source_state()
    _validate_clean_source(current, expected_git_revision)
    if current != source:
        raise RuntimeError("selection staging source drifted since initialization")

    paths = {
        "pack_comparison": run_root / "pack_comparison/pack_comparison.json",
        "comparison_control": run_root / "pack_comparison/control_record.json",
        "selection_pack_view": run_root / "pack_comparison/selection_pack_view.json",
        "formal_split_audit": run_root / "formal_split_audit/split_audit.json",
        "selection_evaluation": run_root
        / "idsafe_evaluation/selection_evaluation_manifest.json",
        "selection_decision": run_root / "selection/selection_decision.json",
    }
    payloads = {name: _strict_json(path) for name, path in paths.items()}
    records = {name: _artifact_record(run_root, path) for name, path in paths.items()}

    comparison_sha = records["pack_comparison"]["sha256"]
    view_sha = records["selection_pack_view"]["sha256"]
    evaluation_sha = records["selection_evaluation"]["sha256"]
    control = payloads["comparison_control"]
    view = payloads["selection_pack_view"]
    evaluation = payloads["selection_evaluation"]
    decision = payloads["selection_decision"]
    split_audit = payloads["formal_split_audit"]
    if (
        control.get("status") != "pass"
        or dict(control.get("pack_comparison") or {}).get("sha256") != comparison_sha
        or dict(control.get("selection_pack_view") or {}).get("sha256") != view_sha
    ):
        raise ValueError("comparison control binding mismatch")
    if (
        view.get("artifact_kind") != "val_only_selection_view"
        or "selection_pack_view_sha256" in view
        or dict(view.get("full_comparison") or {}).get("sha256") != comparison_sha
    ):
        raise ValueError("selection view binding mismatch")
    if (
        evaluation.get("artifact_kind") != "idsafe_selection_evaluation"
        or evaluation.get("selection_pack_view_sha256") != view_sha
        or evaluation.get("source_pack_comparison_sha256") != comparison_sha
        or dict(evaluation.get("test_policy") or {}).get("rows_decoded") is not False
        or dict(evaluation.get("test_policy") or {}).get("usage") != "val"
    ):
        raise ValueError("selection evaluation lineage mismatch")
    if (
        decision.get("artifact_kind") != "idsafe_selection_decision"
        or decision.get("evaluation_manifest_sha256") != evaluation_sha
        or decision.get("selection_pack_view_sha256") != view_sha
        or decision.get("source_pack_comparison_sha256") != comparison_sha
        or decision.get("state")
        not in {"candidate_selected", "candidate_rejected_m2_blocked"}
    ):
        raise ValueError("selection decision lineage mismatch")
    if split_audit.get("status") != "pass":
        raise ValueError("formal split audit did not pass")

    staging = {
        "artifact_kind": "idsafe_selection_staging_manifest",
        "artifacts": records,
        "run_id": run_id,
        "schema_version": 1,
        "selection_state": decision["state"],
        "source": source,
        "status": "pass",
    }
    staging_path = run_root / "selection_staging_manifest.json"
    _write_exclusive(staging_path, staging)
    terminal = {
        "artifact_kind": "idsafe_release_run_manifest",
        "mode": "selection_staging",
        "run_id": run_id,
        "schema_version": 1,
        "selection_staging_manifest": _artifact_record(run_root, staging_path),
        "source": source,
        "status": "sealed_selection_staging",
    }
    _write_exclusive(run_root / "run_manifest.json", terminal)
    return terminal


def build_authority_evidence_manifest(
    *,
    output_root: Path,
    run_id: str,
    expected_git_revision: str,
) -> dict[str, Any]:
    run_root = resolve_run_root(output_root, run_id)
    assert_run_open(run_root)
    context = _strict_json(run_root / "run_context.json")
    if (
        context.get("artifact_kind") != "idsafe_release_run_context"
        or context.get("mode") != "authority"
        or context.get("run_id") != run_id
    ):
        raise ValueError("authority run_context mismatch")
    source = dict(context.get("source") or {})
    _validate_clean_source(source, expected_git_revision)
    current = capture_source_state()
    _validate_clean_source(current, expected_git_revision)
    if current != source:
        raise RuntimeError("authority source drifted before evidence sealing")

    payloads: dict[str, dict[str, Any]] = {}
    records: dict[str, dict[str, Any]] = {}
    for name, logical in AUTHORITY_ARTIFACT_PATHS.items():
        path = run_root / logical
        payloads[name] = _strict_json(path)
        records[name] = _artifact_record(run_root, path)
    decision = payloads["selection_decision"]
    if decision.get("state") != "candidate_selected":
        raise ValueError("authority evidence requires a frozen candidate_selected decision")
    failures: list[str] = []
    for name, payload in payloads.items():
        if name in {"pack_comparison", "selection_pack_view", "selection_evaluation", "selection_decision"}:
            continue
        status = payload.get("status")
        if status not in {"pass", "ok"}:
            failures.append(f"{name}:{status}")
    if failures:
        raise ValueError(f"authority evidence contains non-passing artifacts: {failures}")
    manifest = {
        "artifact_kind": "idsafe_release_evidence_manifest",
        "artifacts": records,
        "run_id": run_id,
        "schema_version": 1,
        "source": source,
        "status": "pass",
    }
    _write_exclusive(run_root / "evidence_manifest.json", manifest)
    return manifest


def seal_authority_run(
    *,
    output_root: Path,
    run_id: str,
    expected_git_revision: str,
) -> dict[str, Any]:
    run_root = resolve_run_root(output_root, run_id)
    assert_run_open(run_root)
    context = _strict_json(run_root / "run_context.json")
    source = dict(context.get("source") or {})
    _validate_clean_source(source, expected_git_revision)
    current = capture_source_state()
    _validate_clean_source(current, expected_git_revision)
    if current != source:
        raise RuntimeError("authority source drifted before terminal sealing")
    evidence_path = run_root / "evidence_manifest.json"
    evidence = _strict_json(evidence_path)
    acceptance_path = run_root / "acceptance/acceptance_report.json"
    acceptance = _strict_json(acceptance_path)
    if (
        evidence.get("artifact_kind") != "idsafe_release_evidence_manifest"
        or evidence.get("run_id") != run_id
        or evidence.get("source") != source
        or evidence.get("status") != "pass"
    ):
        raise ValueError("authority evidence manifest mismatch")
    if acceptance.get("status") != "pass" or acceptance.get("run_id") != run_id:
        raise ValueError("authority acceptance is not a same-run pass")
    terminal = {
        "acceptance_report": _artifact_record(run_root, acceptance_path),
        "artifact_kind": "idsafe_release_run_manifest",
        "evidence_manifest": _artifact_record(run_root, evidence_path),
        "mode": "authority",
        "run_id": run_id,
        "schema_version": 1,
        "source": source,
        "status": "pass",
    }
    _write_exclusive(run_root / "run_manifest.json", terminal)
    return terminal


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "initialize-selection-staging",
            "initialize-authority",
            "seal-selection-staging",
            "build-authority-evidence",
            "seal-authority",
        ),
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-git-revision", required=True)
    parser.add_argument("--require-clean-source", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.require_clean_source:
        raise ValueError("formal release evidence requires --require-clean-source")
    if args.mode == "seal-selection-staging":
        payload = seal_selection_staging(
            output_root=args.output_root,
            run_id=args.run_id,
            expected_git_revision=args.expected_git_revision,
        )
    elif args.mode == "build-authority-evidence":
        payload = build_authority_evidence_manifest(
            output_root=args.output_root,
            run_id=args.run_id,
            expected_git_revision=args.expected_git_revision,
        )
    elif args.mode == "seal-authority":
        payload = seal_authority_run(
            output_root=args.output_root,
            run_id=args.run_id,
            expected_git_revision=args.expected_git_revision,
        )
    else:
        payload = initialize_run(
            output_root=args.output_root,
            run_id=args.run_id,
            mode="selection_staging" if args.mode.endswith("selection-staging") else "authority",
            expected_git_revision=args.expected_git_revision,
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
