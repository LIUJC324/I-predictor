#!/usr/bin/env python3
"""Project health check for the runnable i-predictor workflow."""

from __future__ import annotations

import argparse
import compileall
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--profile",
        choices=("core", "full"),
        default="core",
        help=(
            "core runs no-dataset checks; full also runs artifact audit, baseline comparison, "
            "fixed serving regression, single-stream stability, and multi-stream stability "
            "when assets exist."
        ),
    )
    p.add_argument("--device", type=str, default="auto", help="Device for full baseline comparison.")
    p.add_argument("--strict", action="store_true", help="Treat missing optional full-profile assets as failures.")
    p.add_argument("--output-json", type=Path, default=None)
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument("--no-publish-latest", action="store_true")
    p.add_argument("--expected-git-revision", type=str, default=None)
    p.add_argument("--require-clean-source", action="store_true")
    return p.parse_args()


def resolve_output_path(
    *,
    run_id: str | None,
    output_root: Path | None,
    output_json: Path | None,
) -> Path:
    if bool(run_id) != bool(output_root):
        raise ValueError("--run-id and --output-root must be paired")
    if run_id:
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id) is None:
            raise ValueError("run_id must be one portable path component")
        if output_json is not None:
            raise ValueError("formal run output path is fixed; omit --output-json")
        return output_root.resolve() / run_id / "health" / "health_check.json"
    return (
        output_json or PROJECT_ROOT / "outputs" / "diagnostics" / "health_check.json"
    ).resolve()


def run_subprocess(name: str, cmd: List[str]) -> Dict[str, Any]:
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
    return {
        "name": name,
        "cmd": cmd,
        "status": "ok" if proc.returncode == 0 else "failed",
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-4000:],
    }


def capture_source_state() -> Dict[str, Any]:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    porcelain = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    dirty_paths = sorted(line for line in porcelain if line)
    canonical = (json.dumps(dirty_paths, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    return {
        "git_revision": revision,
        "git_dirty": bool(dirty_paths),
        "git_dirty_paths": dirty_paths,
        "git_dirty_content_sha256": hashlib.sha256(canonical).hexdigest(),
    }


def formal_smoke_test_check(*, run_id: str, output_root: Path) -> Dict[str, Any]:
    run_root = output_root.resolve() / run_id
    component = run_root / "smoke"
    report_path = component / "smoke_test_summary.json"
    result = run_subprocess(
        "smoke_test_pipeline",
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "smoke_test_pipeline.py"),
            "--run-id",
            run_id,
            "--output-root",
            str(output_root.resolve()),
            "--no-publish-latest",
        ],
    )
    checked = dict(result)
    checked["json_report"] = str(report_path)
    if checked.get("status") == "failed":
        return checked
    if not report_path.is_file():
        checked["status"] = "failed"
        checked["json_report_failures"] = ["missing_report"]
        return checked
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        checked["status"] = "failed"
        checked["json_report_failures"] = [f"unreadable_report:{exc}"]
        return checked
    failures: List[str] = []
    if payload.get("status") != "pass":
        failures.append("top_level_status")
    if payload.get("run_id") != run_id:
        failures.append("mixed_run_id")
    for raw_path in dict(payload.get("artifacts") or {}).values():
        try:
            Path(str(raw_path)).resolve().relative_to(component.resolve())
        except ValueError:
            failures.append("outside_run_root")
            break
    if failures:
        checked["status"] = "failed"
        checked["json_report_failures"] = failures
        return checked
    checked["report_sha256"] = hashlib.sha256(report_path.read_bytes()).hexdigest()
    return checked


def consume_formal_full_reports(*, run_id: str, output_root: Path) -> List[Dict[str, Any]]:
    run_root = output_root.resolve() / run_id
    required = {
        "checkpoint_registry": "checkpoint_registry/checkpoint_registry_audit.json",
        "selection_evaluation": "idsafe_evaluation/selection_evaluation_manifest.json",
        "selection_decision": "selection/selection_decision.json",
        "final_test_data_audit": "final_test/final_test_data_audit.json",
        "final_test_regression": "final_test/final_test_regression_report.json",
        "serving_regression": "serving_regression/serving_regression_report.json",
        "stream_stability": "stream_stability/stream_stability_report.json",
        "multistream_stability": "multistream_stability/multistream_stability_report.json",
    }
    results: List[Dict[str, Any]] = []
    for name, logical in required.items():
        path = (run_root / logical).resolve()
        try:
            path.relative_to(run_root)
        except ValueError:
            results.append({"name": name, "status": "failed", "failure": "outside_run_root"})
            continue
        if not path.is_file():
            results.append({"name": name, "status": "failed", "failure": "missing_report"})
            continue
        try:
            payload = json.loads(
                path.read_text(encoding="utf-8"),
                parse_constant=lambda value: (_ for _ in ()).throw(
                    ValueError(f"non-finite JSON value: {value}")
                ),
            )
        except Exception as exc:
            results.append({"name": name, "status": "failed", "failure": f"invalid_json:{exc}"})
            continue
        if type(payload) is not dict:
            results.append({"name": name, "status": "failed", "failure": "invalid_json_root"})
            continue
        failure = None
        if name == "selection_decision":
            if payload.get("state") != "candidate_selected":
                failure = "candidate_not_selected"
        elif name == "selection_evaluation":
            policy = dict(payload.get("test_policy") or {})
            if policy.get("rows_decoded") is not False or policy.get("usage") != "val":
                failure = "selection_evaluation_not_val_only"
        elif payload.get("status") not in {"pass", "ok"}:
            failure = f"status={payload.get('status')}"
        if name not in {"selection_evaluation", "selection_decision"} and payload.get("run_id") != run_id:
            failure = "mixed_run_id"
        results.append(
            {
                "name": name,
                "status": "failed" if failure else "ok",
                "failure": failure,
                "json_report": str(path),
                "report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return results


def _json_report_failures(payload: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    if payload.get("status") in {"failed", "fail"}:
        failures.append("top_level_status")
    for run in payload.get("runs") or []:
        if str(run.get("status", "ok")) != "ok":
            failures.append(str(run.get("label", "run")))
    for checkpoint in payload.get("checkpoints") or []:
        status = str((checkpoint.get("checkpoint") or {}).get("status", "loaded"))
        if status not in {"loaded", "ok"}:
            failures.append(str(checkpoint.get("label", "checkpoint")))
    return failures


def apply_json_report_status(result: Dict[str, Any], report_path: Path) -> Dict[str, Any]:
    checked = dict(result)
    checked["json_report"] = str(report_path)
    if checked.get("status") == "failed":
        return checked
    if not report_path.is_file():
        checked["status"] = "failed"
        checked["json_report_failures"] = ["missing_report"]
        return checked
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - defensive against corrupt reports.
        checked["status"] = "failed"
        checked["json_report_failures"] = [f"unreadable_report:{exc}"]
        return checked
    failures = _json_report_failures(payload)
    if failures:
        checked["status"] = "failed"
        checked["json_report_failures"] = failures
    return checked


def compile_python() -> Dict[str, Any]:
    ok = True
    for rel in ("src", "scripts", "tests"):
        ok = compileall.compile_dir(str(PROJECT_ROOT / rel), quiet=1, force=False) and ok
    return {"name": "py_compile", "status": "ok" if ok else "failed"}


def unit_test_check() -> Dict[str, Any]:
    return run_subprocess("unit_tests", [sys.executable, "-m", "unittest", "discover", "tests"])


def required_paths_for_full() -> List[Path]:
    return [
        PROJECT_ROOT / "configs" / "diagnostic_set.yaml",
        PROJECT_ROOT / "configs" / "baseline_comparison.yaml",
        PROJECT_ROOT / "outputs" / "train_runs" / "run_20260420_234823" / "best.pt",
        PROJECT_ROOT / "outputs" / "train_runs" / "run_20260624_010107" / "best.pt",
    ]


def full_assets_available() -> tuple[bool, List[str]]:
    missing = [str(path.relative_to(PROJECT_ROOT)) for path in required_paths_for_full() if not path.exists()]
    return not missing, missing


def required_paths_for_checkpoint_registry() -> List[Path]:
    return [
        PROJECT_ROOT / "configs" / "checkpoint_registry.yaml",
        PROJECT_ROOT / "outputs" / "train_runs" / "run_20260420_234823" / "best.pt",
        PROJECT_ROOT / "outputs" / "train_runs" / "run_20260624_010107" / "best.pt",
        PROJECT_ROOT / "outputs" / "train_runs" / "run_20260710_201437" / "best.pt",
    ]


def checkpoint_registry_assets_available() -> tuple[bool, List[str]]:
    missing = [
        str(path.relative_to(PROJECT_ROOT))
        for path in required_paths_for_checkpoint_registry()
        if not path.exists()
    ]
    return not missing, missing


def checkpoint_registry_check() -> Dict[str, Any]:
    return run_subprocess(
        "checkpoint_registry",
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "audit_checkpoint_registry.py"),
            "--registry",
            str(PROJECT_ROOT / "configs" / "checkpoint_registry.yaml"),
            "--output-json",
            str(PROJECT_ROOT / "outputs" / "diagnostics" / "checkpoint_registry_audit.json"),
            "--output-md",
            str(PROJECT_ROOT / "outputs" / "diagnostics" / "checkpoint_registry_audit.md"),
        ],
    )


def required_paths_for_serving_regression() -> List[Path]:
    data_root = PROJECT_ROOT / "datasets" / "motion_samples" / "public_video_v2_bytetrack"
    return [
        PROJECT_ROOT / "configs" / "serving_regression_public_v2_bytetrack.yaml",
        PROJECT_ROOT / "outputs" / "train_runs" / "run_20260710_201437" / "best.pt",
        data_root / "manifest.json",
        data_root / "clips" / "mixkit_4401_crosswalk_crowd" / "frames.jsonl",
        data_root / "clips" / "mixkit_2026_dark_tunnel" / "frames.jsonl",
        data_root / "clips" / "mixkit_4442_times_square_sunny" / "frames.jsonl",
    ]


def serving_regression_assets_available() -> tuple[bool, List[str]]:
    missing = [
        str(path.relative_to(PROJECT_ROOT))
        for path in required_paths_for_serving_regression()
        if not path.exists()
    ]
    return not missing, missing


def serving_regression_check(device: str) -> Dict[str, Any]:
    return run_subprocess(
        "serving_regression",
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_serving_regression_suite.py"),
            "--config",
            str(PROJECT_ROOT / "configs" / "serving_regression_public_v2_bytetrack.yaml"),
            "--device",
            device,
        ],
    )


def required_paths_for_stream_stability() -> List[Path]:
    return [
        PROJECT_ROOT / "configs" / "stream_stability_public_v2_bytetrack.yaml",
        PROJECT_ROOT / "outputs" / "train_runs" / "run_20260710_201437" / "best.pt",
        PROJECT_ROOT
        / "datasets"
        / "motion_samples"
        / "public_video_v2_bytetrack"
        / "manifest.json",
        PROJECT_ROOT
        / "datasets"
        / "motion_samples"
        / "public_video_v2_bytetrack"
        / "clips"
        / "mixkit_4401_crosswalk_crowd"
        / "frames.jsonl",
    ]


def stream_stability_assets_available() -> tuple[bool, List[str]]:
    missing = [
        str(path.relative_to(PROJECT_ROOT))
        for path in required_paths_for_stream_stability()
        if not path.exists()
    ]
    return not missing, missing


def stream_stability_check(device: str) -> Dict[str, Any]:
    return run_subprocess(
        "stream_stability",
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_stream_stability_test.py"),
            "--config",
            str(PROJECT_ROOT / "configs" / "stream_stability_public_v2_bytetrack.yaml"),
            "--device",
            device,
        ],
    )


def required_paths_for_multistream_stability() -> List[Path]:
    data_root = PROJECT_ROOT / "datasets" / "motion_samples" / "public_video_v2_bytetrack"
    return [
        PROJECT_ROOT / "configs" / "multistream_stability_public_v2_bytetrack.yaml",
        PROJECT_ROOT / "configs" / "checkpoint_registry.yaml",
        PROJECT_ROOT / "outputs" / "train_runs" / "run_20260710_201437" / "best.pt",
        data_root / "manifest.json",
        data_root / "clips" / "mixkit_4401_crosswalk_crowd" / "frames.jsonl",
        data_root / "clips" / "mixkit_2026_dark_tunnel" / "frames.jsonl",
        data_root / "clips" / "mixkit_4442_times_square_sunny" / "frames.jsonl",
    ]


def multistream_stability_assets_available() -> tuple[bool, List[str]]:
    missing = [
        str(path.relative_to(PROJECT_ROOT))
        for path in required_paths_for_multistream_stability()
        if not path.exists()
    ]
    return not missing, missing


def multistream_stability_check(device: str) -> Dict[str, Any]:
    return run_subprocess(
        "multistream_stability",
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_multistream_stability_test.py"),
            "--config",
            str(
                PROJECT_ROOT
                / "configs"
                / "multistream_stability_public_v2_bytetrack.yaml"
            ),
            "--device",
            device,
        ],
    )


def main() -> None:
    args = parse_args()
    run_id = getattr(args, "run_id", None)
    output_root = getattr(args, "output_root", None)
    output_json = resolve_output_path(
        run_id=run_id,
        output_root=output_root,
        output_json=args.output_json,
    )
    formal = bool(run_id)
    if formal and not getattr(args, "no_publish_latest", False):
        raise ValueError("formal health requires --no-publish-latest")
    if formal and output_json.parent.exists():
        raise FileExistsError(f"health component already exists: {output_json.parent}")
    source_state = capture_source_state() if formal else None
    expected_revision = getattr(args, "expected_git_revision", None)
    if (expected_revision or getattr(args, "require_clean_source", False)) and not formal:
        raise ValueError("source authority flags require paired formal run arguments")
    if expected_revision and source_state["git_revision"] != expected_revision:
        raise RuntimeError("health source revision does not match --expected-git-revision")
    if getattr(args, "require_clean_source", False) and source_state["git_dirty"]:
        raise RuntimeError("health requires a clean source tree")
    checks: List[Dict[str, Any]] = []
    checks.append(compile_python())
    checks.append(unit_test_check())
    if formal:
        checks.append(formal_smoke_test_check(run_id=run_id, output_root=output_root))
    else:
        checks.append(run_subprocess("smoke_test_pipeline", [sys.executable, str(PROJECT_ROOT / "scripts" / "smoke_test_pipeline.py")]))

    if args.profile == "full" and formal:
        checks.extend(consume_formal_full_reports(run_id=run_id, output_root=output_root))

    if args.profile == "full" and not formal:
        registry_available, registry_missing = checkpoint_registry_assets_available()
        if registry_available:
            registry_report = (
                PROJECT_ROOT / "outputs" / "diagnostics" / "checkpoint_registry_audit.json"
            )
            checks.append(
                apply_json_report_status(
                    checkpoint_registry_check(),
                    registry_report,
                )
            )
        else:
            status = "failed" if args.strict else "skipped"
            checks.append(
                {
                    "name": "checkpoint_registry_assets",
                    "status": status,
                    "missing": registry_missing,
                }
            )

        available, missing = full_assets_available()
        if available:
            artifact_json = PROJECT_ROOT / "outputs" / "diagnostics" / "artifact_audit.json"
            checks.append(
                apply_json_report_status(
                    run_subprocess(
                        "artifact_audit",
                        [
                            sys.executable,
                            str(PROJECT_ROOT / "scripts" / "audit_prediction_artifacts.py"),
                            "--config",
                            str(PROJECT_ROOT / "configs" / "diagnostic_set.yaml"),
                            "--output-json",
                            str(artifact_json),
                            "--output-md",
                            str(PROJECT_ROOT / "outputs" / "diagnostics" / "artifact_audit.md"),
                        ],
                    ),
                    artifact_json,
                )
            )
            baseline_json = PROJECT_ROOT / "outputs" / "diagnostics" / "baseline_comparison.json"
            checks.append(
                apply_json_report_status(
                    run_subprocess(
                        "baseline_comparison",
                        [
                            sys.executable,
                            str(PROJECT_ROOT / "scripts" / "run_baseline_comparison.py"),
                            "--config",
                            str(PROJECT_ROOT / "configs" / "baseline_comparison.yaml"),
                            "--device",
                            args.device,
                        ],
                    ),
                    baseline_json,
                )
            )
        else:
            status = "failed" if args.strict else "skipped"
            checks.append({"name": "full_profile_assets", "status": status, "missing": missing})

        serving_available, serving_missing = serving_regression_assets_available()
        if serving_available:
            serving_report = (
                PROJECT_ROOT
                / "outputs"
                / "diagnostics"
                / "serving_regression_public_v2_bytetrack"
                / "serving_regression_report.json"
            )
            checks.append(
                apply_json_report_status(
                    serving_regression_check(args.device),
                    serving_report,
                )
            )
        else:
            status = "failed" if args.strict else "skipped"
            checks.append(
                {
                    "name": "serving_regression_assets",
                    "status": status,
                    "missing": serving_missing,
                }
            )

        stability_available, stability_missing = stream_stability_assets_available()
        if stability_available:
            stability_report = (
                PROJECT_ROOT
                / "outputs"
                / "diagnostics"
                / "stream_stability_public_v2_bytetrack"
                / "stream_stability_report.json"
            )
            checks.append(
                apply_json_report_status(
                    stream_stability_check(args.device),
                    stability_report,
                )
            )
        else:
            status = "failed" if args.strict else "skipped"
            checks.append(
                {
                    "name": "stream_stability_assets",
                    "status": status,
                    "missing": stability_missing,
                }
            )

        multistream_available, multistream_missing = (
            multistream_stability_assets_available()
        )
        if multistream_available:
            multistream_report = (
                PROJECT_ROOT
                / "outputs"
                / "diagnostics"
                / "multistream_stability_public_v2_bytetrack"
                / "multistream_stability_report.json"
            )
            checks.append(
                apply_json_report_status(
                    multistream_stability_check(args.device),
                    multistream_report,
                )
            )
        else:
            status = "failed" if args.strict else "skipped"
            checks.append(
                {
                    "name": "multistream_stability_assets",
                    "status": status,
                    "missing": multistream_missing,
                }
            )

    failed = [item for item in checks if item.get("status") == "failed"]
    report = {
        "run_id": run_id,
        "source": source_state,
        "profile": args.profile,
        "status": "failed" if failed else "ok",
        "checks": checks,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "output_json": str(output_json), "checks": len(checks)}, ensure_ascii=False, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
