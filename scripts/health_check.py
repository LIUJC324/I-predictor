#!/usr/bin/env python3
"""Project health check for the runnable i-predictor workflow."""

from __future__ import annotations

import argparse
import compileall
import json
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
        help="core runs no-dataset checks; full also runs artifact audit and baseline comparison when assets exist.",
    )
    p.add_argument("--device", type=str, default="auto", help="Device for full baseline comparison.")
    p.add_argument("--strict", action="store_true", help="Treat missing optional full-profile assets as failures.")
    p.add_argument("--output-json", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "health_check.json")
    return p.parse_args()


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


def main() -> None:
    args = parse_args()
    checks: List[Dict[str, Any]] = []
    checks.append(compile_python())
    checks.append(unit_test_check())
    checks.append(run_subprocess("smoke_test_pipeline", [sys.executable, str(PROJECT_ROOT / "scripts" / "smoke_test_pipeline.py")]))

    if args.profile == "full":
        available, missing = full_assets_available()
        if available:
            checks.append(
                run_subprocess(
                    "artifact_audit",
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "scripts" / "audit_prediction_artifacts.py"),
                        "--config",
                        str(PROJECT_ROOT / "configs" / "diagnostic_set.yaml"),
                        "--output-json",
                        str(PROJECT_ROOT / "outputs" / "diagnostics" / "artifact_audit.json"),
                        "--output-md",
                        str(PROJECT_ROOT / "outputs" / "diagnostics" / "artifact_audit.md"),
                    ],
                )
            )
            checks.append(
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
                )
            )
        else:
            status = "failed" if args.strict else "skipped"
            checks.append({"name": "full_profile_assets", "status": status, "missing": missing})

    failed = [item for item in checks if item.get("status") == "failed"]
    report = {
        "profile": args.profile,
        "status": "failed" if failed else "ok",
        "checks": checks,
    }
    args.output_json.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output_json.resolve().write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "output_json": str(args.output_json.resolve()), "checks": len(checks)}, ensure_ascii=False, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
