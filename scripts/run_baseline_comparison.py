#!/usr/bin/env python3
"""Run fixed model-vs-constant-velocity comparison jobs from a YAML file."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def resolve_path(raw: str | Path | None) -> Path | None:
    if raw is None or str(raw).strip() == "":
        return None
    path = Path(str(raw))
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def parse_eval_json(stdout: str) -> Dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise ValueError("eval command produced no stdout")
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"eval stdout did not contain JSON: {text[:200]}")
    return json.loads(text[start : end + 1])


def summarize_result(run: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    metrics = result.get("metrics") or {}
    fde = float(metrics.get("fde", "nan"))
    ade = float(metrics.get("ade", "nan"))
    cv_fde = float(metrics.get("cv_fde", "nan"))
    cv_ade = float(metrics.get("cv_ade", "nan"))
    fde_improvement = cv_fde - fde
    ade_improvement = cv_ade - ade
    return {
        "label": run.get("label"),
        "domain": run.get("domain"),
        "config": result.get("config"),
        "checkpoint": result.get("checkpoint"),
        "val_samples": result.get("val_samples"),
        "val_batches": result.get("val_batches"),
        "metrics": metrics,
        "delta_vs_cv": {
            "ade": ade_improvement,
            "fde": fde_improvement,
            "ade_improvement_pct": None if cv_ade == 0 else 100.0 * ade_improvement / cv_ade,
            "fde_improvement_pct": None if cv_fde == 0 else 100.0 * fde_improvement / cv_fde,
        },
        "notes": run.get("notes", ""),
    }


def run_one(run: Dict[str, Any], device: str | None) -> Dict[str, Any]:
    config = resolve_path(run.get("config"))
    checkpoint = resolve_path(run.get("checkpoint"))
    if config is None or not config.is_file():
        return {"label": run.get("label"), "status": "skipped", "reason": "missing config", "config": None if config is None else str(config)}
    if checkpoint is None or not checkpoint.is_file():
        return {"label": run.get("label"), "status": "skipped", "reason": "missing checkpoint", "checkpoint": None if checkpoint is None else str(checkpoint)}
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "eval_motion_predictor.py"),
        "--config",
        str(config),
        "--checkpoint",
        str(checkpoint),
    ]
    if device is not None:
        cmd.extend(["--device", device])
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {
            "label": run.get("label"),
            "status": "failed",
            "cmd": cmd,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    parsed = parse_eval_json(proc.stdout)
    summary = summarize_result(run, parsed)
    summary["status"] = "ok"
    summary["cmd"] = cmd
    return summary


def write_markdown(report: Dict[str, Any], path: Path) -> None:
    lines = ["# Baseline Comparison", ""]
    lines.append("| label | status | domain | ADE | FDE | CV ADE | CV FDE | FDE gain | notes |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---|")
    for item in report["runs"]:
        metrics = item.get("metrics") or {}
        delta = item.get("delta_vs_cv") or {}
        lines.append(
            "| {label} | {status} | {domain} | {ade} | {fde} | {cv_ade} | {cv_fde} | {gain} | {notes} |".format(
                label=item.get("label", ""),
                status=item.get("status", ""),
                domain=item.get("domain", ""),
                ade=_fmt(metrics.get("ade")),
                fde=_fmt(metrics.get("fde")),
                cv_ade=_fmt(metrics.get("cv_ade")),
                cv_fde=_fmt(metrics.get("cv_fde")),
                gain=_fmt(delta.get("fde")),
                notes=str(item.get("notes", "")).replace("|", "/"),
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.4f}"
    except Exception:
        return str(value)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "baseline_comparison.yaml")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dry-run", action="store_true", help="Print planned eval commands without running them.")
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--output-root", type=Path, default=None)
    return p.parse_args()


def _formal_component(args: argparse.Namespace) -> Path | None:
    if (args.run_id is None) != (args.output_root is None):
        raise ValueError("--run-id and --output-root must be provided together")
    if args.run_id is None:
        return None
    if not str(args.run_id).strip() or any(char in str(args.run_id) for char in "/\\:"):
        raise ValueError("run_id is not portable")
    component = args.output_root.resolve() / args.run_id / "baseline_comparison"
    component.parent.mkdir(parents=True, exist_ok=True)
    component.mkdir(exist_ok=False)
    return component


def _git_revision() -> str:
    result = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def main() -> None:
    args = parse_args()
    started = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    cfg = load_yaml(args.config.resolve())
    planned: List[Dict[str, Any]] = []
    if args.dry_run:
        for run in cfg.get("runs", []):
            planned.append(
                {
                    "label": run.get("label"),
                    "config": None if resolve_path(run.get("config")) is None else str(resolve_path(run.get("config"))),
                    "checkpoint": None if resolve_path(run.get("checkpoint")) is None else str(resolve_path(run.get("checkpoint"))),
                }
            )
        print(json.dumps({"dry_run": planned}, ensure_ascii=False, indent=2))
        return

    component = _formal_component(args)
    report = {
        "config": str(args.config.resolve()),
        "device": args.device,
        "runs": [run_one(run, args.device) for run in cfg.get("runs", [])],
    }
    output_cfg = cfg.get("output") or {}
    json_path = (
        component / "baseline_comparison.json"
        if component is not None
        else resolve_path(output_cfg.get("json", "outputs/diagnostics/baseline_comparison.json"))
    )
    md_path = (
        component / "baseline_comparison.md"
        if component is not None
        else resolve_path(output_cfg.get("markdown", "outputs/diagnostics/baseline_comparison.md"))
    )
    assert json_path is not None
    assert md_path is not None
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, md_path)
    if component is not None:
        envelope = {
            "artifact_kind": "baseline_comparison_run_envelope",
            "command": list(sys.argv),
            "component": "baseline_comparison",
            "completed_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "git_revision": _git_revision(),
            "output": str(json_path),
            "run_id": args.run_id,
            "schema_version": 1,
            "started_at_utc": started,
            "status": "pass" if all(item.get("status") == "ok" for item in report["runs"]) else "failed",
        }
        (component / "run_envelope.json").write_text(
            json.dumps(envelope, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), "runs": len(report["runs"])}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
