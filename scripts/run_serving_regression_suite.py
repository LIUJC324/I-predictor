#!/usr/bin/env python3
"""Run fixed serving scenarios and enforce output-schema and behavior gates."""

from __future__ import annotations

import argparse
import json
import re
import math
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import RuntimeCheckpointSelection, resolve_runtime_checkpoint  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    return parser.parse_args()


def resolve_output_paths(
    *,
    run_id: str | None,
    output_root: Path | None,
    output_json: Path | None,
    output_md: Path | None,
    default_dir: Path,
) -> tuple[Path, Path]:
    if bool(run_id) != bool(output_root):
        raise ValueError("--run-id and --output-root must be paired")
    if run_id:
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id) is None:
            raise ValueError("run_id must be one portable path component")
        if output_json is not None or output_md is not None:
            raise ValueError("formal run output paths are fixed; omit output overrides")
        component = output_root.resolve() / run_id / "serving_regression"
        return component / "serving_regression_report.json", component / "serving_regression_report.md"
    return (
        (output_json or default_dir / "serving_regression_report.json").resolve(),
        (output_md or default_dir / "serving_regression_report.md").resolve(),
    )


def _load_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as fp:
        payload = yaml.safe_load(fp) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return dict(payload)


def _resolve(raw: str | Path) -> Path:
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def build_checkpoint_cli_args(suite: Dict[str, Any]) -> List[str]:
    checkpoint = suite.get("checkpoint")
    profile = str(suite.get("checkpoint_profile") or "").strip()
    if bool(checkpoint) == bool(profile):
        raise ValueError(
            "suite must define exactly one of checkpoint or checkpoint_profile"
        )
    if checkpoint:
        return ["--checkpoint", str(_resolve(checkpoint))]
    registry = suite.get("checkpoint_registry")
    if not registry:
        raise ValueError("checkpoint_registry is required with checkpoint_profile")
    args = [
        "--checkpoint-profile",
        profile,
        "--checkpoint-registry",
        str(_resolve(registry)),
    ]
    expected_checkpoint_id = suite.get("expected_checkpoint_id")
    if expected_checkpoint_id:
        args.extend(["--expected-checkpoint-id", str(expected_checkpoint_id)])
    if not bool(suite.get("allow_checkpoint_fallback", True)):
        args.append("--no-allow-checkpoint-fallback")
    return args


def resolve_suite_checkpoint(suite: Dict[str, Any]) -> RuntimeCheckpointSelection:
    return resolve_runtime_checkpoint(
        project_root=PROJECT_ROOT,
        checkpoint=suite.get("checkpoint"),
        checkpoint_profile=suite.get("checkpoint_profile"),
        checkpoint_registry=suite.get("checkpoint_registry"),
        tracker_type=suite.get("tracker_type"),
        coordinate_frame=str(suite.get("coordinate_frame", "pixel")),
        max_mean_uncertainty=suite.get("max_mean_uncertainty"),
        expected_checkpoint_id=suite.get("expected_checkpoint_id"),
        allow_fallback=bool(suite.get("allow_checkpoint_fallback", True)),
        expected_evidence_contract=suite.get("expected_evidence_contract"),
        expected_lineage_contract=suite.get("expected_lineage_contract"),
    )


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_scenario(
    *,
    scenario: Dict[str, Any],
    summary: Dict[str, Any],
    rows: List[Dict[str, Any]],
    required_quality_fields: Iterable[str],
    future_steps: int,
    coordinate_frame: str,
    tracker_type: str,
    required_quality_values: Mapping[str, float] | None = None,
) -> Dict[str, Any]:
    failures: List[str] = []
    num_predictions = len(rows)
    min_predictions = int(scenario.get("min_predictions", 1))
    if num_predictions < min_predictions:
        failures.append(f"min_predictions: {num_predictions} < {min_predictions}")
    if int(summary.get("num_predictions", -1)) != num_predictions:
        failures.append(
            f"summary num_predictions mismatch: {summary.get('num_predictions')} != {num_predictions}"
        )
    if str(summary.get("coordinate_frame")) != coordinate_frame:
        failures.append(f"summary coordinate_frame != {coordinate_frame}")
    if str(summary.get("tracker_type")) != tracker_type:
        failures.append(f"summary tracker_type != {tracker_type}")

    expected_profile = str(scenario.get("expected_checkpoint_profile") or "").strip()
    expected_checkpoint_id = str(scenario.get("expected_checkpoint_id") or "").strip()
    allow_fallback = bool(scenario.get("allow_checkpoint_fallback", True))
    resolution = summary.get("checkpoint_resolution")
    if expected_profile or expected_checkpoint_id or not allow_fallback:
        if not isinstance(resolution, dict):
            failures.append("checkpoint_resolution missing from prediction summary")
            resolution = {}
        if expected_profile and str(resolution.get("profile_id")) != expected_profile:
            failures.append(
                f"checkpoint profile_id={resolution.get('profile_id')!r} != {expected_profile!r}"
            )
        if (
            expected_checkpoint_id
            and str(resolution.get("checkpoint_id")) != expected_checkpoint_id
        ):
            failures.append(
                "checkpoint_id="
                f"{resolution.get('checkpoint_id')!r} != {expected_checkpoint_id!r}"
            )
        if not allow_fallback and bool(resolution.get("fallback_used", False)):
            failures.append("checkpoint fallback is forbidden by this formal gate")

    statuses = Counter(str(row.get("prediction_status", "missing")) for row in rows)
    ok_ratio = float(statuses.get("ok", 0)) / float(max(1, num_predictions))
    no_predict_ratio = 1.0 - ok_ratio
    min_ok_ratio = float(scenario.get("min_ok_ratio", 0.0))
    max_no_predict_ratio = float(scenario.get("max_no_predict_ratio", 1.0))
    if ok_ratio + 1e-9 < min_ok_ratio:
        failures.append(f"min_ok_ratio: {ok_ratio:.6f} < {min_ok_ratio:.6f}")
    if no_predict_ratio - 1e-9 > max_no_predict_ratio:
        failures.append(
            f"max_no_predict_ratio: {no_predict_ratio:.6f} > {max_no_predict_ratio:.6f}"
        )
    processing_fps = float(summary.get("processing_fps", 0.0))
    min_processing_fps = float(scenario.get("min_processing_fps", 0.0))
    if processing_fps + 1e-9 < min_processing_fps:
        failures.append(
            f"min_processing_fps: {processing_fps:.3f} < {min_processing_fps:.3f}"
        )
    runtime_stats = summary.get("runtime_stats")
    if not isinstance(runtime_stats, dict):
        failures.append("runtime_stats missing from prediction summary")
        runtime_stats = {}
    expected_frames = int(summary.get("num_frames", 0))
    if int(runtime_stats.get("frames_received", -1)) != expected_frames:
        failures.append("runtime_stats frames_received mismatch")
    if int(runtime_stats.get("frames_processed", -1)) != expected_frames:
        failures.append("runtime_stats frames_processed mismatch")
    frames_rejected = int(runtime_stats.get("frames_rejected", -1))
    if frames_rejected != 0:
        failures.append(f"runtime_stats frames_rejected={frames_rejected}")
    processing_failures = int(runtime_stats.get("processing_failures", -1))
    if processing_failures != 0:
        failures.append(f"runtime_stats processing_failures={processing_failures}")
    max_session_resets = int(scenario.get("max_session_resets", 0))
    session_resets = int(runtime_stats.get("session_resets", -1))
    if session_resets < 0 or session_resets > max_session_resets:
        failures.append(
            f"runtime_stats session_resets={session_resets} > {max_session_resets}"
        )
    max_order_resets = int(scenario.get("max_order_resets", 0))
    order_resets = int(runtime_stats.get("order_resets", -1))
    if order_resets < 0 or order_resets > max_order_resets:
        failures.append(f"runtime_stats order_resets={order_resets} > {max_order_resets}")
    max_active_tracks_limit = int(scenario.get("max_active_tracks", 0))
    max_active_tracks = int(runtime_stats.get("max_active_tracks", -1))
    if max_active_tracks < 0 or (
        max_active_tracks_limit > 0 and max_active_tracks > max_active_tracks_limit
    ):
        failures.append(
            f"runtime_stats max_active_tracks={max_active_tracks} > {max_active_tracks_limit}"
        )
    if abs(float(summary.get("ok_ratio", -1.0)) - ok_ratio) > 1e-6:
        failures.append("summary ok_ratio mismatch")
    if abs(float(summary.get("no_predict_ratio", -1.0)) - no_predict_ratio) > 1e-6:
        failures.append("summary no_predict_ratio mismatch")

    required_quality = tuple(str(field) for field in required_quality_fields)
    required_values: Dict[str, float] = {}
    if required_quality_values is not None:
        if not isinstance(required_quality_values, Mapping):
            failures.append("required_quality_values must be a mapping")
        else:
            for raw_field, raw_expected in required_quality_values.items():
                field = str(raw_field).strip()
                if not field:
                    failures.append("required_quality_values contains an empty field name")
                    continue
                if (
                    isinstance(raw_expected, bool)
                    or not isinstance(raw_expected, (int, float))
                    or not math.isfinite(float(raw_expected))
                ):
                    failures.append(
                        f"required quality value {field} has invalid expected value"
                    )
                    continue
                required_values[field] = float(raw_expected)
    missing_quality: Counter[str] = Counter()
    missing_required_values: Counter[str] = Counter()
    invalid_required_values: Counter[str] = Counter()
    mismatched_required_values: Counter[str] = Counter()
    invalid_ok_future = 0
    invalid_non_ok_future = 0
    invalid_coordinate = 0
    invalid_tracker = 0
    for row in rows:
        status = str(row.get("prediction_status", "missing"))
        future = list(row.get("future_points") or [])
        if status == "ok" and len(future) != int(future_steps):
            invalid_ok_future += 1
        if status != "ok" and future:
            invalid_non_ok_future += 1
        if str(row.get("coordinate_frame")) != coordinate_frame:
            invalid_coordinate += 1
        if str((row.get("metadata") or {}).get("tracker_type")) != tracker_type:
            invalid_tracker += 1
        quality = dict(row.get("quality_diagnostics") or {})
        for field in required_quality:
            if field not in quality:
                missing_quality[field] += 1
        for field, expected in required_values.items():
            if field not in quality:
                missing_required_values[field] += 1
                continue
            actual = quality[field]
            if (
                isinstance(actual, bool)
                or not isinstance(actual, (int, float))
                or not math.isfinite(float(actual))
            ):
                invalid_required_values[field] += 1
                continue
            if not math.isclose(
                float(actual),
                expected,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                mismatched_required_values[field] += 1
    if invalid_ok_future:
        failures.append(f"future_steps mismatch on {invalid_ok_future} ok rows")
    if invalid_non_ok_future:
        failures.append(f"non-ok rows contain future_points: {invalid_non_ok_future}")
    if invalid_coordinate:
        failures.append(f"row coordinate_frame mismatch: {invalid_coordinate}")
    if invalid_tracker:
        failures.append(f"row tracker_type mismatch: {invalid_tracker}")
    for field, count in sorted(missing_quality.items()):
        failures.append(f"missing quality field {field}: {count} rows")
    for field, count in sorted(missing_required_values.items()):
        failures.append(f"required quality value {field} missing: {count} rows")
    for field, count in sorted(invalid_required_values.items()):
        failures.append(f"required quality value {field} invalid: {count} rows")
    for field, count in sorted(mismatched_required_values.items()):
        failures.append(f"required quality value {field} mismatch: {count} rows")

    return {
        "id": str(scenario.get("id", "unknown")),
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "num_predictions": num_predictions,
        "prediction_status_counts": dict(sorted(statuses.items())),
        "ok_ratio": ok_ratio,
        "no_predict_ratio": no_predict_ratio,
        "processing_fps": processing_fps,
        "runtime_stats": runtime_stats,
        "checkpoint_resolution": resolution if isinstance(resolution, dict) else {},
    }


def _append_option(command: List[str], option: str, value: Any) -> None:
    if value is not None:
        command.extend([option, str(value)])


def _run_scenario(
    *,
    scenario: Dict[str, Any],
    suite: Dict[str, Any],
    checkpoint_selection: RuntimeCheckpointSelection,
    output_dir: Path,
    device: str,
) -> Dict[str, Any]:
    scenario_id = str(scenario.get("id") or "").strip()
    if not scenario_id:
        raise ValueError(f"scenario is missing id: {scenario}")
    frames = _resolve(scenario["frames"])
    if not frames.is_file():
        raise FileNotFoundError(f"scenario frames not found: {frames}")
    output = output_dir / f"{scenario_id}.jsonl"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "predict_from_frames.py"),
        "--frames",
        str(frames),
        *build_checkpoint_cli_args(suite),
        "--output",
        str(output),
        "--device",
        device,
        "--coordinate-frame",
        checkpoint_selection.coordinate_frame,
        "--history-size",
        str(int(suite.get("history_size", 8))),
        "--min-track-age",
        str(int(suite.get("min_track_age", 1))),
    ]
    _append_option(command, "--tracker-type", suite.get("tracker_type"))
    _append_option(command, "--max-mean-uncertainty", suite.get("max_mean_uncertainty"))
    _append_option(command, "--feature-contract", suite.get("feature_contract"))
    byte_options = {
        "--byte-track-frame-rate": "byte_track_frame_rate",
        "--byte-track-high-threshold": "byte_track_high_threshold",
        "--byte-track-low-threshold": "byte_track_low_threshold",
        "--byte-track-new-track-threshold": "byte_track_new_track_threshold",
        "--byte-track-buffer": "byte_track_buffer",
        "--byte-track-match-threshold": "byte_track_match_threshold",
    }
    for option, key in byte_options.items():
        _append_option(command, option, suite.get(key))
    if suite.get("byte_track_fuse_score") is False:
        command.append("--no-byte-track-fuse-score")

    started_at = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    elapsed_seconds = time.perf_counter() - started_at
    summary = json.loads(completed.stdout)
    summary["elapsed_seconds"] = elapsed_seconds
    summary["processing_fps"] = float(summary.get("num_frames", 0)) / max(elapsed_seconds, 1e-9)
    rows = _read_jsonl(output)
    gated_scenario = {
        **scenario,
        "expected_checkpoint_profile": suite.get("checkpoint_profile"),
        "expected_checkpoint_id": suite.get("expected_checkpoint_id"),
        "allow_checkpoint_fallback": suite.get("allow_checkpoint_fallback", True),
    }
    result = evaluate_scenario(
        scenario=gated_scenario,
        summary=summary,
        rows=rows,
        required_quality_fields=suite.get("required_quality_fields") or [],
        future_steps=int(suite.get("future_steps", 5)),
        coordinate_frame=checkpoint_selection.coordinate_frame,
        tracker_type=checkpoint_selection.tracker_type,
        required_quality_values=suite.get("required_quality_values"),
    )
    result.update(
        {
            "frames": str(frames),
            "output": str(output),
            "command": command,
            "summary": summary,
        }
    )
    return result


def _render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Serving 回归门禁",
        "",
        f"- 总体状态: `{report['status']}`",
        f"- Checkpoint: `{report['checkpoint']}`",
        f"- Tracker: `{report['tracker_type']}`",
        "",
        "| 场景 | 状态 | 预测数 | ok_ratio | no_predict_ratio | FPS | 失败原因 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for item in report["scenarios"]:
        failures = "; ".join(item.get("failures") or [])
        lines.append(
            f"| {item['id']} | {item['status']} | {item['num_predictions']} | "
            f"{item['ok_ratio']:.4f} | {item['no_predict_ratio']:.4f} | "
            f"{item['processing_fps']:.2f} | {failures} |"
        )
    return "\n".join(lines) + "\n"


def run_suite(
    config_path: Path,
    *,
    device_override: str | None = None,
    output_dir_override: Path | None = None,
) -> Dict[str, Any]:
    config_path = config_path.resolve()
    config = _load_yaml(config_path)
    suite = dict(config.get("suite") or {})
    scenarios = list(config.get("scenarios") or [])
    if not suite or not scenarios:
        raise ValueError(f"config requires suite and scenarios: {config_path}")
    checkpoint_selection = resolve_suite_checkpoint(suite)
    output_dir = (
        output_dir_override.resolve()
        if output_dir_override is not None
        else _resolve(suite.get("output_dir", "outputs/diagnostics/serving_regression_suite"))
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    device = str(device_override or suite.get("device", "auto"))
    results = [
        _run_scenario(
            scenario=scenario,
            suite=suite,
            checkpoint_selection=checkpoint_selection,
            output_dir=output_dir,
            device=device,
        )
        for scenario in scenarios
    ]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "pass" if all(item["status"] == "pass" for item in results) else "fail",
        "config": str(config_path),
        "checkpoint": str(checkpoint_selection.path),
        "checkpoint_resolution": checkpoint_selection.resolution,
        "tracker_type": checkpoint_selection.tracker_type,
        "coordinate_frame": checkpoint_selection.coordinate_frame,
        "max_mean_uncertainty": checkpoint_selection.max_mean_uncertainty,
        "scenarios": results,
    }


def main() -> None:
    args = parse_args()
    config = _load_yaml(args.config.resolve())
    suite = dict(config.get("suite") or {})
    output_dir = _resolve(suite.get("output_dir", "outputs/diagnostics/serving_regression_suite"))
    output_json, output_md = resolve_output_paths(
        run_id=args.run_id,
        output_root=args.output_root,
        output_json=args.output_json,
        output_md=args.output_md,
        default_dir=output_dir,
    )
    report = run_suite(
        args.config,
        device_override=args.device,
        output_dir_override=(output_json.parent / "scenarios") if args.run_id else None,
    )
    if args.run_id:
        report["run_id"] = args.run_id
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    output_md.write_text(_render_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "output_json": str(output_json),
                "output_md": str(output_md),
                "scenarios": len(report["scenarios"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
