#!/usr/bin/env python3
"""Run one pipeline across repeated sessions and gate memory/state stability."""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_motion_prediction_dataset import load_frames  # noqa: E402
from src.prediction import resolve_runtime_checkpoint  # noqa: E402
from src.serving import MotionPredictionPipeline, PredictionPipelineConfig  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--cycles", type=int, default=None)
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
        component = output_root.resolve() / run_id / "stream_stability"
        return component / "stream_stability_report.json", component / "stream_stability_report.md"
    return (
        (output_json or default_dir / "stream_stability_report.json").resolve(),
        (output_md or default_dir / "stream_stability_report.md").resolve(),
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


def evaluate_stability(metrics: Dict[str, Any], gates: Dict[str, Any]) -> Dict[str, Any]:
    failures = []
    expected_profile = str(gates.get("expected_checkpoint_profile") or "").strip()
    expected_checkpoint_id = str(gates.get("expected_checkpoint_id") or "").strip()
    allow_fallback = bool(gates.get("allow_checkpoint_fallback", True))
    resolution = metrics.get("checkpoint_resolution")
    if expected_profile or expected_checkpoint_id or not allow_fallback:
        if not isinstance(resolution, dict):
            failures.append("checkpoint_resolution missing from stability metrics")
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
            failures.append("checkpoint fallback is forbidden by this stability gate")
    expected_frames = int(metrics.get("expected_frames", 0))
    frames_processed = int(metrics.get("frames_processed", -1))
    if frames_processed != expected_frames:
        failures.append(f"frames_processed: {frames_processed} != {expected_frames}")
    frames_rejected = int(metrics.get("frames_rejected", -1))
    if frames_rejected != 0:
        failures.append(f"frames_rejected: {frames_rejected} != 0")
    processing_failures = int(metrics.get("processing_failures", -1))
    if processing_failures != 0:
        failures.append(f"processing_failures: {processing_failures} != 0")
    session_resets = int(metrics.get("session_resets", -1))
    expected_resets = int(metrics.get("expected_session_resets", -1))
    if session_resets != expected_resets:
        failures.append(f"session_resets: {session_resets} != {expected_resets}")

    processing_fps = float(metrics.get("processing_fps", 0.0))
    min_processing_fps = float(gates.get("min_processing_fps", 0.0))
    if processing_fps + 1e-9 < min_processing_fps:
        failures.append(
            f"processing_fps: {processing_fps:.3f} < {min_processing_fps:.3f}"
        )
    rss_growth = float(metrics.get("rss_peak_growth_mb", float("inf")))
    max_rss_growth = float(gates.get("max_rss_growth_mb", float("inf")))
    if rss_growth > max_rss_growth + 1e-9:
        failures.append(
            f"rss_peak_growth_mb: {rss_growth:.3f} > {max_rss_growth:.3f}"
        )
    gpu_growth_raw = metrics.get("gpu_peak_growth_mb")
    max_gpu_growth_raw = gates.get("max_gpu_growth_mb")
    if gpu_growth_raw is not None and max_gpu_growth_raw is not None:
        gpu_growth = float(gpu_growth_raw)
        max_gpu_growth = float(max_gpu_growth_raw)
        if gpu_growth > max_gpu_growth + 1e-9:
            failures.append(
                f"gpu_peak_growth_mb: {gpu_growth:.3f} > {max_gpu_growth:.3f}"
            )
    max_active_tracks = int(metrics.get("max_active_tracks", -1))
    max_active_limit = int(gates.get("max_active_tracks", 0))
    if max_active_tracks < 0 or (max_active_limit > 0 and max_active_tracks > max_active_limit):
        failures.append(
            f"max_active_tracks: {max_active_tracks} > {max_active_limit}"
        )
    return {
        "status": "pass" if not failures else "fail",
        "failures": failures,
    }


def run_stability(
    config_path: Path,
    *,
    device_override: str | None = None,
    cycles_override: int | None = None,
) -> Dict[str, Any]:
    try:
        import psutil
    except ImportError as exc:  # pragma: no cover - dependency check is exercised by health_check.
        raise RuntimeError("stream stability test requires psutil>=5.9") from exc

    config_path = config_path.resolve()
    config = _load_yaml(config_path)
    stability = dict(config.get("stability") or {})
    gates = dict(config.get("gates") or {})
    if not stability or not gates:
        raise ValueError(f"config requires stability and gates mappings: {config_path}")
    checkpoint_selection = resolve_runtime_checkpoint(
        project_root=PROJECT_ROOT,
        checkpoint=stability.get("checkpoint"),
        checkpoint_profile=stability.get("checkpoint_profile"),
        checkpoint_registry=stability.get("checkpoint_registry"),
        tracker_type=stability.get("tracker_type"),
        coordinate_frame=str(stability.get("coordinate_frame", "pixel")),
        max_mean_uncertainty=stability.get("max_mean_uncertainty"),
        expected_checkpoint_id=stability.get("expected_checkpoint_id"),
        allow_fallback=bool(stability.get("allow_checkpoint_fallback", True)),
        expected_evidence_contract=stability.get("expected_evidence_contract"),
        expected_lineage_contract=stability.get("expected_lineage_contract"),
    )
    checkpoint = checkpoint_selection.path
    frames_path = _resolve(stability["frames"])
    if not frames_path.is_file():
        raise FileNotFoundError(f"frames not found: {frames_path}")
    cycles = int(cycles_override or stability.get("cycles", 5))
    if cycles < 2:
        raise ValueError("cycles must be >= 2 so memory growth is measured after warm-up")
    frames = load_frames(
        frames_path,
        min_confidence=float(stability.get("min_confidence", 0.0)),
        min_bbox_area_ratio=float(stability.get("min_bbox_area_ratio", 0.0)),
        max_bbox_area_ratio=float(stability.get("max_detection_bbox_area_ratio", 1.0)),
    )
    if not frames:
        raise ValueError(f"no frames loaded from {frames_path}")
    source_sessions = {frame.session_id for frame in frames}
    if len(source_sessions) != 1:
        raise ValueError("stability input must contain exactly one source session")

    pipeline = MotionPredictionPipeline(
        PredictionPipelineConfig(
            checkpoint_path=checkpoint,
            device=str(device_override or stability.get("device", "auto")),
            tracker_type=checkpoint_selection.tracker_type,
            tracker_iou_threshold=float(stability.get("tracker_iou_threshold", 0.3)),
            max_missed_frames=int(stability.get("max_missed_frames", 6)),
            history_size=int(stability.get("history_size", 8)),
            min_track_age=int(stability.get("min_track_age", 1)),
            max_bbox_area_ratio=float(stability.get("max_prediction_bbox_area_ratio", 1.0)),
            max_velocity_delta_norm=float(stability.get("max_velocity_delta_norm", 0.0)),
            coordinate_frame=checkpoint_selection.coordinate_frame,
            max_mean_uncertainty=checkpoint_selection.max_mean_uncertainty,
            byte_track_frame_rate=int(stability.get("byte_track_frame_rate", 30)),
            byte_track_high_threshold=float(stability.get("byte_track_high_threshold", 0.25)),
            byte_track_low_threshold=float(stability.get("byte_track_low_threshold", 0.10)),
            byte_track_new_track_threshold=float(stability.get("byte_track_new_track_threshold", 0.25)),
            byte_track_buffer=int(stability.get("byte_track_buffer", 30)),
            byte_track_match_threshold=float(stability.get("byte_track_match_threshold", 0.80)),
            byte_track_fuse_score=bool(stability.get("byte_track_fuse_score", True)),
            session_transition_policy="reset",
            frame_order_policy="error",
            feature_contract=str(
                stability.get("feature_contract", "legacy_zero_context_v1")
            ),
        )
    )
    process = psutil.Process()
    mb = 1024.0 * 1024.0
    sample_interval = max(1, int(stability.get("memory_sample_interval_frames", 30)))
    rss_baseline_mb: float | None = None
    rss_peak_mb: float | None = None
    gpu_baseline_mb: float | None = None
    status_counts: Counter[str] = Counter()
    total_predictions = 0
    started_at = time.perf_counter()

    for cycle in range(cycles):
        cycle_session = f"{next(iter(source_sessions))}__stability_{cycle:03d}"
        for frame_number, frame in enumerate(frames):
            predictions = pipeline.update(replace(frame, session_id=cycle_session))
            total_predictions += len(predictions)
            status_counts.update(item.prediction_status for item in predictions)
            if rss_baseline_mb is not None and frame_number % sample_interval == 0:
                rss_peak_mb = max(
                    float(rss_peak_mb or rss_baseline_mb),
                    process.memory_info().rss / mb,
                )
        gc.collect()
        if cycle == 0:
            rss_baseline_mb = process.memory_info().rss / mb
            rss_peak_mb = rss_baseline_mb
            if pipeline.device.type == "cuda":
                pipeline.torch.cuda.synchronize(pipeline.device)
                gpu_baseline_mb = pipeline.torch.cuda.memory_allocated(pipeline.device) / mb
                pipeline.torch.cuda.reset_peak_memory_stats(pipeline.device)

    elapsed_seconds = time.perf_counter() - started_at
    assert rss_baseline_mb is not None
    assert rss_peak_mb is not None
    rss_final_mb = process.memory_info().rss / mb
    rss_peak_mb = max(rss_peak_mb, rss_final_mb)
    gpu_peak_growth_mb: float | None = None
    if pipeline.device.type == "cuda" and gpu_baseline_mb is not None:
        pipeline.torch.cuda.synchronize(pipeline.device)
        gpu_peak_mb = pipeline.torch.cuda.max_memory_allocated(pipeline.device) / mb
        gpu_peak_growth_mb = max(0.0, gpu_peak_mb - gpu_baseline_mb)

    runtime = pipeline.runtime_stats()
    expected_frames = len(frames) * cycles
    metrics: Dict[str, Any] = {
        "cycles": cycles,
        "frames_per_cycle": len(frames),
        "expected_frames": expected_frames,
        "frames_processed": int(runtime["frames_processed"]),
        "frames_rejected": int(runtime["frames_rejected"]),
        "processing_failures": int(runtime["processing_failures"]),
        "session_resets": int(runtime["session_resets"]),
        "expected_session_resets": cycles - 1,
        "max_active_tracks": int(runtime["max_active_tracks"]),
        "total_predictions": total_predictions,
        "prediction_status_counts": dict(sorted(status_counts.items())),
        "elapsed_seconds": elapsed_seconds,
        "processing_fps": expected_frames / max(elapsed_seconds, 1e-9),
        "rss_baseline_mb": rss_baseline_mb,
        "rss_final_mb": rss_final_mb,
        "rss_peak_mb": rss_peak_mb,
        "rss_final_growth_mb": max(0.0, rss_final_mb - rss_baseline_mb),
        "rss_peak_growth_mb": max(0.0, rss_peak_mb - rss_baseline_mb),
        "gpu_baseline_mb": gpu_baseline_mb,
        "gpu_peak_growth_mb": gpu_peak_growth_mb,
        "runtime_stats": runtime,
        "checkpoint_resolution": checkpoint_selection.resolution,
    }
    release_gates = {
        **gates,
        "expected_checkpoint_profile": stability.get("checkpoint_profile"),
        "expected_checkpoint_id": stability.get("expected_checkpoint_id"),
        "allow_checkpoint_fallback": stability.get("allow_checkpoint_fallback", True),
    }
    evaluation = evaluate_stability(metrics, release_gates)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": evaluation["status"],
        "failures": evaluation["failures"],
        "config": str(config_path),
        "checkpoint": str(checkpoint),
        "checkpoint_resolution": checkpoint_selection.resolution,
        "frames": str(frames_path),
        "device": str(pipeline.device),
        "tracker_type": pipeline.config.tracker_type,
        "metrics": metrics,
        "gates": gates,
    }


def _render_markdown(report: Dict[str, Any]) -> str:
    metrics = report["metrics"]
    lines = [
        "# 流式稳定性门禁",
        "",
        f"- 状态: `{report['status']}`",
        f"- Tracker: `{report['tracker_type']}`",
        f"- Checkpoint profile: `{report['checkpoint_resolution'].get('profile_id', 'direct')}`",
        f"- Checkpoint ID: `{report['checkpoint_resolution'].get('checkpoint_id', 'unversioned')}`",
        f"- Device: `{report['device']}`",
        f"- 帧数: `{metrics['frames_processed']}/{metrics['expected_frames']}`",
        f"- 吞吐: `{metrics['processing_fps']:.2f} FPS`",
        f"- RSS 峰值增长: `{metrics['rss_peak_growth_mb']:.2f} MB`",
        f"- GPU 峰值增长: `{metrics['gpu_peak_growth_mb']}` MB",
        f"- 最大活跃轨迹: `{metrics['max_active_tracks']}`",
        f"- Session reset: `{metrics['session_resets']}`",
        "",
        "## 失败原因",
        "",
    ]
    failures = report.get("failures") or []
    lines.extend([f"- {item}" for item in failures] or ["- 无"])
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    report = run_stability(
        args.config,
        device_override=args.device,
        cycles_override=args.cycles,
    )
    if args.run_id:
        report["run_id"] = args.run_id
    config = _load_yaml(args.config.resolve())
    stability = dict(config.get("stability") or {})
    output_dir = _resolve(stability.get("output_dir", "outputs/diagnostics/stream_stability"))
    output_json, output_md = resolve_output_paths(
        run_id=args.run_id,
        output_root=args.output_root,
        output_json=args.output_json,
        output_md=args.output_md,
        default_dir=output_dir,
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    output_md.write_text(_render_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "output_json": str(output_json),
                "output_md": str(output_md),
                "frames_processed": report["metrics"]["frames_processed"],
                "processing_fps": report["metrics"]["processing_fps"],
                "rss_peak_growth_mb": report["metrics"]["rss_peak_growth_mb"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
