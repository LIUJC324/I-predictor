#!/usr/bin/env python3
"""Run multiple camera streams concurrently through one shared model runtime."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_motion_prediction_dataset import load_frames  # noqa: E402
from src.prediction import resolve_runtime_checkpoint  # noqa: E402
from src.serving import (  # noqa: E402
    FrameOrderError,
    MultiStreamPredictionService,
    MultiStreamServiceConfig,
    PredictionPipelineConfig,
)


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
        component = output_root.resolve() / run_id / "multistream_stability"
        return (
            component / "multistream_stability_report.json",
            component / "multistream_stability_report.md",
        )
    return (
        (output_json or default_dir / "multistream_stability_report.json").resolve(),
        (output_md or default_dir / "multistream_stability_report.md").resolve(),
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


def _quantized_points(points: Any, digits: int = 4) -> list[list[float]]:
    return [
        [round(float(value), digits) for value in list(point)[:2]]
        for point in list(points or [])
    ]


def build_stream_cycle_signature(
    rows: list[dict[str, Any]],
    lifecycle: dict[str, Any],
) -> dict[str, Any]:
    normalized_rows = []
    for row in rows:
        history_points = _quantized_points([row.get("history_last") or []])
        normalized_rows.append(
            {
                "frame_number": int(row["frame_number"]),
                "track_id": int(row["track_id"]),
                "status": str(row["status"]),
                "history_last": history_points[0] if history_points else [],
                "future": _quantized_points(row.get("future") or []),
            }
        )
    normalized_rows.sort(
        key=lambda item: (
            item["frame_number"],
            item["track_id"],
            item["status"],
        )
    )
    status_counts = Counter(str(item["status"]) for item in normalized_rows)
    track_ids = sorted({int(item["track_id"]) for item in normalized_rows})
    normalized_lifecycle = {
        "normalized_session_id": str(
            lifecycle.get("normalized_session_id") or ""
        ),
        "unexpected_session_resets": int(
            lifecycle.get("unexpected_session_resets", 0)
        ),
        "unexpected_order_resets": int(
            lifecycle.get("unexpected_order_resets", 0)
        ),
        "unexpected_manual_resets": int(
            lifecycle.get("unexpected_manual_resets", 0)
        ),
        "unexpected_frames_rejected": int(
            lifecycle.get("unexpected_frames_rejected", 0)
        ),
    }
    payload = {
        "rows": normalized_rows,
        "track_ids": track_ids,
        "prediction_status_counts": dict(sorted(status_counts.items())),
        "normalized_lifecycle": normalized_lifecycle,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    last_row = normalized_rows[-1] if normalized_rows else {}
    future = list(last_row.get("future") or [])
    return {
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "summary": {
            "prediction_rows": len(normalized_rows),
            "track_ids": track_ids,
            "prediction_status_counts": payload["prediction_status_counts"],
            "normalized_lifecycle": normalized_lifecycle,
            "last_history_point": list(last_row.get("history_last") or []),
            "last_future_point": list(future[-1]) if future else [],
        },
    }


def _metric_int(metrics: dict[str, Any], key: str, default: int = -1) -> int:
    try:
        return int(metrics.get(key, default))
    except (TypeError, ValueError):
        return default


def _metric_float(
    metrics: dict[str, Any],
    key: str,
    default: float = float("nan"),
) -> float:
    try:
        return float(metrics.get(key, default))
    except (TypeError, ValueError):
        return default


def _valid_snapshot_timestamps(metrics: dict[str, Any]) -> bool:
    if "snapshot_started_at" not in metrics or "snapshot_finished_at" not in metrics:
        return False
    try:
        started_at = float(metrics["snapshot_started_at"])
        finished_at = float(metrics["snapshot_finished_at"])
    except (TypeError, ValueError):
        return False
    return (
        math.isfinite(started_at)
        and math.isfinite(finished_at)
        and finished_at >= started_at
    )


def _validate_worker_threads(raw: Any, *, stream_count: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError("worker_threads must be a positive integer")
    worker_threads = raw
    if worker_threads < stream_count:
        raise ValueError(
            "worker_threads must be >= configured stream count "
            f"({worker_threads} < {stream_count})"
        )
    return worker_threads


def _nonnegative_finite_gate(
    gates: dict[str, Any],
    key: str,
    failures: list[str],
) -> float | None:
    try:
        value = float(gates[key])
    except (KeyError, TypeError, ValueError):
        value = float("nan")
    if not math.isfinite(value) or value < 0.0:
        failures.append(
            f"{key} gate: expected finite non-negative value, got {value}"
        )
        return None
    return value


def _validate_fault_injection(
    raw: dict[str, Any],
    *,
    streams: dict[str, list[Any]],
    cycles: int,
    required: bool,
) -> dict[str, Any]:
    enabled = bool(raw.get("enabled", False))
    if not enabled:
        if required:
            raise ValueError(
                "formal multi-stream gates require enabled fault_injection evidence"
            )
        return {"enabled": False}

    mode = str(raw.get("mode") or "").strip()
    stream_id = str(raw.get("stream_id") or "").strip()
    expected_exception = str(raw.get("expected_exception") or "").strip()
    try:
        cycle = int(raw.get("cycle", -1))
        frame_number = int(raw.get("frame_number", -1))
    except (TypeError, ValueError) as exc:
        raise ValueError("fault_injection cycle and frame_number must be integers") from exc
    if mode != "frame_order":
        raise ValueError("fault_injection.mode must be 'frame_order'")
    if expected_exception != "FrameOrderError":
        raise ValueError(
            "fault_injection.expected_exception must be 'FrameOrderError'"
        )
    if stream_id not in streams:
        raise ValueError(
            f"fault_injection.stream_id must name a configured stream: {stream_id!r}"
        )
    if cycle < 0 or cycle >= cycles:
        raise ValueError(f"fault_injection.cycle must be in [0, {cycles - 1}]")
    if frame_number <= 0 or frame_number >= len(streams[stream_id]):
        raise ValueError(
            "fault_injection.frame_number must be > 0 and smaller than the "
            f"target stream length ({len(streams[stream_id])})"
        )
    short_streams = sorted(
        configured_stream_id
        for configured_stream_id, frames in streams.items()
        if frame_number >= len(frames)
    )
    if short_streams:
        raise ValueError(
            "fault_injection.frame_number must exist in all configured streams; "
            f"too short: {short_streams}"
        )
    return {
        "enabled": True,
        "mode": mode,
        "stream_id": stream_id,
        "cycle": cycle,
        "frame_number": frame_number,
        "expected_exception": expected_exception,
    }


def _is_expected_fault_observation(
    observed_exception: str,
    error_code: str,
    expected_exception: str,
) -> bool:
    return (
        observed_exception == expected_exception == "FrameOrderError"
        and error_code == "frame_order"
    )


def _normalize_cycle_lifecycle(
    *,
    baseline: dict[str, Any],
    current: dict[str, Any],
    source_session_id: str,
    expected_cycle_session_id: str,
    cycle: int,
    expected_fault_rejections: int,
) -> dict[str, Any]:
    def delta(key: str) -> int:
        return int(current.get(key, 0)) - int(baseline.get(key, 0))

    actual_session_id = str(current.get("current_session_id") or "")
    normalized_session_id = (
        source_session_id
        if actual_session_id == expected_cycle_session_id
        else actual_session_id
    )
    return {
        "normalized_session_id": normalized_session_id,
        "unexpected_session_resets": delta("session_resets") - (1 if cycle else 0),
        "unexpected_order_resets": delta("order_resets"),
        "unexpected_manual_resets": delta("manual_resets"),
        "unexpected_frames_rejected": (
            delta("frames_rejected") - int(expected_fault_rejections)
        ),
    }


def evaluate_multistream_stability(
    metrics: Dict[str, Any],
    gates: Dict[str, Any],
) -> Dict[str, Any]:
    failures = []
    expected_frames = int(metrics.get("expected_frames", 0))
    frames_processed = int(metrics.get("frames_processed", -1))
    if frames_processed != expected_frames:
        failures.append(f"frames_processed: {frames_processed} != {expected_frames}")
    failed_updates = _metric_int(metrics, "failed_updates")
    capacity_rejections = int(metrics.get("capacity_rejections", -1))
    if capacity_rejections != 0:
        failures.append(f"capacity_rejections: {capacity_rejections} != 0")

    expected_streams = int(gates.get("expected_streams", 0))
    worker_threads = _metric_int(metrics, "worker_threads")
    if worker_threads < expected_streams:
        failures.append(
            f"worker_threads: {worker_threads} < expected_streams {expected_streams}"
        )
    active_streams = int(metrics.get("active_streams", -1))
    max_active_streams = int(metrics.get("max_active_streams", -1))
    if active_streams != expected_streams:
        failures.append(f"active_streams: {active_streams} != {expected_streams}")
    if max_active_streams != expected_streams:
        failures.append(
            f"max_active_streams: {max_active_streams} != {expected_streams}"
        )

    model_load_count = int(metrics.get("model_load_count", -1))
    max_model_load_count = int(gates.get("max_model_load_count", 1))
    if model_load_count != 1 or model_load_count > max_model_load_count:
        failures.append(
            f"model_load_count: {model_load_count} not in [1, {max_model_load_count}]"
        )
    inference_failures = int(metrics.get("inference_failures", -1))
    if inference_failures != 0:
        failures.append(f"inference_failures: {inference_failures} != 0")
    missing_stream_id_predictions = int(
        metrics.get("missing_stream_id_predictions", -1)
    )
    if missing_stream_id_predictions != 0:
        failures.append(
            "missing_stream_id_predictions: "
            f"{missing_stream_id_predictions} != 0"
        )

    processing_fps = _metric_float(metrics, "processing_fps")
    min_processing_fps = _nonnegative_finite_gate(
        gates,
        "min_processing_fps",
        failures,
    )
    if not math.isfinite(processing_fps) or (
        min_processing_fps is not None
        and processing_fps + 1e-9 < min_processing_fps
    ):
        failures.append(
            "processing_fps: expected finite value >= "
            f"{min_processing_fps}, got {processing_fps}"
        )
    rss_growth = _metric_float(metrics, "rss_peak_growth_mb")
    max_rss_growth = _nonnegative_finite_gate(
        gates,
        "max_rss_growth_mb",
        failures,
    )
    if not math.isfinite(rss_growth) or (
        max_rss_growth is not None
        and rss_growth > max_rss_growth + 1e-9
    ):
        failures.append(
            "rss_peak_growth_mb: expected finite value <= "
            f"{max_rss_growth}, got {rss_growth}"
        )
    gpu_growth_raw = metrics.get("gpu_peak_growth_mb")
    max_gpu_growth = _nonnegative_finite_gate(
        gates,
        "max_gpu_growth_mb",
        failures,
    )
    if gpu_growth_raw is not None:
        try:
            gpu_growth = float(gpu_growth_raw)
        except (TypeError, ValueError):
            gpu_growth = float("nan")
        if not math.isfinite(gpu_growth) or (
            max_gpu_growth is not None
            and gpu_growth > max_gpu_growth + 1e-9
        ):
            failures.append(
                "gpu_peak_growth_mb: expected finite value <= "
                f"{max_gpu_growth}, got {gpu_growth}"
            )

    max_active_tracks_total = int(metrics.get("max_active_tracks_total", -1))
    max_active_tracks_limit = int(gates.get("max_active_tracks_total", 0))
    if max_active_tracks_total < 0 or (
        max_active_tracks_limit > 0
        and max_active_tracks_total > max_active_tracks_limit
    ):
        failures.append(
            f"max_active_tracks_total: {max_active_tracks_total} > {max_active_tracks_limit}"
        )
    expected_by_stream = dict(metrics.get("per_stream_expected_frames") or {})
    processed_by_stream = dict(metrics.get("per_stream_processed_frames") or {})
    if expected_by_stream != processed_by_stream:
        failures.append(
            f"per_stream frame mismatch: processed={processed_by_stream}, expected={expected_by_stream}"
        )
    if bool(gates.get("require_cycle_reproducibility", False)):
        cycle_signatures = list(metrics.get("cycle_signatures") or [])
        if len(cycle_signatures) < 2 or any(
            signature != cycle_signatures[0]
            for signature in cycle_signatures[1:]
        ):
            failures.append(
                f"cycle_reproducibility mismatch: {cycle_signatures}"
            )

    expected_stream_ids = sorted(expected_by_stream)
    if bool(gates.get("require_per_stream_reproducibility", False)):
        signature_cycles = metrics.get("per_stream_cycle_signatures")
        configured_cycles = _metric_int(metrics, "cycles")
        signature_coverage_ok = (
            isinstance(signature_cycles, list)
            and len(signature_cycles) >= 2
            and len(signature_cycles) == configured_cycles
        )
        if signature_coverage_ok:
            for cycle_index, cycle_payload in enumerate(signature_cycles):
                if not isinstance(cycle_payload, dict):
                    signature_coverage_ok = False
                    break
                streams_payload = cycle_payload.get("streams")
                if (
                    cycle_payload.get("cycle") != cycle_index
                    or not isinstance(streams_payload, dict)
                    or sorted(streams_payload) != expected_stream_ids
                ):
                    signature_coverage_ok = False
                    break
                for stream_signature in streams_payload.values():
                    if (
                        not isinstance(stream_signature, dict)
                        or not str(stream_signature.get("sha256") or "").strip()
                        or not isinstance(stream_signature.get("summary"), dict)
                        or not stream_signature["summary"]
                    ):
                        signature_coverage_ok = False
                        break
                if not signature_coverage_ok:
                    break
        signature_reproducible = bool(signature_coverage_ok)
        if signature_reproducible:
            for stream_id in expected_stream_ids:
                stream_hashes = {
                    str(cycle_payload["streams"][stream_id]["sha256"])
                    for cycle_payload in signature_cycles
                }
                if len(stream_hashes) != 1:
                    signature_reproducible = False
                    break
        if not signature_coverage_ok or not signature_reproducible:
            failures.append(
                "per_stream_reproducibility: missing, malformed, or mismatched "
                "per-stream cycle signatures"
            )

    if bool(gates.get("require_fault_isolation", False)):
        fault_injections = _metric_int(metrics, "fault_injections")
        isolated_faults = _metric_int(metrics, "isolated_faults")
        fault_recoveries = _metric_int(metrics, "fault_recoveries")
        unexpected_errors = _metric_int(metrics, "unexpected_errors")
        min_isolated_faults = int(gates.get("min_isolated_faults", 1))
        fault_events = metrics.get("fault_events")
        fault_events_ok = (
            isinstance(fault_events, list)
            and len(fault_events) == fault_injections
        )
        if fault_events_ok:
            configured_cycles = _metric_int(metrics, "cycles")
            for event in fault_events:
                if not isinstance(event, dict):
                    fault_events_ok = False
                    break
                try:
                    event_cycle = int(event.get("cycle", -1))
                    event_frame_number = int(event.get("frame_number", -1))
                except (TypeError, ValueError):
                    fault_events_ok = False
                    break
                if not all(
                    (
                        0 <= event_cycle < configured_cycles,
                        event_frame_number > 0,
                        str(event.get("stream_id") or "") in expected_stream_ids,
                        event.get("mode") == "frame_order",
                        event.get("expected_exception") == "FrameOrderError",
                        event.get("observed_exception") == "FrameOrderError",
                        event.get("error_code") == "frame_order",
                        event.get("history_established") is True,
                        event.get("target_retry_succeeded") is True,
                        event.get("peer_streams_succeeded") is True,
                        event.get("peer_reset_counts_unchanged") is True,
                        event.get("isolated") is True,
                    )
                ):
                    fault_events_ok = False
                    break
        fault_accounting_ok = (
            failed_updates == fault_injections == isolated_faults
            and fault_recoveries == fault_injections
            and isolated_faults >= min_isolated_faults
            and unexpected_errors == 0
            and fault_events_ok
        )
        if not fault_accounting_ok:
            failures.append(
                "fault_isolation: expected accounted recoverable FrameOrderError "
                f"(failed_updates={failed_updates}, fault_injections={fault_injections}, "
                f"isolated_faults={isolated_faults}, "
                f"fault_recoveries={fault_recoveries}, "
                f"unexpected_errors={unexpected_errors})"
            )
    elif failed_updates != 0:
        failures.append(f"failed_updates: {failed_updates} != 0")

    if bool(gates.get("require_shared_runtime_identity", False)):
        runtime_ids = metrics.get("runtime_instance_ids")
        service_runtime_id = str(
            metrics.get("service_runtime_instance_id") or ""
        ).strip()
        per_stream_runtime_ids = metrics.get("per_stream_runtime_instance_ids")
        missing_runtime_ids = metrics.get("missing_runtime_instance_id_streams")
        mismatched_runtime_ids = metrics.get(
            "mismatched_runtime_instance_id_streams"
        )
        runtime_identity_ok = (
            metrics.get("runtime_identity_consistent") is True
            and isinstance(runtime_ids, list)
            and len(runtime_ids) == 1
            and bool(str(runtime_ids[0] or "").strip())
            and str(runtime_ids[0]).strip() == service_runtime_id
            and isinstance(per_stream_runtime_ids, dict)
            and sorted(per_stream_runtime_ids) == expected_stream_ids
            and all(
                str(runtime_id or "").strip() == service_runtime_id
                for runtime_id in per_stream_runtime_ids.values()
            )
            and isinstance(missing_runtime_ids, list)
            and missing_runtime_ids == []
            and isinstance(mismatched_runtime_ids, list)
            and mismatched_runtime_ids == []
        )
        if not runtime_identity_ok:
            failures.append(
                "shared_runtime_identity: expected one non-empty service runtime "
                "shared by the exact configured stream set"
            )

    if bool(gates.get("require_quiescent_snapshot", False)):
        if (
            metrics.get("snapshot_mode") != "quiescent"
            or not _valid_snapshot_timestamps(metrics)
        ):
            failures.append(
                "quiescent_snapshot: expected quiescent mode with ordered timestamps"
            )
    return {
        "status": "pass" if not failures else "fail",
        "failures": failures,
    }


def _run_multistream_stability_unmanaged(
    config_path: Path,
    *,
    device_override: str | None = None,
    cycles_override: int | None = None,
    _service_holder: dict[str, Any] | None = None,
) -> Dict[str, Any]:
    try:
        import psutil
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("multi-stream stability test requires psutil>=5.9") from exc

    config_path = config_path.resolve()
    config = _load_yaml(config_path)
    multistream = dict(config.get("multistream") or {})
    gates = dict(config.get("gates") or {})
    stream_configs = list(multistream.get("streams") or [])
    if not multistream or not gates or not stream_configs:
        raise ValueError(
            f"config requires multistream, gates, and multistream.streams: {config_path}"
        )
    workers = _validate_worker_threads(
        multistream.get("worker_threads", len(stream_configs)),
        stream_count=len(stream_configs),
    )
    selection = resolve_runtime_checkpoint(
        project_root=PROJECT_ROOT,
        checkpoint=multistream.get("checkpoint"),
        checkpoint_profile=multistream.get("checkpoint_profile"),
        checkpoint_registry=multistream.get("checkpoint_registry"),
        tracker_type=multistream.get("tracker_type"),
        coordinate_frame=str(multistream.get("coordinate_frame", "pixel")),
        max_mean_uncertainty=multistream.get("max_mean_uncertainty"),
        expected_checkpoint_id=multistream.get("expected_checkpoint_id"),
        allow_fallback=bool(multistream.get("allow_checkpoint_fallback", True)),
        expected_evidence_contract=multistream.get("expected_evidence_contract"),
        expected_lineage_contract=multistream.get("expected_lineage_contract"),
    )
    streams: dict[str, list[Any]] = {}
    source_sessions: dict[str, str] = {}
    stream_sources: dict[str, str] = {}
    for item in stream_configs:
        stream_id = str(item.get("id") or "").strip()
        if not stream_id or stream_id in streams:
            raise ValueError(f"stream ids must be unique and non-empty: {item}")
        frames_path = _resolve(item["frames"])
        if not frames_path.is_file():
            raise FileNotFoundError(f"stream frames not found: {frames_path}")
        frames = load_frames(
            frames_path,
            min_confidence=float(multistream.get("min_confidence", 0.0)),
            min_bbox_area_ratio=float(multistream.get("min_bbox_area_ratio", 0.0)),
            max_bbox_area_ratio=float(
                multistream.get("max_detection_bbox_area_ratio", 1.0)
            ),
        )
        sessions = {frame.session_id for frame in frames}
        if not frames or len(sessions) != 1:
            raise ValueError(
                f"stream {stream_id!r} must contain frames from exactly one session"
            )
        streams[stream_id] = frames
        source_sessions[stream_id] = next(iter(sessions))
        stream_sources[stream_id] = str(frames_path)

    cycles = int(cycles_override or multistream.get("cycles", 2))
    if cycles < 2:
        raise ValueError("cycles must be >= 2 so memory growth is measured after warm-up")
    fault_injection = _validate_fault_injection(
        dict(multistream.get("fault_injection") or {}),
        streams=streams,
        cycles=cycles,
        required=bool(gates.get("require_fault_isolation", False)),
    )
    max_streams = int(multistream.get("max_streams", len(streams)))
    if max_streams < len(streams):
        raise ValueError("max_streams must be >= configured stream count")
    pipeline_config = PredictionPipelineConfig(
        checkpoint_path=selection.path,
        device=str(device_override or multistream.get("device", "auto")),
        tracker_type=selection.tracker_type,
        tracker_iou_threshold=float(multistream.get("tracker_iou_threshold", 0.3)),
        max_missed_frames=int(multistream.get("max_missed_frames", 6)),
        history_size=int(multistream.get("history_size", 8)),
        min_track_age=int(multistream.get("min_track_age", 1)),
        max_bbox_area_ratio=float(
            multistream.get("max_prediction_bbox_area_ratio", 1.0)
        ),
        max_velocity_delta_norm=float(
            multistream.get("max_velocity_delta_norm", 0.0)
        ),
        coordinate_frame=selection.coordinate_frame,
        max_mean_uncertainty=selection.max_mean_uncertainty,
        byte_track_frame_rate=int(multistream.get("byte_track_frame_rate", 30)),
        byte_track_high_threshold=float(
            multistream.get("byte_track_high_threshold", 0.25)
        ),
        byte_track_low_threshold=float(
            multistream.get("byte_track_low_threshold", 0.10)
        ),
        byte_track_new_track_threshold=float(
            multistream.get("byte_track_new_track_threshold", 0.25)
        ),
        byte_track_buffer=int(multistream.get("byte_track_buffer", 30)),
        byte_track_match_threshold=float(
            multistream.get("byte_track_match_threshold", 0.80)
        ),
        byte_track_fuse_score=bool(multistream.get("byte_track_fuse_score", True)),
        session_transition_policy="reset",
        frame_order_policy="error",
        feature_contract=str(
            multistream.get("feature_contract", "legacy_zero_context_v1")
        ),
    )
    service = MultiStreamPredictionService(
        MultiStreamServiceConfig(
            pipeline_config=pipeline_config,
            max_streams=max_streams,
            idle_timeout_seconds=float(multistream.get("idle_timeout_seconds", 0.0)),
        )
    )
    if _service_holder is not None:
        _service_holder["service"] = service
    process = psutil.Process()
    mb = 1024.0 * 1024.0
    rss_baseline_mb: float | None = None
    rss_peak_mb: float | None = None
    gpu_baseline_mb: float | None = None
    status_counts: Counter[str] = Counter()
    total_predictions = 0
    missing_stream_id_predictions = 0
    cycle_signatures = []
    per_stream_cycle_signatures = []
    fault_events = []
    fault_injections = 0
    fault_recoveries = 0
    isolated_faults = 0
    errors = []
    sample_interval = max(
        1,
        int(multistream.get("memory_sample_interval_rounds", 15)),
    )
    max_rounds = max(len(frames) for frames in streams.values())
    started_at = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for cycle in range(cycles):
            cycle_snapshot_before = service.snapshot_quiescent()
            cycle_status_counts: Counter[str] = Counter()
            cycle_rows: dict[str, list[dict[str, Any]]] = {
                stream_id: [] for stream_id in streams
            }
            cycle_session_ids = {
                stream_id: f"{source_sessions[stream_id]}__multistream_{cycle:03d}"
                for stream_id in streams
            }
            cycle_calls_before = int(
                service.model_runtime.snapshot().get("inference_calls", 0)
            )
            for frame_number in range(max_rounds):
                successful_results: list[tuple[str, int, list[Any]]] = []
                is_fault_round = bool(
                    fault_injection.get("enabled")
                    and cycle == fault_injection.get("cycle")
                    and frame_number == fault_injection.get("frame_number")
                )
                if is_fault_round:
                    target_stream_id = str(fault_injection["stream_id"])
                    fault_injections += 1
                    fault_snapshot_before = service.snapshot_quiescent()
                    target_before = dict(
                        (fault_snapshot_before.get("per_stream") or {}).get(
                            target_stream_id
                        )
                        or {}
                    )
                    previous_target_frame = streams[target_stream_id][frame_number - 1]
                    history_established = bool(
                        target_before.get("current_session_id")
                        == cycle_session_ids[target_stream_id]
                        and int(target_before.get("last_frame_index", -1))
                        == int(previous_target_frame.frame_index)
                    )
                    peer_stream_ids = sorted(
                        stream_id
                        for stream_id in streams
                        if stream_id != target_stream_id
                    )
                    reset_keys = (
                        "session_resets",
                        "order_resets",
                        "manual_resets",
                    )
                    peer_reset_counts_before = {
                        stream_id: {
                            key: int(
                                (
                                    fault_snapshot_before.get("per_stream") or {}
                                ).get(stream_id, {}).get(key, 0)
                            )
                            for key in reset_keys
                        }
                        for stream_id in peer_stream_ids
                    }
                    pending = {}
                    for stream_id, frames in streams.items():
                        if frame_number >= len(frames):
                            continue
                        if stream_id == target_stream_id:
                            frame = replace(
                                frames[frame_number - 1],
                                session_id=cycle_session_ids[stream_id],
                            )
                            phase = "fault"
                        else:
                            frame = replace(
                                frames[frame_number],
                                session_id=cycle_session_ids[stream_id],
                            )
                            phase = "peer"
                        pending[executor.submit(service.update, stream_id, frame)] = (
                            stream_id,
                            phase,
                        )

                    observed_exception = ""
                    error_code = ""
                    peer_success_ids: set[str] = set()
                    for future in as_completed(pending):
                        stream_id, phase = pending[future]
                        try:
                            predictions = future.result()
                        except Exception as exc:
                            if phase == "fault":
                                observed_exception = type(exc).__name__
                                error_code = str(getattr(exc, "code", "") or "")
                                if not (
                                    isinstance(exc, FrameOrderError)
                                    and error_code == "frame_order"
                                ):
                                    errors.append(
                                        {
                                            "stream_id": stream_id,
                                            "cycle": cycle,
                                            "frame_number": frame_number,
                                            "phase": "fault",
                                            "exception": type(exc).__name__,
                                            "error_code": error_code,
                                            "error": str(exc),
                                        }
                                    )
                            else:
                                errors.append(
                                    {
                                        "stream_id": stream_id,
                                        "cycle": cycle,
                                        "frame_number": frame_number,
                                        "phase": "peer",
                                        "exception": type(exc).__name__,
                                        "error_code": str(
                                            getattr(exc, "code", "") or ""
                                        ),
                                        "error": str(exc),
                                    }
                                )
                            continue
                        if phase == "fault":
                            observed_exception = "NoException"
                            errors.append(
                                {
                                    "stream_id": stream_id,
                                    "cycle": cycle,
                                    "frame_number": frame_number,
                                    "phase": "fault",
                                    "exception": "NoException",
                                    "error_code": "",
                                    "error": "fault update unexpectedly succeeded",
                                }
                            )
                        else:
                            peer_success_ids.add(stream_id)
                            successful_results.append(
                                (stream_id, frame_number, predictions)
                            )

                    retry_succeeded = False
                    retry_frame = replace(
                        streams[target_stream_id][frame_number],
                        session_id=cycle_session_ids[target_stream_id],
                    )
                    try:
                        retry_predictions = service.update(
                            target_stream_id,
                            retry_frame,
                        )
                    except Exception as exc:
                        errors.append(
                            {
                                "stream_id": target_stream_id,
                                "cycle": cycle,
                                "frame_number": frame_number,
                                "phase": "target_retry",
                                "exception": type(exc).__name__,
                                "error_code": str(getattr(exc, "code", "") or ""),
                                "error": str(exc),
                            }
                        )
                    else:
                        retry_succeeded = True
                        successful_results.append(
                            (target_stream_id, frame_number, retry_predictions)
                        )

                    fault_snapshot_after = service.snapshot_quiescent()
                    peer_reset_counts_after = {
                        stream_id: {
                            key: int(
                                (fault_snapshot_after.get("per_stream") or {})
                                .get(stream_id, {})
                                .get(key, 0)
                            )
                            for key in reset_keys
                        }
                        for stream_id in peer_stream_ids
                    }
                    event = {
                        "cycle": cycle,
                        "frame_number": frame_number,
                        "stream_id": target_stream_id,
                        "mode": str(fault_injection["mode"]),
                        "expected_exception": str(
                            fault_injection["expected_exception"]
                        ),
                        "observed_exception": observed_exception,
                        "error_code": error_code,
                        "history_established": history_established,
                        "target_retry_succeeded": retry_succeeded,
                        "peer_streams_succeeded": (
                            peer_success_ids == set(peer_stream_ids)
                        ),
                        "peer_reset_counts_unchanged": (
                            peer_reset_counts_before == peer_reset_counts_after
                        ),
                    }
                    expected_fault_observed = _is_expected_fault_observation(
                        str(event["observed_exception"]),
                        str(event["error_code"]),
                        str(event["expected_exception"]),
                    )
                    if expected_fault_observed and retry_succeeded:
                        fault_recoveries += 1
                    event["isolated"] = all(
                        (
                            expected_fault_observed,
                            event["history_established"],
                            event["target_retry_succeeded"],
                            event["peer_streams_succeeded"],
                            event["peer_reset_counts_unchanged"],
                        )
                    )
                    fault_events.append(event)
                    if event["isolated"]:
                        isolated_faults += 1
                else:
                    pending = {}
                    for stream_id, frames in streams.items():
                        if frame_number >= len(frames):
                            continue
                        frame = replace(
                            frames[frame_number],
                            session_id=cycle_session_ids[stream_id],
                        )
                        pending[executor.submit(service.update, stream_id, frame)] = (
                            stream_id,
                            frame_number,
                        )
                    for future in as_completed(pending):
                        stream_id, frame_number_for_error = pending[future]
                        try:
                            predictions = future.result()
                        except Exception as exc:
                            errors.append(
                                {
                                    "stream_id": stream_id,
                                    "cycle": cycle,
                                    "frame_number": frame_number_for_error,
                                    "phase": "normal",
                                    "exception": type(exc).__name__,
                                    "error_code": str(
                                        getattr(exc, "code", "") or ""
                                    ),
                                    "error": str(exc),
                                }
                            )
                            continue
                        successful_results.append(
                            (stream_id, frame_number_for_error, predictions)
                        )

                for stream_id, successful_frame_number, predictions in successful_results:
                    total_predictions += len(predictions)
                    missing_stream_id_predictions += sum(
                        1
                        for item in predictions
                        if str((item.metadata or {}).get("stream_id")) != stream_id
                    )
                    status_counts.update(
                        item.prediction_status for item in predictions
                    )
                    cycle_status_counts.update(
                        item.prediction_status for item in predictions
                    )
                    for item in predictions:
                        history_last = (
                            _quantized_points(item.history_points[-1:])
                            if item.history_points
                            else []
                        )
                        cycle_rows[stream_id].append(
                            {
                                "frame_number": successful_frame_number,
                                "track_id": int(item.track_id),
                                "status": str(item.prediction_status),
                                "history_last": (
                                    history_last[0] if history_last else []
                                ),
                                "future": _quantized_points(item.future_points),
                            }
                        )
                if (
                    rss_baseline_mb is not None
                    and frame_number % sample_interval == 0
                ):
                    rss_peak_mb = max(
                        float(rss_peak_mb or rss_baseline_mb),
                        process.memory_info().rss / mb,
                    )
            gc.collect()
            if cycle == 0:
                rss_baseline_mb = process.memory_info().rss / mb
                rss_peak_mb = rss_baseline_mb
                if service.model_runtime.device.type == "cuda":
                    service.model_runtime.torch.cuda.synchronize(
                        service.model_runtime.device
                    )
                    gpu_baseline_mb = (
                        service.model_runtime.torch.cuda.memory_allocated(
                            service.model_runtime.device
                        )
                        / mb
                    )
                    service.model_runtime.torch.cuda.reset_peak_memory_stats(
                        service.model_runtime.device
                    )
            cycle_calls_after = int(
                service.model_runtime.snapshot().get("inference_calls", 0)
            )
            cycle_signatures.append(
                {
                    "inference_calls": cycle_calls_after - cycle_calls_before,
                    "prediction_status_counts": dict(
                        sorted(cycle_status_counts.items())
                    ),
                }
            )
            cycle_snapshot_after = service.snapshot_quiescent()
            cycle_stream_signatures = {}
            for stream_id in sorted(streams):
                baseline_lifecycle = dict(
                    (cycle_snapshot_before.get("per_stream") or {}).get(stream_id)
                    or {}
                )
                current_lifecycle = dict(
                    (cycle_snapshot_after.get("per_stream") or {}).get(stream_id)
                    or {}
                )
                expected_fault_rejections = int(
                    fault_injection.get("enabled", False)
                    and cycle == fault_injection.get("cycle")
                    and stream_id == fault_injection.get("stream_id")
                )
                normalized_lifecycle = _normalize_cycle_lifecycle(
                    baseline=baseline_lifecycle,
                    current=current_lifecycle,
                    source_session_id=source_sessions[stream_id],
                    expected_cycle_session_id=cycle_session_ids[stream_id],
                    cycle=cycle,
                    expected_fault_rejections=expected_fault_rejections,
                )
                cycle_stream_signatures[stream_id] = build_stream_cycle_signature(
                    cycle_rows[stream_id],
                    normalized_lifecycle,
                )
            per_stream_cycle_signatures.append(
                {
                    "cycle": cycle,
                    "streams": cycle_stream_signatures,
                }
            )

    elapsed_seconds = time.perf_counter() - started_at
    assert rss_baseline_mb is not None
    assert rss_peak_mb is not None
    rss_final_mb = process.memory_info().rss / mb
    rss_peak_mb = max(rss_peak_mb, rss_final_mb)
    gpu_peak_growth_mb: float | None = None
    if service.model_runtime.device.type == "cuda" and gpu_baseline_mb is not None:
        service.model_runtime.torch.cuda.synchronize(service.model_runtime.device)
        gpu_peak_mb = (
            service.model_runtime.torch.cuda.max_memory_allocated(
                service.model_runtime.device
            )
            / mb
        )
        gpu_peak_growth_mb = max(0.0, gpu_peak_mb - gpu_baseline_mb)

    service_stats = service.snapshot_quiescent()
    expected_by_stream = {
        stream_id: len(frames) * cycles
        for stream_id, frames in streams.items()
    }
    processed_by_stream = {
        stream_id: int(
            (service_stats["per_stream"].get(stream_id) or {}).get(
                "service_successful_updates",
                0,
            )
        )
        for stream_id in streams
    }
    expected_frames = sum(expected_by_stream.values())
    model_stats = dict(service_stats.get("model_runtime") or {})
    max_active_tracks_total = sum(
        int((item or {}).get("max_active_tracks", 0))
        for item in service_stats["per_stream"].values()
    )
    metrics = {
        "cycles": cycles,
        "worker_threads": workers,
        "expected_frames": expected_frames,
        "frames_processed": int(service_stats["successful_updates"]),
        "failed_updates": int(service_stats["failed_updates"]),
        "fault_injections": fault_injections,
        "isolated_faults": isolated_faults,
        "fault_recoveries": fault_recoveries,
        "fault_events": fault_events,
        "unexpected_errors": len(errors),
        "capacity_rejections": int(service_stats["capacity_rejections"]),
        "active_streams": int(service_stats["active_streams"]),
        "max_active_streams": int(service_stats["max_active_streams"]),
        "model_load_count": int(model_stats.get("model_load_count", 0)),
        "inference_calls": int(model_stats.get("inference_calls", 0)),
        "inference_failures": int(model_stats.get("inference_failures", 0)),
        "missing_stream_id_predictions": missing_stream_id_predictions,
        "total_predictions": total_predictions,
        "prediction_status_counts": dict(sorted(status_counts.items())),
        "elapsed_seconds": elapsed_seconds,
        "processing_fps": expected_frames / max(elapsed_seconds, 1e-9),
        "rss_baseline_mb": rss_baseline_mb,
        "rss_final_mb": rss_final_mb,
        "rss_peak_mb": rss_peak_mb,
        "rss_peak_growth_mb": max(0.0, rss_peak_mb - rss_baseline_mb),
        "gpu_baseline_mb": gpu_baseline_mb,
        "gpu_peak_growth_mb": gpu_peak_growth_mb,
        "max_active_tracks_total": max_active_tracks_total,
        "per_stream_expected_frames": expected_by_stream,
        "per_stream_processed_frames": processed_by_stream,
        "cycle_signatures": cycle_signatures,
        "per_stream_cycle_signatures": per_stream_cycle_signatures,
        "runtime_instance_ids": service_stats.get("runtime_instance_ids"),
        "service_runtime_instance_id": str(
            service_stats.get("service_runtime_instance_id") or ""
        ),
        "per_stream_runtime_instance_ids": service_stats.get(
            "per_stream_runtime_instance_ids"
        ),
        "runtime_identity_consistent": service_stats.get(
            "runtime_identity_consistent"
        ),
        "missing_runtime_instance_id_streams": service_stats.get(
            "missing_runtime_instance_id_streams"
        ),
        "mismatched_runtime_instance_id_streams": service_stats.get(
            "mismatched_runtime_instance_id_streams"
        ),
        "snapshot_mode": service_stats.get("snapshot_mode"),
        "snapshot_started_at": service_stats.get("snapshot_started_at"),
        "snapshot_finished_at": service_stats.get("snapshot_finished_at"),
        "service_runtime": service_stats,
        "errors": errors,
    }
    evaluation = evaluate_multistream_stability(metrics, gates)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": evaluation["status"],
        "failures": evaluation["failures"],
        "config": str(config_path),
        "checkpoint": str(selection.path),
        "checkpoint_resolution": selection.resolution,
        "device": str(service.model_runtime.device),
        "tracker_type": selection.tracker_type,
        "stream_sources": stream_sources,
        "metrics": metrics,
        "gates": gates,
    }


def run_multistream_stability(
    config_path: Path,
    *,
    device_override: str | None = None,
    cycles_override: int | None = None,
) -> Dict[str, Any]:
    service_holder: dict[str, Any] = {}
    try:
        report = _run_multistream_stability_unmanaged(
            config_path,
            device_override=device_override,
            cycles_override=cycles_override,
            _service_holder=service_holder,
        )
    except BaseException as exc:
        service = service_holder.get("service")
        if service is not None:
            try:
                service.close()
            except BaseException as cleanup_exc:
                exc.add_note(
                    "multi-stream service cleanup failed: "
                    f"{type(cleanup_exc).__name__}: {cleanup_exc}"
                )
        raise

    service = service_holder.get("service")
    if service is not None:
        service.close()
    return report


def _render_markdown(report: Dict[str, Any]) -> str:
    metrics = report["metrics"]
    lines = [
        "# 多流并发稳定性门禁",
        "",
        f"- 状态: `{report['status']}`",
        f"- Checkpoint profile: `{report['checkpoint_resolution'].get('profile_id')}`",
        f"- Checkpoint ID: `{report['checkpoint_resolution'].get('checkpoint_id')}`",
        f"- Device: `{report['device']}`",
        f"- 流数: `{metrics['active_streams']}`",
        f"- 帧数: `{metrics['frames_processed']}/{metrics['expected_frames']}`",
        f"- 聚合吞吐: `{metrics['processing_fps']:.2f} FPS`",
        f"- 模型加载次数: `{metrics['model_load_count']}`",
        f"- RSS 峰值增长: `{metrics['rss_peak_growth_mb']:.2f} MB`",
        f"- GPU 峰值增长: `{metrics['gpu_peak_growth_mb']}` MB",
        "",
        "## 每路完整性",
        "",
        "| Stream | 已处理 | 期望 |",
        "|---|---:|---:|",
    ]
    for stream_id, expected in metrics["per_stream_expected_frames"].items():
        processed = metrics["per_stream_processed_frames"].get(stream_id, 0)
        lines.append(f"| {stream_id} | {processed} | {expected} |")
    lines.extend(["", "## 失败原因", ""])
    lines.extend([f"- {item}" for item in report.get("failures") or []] or ["- 无"])
    return "\n".join(lines) + "\n"


def _write_report_outputs(
    report: Dict[str, Any],
    output_json: Path,
    output_md: Path,
) -> None:
    serialized_json = json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    rendered_markdown = _render_markdown(report)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(serialized_json, encoding="utf-8")
    output_md.write_text(rendered_markdown, encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = run_multistream_stability(
        args.config,
        device_override=args.device,
        cycles_override=args.cycles,
    )
    if args.run_id:
        report["run_id"] = args.run_id
    config = _load_yaml(args.config.resolve())
    multistream = dict(config.get("multistream") or {})
    output_dir = _resolve(
        multistream.get(
            "output_dir",
            "outputs/diagnostics/multistream_stability",
        )
    )
    output_json, output_md = resolve_output_paths(
        run_id=args.run_id,
        output_root=args.output_root,
        output_json=args.output_json,
        output_md=args.output_md,
        default_dir=output_dir,
    )
    _write_report_outputs(report, output_json, output_md)
    print(
        json.dumps(
            {
                "status": report["status"],
                "output_json": str(output_json),
                "output_md": str(output_md),
                "streams": report["metrics"]["active_streams"],
                "frames_processed": report["metrics"]["frames_processed"],
                "processing_fps": report["metrics"]["processing_fps"],
                "model_load_count": report["metrics"]["model_load_count"],
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
