#!/usr/bin/env python3
"""Generate a lightweight acceptance-readiness report from existing artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-json", type=Path, default=None)
    p.add_argument("--output-md", type=Path, default=None)
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--output-root", type=Path, default=None)
    return p.parse_args()


def resolve_output_paths(
    *,
    run_id: str | None,
    output_root: Path | None,
    output_json: Path | None,
    output_md: Path | None,
) -> tuple[Path, Path]:
    if bool(run_id) != bool(output_root):
        raise ValueError("--run-id and --output-root must be paired")
    if run_id:
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id) is None:
            raise ValueError("run_id must be one portable path component")
        if output_json is not None or output_md is not None:
            raise ValueError("formal run output paths are fixed; omit output overrides")
        component = output_root.resolve() / run_id / "acceptance"
        return component / "acceptance_report.json", component / "acceptance_report.md"
    legacy = PROJECT_ROOT / "outputs" / "diagnostics"
    return (
        (output_json or legacy / "acceptance_report.json").resolve(),
        (output_md or legacy / "acceptance_report.md").resolve(),
    )


def build_same_run_acceptance_report(run_root: Path, *, run_id: str) -> Dict[str, Any]:
    from scripts import run_release_evidence as release

    run_root = run_root.resolve()
    evidence_path = run_root / "evidence_manifest.json"
    evidence = release._strict_json(evidence_path)
    failures: List[str] = []
    if (
        evidence.get("artifact_kind") != "idsafe_release_evidence_manifest"
        or evidence.get("run_id") != run_id
        or evidence.get("status") != "pass"
    ):
        failures.append("evidence_manifest_header")
    records = evidence.get("artifacts")
    if type(records) is not dict or set(records) != set(release.AUTHORITY_ARTIFACT_PATHS):
        failures.append("evidence_manifest_artifacts")
        records = {}
    checks: List[Dict[str, Any]] = []
    same_run_required = {
        "checkpoint_registry_audit",
        "final_test_data_audit",
        "final_test_regression",
        "serving_regression",
        "stream_stability",
        "multistream_stability",
        "smoke",
        "health",
    }
    for name, expected_logical in release.AUTHORITY_ARTIFACT_PATHS.items():
        record = records.get(name)
        status = "pass"
        detail = "verified"
        if type(record) is not dict or set(record) != {"logical_path", "sha256", "size_bytes"}:
            status, detail = "fail", "record_shape"
        elif record.get("logical_path") != expected_logical:
            status, detail = "fail", "logical_path"
        else:
            path = (run_root / expected_logical).resolve()
            try:
                path.relative_to(run_root)
            except ValueError:
                status, detail = "fail", "outside_run_root"
            if status == "pass" and (
                not path.is_file()
                or _sha256(path) != record.get("sha256")
                or path.stat().st_size != record.get("size_bytes")
            ):
                status, detail = "fail", "hash_or_size"
            if status == "pass":
                try:
                    payload = release._strict_json(path)
                except Exception as exc:
                    status, detail = "fail", f"invalid_json:{exc}"
                    payload = {}
                if name in same_run_required and payload.get("run_id") != run_id:
                    status, detail = "fail", "mixed_run_id"
                if name == "selection_decision":
                    if payload.get("state") != "candidate_selected":
                        status, detail = "fail", "candidate_not_selected"
                elif name not in {
                    "pack_comparison",
                    "selection_pack_view",
                    "selection_evaluation",
                } and payload.get("status") not in {"pass", "ok"}:
                    status, detail = "fail", f"status={payload.get('status')}"
        checks.append({"name": name, "status": status, "detail": detail})
        if status != "pass":
            failures.append(f"{name}:{detail}")
    return {
        "artifact_kind": "idsafe_same_run_acceptance_report",
        "checks": checks,
        "evidence_manifest_sha256": _sha256(evidence_path) if evidence_path.is_file() else None,
        "failures": failures,
        "run_id": run_id,
        "schema_version": 1,
        "status": "pass" if not failures else "needs_attention",
    }


def _load_json(path: Path) -> Dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _rel(root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _source(path: Path, root: Path) -> str:
    return _rel(root, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_path(root: Path, raw: Any) -> Path:
    path = Path(str(raw or ""))
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def summarize_health_check(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "diagnostics" / "health_check.json"
    payload = _load_json(path)
    if payload is None:
        return {"status": "missing", "source": _source(path, root), "summary": "未找到 health_check.json"}
    checks = list(payload.get("checks") or [])
    required = {
        "py_compile",
        "unit_tests",
        "smoke_test_pipeline",
        "checkpoint_registry",
        "artifact_audit",
        "baseline_comparison",
        "serving_regression",
        "stream_stability",
        "multistream_stability",
    }
    by_name = {
        str(item.get("name", "unknown")): str(item.get("status", "unknown"))
        for item in checks
    }
    missing = sorted(required - set(by_name))
    failed = sorted(
        name
        for name, status in by_name.items()
        if status == "failed" or (name in required and status != "ok")
    )
    profile = str(payload.get("profile", "unknown"))
    passed = (
        profile == "full"
        and payload.get("status") == "ok"
        and not failed
        and not missing
    )
    return {
        "status": "pass" if passed else "fail",
        "source": _source(path, root),
        "profile": profile,
        "num_checks": len(checks),
        "failed_checks": failed,
        "missing_checks": missing,
        "summary": (
            f"{payload.get('status', 'unknown')} / profile={profile} / "
            f"{len(checks)} checks / missing={missing}"
        ),
    }


def summarize_baseline(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "diagnostics" / "baseline_comparison.json"
    payload = _load_json(path)
    if payload is None:
        return {"status": "missing", "source": _source(path, root), "summary": "未找到 baseline_comparison.json"}
    runs = list(payload.get("runs") or [])
    target = next((run for run in runs if run.get("label") == "target_domain_finetune"), None)
    if target is None and runs:
        target = runs[-1]
    if target is None:
        return {"status": "fail", "source": _source(path, root), "summary": "baseline comparison 无有效 run"}
    metrics = dict(target.get("metrics") or {})
    delta = dict(target.get("delta_vs_cv") or {})
    improvement = float(delta.get("fde_improvement_pct", 0.0))
    fde = float(metrics.get("fde", 0.0))
    cv_fde = float(metrics.get("cv_fde", 0.0))
    return {
        "status": "pass" if str(target.get("status", "ok")) == "ok" and improvement > 0 else "fail",
        "source": _source(path, root),
        "label": target.get("label", "unknown"),
        "fde": fde,
        "cv_fde": cv_fde,
        "fde_improvement_pct": improvement,
        "summary": f"{target.get('label', 'unknown')}: FDE {fde:.4f} vs CV {cv_fde:.4f}, gain {improvement:.2f}%",
    }


def _has_classes(summary: Dict[str, Any], split: str, required: Iterable[str]) -> bool:
    split_summary = dict((summary.get(split) or {}))
    counts = dict(split_summary.get("class_counts") or {})
    return all(int(counts.get(name, 0)) > 0 for name in required)


def summarize_public_v2_split(root: Path) -> Dict[str, Any]:
    path = root / "datasets" / "motion_samples" / "public_video_v2" / "splits" / "motion_samples_split_manifest.json"
    payload = _load_json(path)
    if payload is None:
        return {"status": "missing", "source": _source(path, root), "summary": "未找到 public_video_v2 split manifest"}
    counts = dict(payload.get("counts") or {})
    summary = dict(payload.get("summary") or {})
    required_counts = all(int(counts.get(split, 0)) > 0 for split in ("train", "val", "test"))
    val_ok = _has_classes(summary, "val", ("car", "person"))
    test_ok = _has_classes(summary, "test", ("car", "person"))
    test_sessions = int((summary.get("test") or {}).get("num_sessions", 0))
    status = "pass" if required_counts and val_ok and test_ok and test_sessions >= 2 else "warning"
    return {
        "status": status,
        "source": _source(path, root),
        "counts": counts,
        "val_has_car_person": val_ok,
        "test_has_car_person": test_ok,
        "test_sessions": test_sessions,
        "summary": f"train {counts.get('train', 0)}, val {counts.get('val', 0)}, test {counts.get('test', 0)}",
    }


def summarize_bytetrack_data_version(root: Path) -> Dict[str, Any]:
    pack_root = root / "datasets" / "motion_samples" / "public_video_v2_bytetrack"
    manifest_path = pack_root / "manifest.json"
    split_path = pack_root / "splits" / "motion_samples_split_manifest.json"
    manifest = _load_json(manifest_path)
    split = _load_json(split_path)
    if manifest is None or split is None:
        missing = [
            _source(path, root)
            for path, payload in ((manifest_path, manifest), (split_path, split))
            if payload is None
        ]
        return {
            "status": "missing",
            "source": ", ".join(missing),
            "summary": "缺少 ByteTrack 数据版本 manifest 或 split",
        }
    pack = dict(manifest.get("pack") or {})
    source_pack = dict(manifest.get("source_pack") or {})
    clips = list(manifest.get("clips") or [])
    source_root = Path(str(pack.get("source_root", ""))).resolve()
    output_root = Path(str(pack.get("output_root", ""))).resolve()
    isolated = source_root != output_root and source_root not in output_root.parents
    source_config = _artifact_path(root, source_pack.get("config"))
    expected_config_hash = str(source_pack.get("config_sha256", ""))
    source_config_integrity = (
        source_config.is_file()
        and len(expected_config_hash) == 64
        and _sha256(source_config) == expected_config_hash
    )

    def clip_has_integrity(item: Dict[str, Any]) -> bool:
        expected_hash = str(item.get("frames_sha256", ""))
        source_frames = _artifact_path(root, item.get("source_frames"))
        target_frames = _artifact_path(root, item.get("frames"))
        return (
            str(item.get("status")) == "derived_from_frames"
            and len(expected_hash) == 64
            and source_frames.is_file()
            and target_frames.is_file()
            and _sha256(source_frames) == expected_hash
            and _sha256(target_frames) == expected_hash
        )

    clip_integrity = bool(clips) and all(clip_has_integrity(item) for item in clips)
    merged_count = int(manifest.get("merged_sample_count", 0))
    split_counts = dict(split.get("counts") or {})
    split_summary = dict(split.get("summary") or {})
    split_total = sum(int(split_counts.get(name, 0)) for name in ("train", "val", "test"))
    val_ok = _has_classes(split_summary, "val", ("car", "person"))
    test_ok = _has_classes(split_summary, "test", ("car", "person"))
    tracker_ok = str(pack.get("tracker_type")) == "byte_track"
    integrity_ok = (
        tracker_ok
        and isolated
        and source_config_integrity
        and clip_integrity
        and merged_count > 0
        and split_total == merged_count
        and val_ok
        and test_ok
    )
    return {
        "status": "pass" if integrity_ok else "fail",
        "source": f"{_source(manifest_path, root)}, {_source(split_path, root)}",
        "tracker_type": pack.get("tracker_type"),
        "merged_sample_count": merged_count,
        "split_counts": split_counts,
        "source_output_isolated": isolated,
        "source_config_integrity": source_config_integrity,
        "clip_integrity": clip_integrity,
        "integrity_ok": integrity_ok,
        "val_has_car_person": val_ok,
        "test_has_car_person": test_ok,
        "summary": (
            f"tracker={pack.get('tracker_type')}, samples={merged_count}, "
            f"train/val/test={split_counts.get('train', 0)}/{split_counts.get('val', 0)}/{split_counts.get('test', 0)}"
        ),
    }


def summarize_bytetrack_checkpoint(root: Path) -> Dict[str, Any]:
    diagnostics = root / "outputs" / "diagnostics"
    baseline_path = diagnostics / "public_video_v2_bytetrack_baseline_comparison.json"
    pretest_path = diagnostics / "public_video_v2_bytetrack_pretrain_test.json"
    posttest_path = diagnostics / "public_video_v2_bytetrack_posttrain_test.json"
    checkpoint_path = root / "outputs" / "train_runs" / "run_20260710_201437" / "best.pt"
    baseline = _load_json(baseline_path)
    pretest = _load_json(pretest_path)
    posttest = _load_json(posttest_path)
    if baseline is None or pretest is None or posttest is None or not checkpoint_path.is_file():
        return {
            "status": "missing",
            "source": _source(baseline_path, root),
            "summary": "缺少 ByteTrack checkpoint 或 val/test 对比证据",
        }
    run = next(
        (
            item
            for item in baseline.get("runs") or []
            if str(item.get("label")) == "public_v2_bytetrack_finetune"
        ),
        None,
    )
    if run is None:
        return {
            "status": "fail",
            "source": _source(baseline_path, root),
            "summary": "ByteTrack baseline comparison 缺少 finetune run",
        }
    metrics = dict(run.get("metrics") or {})
    delta = dict(run.get("delta_vs_cv") or {})
    pre_fde = float((((pretest.get("groups") or {}).get("all") or {}).get("fde", 0.0)))
    post_fde = float((((posttest.get("groups") or {}).get("all") or {}).get("fde", 0.0)))
    test_improvement = pre_fde - post_fde
    cv_gain = float(delta.get("fde_improvement_pct", 0.0))
    passed = str(run.get("status", "ok")) == "ok" and cv_gain > 0.0 and test_improvement > 0.0
    return {
        "status": "pass" if passed else "fail",
        "source": (
            f"{_source(baseline_path, root)}, {_source(pretest_path, root)}, "
            f"{_source(posttest_path, root)}"
        ),
        "checkpoint": _source(checkpoint_path, root),
        "val_fde": float(metrics.get("fde", 0.0)),
        "val_cv_fde": float(metrics.get("cv_fde", 0.0)),
        "val_fde_improvement_pct": cv_gain,
        "pretrain_test_fde": pre_fde,
        "posttrain_test_fde": post_fde,
        "test_fde_improvement": test_improvement,
        "summary": (
            f"val FDE {float(metrics.get('fde', 0.0)):.4f} vs CV {float(metrics.get('cv_fde', 0.0)):.4f}; "
            f"test {pre_fde:.4f}->{post_fde:.4f}"
        ),
    }


def summarize_serving_regression(root: Path) -> Dict[str, Any]:
    path = (
        root
        / "outputs"
        / "diagnostics"
        / "serving_regression_public_v2_bytetrack"
        / "serving_regression_report.json"
    )
    payload = _load_json(path)
    if payload is None:
        return {
            "status": "missing",
            "source": _source(path, root),
            "summary": "缺少 serving regression report",
        }
    scenarios = list(payload.get("scenarios") or [])
    failed = [str(item.get("id", "unknown")) for item in scenarios if item.get("status") != "pass"]
    fps_values = [float(item.get("processing_fps", 0.0)) for item in scenarios]
    minimum_fps = min(fps_values) if fps_values else 0.0
    passed = str(payload.get("status")) == "pass" and len(scenarios) >= 3 and not failed and minimum_fps > 0
    return {
        "status": "pass" if passed else "fail",
        "source": _source(path, root),
        "num_scenarios": len(scenarios),
        "failed_scenarios": failed,
        "min_processing_fps": minimum_fps,
        "summary": f"{len(scenarios)} scenarios, min FPS {minimum_fps:.2f}, failed={failed}",
    }


def summarize_stream_stability(root: Path) -> Dict[str, Any]:
    path = (
        root
        / "outputs"
        / "diagnostics"
        / "stream_stability_public_v2_bytetrack"
        / "stream_stability_report.json"
    )
    payload = _load_json(path)
    if payload is None:
        return {
            "status": "missing",
            "source": _source(path, root),
            "summary": "缺少 stream stability report",
        }
    metrics = dict(payload.get("metrics") or {})
    gates = dict(payload.get("gates") or {})
    expected_frames = int(metrics.get("expected_frames", 0))
    frames_processed = int(metrics.get("frames_processed", -1))
    frames_rejected = int(metrics.get("frames_rejected", -1))
    processing_failures = int(metrics.get("processing_failures", -1))
    session_resets = int(metrics.get("session_resets", -1))
    expected_resets = int(metrics.get("expected_session_resets", -1))
    processing_fps = float(metrics.get("processing_fps", 0.0))
    rss_growth = float(metrics.get("rss_peak_growth_mb", float("inf")))
    gpu_growth = metrics.get("gpu_peak_growth_mb")
    max_active_tracks = int(metrics.get("max_active_tracks", -1))
    passed = (
        str(payload.get("status")) == "pass"
        and expected_frames > 0
        and frames_processed == expected_frames
        and frames_rejected == 0
        and processing_failures == 0
        and session_resets == expected_resets
        and processing_fps >= float(gates.get("min_processing_fps", 0.0))
        and rss_growth <= float(gates.get("max_rss_growth_mb", float("inf")))
        and max_active_tracks <= int(gates.get("max_active_tracks", max_active_tracks))
    )
    if gpu_growth is not None:
        passed = passed and float(gpu_growth) <= float(
            gates.get("max_gpu_growth_mb", float("inf"))
        )
    return {
        "status": "pass" if passed else "fail",
        "source": _source(path, root),
        "frames_processed": frames_processed,
        "processing_fps": processing_fps,
        "rss_peak_growth_mb": rss_growth,
        "gpu_peak_growth_mb": gpu_growth,
        "session_resets": session_resets,
        "max_active_tracks": max_active_tracks,
        "summary": (
            f"{frames_processed}/{expected_frames} frames, {processing_fps:.2f} FPS, "
            f"RSS +{rss_growth:.2f} MB, active_tracks<={max_active_tracks}"
        ),
    }


def summarize_checkpoint_registry(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "diagnostics" / "checkpoint_registry_audit.json"
    payload = _load_json(path)
    if payload is None:
        return {
            "status": "missing",
            "source": _source(path, root),
            "summary": "缺少 checkpoint 注册表审计报告",
        }
    expected = {
        "stable_general_pixel": "target_domain_v1_20260624",
        "bytetrack_public_v2": "public_v2_bytetrack_20260710",
        "kitti_offline": "kitti_v2_20260420",
    }
    profiles = {
        str(item.get("profile_id")): dict(item)
        for item in payload.get("profiles") or []
    }
    missing_profiles = sorted(set(expected) - set(profiles))
    mismatches = {
        profile_id: str((profiles.get(profile_id) or {}).get("checkpoint_id"))
        for profile_id, checkpoint_id in expected.items()
        if str((profiles.get(profile_id) or {}).get("checkpoint_id")) != checkpoint_id
    }
    failed_profiles = sorted(
        profile_id
        for profile_id in expected
        if str((profiles.get(profile_id) or {}).get("status")) != "pass"
    )
    fallback_profiles = sorted(
        profile_id
        for profile_id in expected
        if bool((profiles.get(profile_id) or {}).get("fallback_used", False))
    )
    passed = (
        str(payload.get("status")) == "pass"
        and not missing_profiles
        and not mismatches
        and not failed_profiles
        and not fallback_profiles
    )
    return {
        "status": "pass" if passed else "fail",
        "source": _source(path, root),
        "profiles": profiles,
        "missing_profiles": missing_profiles,
        "checkpoint_mismatches": mismatches,
        "failed_profiles": failed_profiles,
        "fallback_profiles": fallback_profiles,
        "fallback_used": bool(fallback_profiles),
        "summary": (
            f"{len(profiles)}/{len(expected)} profiles; "
            f"fallback={fallback_profiles}, mismatch={mismatches}"
        ),
    }


def summarize_multistream_stability(root: Path) -> Dict[str, Any]:
    path = (
        root
        / "outputs"
        / "diagnostics"
        / "multistream_stability_public_v2_bytetrack"
        / "multistream_stability_report.json"
    )
    payload = _load_json(path)
    if payload is None:
        return {
            "status": "missing",
            "source": _source(path, root),
            "summary": "缺少 multi-stream stability report",
        }
    if not isinstance(payload, dict):
        return {
            "status": "fail",
            "source": _source(path, root),
            "summary": "multi-stream stability report 根节点不是对象",
        }

    def strict_int(value: Any, default: int = -1) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            return default
        return value

    def strict_float(value: Any, default: float = float("nan")) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return default
        number = float(value)
        return number if math.isfinite(number) else default

    metrics_raw = payload.get("metrics")
    gates_raw = payload.get("gates")
    resolution_raw = payload.get("checkpoint_resolution")
    metrics = metrics_raw if isinstance(metrics_raw, dict) else {}
    gates = gates_raw if isinstance(gates_raw, dict) else {}
    resolution = resolution_raw if isinstance(resolution_raw, dict) else {}
    schema_objects_ok = all(
        isinstance(item, dict)
        for item in (metrics_raw, gates_raw, resolution_raw)
    )

    expected_frames = strict_int(metrics.get("expected_frames"), 0)
    frames_processed = strict_int(metrics.get("frames_processed"))
    failed_updates = strict_int(metrics.get("failed_updates"))
    capacity_rejections = strict_int(metrics.get("capacity_rejections"))
    active_streams = strict_int(metrics.get("active_streams"))
    max_active_streams = strict_int(metrics.get("max_active_streams"))
    max_active_tracks_total = strict_int(metrics.get("max_active_tracks_total"))
    worker_threads = strict_int(metrics.get("worker_threads"))
    expected_streams = strict_int(gates.get("expected_streams"), 0)
    model_load_count = strict_int(metrics.get("model_load_count"))
    inference_failures = strict_int(metrics.get("inference_failures"))
    missing_stream_ids = strict_int(
        metrics.get("missing_stream_id_predictions")
    )
    elapsed_seconds = strict_float(metrics.get("elapsed_seconds"))
    processing_fps = strict_float(metrics.get("processing_fps"))
    rss_growth = strict_float(metrics.get("rss_peak_growth_mb"))
    gpu_growth_raw = metrics.get("gpu_peak_growth_mb")
    gpu_growth = (
        None if gpu_growth_raw is None else strict_float(gpu_growth_raw)
    )
    min_processing_fps = strict_float(gates.get("min_processing_fps"))
    max_rss_growth = strict_float(gates.get("max_rss_growth_mb"))
    max_gpu_growth = strict_float(gates.get("max_gpu_growth_mb"))
    max_active_tracks_limit = strict_int(gates.get("max_active_tracks_total"))
    max_model_load_count = strict_int(gates.get("max_model_load_count"))

    expected_by_stream_raw = metrics.get("per_stream_expected_frames")
    processed_by_stream_raw = metrics.get("per_stream_processed_frames")
    expected_map_ok = (
        isinstance(expected_by_stream_raw, dict)
        and bool(expected_by_stream_raw)
        and all(
            isinstance(stream_id, str)
            and bool(stream_id.strip())
            and strict_int(count) >= 0
            for stream_id, count in expected_by_stream_raw.items()
        )
    )
    processed_map_ok = (
        isinstance(processed_by_stream_raw, dict)
        and bool(processed_by_stream_raw)
        and all(
            isinstance(stream_id, str)
            and bool(stream_id.strip())
            and strict_int(count) >= 0
            for stream_id, count in processed_by_stream_raw.items()
        )
    )
    expected_by_stream = (
        dict(expected_by_stream_raw) if expected_map_ok else {}
    )
    processed_by_stream = (
        dict(processed_by_stream_raw) if processed_map_ok else {}
    )
    expected_stream_ids = sorted(expected_by_stream)

    cycles = strict_int(metrics.get("cycles"))
    cycle_signatures = metrics.get("cycle_signatures")
    aggregate_cycle_ok = (
        gates.get("require_cycle_reproducibility") is True
        and cycles >= 2
        and isinstance(cycle_signatures, list)
        and len(cycle_signatures) == cycles
        and all(isinstance(signature, dict) and signature for signature in cycle_signatures)
        and all(
            signature == cycle_signatures[0]
            for signature in cycle_signatures[1:]
        )
    )
    signature_cycles_raw = metrics.get("per_stream_cycle_signatures")
    signature_coverage_ok = (
        cycles >= 2
        and isinstance(signature_cycles_raw, list)
        and len(signature_cycles_raw) == cycles
        and bool(expected_stream_ids)
    )
    signature_hashes = {stream_id: [] for stream_id in expected_stream_ids}
    signature_cycle_ids = []
    if signature_coverage_ok:
        for cycle in signature_cycles_raw:
            if not isinstance(cycle, dict):
                signature_coverage_ok = False
                break
            cycle_id = strict_int(cycle.get("cycle"))
            streams = cycle.get("streams")
            if (
                cycle_id < 0
                or not isinstance(streams, dict)
                or not all(isinstance(stream_id, str) for stream_id in streams)
                or sorted(streams) != expected_stream_ids
            ):
                signature_coverage_ok = False
                break
            signature_cycle_ids.append(cycle_id)
            for stream_id in expected_stream_ids:
                signature = streams.get(stream_id)
                if not isinstance(signature, dict):
                    signature_coverage_ok = False
                    break
                sha256 = signature.get("sha256")
                summary = signature.get("summary")
                if (
                    not isinstance(sha256, str)
                    or len(sha256.strip()) != 64
                    or any(
                        character not in "0123456789abcdefABCDEF"
                        for character in sha256.strip()
                    )
                    or not isinstance(summary, dict)
                    or not summary
                ):
                    signature_coverage_ok = False
                    break
                signature_hashes[stream_id].append(sha256.strip())
            if not signature_coverage_ok:
                break
    signature_coverage_ok = (
        signature_coverage_ok
        and sorted(signature_cycle_ids) == list(range(cycles))
    )
    signature_reproducible = signature_coverage_ok and all(
        len(hashes) == cycles and len(set(hashes)) == 1
        for hashes in signature_hashes.values()
    )

    fault_injections = strict_int(metrics.get("fault_injections"))
    isolated_faults = strict_int(metrics.get("isolated_faults"))
    fault_recoveries = strict_int(metrics.get("fault_recoveries"))
    unexpected_errors = strict_int(metrics.get("unexpected_errors"))
    min_isolated_faults = strict_int(gates.get("min_isolated_faults"))
    fault_events = metrics.get("fault_events")
    fault_events_ok = (
        isinstance(fault_events, list)
        and len(fault_events) == fault_injections
    )
    if fault_events_ok:
        for event in fault_events:
            if not isinstance(event, dict):
                fault_events_ok = False
                break
            event_cycle = strict_int(event.get("cycle"))
            event_frame = strict_int(event.get("frame_number"))
            if not all(
                (
                    0 <= event_cycle < cycles,
                    event_frame > 0,
                    event.get("stream_id") in expected_stream_ids,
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
    service_runtime_raw = metrics.get("service_runtime")
    service_runtime = (
        service_runtime_raw if isinstance(service_runtime_raw, dict) else {}
    )
    service_failed_updates = strict_int(service_runtime.get("failed_updates"))
    report_errors = metrics.get("errors")
    fault_evidence_ok = (
        gates.get("require_fault_isolation") is True
        and failed_updates
        == fault_injections
        == isolated_faults
        == fault_recoveries
        == service_failed_updates
        == 1
        and min_isolated_faults == 1
        and unexpected_errors == 0
        and isinstance(report_errors, list)
        and report_errors == []
        and fault_events_ok
    )

    runtime_ids = metrics.get("runtime_instance_ids")
    service_runtime_id = metrics.get("service_runtime_instance_id")
    per_stream_runtime_ids = metrics.get("per_stream_runtime_instance_ids")
    missing_runtime_ids = metrics.get("missing_runtime_instance_id_streams")
    mismatched_runtime_ids = metrics.get("mismatched_runtime_instance_id_streams")
    snapshot_runtime_ids = service_runtime.get("runtime_instance_ids")
    snapshot_service_runtime_id = service_runtime.get(
        "service_runtime_instance_id"
    )
    snapshot_per_stream_runtime_ids = service_runtime.get(
        "per_stream_runtime_instance_ids"
    )
    snapshot_missing_runtime_ids = service_runtime.get(
        "missing_runtime_instance_id_streams"
    )
    snapshot_mismatched_runtime_ids = service_runtime.get(
        "mismatched_runtime_instance_id_streams"
    )
    shared_runtime_ok = (
        gates.get("require_shared_runtime_identity") is True
        and metrics.get("runtime_identity_consistent") is True
        and isinstance(runtime_ids, list)
        and len(runtime_ids) == 1
        and isinstance(runtime_ids[0], str)
        and bool(runtime_ids[0].strip())
        and isinstance(service_runtime_id, str)
        and service_runtime_id.strip() == runtime_ids[0].strip()
        and isinstance(per_stream_runtime_ids, dict)
        and all(isinstance(stream_id, str) for stream_id in per_stream_runtime_ids)
        and sorted(per_stream_runtime_ids) == expected_stream_ids
        and all(
            isinstance(runtime_id, str)
            and runtime_id.strip() == service_runtime_id.strip()
            for runtime_id in per_stream_runtime_ids.values()
        )
        and isinstance(missing_runtime_ids, list)
        and missing_runtime_ids == []
        and isinstance(mismatched_runtime_ids, list)
        and mismatched_runtime_ids == []
        and service_runtime.get("runtime_identity_consistent") is True
        and isinstance(snapshot_runtime_ids, list)
        and snapshot_runtime_ids == runtime_ids
        and isinstance(snapshot_service_runtime_id, str)
        and snapshot_service_runtime_id == service_runtime_id
        and isinstance(snapshot_per_stream_runtime_ids, dict)
        and snapshot_per_stream_runtime_ids == per_stream_runtime_ids
        and isinstance(snapshot_missing_runtime_ids, list)
        and snapshot_missing_runtime_ids == missing_runtime_ids
        and isinstance(snapshot_mismatched_runtime_ids, list)
        and snapshot_mismatched_runtime_ids == mismatched_runtime_ids
    )

    snapshot_started_at = strict_float(metrics.get("snapshot_started_at"))
    snapshot_finished_at = strict_float(metrics.get("snapshot_finished_at"))
    service_snapshot_started_at = strict_float(
        service_runtime.get("snapshot_started_at")
    )
    service_snapshot_finished_at = strict_float(
        service_runtime.get("snapshot_finished_at")
    )
    active_operations = strict_int(service_runtime.get("active_operations"))
    quiescent_ok = (
        gates.get("require_quiescent_snapshot") is True
        and metrics.get("snapshot_mode") == "quiescent"
        and service_runtime.get("snapshot_mode") == "quiescent"
        and active_operations == 0
        and snapshot_started_at >= 0.0
        and snapshot_finished_at >= snapshot_started_at
        and service_snapshot_started_at >= 0.0
        and service_snapshot_finished_at >= service_snapshot_started_at
        and service_snapshot_started_at == snapshot_started_at
        and service_snapshot_finished_at == snapshot_finished_at
    )

    evidence_gates_ok = (
        gates.get("require_cycle_reproducibility") is True
        and gates.get("require_per_stream_reproducibility") is True
        and gates.get("require_fault_isolation") is True
        and gates.get("require_shared_runtime_identity") is True
        and gates.get("require_quiescent_snapshot") is True
    )
    resource_gates_ok = (
        math.isfinite(min_processing_fps)
        and min_processing_fps >= 0.0
        and math.isfinite(max_rss_growth)
        and max_rss_growth >= 0.0
        and math.isfinite(max_gpu_growth)
        and max_gpu_growth >= 0.0
        and max_active_tracks_limit > 0
        and max_model_load_count >= 1
    )
    passed = (
        schema_objects_ok
        and str(payload.get("status")) == "pass"
        and expected_frames > 0
        and frames_processed == expected_frames
        and capacity_rejections == 0
        and expected_map_ok
        and processed_map_ok
        and expected_by_stream == processed_by_stream
        and sum(expected_by_stream.values()) == expected_frames
        and sum(processed_by_stream.values()) == frames_processed
        and active_streams == expected_streams == len(expected_stream_ids)
        and max_active_streams == expected_streams
        and 0 <= max_active_tracks_total <= max_active_tracks_limit
        and worker_threads >= expected_streams
        and model_load_count == 1
        and model_load_count <= max_model_load_count
        and inference_failures == 0
        and missing_stream_ids == 0
        and elapsed_seconds > 0.0
        and processing_fps >= min_processing_fps
        and rss_growth <= max_rss_growth
        and (gpu_growth is None or gpu_growth <= max_gpu_growth)
        and str(resolution.get("checkpoint_id"))
        == "public_v2_bytetrack_20260710"
        and resolution.get("fallback_used") is False
        and evidence_gates_ok
        and resource_gates_ok
        and aggregate_cycle_ok
        and signature_coverage_ok
        and signature_reproducible
        and fault_evidence_ok
        and shared_runtime_ok
        and quiescent_ok
    )
    return {
        "status": "pass" if passed else "fail",
        "source": _source(path, root),
        "frames_processed": frames_processed,
        "expected_frames": expected_frames,
        "active_streams": active_streams,
        "max_active_streams": max_active_streams,
        "max_active_tracks_total": max_active_tracks_total,
        "worker_threads": worker_threads,
        "model_load_count": model_load_count,
        "failed_updates": failed_updates,
        "fault_injections": fault_injections,
        "isolated_faults": isolated_faults,
        "fault_recoveries": fault_recoveries,
        "unexpected_errors": unexpected_errors,
        "fault_evidence_ok": fault_evidence_ok,
        "signature_streams": expected_stream_ids,
        "signature_cycle_count": (
            len(signature_cycles_raw)
            if isinstance(signature_cycles_raw, list)
            else 0
        ),
        "aggregate_cycle_reproducible": aggregate_cycle_ok,
        "signature_coverage_ok": signature_coverage_ok,
        "signature_reproducible": signature_reproducible,
        "runtime_instance_count": (
            len(runtime_ids) if isinstance(runtime_ids, list) else 0
        ),
        "runtime_identity_consistent": shared_runtime_ok,
        "snapshot_mode": metrics.get("snapshot_mode"),
        "active_operations": active_operations,
        "elapsed_seconds": elapsed_seconds,
        "processing_fps": processing_fps,
        "rss_peak_growth_mb": rss_growth,
        "gpu_peak_growth_mb": gpu_growth,
        "fallback_used": bool(resolution.get("fallback_used", True)),
        "summary": (
            f"{active_streams} streams, {frames_processed}/{expected_frames} frames, "
            f"{processing_fps:.2f} FPS, model_loads={model_load_count}, "
            f"faults={isolated_faults}/{fault_injections}, "
            f"snapshot={metrics.get('snapshot_mode')}"
        ),
    }


def summarize_tracker_tuning(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "diagnostics" / "tracker_lifecycle_tuning" / "tracker_lifecycle_tuning.json"
    payload = _load_json(path)
    if payload is None:
        return {"status": "missing", "source": _source(path, root), "summary": "未找到 tracker lifecycle tuning 报告"}
    recommendation = dict(payload.get("recommendation") or {})
    selected = str(recommendation.get("selected_label", "unknown"))
    should_update = bool(recommendation.get("should_update_config", False))
    evaluations = {
        str(item.get("label", "")): item
        for item in recommendation.get("evaluations") or []
    }
    selected_passed = bool((evaluations.get(selected) or {}).get("passed", False))
    baseline_safe = selected == "simple_iou_baseline" and not should_update
    return {
        "status": "pass" if selected_passed or baseline_safe else "warning",
        "source": _source(path, root),
        "selected_label": selected,
        "should_update_config": should_update,
        "selected_candidate_passed": selected_passed,
        "summary": f"selected={selected}, update_config={should_update}",
    }


def summarize_manual_review_packet(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "diagnostics" / "manual_review_cases.json"
    payload = _load_json(path)
    if payload is None:
        return {"status": "missing", "source": _source(path, root), "summary": "未找到 manual review cases"}
    summary = dict(payload.get("summary") or {})
    num_cases = int(summary.get("num_cases", len(payload.get("cases") or [])))
    status_counts = dict(summary.get("status_counts") or {})
    return {
        "status": "pass" if num_cases > 0 else "warning",
        "source": _source(path, root),
        "num_cases": num_cases,
        "status_counts": status_counts,
        "summary": f"{num_cases} manual-review cases",
    }


def summarize_manual_review_results(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "diagnostics" / "manual_review_summary.json"
    payload = _load_json(path)
    if payload is None:
        return {"status": "warning", "source": _source(path, root), "summary": "人工核验结果尚未汇总"}
    review_status = str(payload.get("status", "pending"))
    reviewed_cases = int(payload.get("reviewed_cases", 0))
    num_cases = int(payload.get("num_cases", 0))
    reviewed_ratio = float(payload.get("reviewed_ratio", 0.0))
    critical_errors = int(payload.get("critical_error_count", 0))
    invalid_labels = int(payload.get("invalid_label_count", 0))
    return {
        "status": "pass" if review_status == "complete" else "warning",
        "source": _source(path, root),
        "review_status": review_status,
        "reviewed_cases": reviewed_cases,
        "num_cases": num_cases,
        "reviewed_ratio": reviewed_ratio,
        "critical_error_count": critical_errors,
        "invalid_label_count": invalid_labels,
        "summary": f"{reviewed_cases}/{num_cases} reviewed, status={review_status}, invalid_labels={invalid_labels}",
    }


def summarize_manual_review_sheet(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "diagnostics" / "manual_review_sheet.html"
    if not path.is_file():
        return {"status": "warning", "source": _source(path, root), "summary": "人工核验可视化清单尚未生成"}
    text = path.read_text(encoding="utf-8", errors="ignore")
    has_title = "人工核验可视化清单" in text
    return {
        "status": "pass" if has_title else "warning",
        "source": _source(path, root),
        "bytes": path.stat().st_size,
        "summary": "manual review HTML sheet ready" if has_title else "manual review HTML sheet missing expected title",
    }


def summarize_checkpoint(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "train_runs" / "run_20260624_010107" / "best.pt"
    return {
        "status": "pass" if path.is_file() else "missing",
        "source": _source(path, root),
        "summary": "target-domain checkpoint exists" if path.is_file() else "缺少 target-domain checkpoint",
    }


def summarize_docs(root: Path) -> Dict[str, Any]:
    required = [
        root / "README.md",
        root / "AGENTS.md",
        root / "docs" / "STATUS.md",
        root / "docs" / "TESTING.md",
        root / "docs" / "PLANNING.md",
    ]
    missing = [_source(path, root) for path in required if not path.is_file()]
    return {
        "status": "pass" if not missing else "missing",
        "source": ", ".join(_source(path, root) for path in required),
        "missing": missing,
        "summary": "关键文档齐全" if not missing else "缺少关键文档: " + ", ".join(missing),
    }


def build_acceptance_report(root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    root = root.resolve()
    checks = {
        "health_check": summarize_health_check(root),
        "baseline_comparison": summarize_baseline(root),
        "public_video_v2_split": summarize_public_v2_split(root),
        "tracker_tuning": summarize_tracker_tuning(root),
        "bytetrack_data_version": summarize_bytetrack_data_version(root),
        "bytetrack_checkpoint": summarize_bytetrack_checkpoint(root),
        "serving_regression": summarize_serving_regression(root),
        "stream_stability": summarize_stream_stability(root),
        "multistream_stability": summarize_multistream_stability(root),
        "checkpoint_registry": summarize_checkpoint_registry(root),
        "manual_review_packet": summarize_manual_review_packet(root),
        "manual_review_results": summarize_manual_review_results(root),
        "manual_review_sheet": summarize_manual_review_sheet(root),
        "target_checkpoint": summarize_checkpoint(root),
        "docs": summarize_docs(root),
    }
    hard_statuses = {item["status"] for item in checks.values()}
    status = "needs_attention" if hard_statuses.intersection({"fail", "missing"}) else "ready_with_warnings"
    risks = [
        "公开视频伪标签不是人工真值，不能作为安全认证指标。",
        "像素平面轨迹未标定时不能解释为米制驾驶轨迹。",
        "ByteTrack 已通过 proxy 门禁，但局部场景的 ID switch 和速度跳变仍需人工核验。",
        "三流服务已共享单模型并通过资源门禁，但当前 forward 串行保护，尚未验证跨流 batch inference。",
    ]
    next_actions = [
        "打开 manual_review_sheet.html 辅助核验，回填 manual_review_cases.csv 后运行 summarize_manual_review_results.py。",
        "复核夜间 val 小幅退化和白天混行中的 ID switch，决定 checkpoint 场景回退规则。",
        "持续审计 checkpoint 哈希与配置契约，正式门禁禁止候选模型静默回退。",
        "扩展三流门禁到更长持续运行并评估跨流 batching，再推进邻居交互、多假设输出和地面坐标评估。",
    ]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root),
        "status": status,
        "checks": checks,
        "risks": risks,
        "next_actions": next_actions,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# 项目验收就绪报告",
        "",
        f"- 总体状态: `{report.get('status', 'unknown')}`",
        f"- 生成时间: `{report.get('generated_at', 'unknown')}`",
        "",
        "## 检查项",
        "",
        "| 项目 | 状态 | 摘要 | 来源 |",
        "|---|---|---|---|",
    ]
    for key, item in (report.get("checks") or {}).items():
        lines.append(
            "| {key} | {status} | {summary} | `{source}` |".format(
                key=key,
                status=item.get("status", "unknown"),
                summary=str(item.get("summary", "")),
                source=str(item.get("source", "")),
            )
        )
    lines.extend(["", "## 风险", ""])
    for risk in report.get("risks", []):
        lines.append(f"- {risk}")
    lines.extend(["", "## 下一步", ""])
    for action in report.get("next_actions", []):
        lines.append(f"- {action}")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    output_json, output_md = resolve_output_paths(
        run_id=args.run_id,
        output_root=args.output_root,
        output_json=args.output_json,
        output_md=args.output_md,
    )
    if args.run_id:
        report = build_same_run_acceptance_report(
            args.output_root.resolve() / args.run_id,
            run_id=args.run_id,
        )
    else:
        report = build_acceptance_report(PROJECT_ROOT)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "output_json": str(output_json),
                "output_md": str(output_md),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.run_id and report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
