#!/usr/bin/env python3
"""Compare supported trackers on the fixed diagnostic frames."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_diagnostic_set import (  # noqa: E402
    load_yaml,
    resolve_project_path,
    summarize_track_diagnostics,
)
from scripts.build_motion_prediction_dataset import (  # noqa: E402
    build_samples,
    group_by_session,
    load_frames,
)


TRACKERS = ("simple_iou", "sort_like", "byte_track")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "diagnostic_set.yaml")
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "tracker_ab")
    p.add_argument("--clip", action="append", default=None, help="Only compare selected clip id; can be repeated.")
    return p.parse_args()


def _clip_value(clip: Dict[str, Any], defaults: Dict[str, Any], key: str, default: Any) -> Any:
    return clip.get(key, defaults.get(key, default))


def _frames_path(cfg: Dict[str, Any], defaults: Dict[str, Any], clip: Dict[str, Any]) -> Path:
    diag = dict(cfg.get("diagnostic_set") or {})
    output_root = resolve_project_path(diag.get("output_root", "outputs/diagnostics/public_video_v1"))
    output_dir = resolve_project_path(clip.get("output_dir", output_root / str(clip["id"])))
    return output_dir / "frames.jsonl"


def compare_one_tracker(
    *,
    frames_path: Path,
    clip: Dict[str, Any],
    defaults: Dict[str, Any],
    tracker_type: str,
) -> Dict[str, Any]:
    history = int(_clip_value(clip, defaults, "history_size", 8))
    future = int(_clip_value(clip, defaults, "future_steps", 5))
    min_confidence = float(_clip_value(clip, defaults, "confidence_threshold", 0.0))
    min_bbox = float(_clip_value(clip, defaults, "min_bbox_area_ratio", 0.0))
    max_bbox = float(_clip_value(clip, defaults, "max_bbox_area_ratio", 1.0))
    iou_threshold = float(_clip_value(clip, defaults, "tracker_iou_threshold", 0.3))
    max_missed = int(_clip_value(clip, defaults, "max_missed_frames", 6))
    min_track_age = int(_clip_value(clip, defaults, "min_track_age", 1))
    max_velocity_delta = float(_clip_value(clip, defaults, "max_velocity_delta_norm", 0.0))
    center_fallback_distance = float(_clip_value(clip, defaults, "center_fallback_distance", 0.0))
    center_fallback_min_iou = float(_clip_value(clip, defaults, "center_fallback_min_iou", 0.0))
    center_fallback_max_speed = float(_clip_value(clip, defaults, "center_fallback_max_speed", 0.0))
    center_fallback_max_scale_ratio = float(_clip_value(clip, defaults, "center_fallback_max_scale_ratio", 0.0))
    center_fallback_min_velocity_cosine = float(_clip_value(clip, defaults, "center_fallback_min_velocity_cosine", -1.0))

    frames = load_frames(
        frames_path,
        min_confidence=min_confidence,
        min_bbox_area_ratio=min_bbox,
        max_bbox_area_ratio=max_bbox,
    )
    frames_by_session = group_by_session(frames)
    samples = build_samples(
        frames_by_session=frames_by_session,
        history_size=history,
        future_size=future,
        iou_threshold=iou_threshold,
        max_missed_frames=max_missed,
        tracker_type=tracker_type,
        sort_second_stage_iou=float(_clip_value(clip, defaults, "sort_second_stage_iou", 0.15)),
        sort_high_confidence=float(_clip_value(clip, defaults, "sort_high_confidence", 0.5)),
        sort_max_center_distance=float(_clip_value(clip, defaults, "sort_max_center_distance", 180.0)),
        center_fallback_distance=center_fallback_distance,
        center_fallback_min_iou=center_fallback_min_iou,
        center_fallback_max_speed=center_fallback_max_speed,
        center_fallback_max_scale_ratio=center_fallback_max_scale_ratio,
        center_fallback_min_velocity_cosine=center_fallback_min_velocity_cosine,
        min_track_age=min_track_age,
        max_bbox_area_ratio=max_bbox,
        max_velocity_delta_norm=max_velocity_delta,
    )
    diagnostics = summarize_track_diagnostics(
        frames_path,
        iou_threshold=iou_threshold,
        max_missed_frames=max_missed,
        max_history=max(history + future, 32),
        tracker_type=tracker_type,
        short_track_age=min_track_age,
        velocity_jump_threshold=max_velocity_delta,
        min_confidence=min_confidence,
        min_bbox_area_ratio=min_bbox,
        max_bbox_area_ratio_filter=max_bbox,
        sort_second_stage_iou=float(_clip_value(clip, defaults, "sort_second_stage_iou", 0.15)),
        sort_high_confidence=float(_clip_value(clip, defaults, "sort_high_confidence", 0.5)),
        sort_max_center_distance=float(_clip_value(clip, defaults, "sort_max_center_distance", 180.0)),
        center_fallback_distance=center_fallback_distance,
        center_fallback_min_iou=center_fallback_min_iou,
        center_fallback_max_speed=center_fallback_max_speed,
        center_fallback_max_scale_ratio=center_fallback_max_scale_ratio,
        center_fallback_min_velocity_cosine=center_fallback_min_velocity_cosine,
    )
    return {
        "tracker_type": tracker_type,
        "frames_path": str(frames_path),
        "num_frames": len(frames),
        "num_sessions": len(frames_by_session),
        "num_samples": len(samples),
        "history_size": history,
        "future_steps": future,
        "filters": {
            "min_confidence": min_confidence,
            "min_bbox_area_ratio": min_bbox,
            "max_bbox_area_ratio": max_bbox,
            "min_track_age": min_track_age,
            "max_velocity_delta_norm": max_velocity_delta,
            "center_fallback_distance": center_fallback_distance,
            "center_fallback_min_iou": center_fallback_min_iou,
            "center_fallback_max_speed": center_fallback_max_speed,
            "center_fallback_max_scale_ratio": center_fallback_max_scale_ratio,
            "center_fallback_min_velocity_cosine": center_fallback_min_velocity_cosine,
        },
        "track_diagnostics": diagnostics,
    }


def _delta(candidate: Dict[str, Any], simple: Dict[str, Any], key: str) -> float:
    left = float((candidate.get("track_diagnostics") or {}).get(key, 0.0))
    right = float((simple.get("track_diagnostics") or {}).get(key, 0.0))
    return left - right


def summarize_clip(clip_record: Dict[str, Any]) -> Dict[str, Any]:
    by_tracker = {item["tracker_type"]: item for item in clip_record.get("trackers", [])}
    simple = by_tracker.get("simple_iou", {})
    sort_like = by_tracker.get("sort_like", {})
    comparisons = []
    for tracker_type, candidate in by_tracker.items():
        if tracker_type == "simple_iou":
            continue
        comparisons.append(
            {
                "tracker_type": tracker_type,
                "sample_delta": int(candidate.get("num_samples", 0)) - int(simple.get("num_samples", 0)),
                "track_delta": _delta(candidate, simple, "num_tracks"),
                "short_track_ratio_delta": _delta(candidate, simple, "short_track_ratio"),
                "velocity_jump_delta": _delta(candidate, simple, "velocity_jump_count"),
                "id_switch_proxy_delta": _delta(candidate, simple, "id_switch_proxy_count"),
            }
        )
    return {
        "clip": clip_record.get("id"),
        "sample_delta": int(sort_like.get("num_samples", 0)) - int(simple.get("num_samples", 0)),
        "track_delta": _delta(sort_like, simple, "num_tracks"),
        "short_track_ratio_delta": _delta(sort_like, simple, "short_track_ratio"),
        "velocity_jump_delta": _delta(sort_like, simple, "velocity_jump_count"),
        "id_switch_proxy_delta": _delta(sort_like, simple, "id_switch_proxy_count"),
        "comparisons": comparisons,
    }


def write_markdown(report: Dict[str, Any], path: Path) -> None:
    lines = [
        "# Tracker A/B 诊断",
        "",
        f"- 配置: `{report['config']}`",
        "- 对比项: `simple_iou` vs `sort_like` vs `byte_track`",
        "- 说明: 本报告只使用既有 `frames.jsonl`，不重跑 YOLO，不改 checkpoint。",
        "",
        "## 汇总",
        "",
        "| Clip | Tracker | 样本变化 | Track 变化 | 短轨迹比例变化 | 速度跳变变化 | ID switch proxy 变化 | 建议 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for item in report["summary"]:
        for comparison in item.get("comparisons", []):
            advice = "继续保留 simple_iou"
            if (
                float(comparison["short_track_ratio_delta"]) <= 0
                and float(comparison["velocity_jump_delta"]) <= 0
                and float(comparison["id_switch_proxy_delta"]) <= 0
            ):
                advice = "可进入固定门禁复核"
            lines.append(
                "| {clip} | {tracker} | {sample_delta} | {track_delta:.0f} | {short_delta:.4f} | {jump_delta:.0f} | {switch_delta:.0f} | {advice} |".format(
                    clip=item["clip"],
                    tracker=comparison["tracker_type"],
                    sample_delta=comparison["sample_delta"],
                    track_delta=float(comparison["track_delta"]),
                    short_delta=float(comparison["short_track_ratio_delta"]),
                    jump_delta=float(comparison["velocity_jump_delta"]),
                    switch_delta=float(comparison["id_switch_proxy_delta"]),
                    advice=advice,
                )
            )
    lines.extend(["", "## 明细", ""])
    for clip in report["clips"]:
        lines.append(f"### {clip['id']}")
        lines.append("")
        lines.append("| Tracker | Samples | Tracks | Short Ratio | Avg Age | Max BBox | Velocity Jumps | ID Switch Proxy |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for item in clip["trackers"]:
            diag = item["track_diagnostics"]
            lines.append(
                "| {tracker} | {samples} | {tracks} | {short:.4f} | {age:.2f} | {bbox:.4f} | {jumps} | {switches} |".format(
                    tracker=item["tracker_type"],
                    samples=item["num_samples"],
                    tracks=diag.get("num_tracks", 0),
                    short=float(diag.get("short_track_ratio", 0.0)),
                    age=float(diag.get("average_track_age", 0.0)),
                    bbox=float(diag.get("max_bbox_area_ratio", 0.0)),
                    jumps=diag.get("velocity_jump_count", 0),
                    switches=diag.get("id_switch_proxy_count", 0),
                )
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config.resolve())
    defaults = dict(cfg.get("defaults") or {})
    selected = set(args.clip or [])
    clips = [clip for clip in cfg.get("clips", []) if not selected or str(clip.get("id")) in selected]
    if not clips:
        raise SystemExit("No clips selected.")

    report: Dict[str, Any] = {
        "config": str(args.config.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "trackers": list(TRACKERS),
        "clips": [],
        "summary": [],
    }
    for clip in clips:
        clip_id = str(clip["id"])
        frames_path = _frames_path(cfg, defaults, clip)
        record: Dict[str, Any] = {
            "id": clip_id,
            "description": clip.get("description", ""),
            "frames_path": str(frames_path),
            "trackers": [],
        }
        if not frames_path.is_file():
            record["status"] = "missing_frames"
            report["clips"].append(record)
            continue
        for tracker_type in TRACKERS:
            record["trackers"].append(
                compare_one_tracker(
                    frames_path=frames_path,
                    clip=clip,
                    defaults=defaults,
                    tracker_type=tracker_type,
                )
            )
        record["status"] = "ok"
        report["clips"].append(record)
        report["summary"].append(summarize_clip(record))

    args.output_dir.resolve().mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir.resolve() / "tracker_ab.json"
    md_path = args.output_dir.resolve() / "tracker_ab.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, md_path)
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), "clips": len(report["clips"])}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
