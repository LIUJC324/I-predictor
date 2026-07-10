#!/usr/bin/env python3
"""Build the fixed public-video diagnostic set from configs/diagnostic_set.yaml."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_motion_prediction_dataset import load_frames  # noqa: E402
from src.tracking.tracker import build_track_manager, normalize_tracker_type  # noqa: E402


def load_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize_frames(path: Path) -> Dict[str, Any]:
    rows = list(read_jsonl(path))
    class_counts: Counter[str] = Counter()
    det_count = 0
    timestamps: List[float] = []
    sessions = set()
    for row in rows:
        sessions.add(str(row.get("session_id", "")))
        timestamps.append(float(row.get("frame_timestamp", 0.0)))
        for det in row.get("detections", []):
            det_count += 1
            class_counts[str(det.get("class_name", "unknown"))] += 1
    duration = max(timestamps) - min(timestamps) if len(timestamps) >= 2 else 0.0
    fps_est = (len(rows) - 1) / duration if duration > 1e-6 and len(rows) >= 2 else 0.0
    return {
        "path": str(path),
        "num_frames": len(rows),
        "num_sessions": len(sessions),
        "num_detections": det_count,
        "class_counts": dict(sorted(class_counts.items())),
        "estimated_fps": fps_est,
        "estimated_motion_dt": 1.0 / fps_est if fps_est > 1e-6 else None,
    }


def summarize_samples(path: Path) -> Dict[str, Any]:
    rows = list(read_jsonl(path))
    class_counts: Counter[str] = Counter()
    history_lengths: Counter[int] = Counter()
    future_lengths: Counter[int] = Counter()
    track_ids = set()
    sessions = set()
    quality_keys: Counter[str] = Counter()
    for row in rows:
        sessions.add(str(row.get("session_id", "")))
        track_ids.add(str(row.get("track_id", "")))
        history = row.get("history", [])
        future = row.get("future", [])
        history_lengths[len(history)] += 1
        future_lengths[len(future)] += 1
        if history:
            class_counts[str(history[-1].get("class_name", "unknown"))] += 1
            for key in (history[-1].get("quality") or {}).keys():
                quality_keys[str(key)] += 1
    return {
        "path": str(path),
        "num_samples": len(rows),
        "num_sessions": len(sessions),
        "num_tracks": len(track_ids),
        "class_counts": dict(sorted(class_counts.items())),
        "history_lengths": {str(k): v for k, v in sorted(history_lengths.items())},
        "future_lengths": {str(k): v for k, v in sorted(future_lengths.items())},
        "quality_keys_seen": sorted(quality_keys.keys()),
    }


def summarize_track_diagnostics(
    path: Path,
    *,
    iou_threshold: float,
    max_missed_frames: int,
    max_history: int,
    tracker_type: str,
    short_track_age: int,
    velocity_jump_threshold: float,
    min_confidence: float = 0.0,
    min_bbox_area_ratio: float = 0.0,
    max_bbox_area_ratio_filter: float = 1.0,
    sort_second_stage_iou: float = 0.15,
    sort_high_confidence: float = 0.5,
    sort_max_center_distance: float = 180.0,
    center_fallback_distance: float = 0.0,
    center_fallback_min_iou: float = 0.0,
    center_fallback_max_speed: float = 0.0,
    center_fallback_max_scale_ratio: float = 0.0,
    center_fallback_min_velocity_cosine: float = -1.0,
    byte_track_frame_rate: int = 30,
    byte_track_high_threshold: float = 0.25,
    byte_track_low_threshold: float = 0.10,
    byte_track_new_track_threshold: float = 0.25,
    byte_track_buffer: int = 30,
    byte_track_match_threshold: float = 0.80,
    byte_track_fuse_score: bool = True,
) -> Dict[str, Any]:
    if not path.is_file():
        return {
            "path": str(path),
            "num_tracks": 0,
            "short_track_ratio": 0.0,
            "average_track_age": 0.0,
            "max_bbox_area_ratio": 0.0,
            "velocity_jump_count": 0,
        }
    tracker = build_track_manager(
        tracker_type=tracker_type,
        iou_threshold=iou_threshold,
        max_missed_frames=max_missed_frames,
        max_history=max_history,
        second_stage_iou_threshold=sort_second_stage_iou,
        high_confidence_threshold=sort_high_confidence,
        max_center_distance=sort_max_center_distance,
        center_fallback_distance=center_fallback_distance,
        center_fallback_min_iou=center_fallback_min_iou,
        center_fallback_max_speed=center_fallback_max_speed,
        center_fallback_max_scale_ratio=center_fallback_max_scale_ratio,
        center_fallback_min_velocity_cosine=center_fallback_min_velocity_cosine,
        byte_track_frame_rate=byte_track_frame_rate,
        byte_track_high_threshold=byte_track_high_threshold,
        byte_track_low_threshold=byte_track_low_threshold,
        byte_track_new_track_threshold=byte_track_new_track_threshold,
        byte_track_buffer=byte_track_buffer,
        byte_track_match_threshold=byte_track_match_threshold,
        byte_track_fuse_score=byte_track_fuse_score,
    )
    frames = load_frames(
        path,
        min_confidence=min_confidence,
        min_bbox_area_ratio=min_bbox_area_ratio,
        max_bbox_area_ratio=max_bbox_area_ratio_filter,
    )
    observations_by_track: Dict[int, int] = Counter()
    track_max_age: Dict[int, float] = {}
    ages: List[float] = []
    max_bbox_area_ratio = 0.0
    velocity_jump_count = 0
    id_switch_proxy_count = 0
    for frame in frames:
        observations = tracker.update(frame)
        for obs in observations:
            quality = obs.quality or {}
            track_id = int(obs.track_id)
            age = float(quality.get("track_age", 0.0))
            bbox_ratio = float(quality.get("bbox_area_ratio", 0.0))
            velocity_delta = float(quality.get("velocity_delta_norm", 0.0))
            miss_streak = float(quality.get("track_miss_streak", 0.0))
            crowding = float(quality.get("crowding_overlap", 0.0))
            observations_by_track[track_id] += 1
            track_max_age[track_id] = max(track_max_age.get(track_id, 0.0), age)
            ages.append(age)
            max_bbox_area_ratio = max(max_bbox_area_ratio, bbox_ratio)
            if velocity_jump_threshold > 0 and velocity_delta > velocity_jump_threshold:
                velocity_jump_count += 1
            if miss_streak > 0 and crowding > 0.05:
                id_switch_proxy_count += 1
    num_tracks = len(observations_by_track)
    short_tracks = sum(1 for age in track_max_age.values() if age < short_track_age)
    return {
        "path": str(path),
        "num_tracks": num_tracks,
        "short_track_ratio": 0.0 if num_tracks == 0 else short_tracks / num_tracks,
        "average_track_age": 0.0 if not ages else sum(ages) / len(ages),
        "max_bbox_area_ratio": max_bbox_area_ratio,
        "velocity_jump_count": velocity_jump_count,
        "id_switch_proxy_count": id_switch_proxy_count,
        "tracker_type": normalize_tracker_type(tracker_type),
        "sort_second_stage_iou": float(sort_second_stage_iou),
        "sort_high_confidence": float(sort_high_confidence),
        "sort_max_center_distance": float(sort_max_center_distance),
        "center_fallback_distance": float(center_fallback_distance),
        "center_fallback_min_iou": float(center_fallback_min_iou),
        "center_fallback_max_speed": float(center_fallback_max_speed),
        "center_fallback_max_scale_ratio": float(center_fallback_max_scale_ratio),
        "center_fallback_min_velocity_cosine": float(center_fallback_min_velocity_cosine),
        "byte_track_frame_rate": int(byte_track_frame_rate),
        "byte_track_high_threshold": float(byte_track_high_threshold),
        "byte_track_low_threshold": float(byte_track_low_threshold),
        "byte_track_new_track_threshold": float(byte_track_new_track_threshold),
        "byte_track_buffer": int(byte_track_buffer),
        "byte_track_match_threshold": float(byte_track_match_threshold),
        "byte_track_fuse_score": bool(byte_track_fuse_score),
        "min_confidence": float(min_confidence),
        "min_bbox_area_ratio": float(min_bbox_area_ratio),
        "max_bbox_area_ratio_filter": float(max_bbox_area_ratio_filter),
        "short_track_age": int(short_track_age),
        "velocity_jump_threshold": float(velocity_jump_threshold),
    }


def build_clip_command(defaults: Dict[str, Any], clip: Dict[str, Any], output_dir: Path, video_path: Path) -> List[str]:
    return [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "public_video_to_motion_finetune.py"),
        "--video",
        str(video_path),
        "--output-dir",
        str(output_dir),
        "--session-id",
        str(clip["id"]),
        "--max-frames",
        str(int(clip.get("max_frames", defaults.get("max_frames", 450)))),
        "--yolo-model",
        str(clip.get("yolo_model", defaults.get("yolo_model", "yolo11n.pt"))),
        "--device",
        str(clip.get("detector_device", defaults.get("detector_device", "cpu"))),
        "--conf",
        str(float(clip.get("confidence_threshold", defaults.get("confidence_threshold", 0.35)))),
        "--min-bbox-area-ratio",
        str(float(clip.get("min_bbox_area_ratio", defaults.get("min_bbox_area_ratio", 0.0)))),
        "--max-bbox-area-ratio",
        str(float(clip.get("max_bbox_area_ratio", defaults.get("max_bbox_area_ratio", 1.0)))),
        "--history",
        str(int(clip.get("history_size", defaults.get("history_size", 8)))),
        "--future",
        str(int(clip.get("future_steps", defaults.get("future_steps", 5)))),
        "--tracker-type",
        str(clip.get("tracker_type", clip.get("tracker", defaults.get("tracker_type", defaults.get("tracker", "simple_iou"))))),
        "--tracker-iou-threshold",
        str(float(clip.get("tracker_iou_threshold", defaults.get("tracker_iou_threshold", 0.3)))),
        "--max-missed-frames",
        str(int(clip.get("max_missed_frames", defaults.get("max_missed_frames", 6)))),
        "--sort-second-stage-iou",
        str(float(clip.get("sort_second_stage_iou", defaults.get("sort_second_stage_iou", 0.15)))),
        "--sort-high-confidence",
        str(float(clip.get("sort_high_confidence", defaults.get("sort_high_confidence", 0.5)))),
        "--sort-max-center-distance",
        str(float(clip.get("sort_max_center_distance", defaults.get("sort_max_center_distance", 180.0)))),
        "--center-fallback-distance",
        str(float(clip.get("center_fallback_distance", defaults.get("center_fallback_distance", 0.0)))),
        "--center-fallback-min-iou",
        str(float(clip.get("center_fallback_min_iou", defaults.get("center_fallback_min_iou", 0.0)))),
        "--center-fallback-max-speed",
        str(float(clip.get("center_fallback_max_speed", defaults.get("center_fallback_max_speed", 0.0)))),
        "--center-fallback-max-scale-ratio",
        str(float(clip.get("center_fallback_max_scale_ratio", defaults.get("center_fallback_max_scale_ratio", 0.0)))),
        "--center-fallback-min-velocity-cosine",
        str(float(clip.get("center_fallback_min_velocity_cosine", defaults.get("center_fallback_min_velocity_cosine", -1.0)))),
        "--min-track-age",
        str(int(clip.get("min_track_age", defaults.get("min_track_age", 1)))),
        "--max-velocity-delta-norm",
        str(float(clip.get("max_velocity_delta_norm", defaults.get("max_velocity_delta_norm", 0.0)))),
        "--skip-train",
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "diagnostic_set.yaml")
    p.add_argument("--clip", action="append", default=None, help="Build only this clip id; can be repeated.")
    p.add_argument("--dry-run", action="store_true", help="Print commands and expected outputs without running YOLO.")
    p.add_argument("--skip-existing", action="store_true", help="Skip clips with existing frames and samples.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config.resolve())
    defaults = dict(cfg.get("defaults") or {})
    diag = dict(cfg.get("diagnostic_set") or {})
    selected = set(args.clip or [])
    clips = [clip for clip in cfg.get("clips", []) if not selected or clip.get("id") in selected]
    if not clips:
        raise SystemExit("No clips selected.")

    output_root = resolve_project_path(diag.get("output_root", "outputs/diagnostics/public_video_v1"))
    output_root.mkdir(parents=True, exist_ok=True)
    command_log = output_root / "command_log.jsonl"
    manifest = {
        "diagnostic_set": diag,
        "defaults": defaults,
        "clips": [],
    }

    for clip in clips:
        clip_id = str(clip["id"])
        video_path = resolve_project_path(clip["video"])
        output_dir = resolve_project_path(clip.get("output_dir", output_root / clip_id))
        frames_path = output_dir / "frames.jsonl"
        samples_path = output_dir / "motion_samples.jsonl"
        cmd = build_clip_command(defaults, clip, output_dir, video_path)
        clip_record: Dict[str, Any] = {
            "id": clip_id,
            "role": clip.get("role", "validation"),
            "description": clip.get("description", ""),
            "video": str(video_path),
            "output_dir": str(output_dir),
            "source_note": clip.get("source_note", ""),
            "command": cmd,
        }

        if not video_path.is_file():
            clip_record["status"] = "missing_video"
            manifest["clips"].append(clip_record)
            continue

        if args.dry_run:
            clip_record["status"] = "dry_run"
            clip_record["expected_frames"] = str(frames_path)
            clip_record["expected_samples"] = str(samples_path)
            manifest["clips"].append(clip_record)
            continue

        if args.skip_existing and frames_path.is_file() and samples_path.is_file():
            clip_record["status"] = "skipped_existing"
        else:
            output_dir.mkdir(parents=True, exist_ok=True)
            with command_log.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps({"clip": clip_id, "cmd": cmd}, ensure_ascii=False) + "\n")
            subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))
            (output_dir / "diagnostic_source_note.txt").write_text(
                str(clip.get("source_note", "")) + "\n",
                encoding="utf-8",
            )
            clip_record["status"] = "built"

        clip_record["frames"] = summarize_frames(frames_path)
        clip_record["samples"] = summarize_samples(samples_path)
        clip_record["track_diagnostics"] = summarize_track_diagnostics(
            frames_path,
            iou_threshold=float(clip.get("tracker_iou_threshold", defaults.get("tracker_iou_threshold", 0.3))),
            max_missed_frames=int(clip.get("max_missed_frames", defaults.get("max_missed_frames", 6))),
            max_history=max(
                int(clip.get("history_size", defaults.get("history_size", 8)))
                + int(clip.get("future_steps", defaults.get("future_steps", 5))),
                32,
            ),
            tracker_type=str(clip.get("tracker_type", clip.get("tracker", defaults.get("tracker_type", defaults.get("tracker", "simple_iou"))))),
            short_track_age=int(clip.get("min_track_age", defaults.get("min_track_age", 1))),
            velocity_jump_threshold=float(clip.get("max_velocity_delta_norm", defaults.get("max_velocity_delta_norm", 0.0))),
            min_confidence=float(clip.get("confidence_threshold", defaults.get("confidence_threshold", 0.0))),
            min_bbox_area_ratio=float(clip.get("min_bbox_area_ratio", defaults.get("min_bbox_area_ratio", 0.0))),
            max_bbox_area_ratio_filter=float(clip.get("max_bbox_area_ratio", defaults.get("max_bbox_area_ratio", 1.0))),
            sort_second_stage_iou=float(clip.get("sort_second_stage_iou", defaults.get("sort_second_stage_iou", 0.15))),
            sort_high_confidence=float(clip.get("sort_high_confidence", defaults.get("sort_high_confidence", 0.5))),
            sort_max_center_distance=float(clip.get("sort_max_center_distance", defaults.get("sort_max_center_distance", 180.0))),
            center_fallback_distance=float(clip.get("center_fallback_distance", defaults.get("center_fallback_distance", 0.0))),
            center_fallback_min_iou=float(clip.get("center_fallback_min_iou", defaults.get("center_fallback_min_iou", 0.0))),
            center_fallback_max_speed=float(clip.get("center_fallback_max_speed", defaults.get("center_fallback_max_speed", 0.0))),
            center_fallback_max_scale_ratio=float(clip.get("center_fallback_max_scale_ratio", defaults.get("center_fallback_max_scale_ratio", 0.0))),
            center_fallback_min_velocity_cosine=float(clip.get("center_fallback_min_velocity_cosine", defaults.get("center_fallback_min_velocity_cosine", -1.0))),
        )
        manifest["clips"].append(clip_record)

    manifest_path = output_root / "diagnostic_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "clips": len(manifest["clips"])}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
