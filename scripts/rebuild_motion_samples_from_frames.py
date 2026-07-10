#!/usr/bin/env python3
"""从已有标准化 frames.jsonl 重新生成 motion_samples.jsonl（不重跑 YOLO）。

用于跟踪逻辑或 quality/occlusion 代理更新后刷新伪标签，例如 `SimpleTrackManager`
 写入新的 `quality.occlusion_score` 后，对 `prepare_motion_samples_from_yolo.py`
 产出的 `frames.jsonl` 再跑一次本脚本即可。

示例：
  py -3 scripts/rebuild_motion_samples_from_frames.py \\
    --input datasets/motion_samples/open_mixkit_pack/clips/mixkit_4331_traffic_rainy_night/frames.jsonl \\
    --output datasets/motion_samples/open_mixkit_pack/clips/mixkit_4331_traffic_rainy_night/motion_samples.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_motion_prediction_dataset import (  # noqa: E402
    build_samples,
    group_by_session,
    load_frames,
    save_samples,
)
from scripts.build_diagnostic_set import summarize_track_diagnostics  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="Input frames JSONL (FrameDetections per line).")
    p.add_argument("--output", type=Path, required=True, help="Output motion_samples.jsonl path.")
    p.add_argument("--min-confidence", type=float, default=0.0, help="Drop detections below this confidence.")
    p.add_argument("--min-bbox-area-ratio", type=float, default=0.0, help="Drop detections smaller than this frame-area ratio.")
    p.add_argument("--max-bbox-area-ratio", type=float, default=1.0, help="Drop detections larger than this frame-area ratio.")
    p.add_argument("--history", type=int, default=8, help="History length per sample.")
    p.add_argument("--future", type=int, default=5, help="Future length per sample.")
    p.add_argument("--iou-threshold", type=float, default=0.3, help="Tracker association IoU threshold.")
    p.add_argument("--tracker-type", choices=("simple_iou", "sort_like", "byte_track"), default="simple_iou", help="Tracker backend.")
    p.add_argument("--max-missed-frames", type=int, default=6, help="Tracker max consecutive misses.")
    p.add_argument("--sort-second-stage-iou", type=float, default=0.15)
    p.add_argument("--sort-high-confidence", type=float, default=0.5)
    p.add_argument("--sort-max-center-distance", type=float, default=180.0)
    p.add_argument("--center-fallback-distance", type=float, default=0.0, help="Optional simple_iou center-distance fallback; <=0 disables.")
    p.add_argument("--center-fallback-min-iou", type=float, default=0.0, help="Minimum IoU required before simple_iou center fallback may match.")
    p.add_argument("--center-fallback-max-speed", type=float, default=0.0, help="Max fallback center speed in px/s; <=0 disables.")
    p.add_argument("--center-fallback-max-scale-ratio", type=float, default=0.0, help="Max fallback bbox width/height ratio change; <=0 disables.")
    p.add_argument("--center-fallback-min-velocity-cosine", type=float, default=-1.0, help="Minimum cosine between previous and fallback velocity; <-1 disables.")
    p.add_argument("--min-track-age", type=int, default=1, help="Drop samples whose last history point is younger than this track age.")
    p.add_argument(
        "--max-velocity-delta-norm",
        type=float,
        default=0.0,
        help="Drop samples whose last history velocity jump exceeds this px/s threshold; <=0 disables.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    inp = args.input.resolve()
    out = args.output.resolve()
    if not inp.is_file():
        raise FileNotFoundError(f"frames input not found: {inp}")

    frames = load_frames(
        inp,
        min_confidence=args.min_confidence,
        min_bbox_area_ratio=args.min_bbox_area_ratio,
        max_bbox_area_ratio=args.max_bbox_area_ratio,
    )
    frames_by_session = group_by_session(frames)
    samples = build_samples(
        frames_by_session=frames_by_session,
        history_size=args.history,
        future_size=args.future,
        iou_threshold=args.iou_threshold,
        max_missed_frames=args.max_missed_frames,
        tracker_type=args.tracker_type,
        sort_second_stage_iou=args.sort_second_stage_iou,
        sort_high_confidence=args.sort_high_confidence,
        sort_max_center_distance=args.sort_max_center_distance,
        center_fallback_distance=args.center_fallback_distance,
        center_fallback_min_iou=args.center_fallback_min_iou,
        center_fallback_max_speed=args.center_fallback_max_speed,
        center_fallback_max_scale_ratio=args.center_fallback_max_scale_ratio,
        center_fallback_min_velocity_cosine=args.center_fallback_min_velocity_cosine,
        min_track_age=args.min_track_age,
        max_bbox_area_ratio=args.max_bbox_area_ratio,
        max_velocity_delta_norm=args.max_velocity_delta_norm,
    )
    save_samples(out, samples)
    track_diagnostics = summarize_track_diagnostics(
        inp,
        tracker_type=args.tracker_type,
        iou_threshold=args.iou_threshold,
        max_missed_frames=args.max_missed_frames,
        max_history=max(args.history + args.future, 32),
        short_track_age=args.min_track_age,
        velocity_jump_threshold=args.max_velocity_delta_norm,
        min_confidence=args.min_confidence,
        min_bbox_area_ratio=args.min_bbox_area_ratio,
        max_bbox_area_ratio_filter=args.max_bbox_area_ratio,
        sort_second_stage_iou=args.sort_second_stage_iou,
        sort_high_confidence=args.sort_high_confidence,
        sort_max_center_distance=args.sort_max_center_distance,
        center_fallback_distance=args.center_fallback_distance,
        center_fallback_min_iou=args.center_fallback_min_iou,
        center_fallback_max_speed=args.center_fallback_max_speed,
        center_fallback_max_scale_ratio=args.center_fallback_max_scale_ratio,
        center_fallback_min_velocity_cosine=args.center_fallback_min_velocity_cosine,
    )
    print(
        json.dumps(
            {
                "type": "rebuild_motion_samples_done",
                "input": str(inp),
                "output": str(out),
                "num_frames": len(frames),
                "num_sessions": len(frames_by_session),
                "num_samples": len(samples),
                "history": args.history,
                "future": args.future,
                "tracker_type": args.tracker_type,
                "iou_threshold": args.iou_threshold,
                "max_missed_frames": args.max_missed_frames,
                "min_confidence": args.min_confidence,
                "min_bbox_area_ratio": args.min_bbox_area_ratio,
                "max_bbox_area_ratio": args.max_bbox_area_ratio,
                "min_track_age": args.min_track_age,
                "max_velocity_delta_norm": args.max_velocity_delta_norm,
                "center_fallback_distance": args.center_fallback_distance,
                "center_fallback_min_iou": args.center_fallback_min_iou,
                "center_fallback_max_speed": args.center_fallback_max_speed,
                "center_fallback_max_scale_ratio": args.center_fallback_max_scale_ratio,
                "center_fallback_min_velocity_cosine": args.center_fallback_min_velocity_cosine,
                "track_diagnostics": track_diagnostics,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
