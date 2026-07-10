from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_motion_prediction_dataset import build_samples, group_by_session, load_frames, save_samples
from scripts.convert_yolo_results_to_motion_jsonl import (
    DEFAULT_MAPPING,
    convert_per_detection_rows,
    convert_per_frame_rows,
    infer_record_type,
    load_class_mapping,
    load_json_or_jsonl,
    load_mapping,
    merge_mapping,
    save_frames,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-step pipeline: YOLO outputs -> standardized frames -> motion samples."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input JSON or JSONL from YOLO pipeline.")
    parser.add_argument("--frames-output", type=Path, required=True, help="Output standardized frame JSONL.")
    parser.add_argument("--samples-output", type=Path, required=True, help="Output motion sample JSONL.")
    parser.add_argument("--mapping-config", type=Path, default=None, help="Optional custom YOLO field mapping JSON.")
    parser.add_argument("--class-mapping", type=Path, default=None, help="Optional class mapping JSON.")
    parser.add_argument("--default-session-id", type=str, default="session_0")
    parser.add_argument("--default-fps", type=float, default=10.0)
    parser.add_argument("--default-width", type=int, default=1280)
    parser.add_argument("--default-height", type=int, default=720)
    parser.add_argument("--default-model-version", type=str, default="yolo")
    parser.add_argument("--default-source-type", type=str, default="stream")
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--min-bbox-area-ratio", type=float, default=0.0)
    parser.add_argument("--max-bbox-area-ratio", type=float, default=1.0)
    parser.add_argument("--history", type=int, default=8)
    parser.add_argument("--future", type=int, default=5)
    parser.add_argument("--iou-threshold", type=float, default=0.3)
    parser.add_argument("--tracker-type", choices=("simple_iou", "sort_like", "byte_track"), default="simple_iou")
    parser.add_argument("--max-missed-frames", type=int, default=6)
    parser.add_argument("--sort-second-stage-iou", type=float, default=0.15)
    parser.add_argument("--sort-high-confidence", type=float, default=0.5)
    parser.add_argument("--sort-max-center-distance", type=float, default=180.0)
    parser.add_argument("--center-fallback-distance", type=float, default=0.0, help="Optional simple_iou center-distance fallback; <=0 disables.")
    parser.add_argument("--center-fallback-min-iou", type=float, default=0.0, help="Minimum IoU required before simple_iou center fallback may match.")
    parser.add_argument("--center-fallback-max-speed", type=float, default=0.0, help="Max fallback center speed in px/s; <=0 disables.")
    parser.add_argument("--center-fallback-max-scale-ratio", type=float, default=0.0, help="Max fallback bbox width/height ratio change; <=0 disables.")
    parser.add_argument("--center-fallback-min-velocity-cosine", type=float, default=-1.0, help="Minimum cosine between previous and fallback velocity; <-1 disables.")
    parser.add_argument("--min-track-age", type=int, default=1)
    parser.add_argument(
        "--max-velocity-delta-norm",
        type=float,
        default=0.0,
        help="Drop samples whose last history velocity jump exceeds this px/s threshold; <=0 disables.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_json_or_jsonl(args.input.resolve())
    custom_mapping = load_mapping(args.mapping_config.resolve() if args.mapping_config else None)
    mapping = merge_mapping(DEFAULT_MAPPING, custom_mapping)
    id_to_name, name_to_id = load_class_mapping(args.class_mapping.resolve() if args.class_mapping else None)
    record_type = infer_record_type(rows, mapping)

    if record_type == "per_detection":
        frames = convert_per_detection_rows(rows, mapping, id_to_name, name_to_id, args)
    else:
        frames = convert_per_frame_rows(rows, mapping, id_to_name, name_to_id, args)

    frames.sort(key=lambda item: (item.session_id, item.frame_index, item.frame_timestamp))
    save_frames(args.frames_output.resolve(), frames)

    loaded_frames = load_frames(
        args.frames_output.resolve(),
        min_confidence=args.min_confidence,
        min_bbox_area_ratio=args.min_bbox_area_ratio,
        max_bbox_area_ratio=args.max_bbox_area_ratio,
    )
    frames_by_session = group_by_session(loaded_frames)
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
    save_samples(args.samples_output.resolve(), samples)
    print(
        json.dumps(
            {
                "input": str(args.input),
                "frames_output": str(args.frames_output),
                "samples_output": str(args.samples_output),
                "record_type": record_type,
                "num_rows": len(rows),
                "num_frames": len(loaded_frames),
                "num_sessions": len(frames_by_session),
                "num_samples": len(samples),
                "history_size": args.history,
                "future_size": args.future,
                "tracker_type": args.tracker_type,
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
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
