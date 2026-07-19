#!/usr/bin/env python3
"""Run the serving pipeline on standardized FrameDetections JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PACKAGE_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def infer_runtime_project_root(
    *, cwd: Path | None = None, package_root: Path = PACKAGE_PROJECT_ROOT
) -> Path:
    candidate = (cwd or Path.cwd()).resolve()
    if (candidate / "configs/checkpoint_registry.yaml").is_file():
        return candidate
    return package_root.resolve()


PROJECT_ROOT = infer_runtime_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_motion_prediction_dataset import group_by_session, load_frames  # noqa: E402
from src.prediction import RuntimeCheckpointSelection, resolve_runtime_checkpoint  # noqa: E402
from src.serving import MotionPredictionPipeline, PredictionPipelineConfig  # noqa: E402


CheckpointSelection = RuntimeCheckpointSelection


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=Path, required=True, help="Input FrameDetections JSONL.")
    checkpoint_group = p.add_mutually_exclusive_group(required=True)
    checkpoint_group.add_argument(
        "--checkpoint",
        type=Path,
        help="Direct best.pt/last.pt path; registry profiles are preferred for serving.",
    )
    checkpoint_group.add_argument(
        "--checkpoint-profile",
        type=str,
        help="Verified profile id from --checkpoint-registry.",
    )
    p.add_argument(
        "--checkpoint-registry",
        type=Path,
        default=PROJECT_ROOT / "configs" / "checkpoint_registry.yaml",
    )
    p.add_argument("--expected-checkpoint-id", type=str, default=None)
    p.add_argument(
        "--allow-checkpoint-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--output", type=Path, required=True, help="Output prediction JSONL.")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument(
        "--feature-contract",
        choices=("legacy_zero_context_v1",),
        default="legacy_zero_context_v1",
        help="Explicit model-input contract; historical checkpoints use disclosed zero context.",
    )
    p.add_argument(
        "--tracker-type",
        choices=("simple_iou", "sort_like", "byte_track"),
        default=None,
        help="Defaults to profile tracker or simple_iou for a direct checkpoint.",
    )
    p.add_argument("--tracker-iou-threshold", type=float, default=0.3)
    p.add_argument("--max-missed-frames", type=int, default=6)
    p.add_argument("--history-size", type=int, default=8)
    p.add_argument("--min-confidence", type=float, default=0.0)
    p.add_argument("--min-bbox-area-ratio", type=float, default=0.0)
    p.add_argument("--max-detection-bbox-area-ratio", type=float, default=1.0)
    p.add_argument("--max-prediction-bbox-area-ratio", type=float, default=1.0)
    p.add_argument("--min-track-age", type=int, default=1)
    p.add_argument("--max-velocity-delta-norm", type=float, default=0.0)
    p.add_argument("--coordinate-frame", choices=("pixel", "agent_centric", "ground_plane"), default="pixel")
    homography_group = p.add_mutually_exclusive_group()
    homography_group.add_argument(
        "--homography",
        type=str,
        default=None,
        help="Comma-separated 3x3 pixel-to-ground homography, required for --coordinate-frame ground_plane.",
    )
    homography_group.add_argument(
        "--homography-config",
        type=Path,
        default=None,
        help="Versioned calibration YAML; preferred over an unversioned inline matrix.",
    )
    p.add_argument(
        "--max-mean-uncertainty",
        type=float,
        default=None,
        help="Defaults to the selected registry checkpoint threshold; direct paths default to 0.",
    )
    p.add_argument("--sort-second-stage-iou", type=float, default=0.15)
    p.add_argument("--sort-high-confidence", type=float, default=0.5)
    p.add_argument("--sort-max-center-distance", type=float, default=180.0)
    p.add_argument("--center-fallback-distance", type=float, default=0.0, help="Optional simple_iou center-distance fallback; <=0 disables.")
    p.add_argument("--center-fallback-min-iou", type=float, default=0.0, help="Minimum IoU required before simple_iou center fallback may match.")
    p.add_argument("--center-fallback-max-speed", type=float, default=0.0, help="Max fallback center speed in px/s; <=0 disables.")
    p.add_argument("--center-fallback-max-scale-ratio", type=float, default=0.0, help="Max fallback bbox width/height ratio change; <=0 disables.")
    p.add_argument("--center-fallback-min-velocity-cosine", type=float, default=-1.0, help="Minimum cosine between previous and fallback velocity; <-1 disables.")
    p.add_argument("--byte-track-frame-rate", type=int, default=30)
    p.add_argument("--byte-track-high-threshold", type=float, default=0.25)
    p.add_argument("--byte-track-low-threshold", type=float, default=0.10)
    p.add_argument("--byte-track-new-track-threshold", type=float, default=0.25)
    p.add_argument("--byte-track-buffer", type=int, default=30)
    p.add_argument("--byte-track-match-threshold", type=float, default=0.80)
    p.add_argument("--byte-track-fuse-score", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--session-transition-policy",
        choices=("reset", "error"),
        default="reset",
        help="Reset tracker or reject when session_id changes.",
    )
    p.add_argument(
        "--frame-order-policy",
        choices=("error", "reset"),
        default="error",
        help="Reject non-monotonic frames or reset tracker for camera restarts.",
    )
    return p.parse_args()


def resolve_checkpoint_selection(args: argparse.Namespace) -> CheckpointSelection:
    return resolve_runtime_checkpoint(
        project_root=PROJECT_ROOT,
        checkpoint=args.checkpoint,
        checkpoint_profile=args.checkpoint_profile,
        checkpoint_registry=args.checkpoint_registry,
        tracker_type=args.tracker_type,
        # A registry profile verifies the model/training coordinate contract.
        # ``args.coordinate_frame`` is the requested serving-output transform.
        coordinate_frame=(
            None if args.checkpoint_profile else str(args.coordinate_frame)
        ),
        max_mean_uncertainty=args.max_mean_uncertainty,
        expected_checkpoint_id=args.expected_checkpoint_id,
        allow_fallback=args.allow_checkpoint_fallback,
    )


def parse_homography(raw: str | None) -> list[float] | None:
    if raw is None or not raw.strip():
        return None
    values = [float(v.strip()) for v in raw.split(",") if v.strip()]
    if len(values) != 9:
        raise ValueError("--homography must contain 9 comma-separated numbers")
    return values


def main() -> None:
    args = parse_args()
    selection = resolve_checkpoint_selection(args)
    frames = load_frames(
        args.frames.resolve(),
        min_confidence=args.min_confidence,
        min_bbox_area_ratio=args.min_bbox_area_ratio,
        max_bbox_area_ratio=args.max_detection_bbox_area_ratio,
    )
    frames_by_session = group_by_session(frames)
    pipeline = MotionPredictionPipeline(
        PredictionPipelineConfig(
            checkpoint_path=selection.path,
            device=args.device,
            feature_contract=args.feature_contract,
            tracker_type=selection.tracker_type,
            tracker_iou_threshold=args.tracker_iou_threshold,
            max_missed_frames=args.max_missed_frames,
            history_size=args.history_size,
            min_track_age=args.min_track_age,
            max_bbox_area_ratio=args.max_prediction_bbox_area_ratio,
            max_velocity_delta_norm=args.max_velocity_delta_norm,
            coordinate_frame=args.coordinate_frame,
            homography_pixel_to_ground=parse_homography(args.homography),
            homography_config_path=args.homography_config,
            max_mean_uncertainty=selection.max_mean_uncertainty,
            sort_second_stage_iou=args.sort_second_stage_iou,
            sort_high_confidence=args.sort_high_confidence,
            sort_max_center_distance=args.sort_max_center_distance,
            center_fallback_distance=args.center_fallback_distance,
            center_fallback_min_iou=args.center_fallback_min_iou,
            center_fallback_max_speed=args.center_fallback_max_speed,
            center_fallback_max_scale_ratio=args.center_fallback_max_scale_ratio,
            center_fallback_min_velocity_cosine=args.center_fallback_min_velocity_cosine,
            byte_track_frame_rate=args.byte_track_frame_rate,
            byte_track_high_threshold=args.byte_track_high_threshold,
            byte_track_low_threshold=args.byte_track_low_threshold,
            byte_track_new_track_threshold=args.byte_track_new_track_threshold,
            byte_track_buffer=args.byte_track_buffer,
            byte_track_match_threshold=args.byte_track_match_threshold,
            byte_track_fuse_score=args.byte_track_fuse_score,
            session_transition_policy=args.session_transition_policy,
            frame_order_policy=args.frame_order_policy,
        )
    )
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    num_predictions = 0
    status_counts: dict[str, int] = {}
    track_ids: set[str] = set()
    with args.output.resolve().open("w", encoding="utf-8") as fp:
        for session_id, session_frames in frames_by_session.items():
            for frame in session_frames:
                predictions = pipeline.update(frame)
                for prediction in predictions:
                    row = prediction.to_dict()
                    row["session_id"] = session_id
                    row["frame_index"] = int(frame.frame_index)
                    row["frame_timestamp"] = float(frame.frame_timestamp)
                    fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                    num_predictions += 1
                    track_ids.add(f"{session_id}:{row.get('track_id')}")
                    status = str(row.get("prediction_status", "unknown"))
                    status_counts[status] = status_counts.get(status, 0) + 1
    ok_count = int(status_counts.get("ok", 0))
    no_predict_count = max(0, int(num_predictions) - ok_count)
    print(
        json.dumps(
            {
                "frames": str(args.frames.resolve()),
                "checkpoint": str(selection.path),
                "checkpoint_resolution": selection.resolution,
                "output": str(args.output.resolve()),
                "num_sessions": len(frames_by_session),
                "num_frames": len(frames),
                "num_tracks": len(track_ids),
                "num_predictions": num_predictions,
                "prediction_status_counts": status_counts,
                "ok_ratio": 0.0 if num_predictions == 0 else ok_count / num_predictions,
                "no_predict_ratio": 0.0 if num_predictions == 0 else no_predict_count / num_predictions,
                "coordinate_frame": args.coordinate_frame,
                "tracker_type": selection.tracker_type,
                "max_mean_uncertainty": selection.max_mean_uncertainty,
                "center_fallback_distance": args.center_fallback_distance,
                "center_fallback_min_iou": args.center_fallback_min_iou,
                "center_fallback_max_speed": args.center_fallback_max_speed,
                "center_fallback_max_scale_ratio": args.center_fallback_max_scale_ratio,
                "center_fallback_min_velocity_cosine": args.center_fallback_min_velocity_cosine,
                "byte_track_frame_rate": args.byte_track_frame_rate,
                "byte_track_high_threshold": args.byte_track_high_threshold,
                "byte_track_low_threshold": args.byte_track_low_threshold,
                "byte_track_new_track_threshold": args.byte_track_new_track_threshold,
                "byte_track_buffer": args.byte_track_buffer,
                "byte_track_match_threshold": args.byte_track_match_threshold,
                "byte_track_fuse_score": args.byte_track_fuse_score,
                "session_transition_policy": args.session_transition_policy,
                "frame_order_policy": args.frame_order_policy,
                "runtime_stats": pipeline.runtime_stats(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
