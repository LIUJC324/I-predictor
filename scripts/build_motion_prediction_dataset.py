from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.structures import FrameDetections, MotionPredictionSample, TrackObservation
from src.serving.runtime import StreamLifecycle
from src.tracking.tracker import build_track_manager


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build motion prediction samples from frame-level detections.")
    parser.add_argument("--input", type=Path, required=True, help="JSONL file of frame-level detections.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL file of motion samples.")
    parser.add_argument("--history", type=int, default=8, help="Number of history states per sample.")
    parser.add_argument("--future", type=int, default=5, help="Number of future states per sample.")
    parser.add_argument("--min-confidence", type=float, default=0.0, help="Drop detections below this threshold.")
    parser.add_argument("--min-bbox-area-ratio", type=float, default=0.0, help="Drop detections smaller than this frame-area ratio.")
    parser.add_argument("--max-bbox-area-ratio", type=float, default=1.0, help="Drop detections larger than this frame-area ratio.")
    parser.add_argument("--iou-threshold", type=float, default=0.3, help="Association IoU threshold.")
    parser.add_argument(
        "--tracker-type",
        choices=("simple_iou", "sort_like", "byte_track"),
        default="simple_iou",
        help=(
            "Tracking backend: simple_iou preserves the historical baseline, "
            "sort_like adds prediction-aided matching, and byte_track adds "
            "class-aware ByteTrack association."
        ),
    )
    parser.add_argument("--max-missed-frames", type=int, default=6, help="Track timeout in frames.")
    parser.add_argument("--sort-second-stage-iou", type=float, default=0.15, help="Low-confidence second-stage IoU for sort_like tracker.")
    parser.add_argument("--sort-high-confidence", type=float, default=0.5, help="High-confidence threshold for sort_like first-stage matching.")
    parser.add_argument("--sort-max-center-distance", type=float, default=180.0, help="Max predicted-center distance for sort_like matching.")
    parser.add_argument("--center-fallback-distance", type=float, default=0.0, help="Optional simple_iou center-distance fallback; <=0 disables.")
    parser.add_argument("--center-fallback-min-iou", type=float, default=0.0, help="Minimum IoU required before simple_iou center fallback may match.")
    parser.add_argument("--center-fallback-max-speed", type=float, default=0.0, help="Max fallback center speed in px/s; <=0 disables.")
    parser.add_argument("--center-fallback-max-scale-ratio", type=float, default=0.0, help="Max fallback bbox width/height ratio change; <=0 disables.")
    parser.add_argument("--center-fallback-min-velocity-cosine", type=float, default=-1.0, help="Minimum cosine between previous and fallback velocity; <-1 disables.")
    parser.add_argument("--byte-track-frame-rate", type=int, default=30)
    parser.add_argument("--byte-track-high-threshold", type=float, default=0.25)
    parser.add_argument("--byte-track-low-threshold", type=float, default=0.10)
    parser.add_argument("--byte-track-new-track-threshold", type=float, default=0.25)
    parser.add_argument("--byte-track-buffer", type=int, default=30)
    parser.add_argument("--byte-track-match-threshold", type=float, default=0.80)
    parser.add_argument("--byte-track-fuse-score", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-track-age", type=int, default=1, help="Drop samples whose last history point is younger than this track age.")
    parser.add_argument(
        "--max-velocity-delta-norm",
        type=float,
        default=0.0,
        help="Drop samples whose last history velocity jump exceeds this px/s threshold; <=0 disables.",
    )
    return parser.parse_args()


def _bbox_area_ratio(bbox: List[float], image_size: List[int]) -> float:
    width = max(1.0, float(image_size[0] if image_size else 0))
    height = max(1.0, float(image_size[1] if len(image_size) > 1 else 0))
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return area / max(1.0, width * height)


def load_frames(
    path: Path,
    min_confidence: float,
    min_bbox_area_ratio: float = 0.0,
    max_bbox_area_ratio: float = 1.0,
) -> List[FrameDetections]:
    frames: List[FrameDetections] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            frame = FrameDetections.from_dict(payload)
            filtered = []
            for item in frame.detections:
                if item.confidence < min_confidence:
                    continue
                area_ratio = _bbox_area_ratio(item.bbox, frame.image_size)
                if area_ratio < float(min_bbox_area_ratio):
                    continue
                if area_ratio > float(max_bbox_area_ratio):
                    continue
                filtered.append(item)
            frame.detections = filtered
            frames.append(frame)
    frames.sort(key=lambda item: (item.session_id, item.frame_index, item.frame_timestamp))
    return frames


def group_by_session(frames: Iterable[FrameDetections]) -> Dict[str, List[FrameDetections]]:
    grouped: Dict[str, List[FrameDetections]] = defaultdict(list)
    for frame in frames:
        grouped[frame.session_id].append(frame)
    for session_id in grouped:
        grouped[session_id].sort(key=lambda item: (item.frame_index, item.frame_timestamp))
    return grouped


def slice_track_samples(
    session_id: str,
    observations: List[TrackObservation],
    history_size: int,
    future_size: int,
    min_track_age: int = 1,
    max_bbox_area_ratio: float = 1.0,
    max_velocity_delta_norm: float = 0.0,
    tracker_type: str = "simple_iou",
) -> List[MotionPredictionSample]:
    total = history_size + future_size
    samples: List[MotionPredictionSample] = []
    if len(observations) < total:
        return samples
    for end_index in range(total, len(observations) + 1):
        window = observations[end_index - total:end_index]
        history = window[:history_size]
        future = window[history_size:]
        if not future:
            continue
        last_quality = history[-1].quality or {}
        if int(last_quality.get("track_age", 0)) < int(min_track_age):
            continue
        if float(last_quality.get("bbox_area_ratio", 0.0)) > float(max_bbox_area_ratio):
            continue
        if max_velocity_delta_norm > 0 and float(last_quality.get("velocity_delta_norm", 0.0)) > float(max_velocity_delta_norm):
            continue
        sample_id = f"{session_id}_track{history[-1].track_id}_frame{history[-1].frame_index}"
        samples.append(
            MotionPredictionSample(
                sample_id=sample_id,
                session_id=session_id,
                track_id=history[-1].track_id,
                history=history,
                future=future,
                spatial_context={
                    "crop_strategy": "external_patch_placeholder",
                    "last_bbox": history[-1].bbox,
                },
                metadata={
                    "history_size": history_size,
                    "future_size": future_size,
                    "class_name": history[-1].class_name,
                    "tracker_type": tracker_type,
                },
            )
        )
    return samples


def build_samples(
    frames_by_session: Dict[str, List[FrameDetections]],
    history_size: int,
    future_size: int,
    iou_threshold: float,
    max_missed_frames: int,
    tracker_type: str = "simple_iou",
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
    min_track_age: int = 1,
    max_bbox_area_ratio: float = 1.0,
    max_velocity_delta_norm: float = 0.0,
) -> List[MotionPredictionSample]:
    samples: List[MotionPredictionSample] = []
    for session_id, frames in frames_by_session.items():
        tracker = build_track_manager(
            tracker_type=tracker_type,
            iou_threshold=iou_threshold,
            max_missed_frames=max_missed_frames,
            max_history=max(history_size + future_size, 16),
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
        lifecycle = StreamLifecycle(
            session_transition_policy="error",
            frame_order_policy="error",
        )
        history_by_track: Dict[int, List[TrackObservation]] = defaultdict(list)
        for frame in frames:
            if frame.session_id != session_id:
                raise ValueError(
                    f"frames_by_session key {session_id!r} contains frame from {frame.session_id!r}"
                )
            lifecycle.observe(frame)
            observations = tracker.update(frame)
            for observation in observations:
                history_by_track[observation.track_id].append(observation)
        for track_observations in history_by_track.values():
            samples.extend(
                slice_track_samples(
                    session_id=session_id,
                    observations=track_observations,
                    history_size=history_size,
                    future_size=future_size,
                    min_track_age=min_track_age,
                    max_bbox_area_ratio=max_bbox_area_ratio,
                    max_velocity_delta_norm=max_velocity_delta_norm,
                    tracker_type=tracker_type,
                )
            )
    return samples


def save_samples(path: Path, samples: List[MotionPredictionSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for sample in samples:
            fp.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    frames = load_frames(
        args.input,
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
        byte_track_frame_rate=args.byte_track_frame_rate,
        byte_track_high_threshold=args.byte_track_high_threshold,
        byte_track_low_threshold=args.byte_track_low_threshold,
        byte_track_new_track_threshold=args.byte_track_new_track_threshold,
        byte_track_buffer=args.byte_track_buffer,
        byte_track_match_threshold=args.byte_track_match_threshold,
        byte_track_fuse_score=args.byte_track_fuse_score,
        min_track_age=args.min_track_age,
        max_bbox_area_ratio=args.max_bbox_area_ratio,
        max_velocity_delta_norm=args.max_velocity_delta_norm,
    )
    save_samples(args.output, samples)
    print(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(args.output),
                "num_sessions": len(frames_by_session),
                "num_frames": len(frames),
                "num_samples": len(samples),
                "history_size": args.history,
                "future_size": args.future,
                "tracker_type": args.tracker_type,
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
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
