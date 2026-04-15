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
from src.tracking.tracker import SimpleTrackManager


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build motion prediction samples from frame-level detections.")
    parser.add_argument("--input", type=Path, required=True, help="JSONL file of frame-level detections.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL file of motion samples.")
    parser.add_argument("--history", type=int, default=8, help="Number of history states per sample.")
    parser.add_argument("--future", type=int, default=5, help="Number of future states per sample.")
    parser.add_argument("--min-confidence", type=float, default=0.0, help="Drop detections below this threshold.")
    parser.add_argument("--iou-threshold", type=float, default=0.3, help="Association IoU threshold.")
    parser.add_argument("--max-missed-frames", type=int, default=6, help="Track timeout in frames.")
    return parser.parse_args()


def load_frames(path: Path, min_confidence: float) -> List[FrameDetections]:
    frames: List[FrameDetections] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            frame = FrameDetections.from_dict(payload)
            frame.detections = [item for item in frame.detections if item.confidence >= min_confidence]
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
) -> List[MotionPredictionSample]:
    samples: List[MotionPredictionSample] = []
    for session_id, frames in frames_by_session.items():
        tracker = SimpleTrackManager(
            iou_threshold=iou_threshold,
            max_missed_frames=max_missed_frames,
            max_history=max(history_size + future_size, 16),
        )
        history_by_track: Dict[int, List[TrackObservation]] = defaultdict(list)
        for frame in frames:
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
    frames = load_frames(args.input, min_confidence=args.min_confidence)
    frames_by_session = group_by_session(frames)
    samples = build_samples(
        frames_by_session=frames_by_session,
        history_size=args.history,
        future_size=args.future,
        iou_threshold=args.iou_threshold,
        max_missed_frames=args.max_missed_frames,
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
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
