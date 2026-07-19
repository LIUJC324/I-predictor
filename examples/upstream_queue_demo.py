#!/usr/bin/env python3
"""Reference upstream queue integration using standardized FrameDetections JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_motion_prediction_dataset import load_frames  # noqa: E402
from src.data.structures import FrameDetections  # noqa: E402
from src.integration import QueuedPredictionAdapter  # noqa: E402
from src.prediction import resolve_runtime_checkpoint  # noqa: E402
from src.serving import (  # noqa: E402
    MultiStreamPredictionService,
    MultiStreamServiceConfig,
    PredictionPipelineConfig,
    write_predictions_jsonl,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stream-id", default="camera-demo")
    parser.add_argument("--max-frames", type=int, default=80)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--retry-once", action="store_true")
    parser.add_argument(
        "--checkpoint-registry",
        type=Path,
        default=PROJECT_ROOT / "configs/checkpoint_registry.yaml",
    )
    return parser.parse_args(argv)


def load_reference_frames(
    frames_path: Path,
    *,
    max_frames: int,
) -> list[FrameDetections]:
    """Load and bound input before any worker thread is started."""

    return load_frames(
        frames_path.resolve(),
        min_confidence=0.0,
    )[: max(0, max_frames)]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    frames = load_reference_frames(args.frames, max_frames=args.max_frames)
    selection = resolve_runtime_checkpoint(
        project_root=PROJECT_ROOT,
        checkpoint=None,
        checkpoint_profile="bytetrack_public_v2",
        checkpoint_registry=args.checkpoint_registry,
        tracker_type="byte_track",
        coordinate_frame="pixel",
        max_mean_uncertainty=None,
        expected_checkpoint_id="public_v2_bytetrack_20260710",
        allow_fallback=False,
    )
    service = MultiStreamPredictionService(
        MultiStreamServiceConfig(
            pipeline_config=PredictionPipelineConfig(
                checkpoint_path=selection.path,
                device=args.device,
                tracker_type=selection.tracker_type,
                coordinate_frame=selection.coordinate_frame,
                max_mean_uncertainty=selection.max_mean_uncertainty,
                history_size=8,
                min_track_age=8,
                feature_contract="legacy_zero_context_v1",
                byte_track_frame_rate=30,
                byte_track_high_threshold=0.25,
                byte_track_low_threshold=0.10,
                byte_track_new_track_threshold=0.25,
                byte_track_buffer=30,
                byte_track_match_threshold=0.80,
                byte_track_fuse_score=True,
            ),
            max_streams=1,
        )
    )
    adapter = QueuedPredictionAdapter(service)
    adapter.start()
    predictions = []
    try:
        for frame in frames:
            try:
                result = adapter.submit(args.stream_id, frame).result()
            except Exception:
                if not args.retry_once:
                    raise
                adapter.reset_stream(args.stream_id).result()
                result = adapter.submit(args.stream_id, frame).result()
            predictions.extend(result)
    finally:
        adapter.close()
    write_predictions_jsonl(args.output, predictions)
    print(
        json.dumps(
            {
                "adapter": adapter.snapshot(),
                "checkpoint": selection.resolution,
                "frames": len(frames),
                "output": str(args.output.resolve()),
                "predictions": len(predictions),
                "status": "pass",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
