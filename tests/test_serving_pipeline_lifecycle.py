from __future__ import annotations

import contextlib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.data.structures import FrameDetections
from src.serving.pipeline import MotionPredictionPipeline, PredictionPipelineConfig
from src.serving.runtime import FrameOrderError, StreamLifecycle


def make_frame(session_id: str, frame_index: int, timestamp: float) -> FrameDetections:
    return FrameDetections(
        session_id=session_id,
        frame_index=frame_index,
        frame_timestamp=timestamp,
        image_size=[320, 180],
        model_version="unit_test",
        detections=[],
    )


class FakeTracker:
    def __init__(self, *, fail_update: bool = False) -> None:
        self.fail_update = fail_update
        self.reset_count = 0
        self.update_count = 0

    def reset(self) -> None:
        self.reset_count += 1

    def update(self, frame: FrameDetections):
        self.update_count += 1
        if self.fail_update:
            raise RuntimeError("tracker failed")
        return []

    def active_tracks(self):
        return {}


def make_pipeline(
    *,
    session_transition_policy: str = "reset",
    frame_order_policy: str = "error",
    fail_update: bool = False,
) -> MotionPredictionPipeline:
    pipeline = object.__new__(MotionPredictionPipeline)
    pipeline.config = PredictionPipelineConfig(
        checkpoint_path=Path("unused.pt"),
        session_transition_policy=session_transition_policy,
        frame_order_policy=frame_order_policy,
    )
    pipeline.tracker = FakeTracker(fail_update=fail_update)
    pipeline.lifecycle = StreamLifecycle(
        session_transition_policy=session_transition_policy,
        frame_order_policy=frame_order_policy,
    )
    pipeline.model_runtime = SimpleNamespace(runtime_instance_id="pipeline-lifecycle-test-runtime")
    pipeline.torch = SimpleNamespace(no_grad=contextlib.nullcontext)
    return pipeline


class MotionPredictionPipelineLifecycleTest(unittest.TestCase):
    def test_predict_cli_exposes_stream_lifecycle_policies(self) -> None:
        from scripts.predict_from_frames import parse_args

        argv = [
            "predict_from_frames.py",
            "--frames",
            "frames.jsonl",
            "--checkpoint",
            "checkpoint.pt",
            "--output",
            "predictions.jsonl",
            "--session-transition-policy",
            "error",
            "--frame-order-policy",
            "reset",
        ]
        with patch("sys.argv", argv):
            args = parse_args()

        self.assertEqual(args.session_transition_policy, "error")
        self.assertEqual(args.frame_order_policy, "reset")

    def test_session_change_resets_tracker_before_processing_new_frame(self) -> None:
        pipeline = make_pipeline()
        pipeline.update(make_frame("session_a", 0, 0.0))
        pipeline.update(make_frame("session_a", 1, 0.1))

        predictions = pipeline.update(make_frame("session_b", 0, 0.0))

        self.assertEqual(predictions, [])
        self.assertEqual(pipeline.tracker.reset_count, 1)
        self.assertEqual(pipeline.tracker.update_count, 3)
        stats = pipeline.runtime_stats()
        self.assertEqual(stats["session_resets"], 1)
        self.assertEqual(stats["frames_processed"], 3)

    def test_out_of_order_frame_never_reaches_tracker(self) -> None:
        pipeline = make_pipeline(frame_order_policy="error")
        pipeline.update(make_frame("session", 2, 0.2))

        with self.assertRaises(FrameOrderError):
            pipeline.update(make_frame("session", 1, 0.1))

        self.assertEqual(pipeline.tracker.update_count, 1)
        self.assertEqual(pipeline.runtime_stats()["frames_rejected"], 1)

    def test_manual_reset_clears_tracker_and_stream_position(self) -> None:
        pipeline = make_pipeline()
        pipeline.update(make_frame("session", 5, 0.5))

        pipeline.reset()

        self.assertEqual(pipeline.tracker.reset_count, 1)
        stats = pipeline.runtime_stats()
        self.assertIsNone(stats["current_session_id"])
        self.assertEqual(stats["manual_resets"], 1)

    def test_tracker_failure_is_visible_in_runtime_stats(self) -> None:
        pipeline = make_pipeline(fail_update=True)
        frame = make_frame("session", 0, 0.0)

        with self.assertRaisesRegex(RuntimeError, "tracker failed"):
            pipeline.update(frame)

        stats = pipeline.runtime_stats()
        self.assertEqual(stats["processing_failures"], 1)
        self.assertEqual(stats["frames_processed"], 0)
        self.assertIsNone(stats["current_session_id"])
        self.assertEqual(pipeline.tracker.reset_count, 1)

        pipeline.tracker.fail_update = False
        self.assertEqual(pipeline.update(frame), [])
        self.assertEqual(pipeline.runtime_stats()["frames_processed"], 1)


if __name__ == "__main__":
    unittest.main()
