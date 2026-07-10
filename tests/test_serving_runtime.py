from __future__ import annotations

import unittest

from src.data.structures import DetectionObservation, FrameDetections
from src.serving import StreamLifecycle as PublicStreamLifecycle
from src.serving.runtime import (
    FrameOrderError,
    FrameValidationError,
    SessionTransitionError,
    StreamLifecycle,
)
from scripts.build_motion_prediction_dataset import build_samples


def make_frame(
    session_id: str,
    frame_index: int,
    timestamp: float,
    *,
    detections: list[DetectionObservation] | None = None,
) -> FrameDetections:
    return FrameDetections(
        session_id=session_id,
        frame_index=frame_index,
        frame_timestamp=timestamp,
        image_size=[320, 180],
        model_version="unit_test",
        detections=[] if detections is None else detections,
    )


class StreamLifecycleTest(unittest.TestCase):
    def test_runtime_lifecycle_is_part_of_public_serving_api(self) -> None:
        self.assertIs(PublicStreamLifecycle, StreamLifecycle)

    def test_session_transition_requests_tracker_reset_and_keeps_bounded_state(self) -> None:
        lifecycle = StreamLifecycle(session_transition_policy="reset", frame_order_policy="error")

        first = lifecycle.observe(make_frame("session_a", 0, 0.0))
        second = lifecycle.observe(make_frame("session_a", 1, 0.1))
        switched = lifecycle.observe(make_frame("session_b", 0, 0.0))

        self.assertFalse(first.reset_tracker)
        self.assertFalse(second.reset_tracker)
        self.assertTrue(switched.reset_tracker)
        self.assertEqual(switched.reason, "session_transition")
        stats = lifecycle.snapshot()
        self.assertEqual(stats["current_session_id"], "session_b")
        self.assertEqual(stats["session_resets"], 1)
        self.assertEqual(stats["frames_received"], 3)
        self.assertEqual(stats["frames_accepted"], 3)
        self.assertEqual(stats["frames_rejected"], 0)

    def test_strict_session_policy_rejects_implicit_session_change(self) -> None:
        lifecycle = StreamLifecycle(session_transition_policy="error")
        lifecycle.observe(make_frame("session_a", 0, 0.0))

        with self.assertRaises(SessionTransitionError):
            lifecycle.observe(make_frame("session_b", 0, 0.0))

        self.assertEqual(lifecycle.snapshot()["frames_rejected"], 1)
        self.assertEqual(lifecycle.snapshot()["current_session_id"], "session_a")

    def test_strict_frame_order_rejects_index_or_timestamp_regression(self) -> None:
        lifecycle = StreamLifecycle(frame_order_policy="error")
        lifecycle.observe(make_frame("session", 2, 0.2))

        with self.assertRaises(FrameOrderError):
            lifecycle.observe(make_frame("session", 1, 0.3))
        with self.assertRaises(FrameOrderError):
            lifecycle.observe(make_frame("session", 3, 0.1))

        stats = lifecycle.snapshot()
        self.assertEqual(stats["frames_rejected"], 2)
        self.assertEqual(stats["last_frame_index"], 2)
        self.assertEqual(stats["last_frame_timestamp"], 0.2)

    def test_reset_order_policy_recovers_camera_restart_without_velocity_spike(self) -> None:
        lifecycle = StreamLifecycle(frame_order_policy="reset")
        lifecycle.observe(make_frame("session", 10, 1.0))

        decision = lifecycle.observe(make_frame("session", 0, 0.0))

        self.assertTrue(decision.reset_tracker)
        self.assertEqual(decision.reason, "frame_order_reset")
        stats = lifecycle.snapshot()
        self.assertEqual(stats["order_resets"], 1)
        self.assertEqual(stats["last_frame_index"], 0)

    def test_invalid_frame_is_rejected_before_tracker_state_changes(self) -> None:
        lifecycle = StreamLifecycle()
        malformed = make_frame(
            "session",
            0,
            0.0,
            detections=[
                DetectionObservation(
                    bbox=[20.0, 20.0, 10.0, 40.0],
                    confidence=1.2,
                    class_id=1,
                    class_name="car",
                )
            ],
        )

        with self.assertRaises(FrameValidationError):
            lifecycle.observe(malformed)

        stats = lifecycle.snapshot()
        self.assertEqual(stats["frames_received"], 1)
        self.assertEqual(stats["frames_accepted"], 0)
        self.assertEqual(stats["frames_rejected"], 1)
        self.assertIsNone(stats["current_session_id"])

    def test_empty_detection_frame_is_valid(self) -> None:
        lifecycle = StreamLifecycle()

        decision = lifecycle.observe(make_frame("session", 0, 0.0))

        self.assertFalse(decision.reset_tracker)
        self.assertEqual(lifecycle.snapshot()["frames_accepted"], 1)

    def test_motion_sample_builder_rejects_non_monotonic_session_frames(self) -> None:
        frames = [
            make_frame("session", 0, 0.0),
            make_frame("session", 1, 0.0),
        ]

        with self.assertRaises(FrameOrderError):
            build_samples(
                frames_by_session={"session": frames},
                history_size=2,
                future_size=1,
                iou_threshold=0.3,
                max_missed_frames=6,
            )


if __name__ == "__main__":
    unittest.main()
