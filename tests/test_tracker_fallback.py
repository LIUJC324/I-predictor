from __future__ import annotations

import unittest

from src.data.structures import DetectionObservation, FrameDetections
from src.tracking.tracker import SimpleTrackManager


def make_frame(frame_index: int, timestamp: float, bbox: list[float]) -> FrameDetections:
    return FrameDetections(
        session_id="tracker_fallback_test",
        frame_index=frame_index,
        frame_timestamp=timestamp,
        image_size=[200, 100],
        model_version="unit_test",
        detections=[
            DetectionObservation(
                bbox=bbox,
                confidence=0.9,
                class_id=1,
                class_name="car",
            )
        ],
    )


class SimpleTrackManagerFallbackTest(unittest.TestCase):
    def test_center_fallback_rejects_unreasonable_speed_jump(self) -> None:
        tracker = SimpleTrackManager(
            iou_threshold=0.9,
            center_fallback_distance=60.0,
            center_fallback_max_speed=120.0,
        )

        first = tracker.update(make_frame(0, 0.0, [0, 0, 10, 10]))
        second = tracker.update(make_frame(1, 0.1, [10, 0, 20, 10]))
        third = tracker.update(make_frame(2, 0.2, [40, 0, 50, 10]))

        self.assertEqual(first[0].track_id, 1)
        self.assertEqual(second[0].track_id, 1)
        self.assertEqual(second[0].quality["association_center_fallback"], 1.0)
        self.assertNotEqual(third[0].track_id, 1)

    def test_center_fallback_rejects_large_scale_change(self) -> None:
        tracker = SimpleTrackManager(
            iou_threshold=0.9,
            center_fallback_distance=60.0,
            center_fallback_max_scale_ratio=2.0,
        )

        first = tracker.update(make_frame(0, 0.0, [0, 0, 10, 10]))
        second = tracker.update(make_frame(1, 0.1, [10, 0, 20, 10]))
        third = tracker.update(make_frame(2, 0.2, [20, -10, 50, 20]))

        self.assertEqual(first[0].track_id, 1)
        self.assertEqual(second[0].track_id, 1)
        self.assertEqual(second[0].quality["association_center_fallback"], 1.0)
        self.assertNotEqual(third[0].track_id, 1)

    def test_center_fallback_rejects_reversed_motion_direction(self) -> None:
        tracker = SimpleTrackManager(
            iou_threshold=0.9,
            center_fallback_distance=60.0,
            center_fallback_min_velocity_cosine=0.5,
        )

        first = tracker.update(make_frame(0, 0.0, [0, 0, 10, 10]))
        second = tracker.update(make_frame(1, 0.1, [10, 0, 20, 10]))
        third = tracker.update(make_frame(2, 0.2, [-20, 0, -10, 10]))

        self.assertEqual(first[0].track_id, 1)
        self.assertEqual(second[0].track_id, 1)
        self.assertEqual(second[0].quality["association_center_fallback"], 1.0)
        self.assertNotEqual(third[0].track_id, 1)


if __name__ == "__main__":
    unittest.main()
