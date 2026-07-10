from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from src.data.structures import DetectionObservation, FrameDetections
from src.serving.pipeline import MotionPredictionPipeline, PredictionPipelineConfig
from src.tracking import ByteTrackManager as PublicByteTrackManager
from src.tracking.byte_track import ByteTrackManager
from src.tracking.tracker import build_track_manager, normalize_tracker_type


def make_frame(frame_index: int, timestamp: float, bbox: list[float]) -> FrameDetections:
    return FrameDetections(
        session_id="byte_track_test",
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


def make_empty_frame(frame_index: int, timestamp: float) -> FrameDetections:
    return FrameDetections(
        session_id="byte_track_test",
        frame_index=frame_index,
        frame_timestamp=timestamp,
        image_size=[200, 100],
        model_version="unit_test",
        detections=[],
    )


def make_multiclass_frame(
    frame_index: int,
    timestamp: float,
    car_bbox: list[float],
    person_bbox: list[float],
) -> FrameDetections:
    return FrameDetections(
        session_id="byte_track_multiclass_test",
        frame_index=frame_index,
        frame_timestamp=timestamp,
        image_size=[200, 100],
        model_version="unit_test",
        detections=[
            DetectionObservation(
                bbox=car_bbox,
                confidence=0.9,
                class_id=1,
                class_name="car",
            ),
            DetectionObservation(
                bbox=person_bbox,
                confidence=0.9,
                class_id=0,
                class_name="person",
            ),
        ],
    )


class ByteTrackManagerTest(unittest.TestCase):
    def test_tracker_type_aliases_build_byte_track_manager(self) -> None:
        self.assertEqual(normalize_tracker_type("byte_track"), "byte_track")
        self.assertEqual(normalize_tracker_type("bytetrack"), "byte_track")
        self.assertIsInstance(build_track_manager(tracker_type="byte_track"), ByteTrackManager)
        self.assertIs(PublicByteTrackManager, ByteTrackManager)

    def test_serving_config_exposes_byte_track_parameters(self) -> None:
        config = PredictionPipelineConfig(
            checkpoint_path=Path("checkpoint.pt"),
            tracker_type="byte_track",
            byte_track_buffer=45,
            byte_track_match_threshold=0.75,
        )

        self.assertEqual(config.byte_track_buffer, 45)
        self.assertEqual(config.byte_track_match_threshold, 0.75)

    def test_predict_cli_accepts_byte_track(self) -> None:
        from scripts.predict_from_frames import parse_args

        argv = [
            "predict_from_frames.py",
            "--frames",
            "frames.jsonl",
            "--checkpoint",
            "checkpoint.pt",
            "--output",
            "predictions.jsonl",
            "--tracker-type",
            "byte_track",
        ]
        with patch("sys.argv", argv):
            args = parse_args()

        self.assertEqual(args.tracker_type, "byte_track")

    def test_dataset_builder_cli_accepts_byte_track(self) -> None:
        from scripts.build_motion_prediction_dataset import parse_args

        argv = [
            "build_motion_prediction_dataset.py",
            "--input",
            "frames.jsonl",
            "--output",
            "samples.jsonl",
            "--tracker-type",
            "byte_track",
        ]
        with patch("sys.argv", argv):
            args = parse_args()

        self.assertEqual(args.tracker_type, "byte_track")

    def test_dataset_builder_generates_byte_track_samples(self) -> None:
        from scripts.build_motion_prediction_dataset import build_samples

        frames = [
            make_frame(index, index / 30.0, [20 + index, 20, 50 + index, 60])
            for index in range(10)
        ]
        samples = build_samples(
            frames_by_session={"byte_track_test": frames},
            history_size=3,
            future_size=2,
            iou_threshold=0.3,
            max_missed_frames=6,
            tracker_type="byte_track",
        )

        self.assertGreater(len(samples), 0)
        self.assertEqual(samples[0].metadata["tracker_type"], "byte_track")

    def test_fixed_tracker_ab_includes_byte_track_candidate(self) -> None:
        from scripts.run_tracker_ab import TRACKERS
        from scripts.tune_tracker_lifecycle import (
            CANDIDATES,
            _candidate_params,
            _load_selected_candidates,
        )

        self.assertIn("byte_track", TRACKERS)
        candidate = next(item for item in CANDIDATES if item["label"] == "byte_track_default")
        params = _candidate_params(candidate)
        self.assertEqual(params["tracker_type"], "byte_track")
        self.assertEqual(params["byte_track_buffer"], 30)
        self.assertEqual(params["byte_track_match_threshold"], 0.8)
        selected = _load_selected_candidates(["byte_track_default"])
        self.assertEqual(
            [item["label"] for item in selected],
            ["simple_iou_baseline", "byte_track_default"],
        )

    def test_tracker_ab_summary_compares_each_backend_to_simple_iou(self) -> None:
        from scripts.run_tracker_ab import summarize_clip

        record = {
            "id": "clip",
            "trackers": [
                {
                    "tracker_type": "simple_iou",
                    "num_samples": 10,
                    "track_diagnostics": {
                        "num_tracks": 8,
                        "short_track_ratio": 0.5,
                        "velocity_jump_count": 4,
                        "id_switch_proxy_count": 6,
                    },
                },
                {
                    "tracker_type": "sort_like",
                    "num_samples": 11,
                    "track_diagnostics": {
                        "num_tracks": 7,
                        "short_track_ratio": 0.4,
                        "velocity_jump_count": 5,
                        "id_switch_proxy_count": 5,
                    },
                },
                {
                    "tracker_type": "byte_track",
                    "num_samples": 13,
                    "track_diagnostics": {
                        "num_tracks": 4,
                        "short_track_ratio": 0.2,
                        "velocity_jump_count": 2,
                        "id_switch_proxy_count": 3,
                    },
                },
            ],
        }

        summary = summarize_clip(record)
        comparisons = {item["tracker_type"]: item for item in summary["comparisons"]}

        self.assertEqual(comparisons["sort_like"]["sample_delta"], 1)
        self.assertEqual(comparisons["byte_track"]["sample_delta"], 3)
        self.assertEqual(comparisons["byte_track"]["id_switch_proxy_delta"], -3.0)

    def test_consecutive_detections_keep_identity_and_quality_schema(self) -> None:
        tracker = ByteTrackManager(max_history=8)

        first = tracker.update(make_frame(0, 0.0, [20, 20, 50, 60]))
        second = tracker.update(make_frame(1, 1.0 / 30.0, [22, 20, 52, 60]))

        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertEqual(first[0].track_id, second[0].track_id)
        self.assertEqual(second[0].quality["tracker_is_byte_track"], 1.0)
        self.assertEqual(second[0].quality["track_age"], 2.0)
        self.assertGreater(second[0].velocity_x, 0.0)

    def test_reset_clears_tracker_and_local_history(self) -> None:
        tracker = ByteTrackManager(max_history=8)
        first = tracker.update(make_frame(0, 0.0, [20, 20, 50, 60]))

        tracker.reset()
        after_reset = tracker.update(make_frame(0, 0.0, [20, 20, 50, 60]))

        self.assertEqual(first[0].track_id, 1)
        self.assertEqual(after_reset[0].track_id, 1)
        self.assertEqual(after_reset[0].quality["track_age"], 1.0)

    def test_lost_track_is_hidden_from_serving_but_can_be_recovered(self) -> None:
        tracker = ByteTrackManager(max_history=8, track_buffer=10)
        first = tracker.update(make_frame(0, 0.0, [20, 20, 50, 60]))

        missing = tracker.update(make_empty_frame(1, 1.0 / 30.0))

        self.assertEqual(missing, [])
        self.assertEqual(tracker.active_tracks(), {})

        recovered = tracker.update(make_frame(2, 2.0 / 30.0, [22, 20, 52, 60]))
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0].track_id, first[0].track_id)
        self.assertEqual(recovered[0].quality["track_miss_streak"], 1.0)

    def test_track_identity_never_crosses_object_classes(self) -> None:
        tracker = ByteTrackManager(max_history=8)
        first = tracker.update(
            make_multiclass_frame(
                0,
                0.0,
                car_bbox=[10, 10, 30, 30],
                person_bbox=[60, 10, 80, 30],
            )
        )
        first_classes = {item.track_id: item.class_name for item in first}

        second = tracker.update(
            make_multiclass_frame(
                1,
                1.0 / 30.0,
                car_bbox=[60, 10, 80, 30],
                person_bbox=[10, 10, 30, 30],
            )
        )

        for observation in second:
            if observation.track_id in first_classes:
                self.assertEqual(observation.class_name, first_classes[observation.track_id])

    def test_serving_quality_diagnostics_identifies_byte_track_backend(self) -> None:
        tracker = ByteTrackManager(max_history=8)
        observation = tracker.update(make_frame(0, 0.0, [20, 20, 50, 60]))[0]

        diagnostics = MotionPredictionPipeline._quality_diagnostics(observation)

        self.assertEqual(diagnostics["tracker_is_byte_track"], 1.0)
        self.assertEqual(diagnostics["tracker_is_sort_like"], 0.0)


if __name__ == "__main__":
    unittest.main()
