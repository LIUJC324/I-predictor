from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.data.structures import DetectionObservation, FrameDetections
from src.serving.pipeline import MotionPredictionPipeline, PredictionPipelineConfig
from src.tracking import ByteTrackManager as PublicByteTrackManager
from src.tracking import byte_track as byte_track_module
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


def make_detection_frame(
    session_id: str,
    frame_index: int,
    detections: list[tuple[list[float], float]],
) -> FrameDetections:
    return FrameDetections(
        session_id=session_id,
        frame_index=frame_index,
        frame_timestamp=frame_index / 30.0,
        image_size=[200, 100],
        model_version="unit_test",
        detections=[
            DetectionObservation(
                bbox=bbox,
                confidence=confidence,
                class_id=1,
                class_name="car",
            )
            for bbox, confidence in detections
        ],
    )


class ByteTrackManagerTest(unittest.TestCase):
    def test_contract_reports_exact_formal_backend_shape(self) -> None:
        self.assertTrue(
            hasattr(byte_track_module, "get_byte_track_contract"),
            "ByteTrack adapter must expose get_byte_track_contract",
        )
        contract = byte_track_module.get_byte_track_contract()

        self.assertEqual(
            contract,
            {
                "python_version": "3.11",
                "tracker_type": "byte_track",
                "adapter_version": "ultralytics_instance_scoped_ids_v2",
                "backend_package": "ultralytics",
                "backend_package_version": "8.4.37",
                "assignment_package": "lap",
                "assignment_package_version": "0.5.13",
                "assignment_package_min_version": "0.5.12",
                "byte_track_instance_scoped_ids": True,
            },
        )

    def test_contract_rejects_non_cpython_311_runtime(self) -> None:
        with patch.object(
            byte_track_module.sys,
            "version_info",
            SimpleNamespace(major=3, minor=12),
        ):
            with self.assertRaisesRegex(RuntimeError, "CPython 3.11"):
                byte_track_module.get_byte_track_contract()

    def test_contract_rejects_missing_backend_or_assignment_package(self) -> None:
        for missing_package in ("ultralytics", "lap"):
            with self.subTest(missing_package=missing_package):
                def version(package: str) -> str:
                    if package == missing_package:
                        raise byte_track_module.metadata.PackageNotFoundError(package)
                    return "8.4.37" if package == "ultralytics" else "0.5.13"

                with patch.object(byte_track_module.metadata, "version", side_effect=version):
                    try:
                        byte_track_module.get_byte_track_contract()
                    except byte_track_module.metadata.PackageNotFoundError:
                        self.fail("missing package error must be wrapped as RuntimeError")
                    except RuntimeError as exc:
                        self.assertIn(missing_package, str(exc))
                    else:
                        self.fail("missing package must fail the formal contract")

    def test_contract_compares_lap_minimum_as_numeric_release(self) -> None:
        versions = {"ultralytics": "8.4.37", "lap": "0.5.9"}
        with patch.object(
            byte_track_module.metadata,
            "version",
            side_effect=lambda package: versions[package],
        ):
            with self.assertRaisesRegex(RuntimeError, r"lap>=0\.5\.12"):
                byte_track_module.get_byte_track_contract()

    def test_contract_rejects_unknown_or_malformed_lap_version_syntax(self) -> None:
        for invalid_version in ("0.5.12unknown", "garbage"):
            with self.subTest(invalid_version=invalid_version):
                versions = {"ultralytics": "8.4.37", "lap": invalid_version}
                with patch.object(
                    byte_track_module.metadata,
                    "version",
                    side_effect=lambda package: versions[package],
                ):
                    with self.assertRaisesRegex(RuntimeError, "invalid package version"):
                        byte_track_module.get_byte_track_contract()

    def test_contract_accepts_whitelisted_final_post_and_local_lap_versions(self) -> None:
        for valid_version in ("0.5.12", "0.5.12.post1", "0.5.12+local.1"):
            with self.subTest(valid_version=valid_version):
                versions = {"ultralytics": "8.4.37", "lap": valid_version}
                with patch.object(
                    byte_track_module.metadata,
                    "version",
                    side_effect=lambda package: versions[package],
                ):
                    contract = byte_track_module.get_byte_track_contract()
                self.assertEqual(contract["assignment_package_version"], valid_version)

    def test_contract_treats_same_release_prerelease_as_below_minimum(self) -> None:
        for prerelease in (
            "0.5.12a1",
            "0.5.12alpha1",
            "0.5.12b1",
            "0.5.12beta1",
            "0.5.12rc1",
            "0.5.12.dev1",
        ):
            with self.subTest(prerelease=prerelease):
                versions = {"ultralytics": "8.4.37", "lap": prerelease}
                with patch.object(
                    byte_track_module.metadata,
                    "version",
                    side_effect=lambda package: versions[package],
                ):
                    with self.assertRaisesRegex(RuntimeError, r"lap>=0\.5\.12"):
                        byte_track_module.get_byte_track_contract()

    def test_contract_fails_closed_if_instance_scoped_behavior_is_disabled(self) -> None:
        with patch.object(byte_track_module, "BYTE_TRACK_INSTANCE_SCOPED_IDS", False):
            with self.assertRaisesRegex(RuntimeError, "instance-scoped"):
                byte_track_module.get_byte_track_contract()

    def test_idsafe_constraints_match_tracker_contract(self) -> None:
        constraints_path = (
            Path(__file__).resolve().parents[1] / "constraints" / "idsafe_v2.txt"
        )
        pins: dict[str, str] = {}
        for raw_line in constraints_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            package, separator, version = line.partition("==")
            self.assertEqual(separator, "==", line)
            pins[package.strip()] = version.strip()

        contract = byte_track_module.get_byte_track_contract()
        self.assertEqual(
            pins,
            {
                contract["backend_package"]: contract["backend_package_version"],
                contract["assignment_package"]: contract["assignment_package_version"],
            },
        )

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
        self.assertEqual(second[0].quality.get("byte_track_instance_scoped_ids"), 1.0)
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

    def test_second_tracker_instance_cannot_reset_existing_tracker_id_allocator(self) -> None:
        primary = ByteTrackManager(max_history=8)
        primary.update(
            make_detection_frame(
                "primary",
                0,
                [([10, 10, 30, 30], 0.9)],
            )
        )
        interferer = ByteTrackManager(max_history=8)
        interferer.update(
            make_detection_frame(
                "interferer",
                0,
                [([100, 10, 120, 30], 0.05)],
            )
        )

        primary.update(
            make_detection_frame(
                "primary",
                1,
                [
                    ([11, 10, 31, 30], 0.9),
                    ([100, 10, 120, 30], 0.9),
                ],
            )
        )
        observations = primary.update(
            make_detection_frame(
                "primary",
                2,
                [
                    ([12, 10, 32, 30], 0.9),
                    ([101, 10, 121, 30], 0.9),
                ],
            )
        )

        self.assertEqual(len(observations), 2)
        self.assertEqual(len({item.track_id for item in observations}), 2)

    def test_tracker_instances_do_not_mutate_ultralytics_global_id_counter(self) -> None:
        from ultralytics.trackers.basetrack import BaseTrack

        with patch.object(BaseTrack, "_count", 731):
            first = ByteTrackManager(max_history=8)
            second = ByteTrackManager(max_history=8)

            first.update(make_detection_frame("first", 0, [([10, 10, 30, 30], 0.9)]))
            second.update(make_detection_frame("second", 0, [([80, 10, 100, 30], 0.9)]))

            self.assertEqual(BaseTrack._count, 731)
            self.assertEqual(first._byte_trackers[1].tracked_stracks[0].track_id, 1)
            self.assertEqual(second._byte_trackers[1].tracked_stracks[0].track_id, 1)

    def test_backend_instance_allocator_covers_activate_reactivate_and_reset(self) -> None:
        manager = ByteTrackManager(max_history=8)
        backend = manager._tracker_for_class(1)
        frame = make_detection_frame("backend", 0, [([10, 10, 30, 30], 0.9)])

        # This probe locks the Ultralytics API boundary used by the adapter.
        first = backend.init_track(manager._to_boxes(frame, frame.detections))[0]
        first.activate(backend.kalman_filter, frame_id=1)
        replacement = backend.init_track(manager._to_boxes(frame, frame.detections))[0]
        first.re_activate(replacement, frame_id=2, new_id=True)

        self.assertEqual(first.track_id, 2)
        backend.reset()
        after_reset = backend.init_track(manager._to_boxes(frame, frame.detections))[0]
        after_reset.activate(backend.kalman_filter, frame_id=1)
        self.assertEqual(after_reset.track_id, 1)

    def test_creating_second_class_backend_does_not_reset_first_allocator(self) -> None:
        manager = ByteTrackManager(max_history=8)
        frame = make_detection_frame("classes", 0, [([10, 10, 30, 30], 0.9)])
        boxes = manager._to_boxes(frame, frame.detections)
        first_backend = manager._tracker_for_class(1)
        first_track = first_backend.init_track(boxes)[0]
        first_track.activate(first_backend.kalman_filter, frame_id=1)

        second_backend = manager._tracker_for_class(0)
        second_track = second_backend.init_track(boxes)[0]
        second_track.activate(second_backend.kalman_filter, frame_id=1)
        next_first_track = first_backend.init_track(boxes)[0]
        next_first_track.activate(first_backend.kalman_filter, frame_id=2)

        self.assertEqual(first_track.track_id, 1)
        self.assertEqual(second_track.track_id, 1)
        self.assertEqual(next_first_track.track_id, 2)

    def test_serving_quality_diagnostics_identifies_byte_track_backend(self) -> None:
        tracker = ByteTrackManager(max_history=8)
        observation = tracker.update(make_frame(0, 0.0, [20, 20, 50, 60]))[0]

        diagnostics = MotionPredictionPipeline._quality_diagnostics(observation)

        self.assertEqual(diagnostics["tracker_is_byte_track"], 1.0)
        self.assertEqual(diagnostics["tracker_is_sort_like"], 0.0)
        self.assertEqual(diagnostics.get("byte_track_instance_scoped_ids"), 1.0)


if __name__ == "__main__":
    unittest.main()
