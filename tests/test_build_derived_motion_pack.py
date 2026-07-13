from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import build_derived_motion_pack as build_pack_module
from scripts.build_derived_motion_pack import build_derived_pack
from src.data.structures import DetectionObservation, FrameDetections
from src.tracking.byte_track import get_byte_track_contract


_MISSING = object()


class _SentinelCalled(Exception):
    pass


def _write_frames(path: Path, session_id: str, count: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for index in range(count):
            frame = FrameDetections(
                session_id=session_id,
                frame_index=index,
                frame_timestamp=index / 30.0,
                image_size=[320, 180],
                model_version="unit_test_detector",
                detections=[
                    DetectionObservation(
                        bbox=[40 + index, 30, 90 + index, 100],
                        confidence=0.9,
                        class_id=1,
                        class_name="car",
                    )
                ],
            )
            fp.write(json.dumps(frame.to_dict(), ensure_ascii=False) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_pack_fixture(
    root: Path,
    *,
    expected_tracker_contract: object = _MISSING,
    tracker_type: str = "byte_track",
    clip_overrides: dict[str, object] | None = None,
) -> tuple[Path, Path]:
    source_root = root / "public_video_v2"
    output_root = root / "derived"
    session_id = "clip_train"
    _write_frames(source_root / "clips" / session_id / "frames.jsonl", session_id)
    clip: dict[str, object] = {
        "id": session_id,
        "usage": "train",
        "scene_tags": ["day", "vehicle"],
        "source_page": "https://example.test/video",
    }
    clip.update(clip_overrides or {})
    source_config = root / "source.yaml"
    source_config.write_text(
        json.dumps(
            {
                "pack": {
                    "name": "public_video_v2",
                    "output_root": str(source_root),
                    "history_size": 3,
                    "future_steps": 2,
                    "confidence_threshold": 0.1,
                    "max_bbox_area_ratio": 1.0,
                    "min_track_age": 1,
                    "max_velocity_delta_norm": 0.0,
                },
                "clips": [clip],
            }
        ),
        encoding="utf-8",
    )
    derived_pack: dict[str, object] = {
        "name": "derived",
        "source_pack_config": str(source_config),
        "source_root": str(source_root),
        "output_root": str(output_root),
        "tracker_type": tracker_type,
        "byte_track_frame_rate": 30,
        "byte_track_buffer": 30,
    }
    if expected_tracker_contract is not _MISSING:
        derived_pack["expected_tracker_contract"] = expected_tracker_contract
    derived_config = root / "derived.yaml"
    derived_config.write_text(
        json.dumps({"derived_pack": derived_pack}),
        encoding="utf-8",
    )
    return derived_config, output_root


class BuildDerivedMotionPackTest(unittest.TestCase):
    def test_formal_pack_records_actual_contract_in_pack_and_each_clip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            actual = get_byte_track_contract()
            derived_config, _ = _write_pack_fixture(
                Path(tmp),
                expected_tracker_contract=actual,
            )

            manifest = build_derived_pack(derived_config)

            self.assertIn("tracker_contract", manifest["pack"])
            self.assertIn("tracker_contract", manifest["clips"][0])
            self.assertEqual(manifest["pack"]["tracker_contract"], actual)
            self.assertEqual(manifest["clips"][0]["tracker_contract"], actual)

    def test_formal_contract_requires_exact_key_set(self) -> None:
        actual = get_byte_track_contract()
        variants = {
            "missing": {key: value for key, value in actual.items() if key != "assignment_package"},
            "extra": {**actual, "unexpected": "value"},
        }
        for label, expected in variants.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                derived_config, output_root = _write_pack_fixture(
                    Path(tmp),
                    expected_tracker_contract=expected,
                )
                with self.assertRaisesRegex(ValueError, "key set"):
                    build_derived_pack(derived_config)
                self.assertFalse(output_root.exists())

    def test_formal_contract_rejects_equal_looking_value_with_different_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            expected = get_byte_track_contract()
            expected["byte_track_instance_scoped_ids"] = 1
            derived_config, output_root = _write_pack_fixture(
                Path(tmp),
                expected_tracker_contract=expected,
            )

            with self.assertRaisesRegex(ValueError, "type mismatch"):
                build_derived_pack(derived_config)
            self.assertFalse(output_root.exists())

    def test_formal_contract_rejects_exact_value_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            expected = get_byte_track_contract()
            expected["backend_package_version"] = "0.0.0"
            derived_config, output_root = _write_pack_fixture(
                Path(tmp),
                expected_tracker_contract=expected,
            )

            with self.assertRaisesRegex(ValueError, "value mismatch"):
                build_derived_pack(derived_config)
            self.assertFalse(output_root.exists())

    def test_formal_pack_requires_top_level_byte_track_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            derived_config, output_root = _write_pack_fixture(
                Path(tmp),
                expected_tracker_contract=get_byte_track_contract(),
                tracker_type="simple_iou",
            )

            with self.assertRaisesRegex(ValueError, "top-level tracker_type.*byte_track"):
                build_derived_pack(derived_config)
            self.assertFalse(output_root.exists())

    def test_formal_pack_rejects_any_clip_tracker_or_lifecycle_override_before_writes(self) -> None:
        overrides = {
            "expected_tracker_contract": get_byte_track_contract(),
            "tracker_contract": {"tracker_type": "byte_track"},
            "tracker_type": "byte_track",
            "byte_track_buffer": 30,
            "tracker_params": {"byte_track_buffer": 30},
            "tracker_parameters": {"byte_track_buffer": 30},
            "tracker_config": {"byte_track_buffer": 30},
            "byte_track": {"buffer": 30},
            "sort": {"max_age": 30},
            "center_fallback": {"distance": 0.0},
            "tracking": {"tracker_type": "byte_track"},
            "max_missed_frames": 6,
            "min_track_age": 1,
            "lifecycle": {"max_missed_frames": 6},
            "lifecycle_params": {"max_missed_frames": 6},
        }
        for key, value in overrides.items():
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                derived_config, output_root = _write_pack_fixture(
                    Path(tmp),
                    expected_tracker_contract=get_byte_track_contract(),
                    clip_overrides={key: value},
                )
                with (
                    patch.object(
                        build_pack_module,
                        "get_byte_track_contract",
                        side_effect=_SentinelCalled("contract resolved"),
                    ) as contract_probe,
                    patch.object(
                        build_pack_module,
                        "build_samples",
                        side_effect=_SentinelCalled("tracker constructed"),
                    ) as tracker_probe,
                    patch.object(
                        build_pack_module.Path,
                        "mkdir",
                        side_effect=_SentinelCalled("output write started"),
                    ) as write_probe,
                ):
                    try:
                        build_derived_pack(derived_config)
                    except _SentinelCalled as exc:
                        self.fail(f"override validation ran too late: {exc}")
                    except ValueError as exc:
                        self.assertRegex(str(exc), "clip.*override")
                    else:
                        self.fail("formal clip override must be rejected")
                contract_probe.assert_not_called()
                tracker_probe.assert_not_called()
                write_probe.assert_not_called()
                self.assertFalse(output_root.exists())

    def test_legacy_recipe_does_not_resolve_or_record_formal_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            derived_config, _ = _write_pack_fixture(Path(tmp))
            with patch.object(
                build_pack_module,
                "get_byte_track_contract",
                side_effect=AssertionError("legacy recipe must not resolve formal contract"),
                create=True,
            ):
                manifest = build_derived_pack(derived_config)

            self.assertNotIn("tracker_contract", manifest["pack"])
            self.assertNotIn("tracker_contract", manifest["clips"][0])

    def test_builds_versioned_byte_track_pack_without_mutating_source_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_root = root / "public_video_v2"
            output_root = root / "public_video_v2_bytetrack"
            session_id = "clip_train"
            source_frames = source_root / "clips" / session_id / "frames.jsonl"
            _write_frames(source_frames, session_id)
            (source_frames.parent / "source_note.txt").write_text(
                "source_page: https://example.test/video\nlicense: test-only\n",
                encoding="utf-8",
            )
            source_hash = _sha256(source_frames)

            source_config = root / "public_video_v2.yaml"
            source_config.write_text(
                json.dumps(
                    {
                        "pack": {
                            "name": "public_video_v2",
                            "output_root": str(source_root),
                            "history_size": 3,
                            "future_steps": 2,
                            "confidence_threshold": 0.1,
                            "max_bbox_area_ratio": 1.0,
                            "min_track_age": 1,
                            "max_velocity_delta_norm": 0.0,
                        },
                        "clips": [
                            {
                                "id": session_id,
                                "usage": "train",
                                "scene_tags": ["day", "vehicle"],
                                "source_page": "https://example.test/video",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            derived_config = root / "public_video_v2_bytetrack.yaml"
            derived_config.write_text(
                json.dumps(
                    {
                        "derived_pack": {
                            "name": "public_video_v2_bytetrack",
                            "source_pack_config": str(source_config),
                            "source_root": str(source_root),
                            "output_root": str(output_root),
                            "tracker_type": "byte_track",
                            "byte_track_frame_rate": 30,
                            "byte_track_buffer": 30,
                        }
                    }
                ),
                encoding="utf-8",
            )

            manifest = build_derived_pack(derived_config)

            target_frames = output_root / "clips" / session_id / "frames.jsonl"
            target_samples = output_root / "clips" / session_id / "motion_samples.jsonl"
            self.assertEqual(_sha256(source_frames), source_hash)
            self.assertEqual(_sha256(target_frames), source_hash)
            self.assertTrue(target_samples.is_file())
            with target_samples.open(encoding="utf-8") as fp:
                self.assertGreater(sum(1 for _ in fp), 0)
            self.assertTrue((output_root / "merged_motion_samples.jsonl").is_file())
            self.assertEqual(manifest["pack"]["tracker_type"], "byte_track")
            self.assertEqual(manifest["source_pack"]["config_sha256"], _sha256(source_config))
            self.assertEqual(manifest["clips"][0]["frames_sha256"], source_hash)
            self.assertEqual(manifest["clips"][0]["status"], "derived_from_frames")

    def test_rejects_in_place_rebuild_of_historical_source_pack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_config = root / "source.yaml"
            source_config.write_text(
                json.dumps({"pack": {"name": "source"}, "clips": [{"id": "clip"}]}),
                encoding="utf-8",
            )
            derived_config = root / "derived.yaml"
            derived_config.write_text(
                json.dumps(
                    {
                        "derived_pack": {
                            "source_pack_config": str(source_config),
                            "source_root": str(root / "same"),
                            "output_root": str(root / "same"),
                            "tracker_type": "byte_track",
                        }
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "must differ"):
                build_derived_pack(derived_config)


if __name__ == "__main__":
    unittest.main()
