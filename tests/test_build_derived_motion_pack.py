from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_derived_motion_pack import build_derived_pack
from src.data.structures import DetectionObservation, FrameDetections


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


class BuildDerivedMotionPackTest(unittest.TestCase):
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
