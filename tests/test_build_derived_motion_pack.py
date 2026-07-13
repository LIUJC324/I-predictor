from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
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


def _write_formal_pack_fixture(
    root: Path,
    *,
    clip_ids: tuple[str, ...] = ("clip_train",),
    target_name: str = "idsafe_v2",
) -> tuple[Path, Path, Path, Path]:
    packs_root = root / "packs"
    source_root = packs_root / "source"
    historical_root = packs_root / "historical_bytetrack"
    canonical_target = packs_root / target_name
    historical_root.mkdir(parents=True)
    clips: list[dict[str, object]] = []
    for index, session_id in enumerate(clip_ids):
        _write_frames(source_root / "clips" / session_id / "frames.jsonl", session_id)
        clips.append(
            {
                "id": session_id,
                "usage": "train" if index == 0 else "val",
                "scene_tags": ["vehicle", f"scene_{index}"],
                "source_page": f"https://example.test/{session_id}",
            }
        )
    source_config = root / "source.yaml"
    source_config.write_text(
        json.dumps(
            {
                "pack": {
                    "name": "source",
                    "output_root": str(source_root),
                    "history_size": 3,
                    "future_steps": 2,
                    "confidence_threshold": 0.1,
                    "max_bbox_area_ratio": 1.0,
                    "min_track_age": 1,
                    "max_velocity_delta_norm": 0.0,
                },
                "clips": clips,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    derived_config = root / "formal.yaml"
    derived_config.write_text(
        json.dumps(
            {
                "derived_pack": {
                    "name": target_name,
                    "manifest_schema_version": 2,
                    "logical_root": target_name,
                    "source_pack_config": str(source_config),
                    "source_root": str(source_root),
                    "canonical_target": str(canonical_target),
                    "historical_canonical_roots": [
                        str(source_root),
                        str(historical_root),
                    ],
                    "tracker_type": "byte_track",
                    "expected_tracker_contract": get_byte_track_contract(),
                    "byte_track_frame_rate": 30,
                    "byte_track_high_threshold": 0.25,
                    "byte_track_low_threshold": 0.10,
                    "byte_track_new_track_threshold": 0.25,
                    "byte_track_buffer": 30,
                    "byte_track_match_threshold": 0.80,
                    "byte_track_fuse_score": True,
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return derived_config, source_config, source_root, canonical_target


def _tree_state(root: Path) -> dict[str, tuple[str, int]]:
    state = {
        path.relative_to(root).as_posix(): (
            "dir" if path.is_dir() else _sha256(path),
            path.stat().st_mtime_ns,
        )
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix())
    }
    state["."] = ("dir", root.stat().st_mtime_ns)
    return state


def _assert_canonical_json_bytes(test: unittest.TestCase, path: Path) -> object:
    raw = path.read_bytes()
    test.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
    test.assertNotIn(b"\r", raw)
    payload = json.loads(raw)
    expected = (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )
    test.assertEqual(raw, expected)
    return payload


def _assert_canonical_jsonl_bytes(test: unittest.TestCase, path: Path) -> list[object]:
    raw = path.read_bytes()
    test.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
    test.assertNotIn(b"\r", raw)
    rows = [json.loads(line) for line in raw.splitlines() if line]
    expected_lines = [
        json.dumps(
            row,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        for row in rows
    ]
    test.assertEqual(raw, b"\n".join(expected_lines) + (b"\n" if expected_lines else b""))
    return rows


def _make_directory_link(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
        return
    except OSError as symlink_error:
        completed = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise unittest.SkipTest(
                f"symlink/junction creation unavailable: {symlink_error}; {completed.stderr}"
            )


def _remove_directory_link(link: Path) -> None:
    if not os.path.lexists(link):
        return
    if link.is_symlink():
        link.unlink()
    else:
        os.rmdir(link)


class BuildDerivedMotionPackTest(unittest.TestCase):
    def test_frame_sort_requires_exact_nonempty_unpadded_string_session_id(self) -> None:
        valid = {
            "session_id": "session",
            "frame_index": 0,
            "frame_timestamp": 0.0,
        }
        invalid_values = {
            "missing": _MISSING,
            "bool": True,
            "number": 1,
            "empty": "",
            "blank": "   ",
            "leading_whitespace": " session",
            "trailing_whitespace": "session ",
        }
        for label, value in invalid_values.items():
            row = dict(valid)
            if value is _MISSING:
                row.pop("session_id")
            else:
                row["session_id"] = value
            with self.subTest(label=label), self.assertRaisesRegex(
                (TypeError, ValueError),
                "session_id",
            ):
                build_pack_module._frame_sort_key(row)

    def test_frame_sort_requires_nonnegative_exact_integer_frame_index(self) -> None:
        valid = {
            "session_id": "session",
            "frame_index": 0,
            "frame_timestamp": 0.0,
        }
        invalid_values = {
            "missing": _MISSING,
            "bool": True,
            "string": "0",
            "float": 0.0,
            "negative": -1,
        }
        for label, value in invalid_values.items():
            row = dict(valid)
            if value is _MISSING:
                row.pop("frame_index")
            else:
                row["frame_index"] = value
            with self.subTest(label=label), self.assertRaisesRegex(
                (TypeError, ValueError),
                "frame_index",
            ):
                build_pack_module._frame_sort_key(row)

    def test_frame_sort_requires_nonnegative_finite_exact_numeric_timestamp(self) -> None:
        valid = {
            "session_id": "session",
            "frame_index": 0,
            "frame_timestamp": 0.0,
        }
        self.assertEqual(build_pack_module._frame_sort_key(valid)[2], 0.0)
        integer_timestamp = {**valid, "frame_timestamp": 1}
        self.assertEqual(build_pack_module._frame_sort_key(integer_timestamp)[2], 1)

        invalid_values = {
            "missing": _MISSING,
            "bool": True,
            "string": "0.0",
            "none": None,
            "negative": -0.1,
            "nan": float("nan"),
            "positive_infinity": float("inf"),
            "negative_infinity": float("-inf"),
        }
        for label, value in invalid_values.items():
            row = dict(valid)
            if value is _MISSING:
                row.pop("frame_timestamp")
            else:
                row["frame_timestamp"] = value
            with self.subTest(label=label), self.assertRaisesRegex(
                (TypeError, ValueError),
                "frame_timestamp",
            ):
                build_pack_module._frame_sort_key(row)

    def test_frame_and_sample_session_closure_uses_exact_uncoerced_identity(self) -> None:
        invalid_values = (1, True, None, " session", "session ", "other")
        for label in ("frame", "sample"):
            with self.subTest(label=label, value="valid"):
                build_pack_module._require_exact_session_closure(
                    [{"session_id": "session"}],
                    "session",
                    label=label,
                )
            for value in invalid_values:
                with self.subTest(label=label, value=value), self.assertRaisesRegex(
                    ValueError,
                    f"{label} session mismatch",
                ):
                    build_pack_module._require_exact_session_closure(
                        [{"session_id": value}],
                        "session",
                        label=label,
                    )

    def test_sample_sort_uses_numeric_target_frame_then_numeric_track_and_fails_closed(self) -> None:
        rows = [
            {
                "session_id": "session",
                "sample_id": "a_frame_10",
                "track_id": 1,
                "history": [{"frame_index": 10}],
            },
            {
                "session_id": "session",
                "sample_id": "z_frame_2_track_10",
                "track_id": 10,
                "history": [{"frame_index": 2}],
            },
            {
                "session_id": "session",
                "sample_id": "y_frame_2_track_2",
                "track_id": 2,
                "history": [{"frame_index": 2}],
            },
        ]
        encoded = build_pack_module._canonical_jsonl_bytes(
            rows,
            sort_key=build_pack_module._sample_sort_key,
        )
        ordered = [json.loads(line)["sample_id"] for line in encoded.splitlines()]
        self.assertEqual(
            ordered,
            ["y_frame_2_track_2", "z_frame_2_track_10", "a_frame_10"],
        )

        valid = rows[0]
        invalid_rows = {
            "missing_history": {key: value for key, value in valid.items() if key != "history"},
            "empty_history": {**valid, "history": []},
            "history_not_list": {**valid, "history": {}},
            "last_history_not_object": {**valid, "history": [1]},
            "frame_string": {**valid, "history": [{"frame_index": "10"}]},
            "frame_bool": {**valid, "history": [{"frame_index": True}]},
            "track_string": {**valid, "track_id": "1"},
            "track_bool": {**valid, "track_id": True},
        }
        for label, row in invalid_rows.items():
            with self.subTest(label=label), self.assertRaisesRegex(
                (TypeError, ValueError),
                "history|frame_index|track_id",
            ):
                build_pack_module._sample_sort_key(row)

    def test_jsonl_reader_preserves_unicode_line_separators_and_roundtrips(self) -> None:
        row = {
            "session_id": "session",
            "metadata": "next\u0085line\u2028paragraph\u2029end",
        }
        encoded = build_pack_module._canonical_jsonl_bytes(
            [row],
            sort_key=lambda _row: (),
        )

        self.assertEqual(encoded.count(b"\n"), 1)
        decoded = build_pack_module._read_jsonl_rows_from_bytes(
            encoded,
            Path("unicode-separators.jsonl"),
        )
        self.assertEqual(decoded, [row])
        self.assertEqual(
            build_pack_module._read_jsonl_rows_from_bytes(
                encoded[:-1] + b"\r\n",
                Path("unicode-separators-crlf.jsonl"),
            ),
            [row],
        )
        self.assertEqual(
            build_pack_module._canonical_jsonl_bytes(
                decoded,
                sort_key=lambda _row: (),
            ),
            encoded,
        )

    def test_jsonl_reader_accepts_ascii_cr_only_record_delimiters(self) -> None:
        rows = [
            {"session_id": "session", "frame_index": 0},
            {"session_id": "session", "frame_index": 1},
        ]
        encoded = build_pack_module._canonical_jsonl_bytes(
            rows,
            sort_key=lambda row: (row["frame_index"],),
        )

        self.assertEqual(
            build_pack_module._read_jsonl_rows_from_bytes(
                encoded.replace(b"\n", b"\r"),
                Path("cr-only.jsonl"),
            ),
            rows,
        )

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

    def test_repository_idsafe_v2_recipe_is_exact_and_copies_historical_lifecycle(self) -> None:
        import yaml

        recipe_path = Path("configs/public_video_v2_bytetrack_idsafe_v2.yaml")
        recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))["derived_pack"]
        historical = yaml.safe_load(
            Path("configs/public_video_v2_bytetrack.yaml").read_text(encoding="utf-8")
        )["derived_pack"]
        self.assertEqual(recipe["manifest_schema_version"], 2)
        self.assertEqual(recipe["logical_root"], "public_video_v2_bytetrack_idsafe_v2")
        self.assertEqual(
            recipe["canonical_target"],
            "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2",
        )
        self.assertEqual(
            recipe["historical_canonical_roots"],
            [
                "datasets/motion_samples/public_video_v2",
                "datasets/motion_samples/public_video_v2_bytetrack",
            ],
        )
        self.assertEqual(recipe["expected_tracker_contract"], get_byte_track_contract())
        lifecycle_keys = sorted(key for key in historical if key.startswith("byte_track_"))
        self.assertTrue(lifecycle_keys)
        self.assertEqual(
            {key: recipe[key] for key in lifecycle_keys},
            {key: historical[key] for key in lifecycle_keys},
        )

    def test_formal_object_inventory_record_is_self_describing_and_stat_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frames.jsonl"
            path.write_bytes(b'{"frame_index":0}\n')
            record = build_pack_module._object_record(
                "clips/clip/frames.jsonl",
                path,
                rows=1,
                schema="frame_detections_jsonl_v1",
            )
            self.assertEqual(
                set(record),
                {"logical_path", "sha256", "size_bytes", "row_count", "schema"},
            )
            self.assertEqual(record["logical_path"], "clips/clip/frames.jsonl")
            self.assertEqual(record["sha256"], _sha256(path))
            self.assertEqual(record["size_bytes"], path.stat().st_size)
            self.assertEqual(record["row_count"], 1)
            self.assertEqual(record["schema"], "frame_detections_jsonl_v1")
            for unsafe in (r"C:\host\frames.jsonl", "../frames.jsonl", "/frames.jsonl"):
                with self.subTest(unsafe=unsafe), self.assertRaisesRegex(ValueError, "logical|relative"):
                    build_pack_module._object_record(
                        unsafe,
                        path,
                        rows=1,
                        schema="frame_detections_jsonl_v1",
                    )

    def test_formal_manifest_uses_exact_portable_recipe_and_source_config_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config, source_config, _, target = _write_formal_pack_fixture(Path(tmp))
            build_derived_pack(config)
            manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
            expected_keys = {"logical_path", "sha256", "size_bytes", "row_count", "schema"}
            self.assertNotIn("recipe_sha256", manifest)
            self.assertEqual(set(manifest["recipe"]), expected_keys)
            self.assertEqual(manifest["recipe"]["logical_path"], config.name)
            self.assertEqual(manifest["recipe"]["sha256"], _sha256(config))
            self.assertEqual(manifest["recipe"]["size_bytes"], config.stat().st_size)
            self.assertEqual(manifest["recipe"]["row_count"], 1)
            self.assertEqual(manifest["recipe"]["schema"], "derived_pack_recipe_yaml_v1")
            self.assertEqual(set(manifest["source_pack"]), {"name", "config"})
            self.assertEqual(set(manifest["source_pack"]["config"]), expected_keys)
            self.assertEqual(manifest["source_pack"]["config"]["logical_path"], source_config.name)
            self.assertEqual(manifest["source_pack"]["config"]["sha256"], _sha256(source_config))
            self.assertEqual(
                manifest["source_pack"]["config"]["schema"],
                "source_pack_config_yaml_v1",
            )

        official = build_pack_module._logical_input_record(
            Path("configs/public_video_v2_bytetrack_idsafe_v2.yaml").resolve(),
            schema="derived_pack_recipe_yaml_v1",
        )
        self.assertEqual(
            official["logical_path"],
            "configs/public_video_v2_bytetrack_idsafe_v2.yaml",
        )

    def test_cli_modes_are_mutually_exclusive_and_verify_existing_is_supported(self) -> None:
        with patch.object(
            build_pack_module.sys,
            "argv",
            ["build_derived_motion_pack.py", "--config", "formal.yaml", "--verify-existing"],
        ):
            args = build_pack_module.parse_args()
        self.assertTrue(args.verify_existing)
        self.assertFalse(args.dry_run)

        with patch.object(
            build_pack_module.sys,
            "argv",
            [
                "build_derived_motion_pack.py",
                "--config",
                "formal.yaml",
                "--dry-run",
                "--verify-existing",
            ],
        ), self.assertRaises(SystemExit):
            build_pack_module.parse_args()

    def test_formal_build_and_dry_run_refuse_existing_target_before_contract_or_write(self) -> None:
        for dry_run in (False, True):
            with self.subTest(dry_run=dry_run), tempfile.TemporaryDirectory() as tmp:
                config, _, _, target = _write_formal_pack_fixture(Path(tmp))
                target.mkdir()
                with (
                    patch.object(
                        build_pack_module,
                        "get_byte_track_contract",
                        side_effect=_SentinelCalled("contract"),
                    ) as contract_probe,
                    patch.object(
                        build_pack_module,
                        "build_samples",
                        side_effect=_SentinelCalled("tracker"),
                    ) as tracker_probe,
                    patch.object(
                        build_pack_module.Path,
                        "mkdir",
                        side_effect=_SentinelCalled("write"),
                    ) as write_probe,
                ):
                    try:
                        build_derived_pack(config, dry_run=dry_run)
                    except _SentinelCalled as exc:
                        self.fail(f"preflight ran too late: {exc}")
                    except (FileExistsError, ValueError) as exc:
                        self.assertRegex(str(exc), "canonical target.*exists")
                    else:
                        self.fail("existing formal target must be refused")
                contract_probe.assert_not_called()
                tracker_probe.assert_not_called()
                write_probe.assert_not_called()

    def test_verify_existing_requires_target_and_never_treats_missing_as_build_permission(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config, _, _, target = _write_formal_pack_fixture(Path(tmp))
            with (
                patch.object(
                    build_pack_module,
                    "get_byte_track_contract",
                    side_effect=_SentinelCalled("contract"),
                ) as contract_probe,
                patch.object(
                    build_pack_module,
                    "build_samples",
                    side_effect=_SentinelCalled("tracker"),
                ) as tracker_probe,
            ):
                with self.assertRaisesRegex(FileNotFoundError, "canonical target.*missing"):
                    build_derived_pack(config, verify_existing=True)
            contract_probe.assert_not_called()
            tracker_probe.assert_not_called()
            self.assertFalse(target.exists())

    def test_formal_dry_run_is_read_only_and_does_not_construct_tracker_or_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, _, _, target = _write_formal_pack_fixture(root)
            before = _tree_state(root)
            with (
                patch.object(
                    build_pack_module,
                    "build_samples",
                    side_effect=_SentinelCalled("tracker"),
                ) as tracker_probe,
                patch.object(
                    build_pack_module,
                    "_summarize_formal_track_diagnostics",
                    side_effect=_SentinelCalled("diagnostics tracker"),
                ) as diagnostics_probe,
                patch.object(
                    build_pack_module,
                    "_create_owned_staging",
                    side_effect=_SentinelCalled("staging"),
                ) as staging_probe,
            ):
                plan = build_derived_pack(config, dry_run=True)
            tracker_probe.assert_not_called()
            diagnostics_probe.assert_not_called()
            staging_probe.assert_not_called()
            self.assertTrue(plan["dry_run"])
            self.assertEqual(plan["logical_root"], "idsafe_v2")
            self.assertIn(f".{target.name}.staging-<uuid>", plan["staging_pattern"])
            self.assertFalse(target.exists())
            self.assertEqual(_tree_state(root), before)

    def test_formal_preflight_rejects_collisions_unc_and_unresolvable_roots_before_contract(self) -> None:
        cases = ("equal", "descendant", "ancestor", "unc", "missing_parent", "missing_historical")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config, _, source, target = _write_formal_pack_fixture(root)
                payload = json.loads(config.read_text(encoding="utf-8"))
                derived = payload["derived_pack"]
                if case == "equal":
                    derived["canonical_target"] = str(source)
                elif case == "descendant":
                    derived["canonical_target"] = str(source / "new_child")
                elif case == "ancestor":
                    derived["canonical_target"] = str(source.parent)
                elif case == "unc":
                    derived["canonical_target"] = r"\\server\share\idsafe_v2"
                elif case == "missing_parent":
                    derived["canonical_target"] = str(root / "missing" / "idsafe_v2")
                else:
                    derived["historical_canonical_roots"].append(str(root / "missing_history"))
                config.write_text(json.dumps(payload), encoding="utf-8")
                with patch.object(
                    build_pack_module,
                    "get_byte_track_contract",
                    side_effect=_SentinelCalled("contract"),
                ) as contract_probe:
                    try:
                        build_derived_pack(config, dry_run=True)
                    except _SentinelCalled:
                        self.fail("path preflight must precede tracker contract resolution")
                    except (FileNotFoundError, ValueError) as exc:
                        self.assertRegex(str(exc), "collision|UNC|parent|historical")
                    else:
                        self.fail(f"unsafe path case {case} must fail")
                contract_probe.assert_not_called()
                self.assertFalse(target.exists())

    def test_formal_source_clip_metadata_is_strictly_validated_before_contract_or_staging(self) -> None:
        mutations = {
            "usage_bool": lambda clips: clips[0].__setitem__("usage", True),
            "usage_unknown": lambda clips: clips[0].__setitem__("usage", "holdout"),
            "usage_missing": lambda clips: clips[0].pop("usage"),
            "scene_tags_string": lambda clips: clips[0].__setitem__("scene_tags", "vehicle"),
            "scene_tag_bool": lambda clips: clips[0].__setitem__("scene_tags", [True]),
            "scene_tags_missing": lambda clips: clips[0].pop("scene_tags"),
            "session_bool": lambda clips: clips[0].__setitem__("id", True),
            "session_empty": lambda clips: clips[0].__setitem__("id", ""),
            "session_whitespace": lambda clips: clips[0].__setitem__("id", " clip_a "),
            "session_path": lambda clips: clips[0].__setitem__("id", "bad/session"),
            "session_mismatch": lambda clips: clips[0].__setitem__("session_id", "other"),
            "duplicate_session": lambda clips: clips.append(dict(clips[0])),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                config, source_config, _, target = _write_formal_pack_fixture(Path(tmp))
                source_payload = json.loads(source_config.read_text(encoding="utf-8"))
                mutate(source_payload["clips"])
                source_config.write_text(json.dumps(source_payload), encoding="utf-8")
                with (
                    patch.object(
                        build_pack_module,
                        "get_byte_track_contract",
                        side_effect=_SentinelCalled("contract"),
                    ) as contract_probe,
                    patch.object(
                        build_pack_module,
                        "_create_owned_staging",
                        side_effect=_SentinelCalled("staging"),
                    ) as staging_probe,
                    patch.object(
                        build_pack_module,
                        "_summarize_formal_track_diagnostics",
                        side_effect=_SentinelCalled("statistics"),
                    ) as statistics_probe,
                ):
                    try:
                        build_derived_pack(config)
                    except _SentinelCalled as exc:
                        self.fail(f"clip metadata validation ran too late: {exc}")
                    except (TypeError, ValueError) as exc:
                        self.assertRegex(str(exc), "usage|scene_tags|session")
                    else:
                        self.fail(f"invalid formal clip metadata accepted: {label}")
                contract_probe.assert_not_called()
                staging_probe.assert_not_called()
                statistics_probe.assert_not_called()
                self.assertFalse(target.exists())

    def test_formal_build_rejects_source_frame_session_mismatch_before_artifact_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config, _, source_root, target = _write_formal_pack_fixture(Path(tmp))
            source_frames = source_root / "clips" / "clip_train" / "frames.jsonl"
            rows = [json.loads(line) for line in source_frames.read_bytes().splitlines() if line]
            rows[0]["session_id"] = "other_session"
            source_frames.write_bytes(
                b"".join(
                    json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n"
                    for row in rows
                )
            )

            with (
                patch.object(
                    build_pack_module,
                    "_write_canonical_jsonl",
                    side_effect=_SentinelCalled("artifact write"),
                ) as write_probe,
                patch.object(
                    build_pack_module,
                    "_build_samples_for_formal_clip",
                    side_effect=_SentinelCalled("tracker"),
                ) as tracker_probe,
            ):
                with self.assertRaisesRegex(ValueError, "frame session mismatch"):
                    build_derived_pack(config)

            write_probe.assert_not_called()
            tracker_probe.assert_not_called()
            self.assertFalse(target.exists())
            self.assertEqual(list(target.parent.glob(f".{target.name}.staging-*")), [])

    def test_formal_build_rejects_generated_sample_session_mismatch_before_publication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config, _, _, target = _write_formal_pack_fixture(Path(tmp))
            original_write = build_pack_module._write_canonical_jsonl

            def fail_on_sample_write(path: Path, *args: object, **kwargs: object) -> int:
                if Path(path).name == "motion_samples.jsonl":
                    raise _SentinelCalled("sample artifact write")
                return original_write(path, *args, **kwargs)

            with (
                patch.object(
                    build_pack_module,
                    "_build_samples_for_formal_clip",
                    return_value=([], [{"session_id": "other_session"}]),
                ),
                patch.object(
                    build_pack_module,
                    "_write_canonical_jsonl",
                    side_effect=fail_on_sample_write,
                ) as write_probe,
            ):
                with self.assertRaisesRegex(ValueError, "sample session mismatch"):
                    build_derived_pack(config)

            self.assertGreaterEqual(write_probe.call_count, 1)
            self.assertFalse(target.exists())
            self.assertEqual(list(target.parent.glob(f".{target.name}.staging-*")), [])

    def test_formal_rejects_yaml_changed_between_parse_and_first_snapshot(self) -> None:
        for changed_input in ("recipe", "source_config"):
            with self.subTest(changed_input=changed_input), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config, source_config, _, target = _write_formal_pack_fixture(root)
                victim = config if changed_input == "recipe" else source_config
                original_capture = build_pack_module._capture_input_snapshot

                def mutate_then_capture(*args: object, **kwargs: object) -> object:
                    victim.write_bytes(victim.read_bytes() + b"\n# parse-snapshot-race\n")
                    return original_capture(*args, **kwargs)

                with patch.object(
                    build_pack_module,
                    "_capture_input_snapshot",
                    side_effect=mutate_then_capture,
                ):
                    with self.assertRaisesRegex(RuntimeError, "changed|snapshot|parsed"):
                        build_derived_pack(config)

                self.assertFalse(target.exists())
                self.assertEqual(
                    list(target.parent.glob(f".{target.name}.staging-*")),
                    [],
                )

    def test_formal_rejects_frozen_frame_aba_between_snapshot_and_derivation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, _, source_root, target = _write_formal_pack_fixture(root)
            source_frames = source_root / "clips" / "clip_train" / "frames.jsonl"
            original_bytes = source_frames.read_bytes()
            changed_rows = [json.loads(line) for line in original_bytes.splitlines() if line]
            changed_rows[0]["model_version"] = "aba_tampered_detector"
            changed_bytes = b"".join(
                json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n"
                for row in changed_rows
            )
            original_read_bytes = Path.read_bytes
            original_read_rows = build_pack_module._read_jsonl_rows
            served_changed_snapshot = False

            def aba_read_bytes(path: Path) -> bytes:
                nonlocal served_changed_snapshot
                if Path(path) == source_frames and not served_changed_snapshot:
                    served_changed_snapshot = True
                    return changed_bytes
                return original_read_bytes(path)

            def aba_read_rows(path: Path) -> list[dict[str, object]]:
                if Path(path) != source_frames:
                    return original_read_rows(path)
                source_frames.write_bytes(changed_bytes)
                try:
                    return original_read_rows(path)
                finally:
                    source_frames.write_bytes(original_bytes)

            with (
                patch.object(build_pack_module.Path, "read_bytes", new=aba_read_bytes),
                patch.object(build_pack_module, "_read_jsonl_rows", side_effect=aba_read_rows),
            ):
                with self.assertRaisesRegex(RuntimeError, "changed|snapshot|frozen"):
                    build_derived_pack(config)

            self.assertEqual(source_frames.read_bytes(), original_bytes)
            self.assertFalse(target.exists())
            self.assertEqual(
                list(target.parent.glob(f".{target.name}.staging-*")),
                [],
            )

    def test_verify_rejects_recipe_source_config_or_frames_changed_before_return(self) -> None:
        for changed_input in ("recipe", "source_config", "frames"):
            with self.subTest(changed_input=changed_input), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config, source_config, source_root, target = _write_formal_pack_fixture(root)
                build_derived_pack(config)
                victim = {
                    "recipe": config,
                    "source_config": source_config,
                    "frames": source_root / "clips" / "clip_train" / "frames.jsonl",
                }[changed_input]
                original_scan = build_pack_module._scan_pack_tree_without_following_links

                def mutate_after_final_tree_scan(path: Path) -> tuple[set[str], set[str]]:
                    result = original_scan(path)
                    victim.write_bytes(victim.read_bytes() + b"\n")
                    return result

                with patch.object(
                    build_pack_module,
                    "_scan_pack_tree_without_following_links",
                    side_effect=mutate_after_final_tree_scan,
                ):
                    with self.assertRaisesRegex(RuntimeError, "changed|snapshot|frozen"):
                        build_derived_pack(config, verify_existing=True)

                self.assertTrue(target.is_dir())
                self.assertEqual(
                    list(target.parent.glob(f".{target.name}.staging-*")),
                    [],
                )

    def test_formal_preflight_resolves_symlink_alias_before_accepting_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, _, source, _ = _write_formal_pack_fixture(root)
            alias = source.parent / "source_alias"
            junction_created = False
            try:
                alias.symlink_to(source, target_is_directory=True)
            except OSError as exc:
                completed = subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(alias), str(source)],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if completed.returncode != 0:
                    self.skipTest(
                        f"symlink/junction creation unavailable: {exc}; {completed.stderr}"
                    )
                junction_created = True
            try:
                payload = json.loads(config.read_text(encoding="utf-8"))
                payload["derived_pack"]["canonical_target"] = str(alias)
                config.write_text(json.dumps(payload), encoding="utf-8")
                with patch.object(
                    build_pack_module,
                    "get_byte_track_contract",
                    side_effect=_SentinelCalled("contract"),
                ) as contract_probe:
                    with self.assertRaisesRegex(ValueError, "collision|link|reparse"):
                        build_derived_pack(config, dry_run=True)
                contract_probe.assert_not_called()
            finally:
                if junction_created and alias.exists():
                    os.rmdir(alias)

    def test_formal_build_publishes_canonical_schema_v2_with_external_manifest_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, source_config, source, target = _write_formal_pack_fixture(
                root,
                clip_ids=("clip_z", "clip_a"),
            )
            protected_before = {
                "source_config": source_config.read_bytes(),
                "source": _tree_state(source),
                "historical": _tree_state(source.parent / "historical_bytetrack"),
            }
            raw_source_hashes = {
                session: _sha256(source / "clips" / session / "frames.jsonl")
                for session in ("clip_z", "clip_a")
            }

            with (
                patch.object(
                    build_pack_module.shutil,
                    "move",
                    side_effect=AssertionError("formal publication must not use shutil.move"),
                ) as move_probe,
                patch.object(
                    build_pack_module.os,
                    "replace",
                    side_effect=AssertionError("formal publication must not use os.replace"),
                ) as replace_probe,
            ):
                result = build_derived_pack(config)

            move_probe.assert_not_called()
            replace_probe.assert_not_called()
            self.assertEqual(result["schema_version"], 2)
            manifest = _assert_canonical_json_bytes(self, target / "manifest.json")
            envelope = _assert_canonical_json_bytes(self, target / "build_envelope.json")
            self.assertEqual(envelope["manifest"]["logical_path"], "manifest.json")
            self.assertEqual(envelope["manifest"]["sha256"], _sha256(target / "manifest.json"))
            self.assertNotIn("manifest_sha256", manifest)
            forbidden_keys = {"generated_at", "run_id", "host", "dry_run"}
            self.assertTrue(forbidden_keys.isdisjoint(manifest))
            self.assertEqual(manifest["logical_root"], "idsafe_v2")
            self.assertEqual(manifest["recipe"]["sha256"], _sha256(config))
            self.assertEqual(manifest["source_pack"]["config"]["sha256"], _sha256(source_config))
            self.assertEqual(manifest["tracker_contract"], get_byte_track_contract())
            self.assertEqual(
                [clip["session_id"] for clip in manifest["clips"]],
                ["clip_a", "clip_z"],
            )
            merged_rows = _assert_canonical_jsonl_bytes(
                self,
                target / manifest["merged_samples"]["logical_path"],
            )
            self.assertEqual(manifest["merged_samples"]["row_count"], len(merged_rows))
            self.assertEqual(
                manifest["merged_samples"]["sha256"],
                _sha256(target / manifest["merged_samples"]["logical_path"]),
            )
            manifest_text = json.dumps(manifest, ensure_ascii=False)
            self.assertNotIn(str(source), manifest_text)
            self.assertNotIn(str(target), manifest_text)
            self.assertNotIn(".staging-", manifest_text)
            self.assertNotIn("\\", manifest_text)
            for clip in manifest["clips"]:
                session_id = clip["session_id"]
                self.assertEqual(
                    set(clip["source_frames"]),
                    {"logical_path", "sha256", "size_bytes", "row_count", "schema"},
                )
                self.assertEqual(clip["source_frames"]["sha256"], raw_source_hashes[session_id])
                self.assertEqual(clip["tracker_contract"], get_byte_track_contract())
                for key in ("frames", "motion_samples", "track_diagnostics"):
                    record = clip[key]
                    self.assertEqual(
                        set(record),
                        {"logical_path", "sha256", "size_bytes", "row_count", "schema"},
                    )
                    object_path = target / record["logical_path"]
                    self.assertFalse(Path(record["logical_path"]).is_absolute())
                    self.assertNotIn("\\", record["logical_path"])
                    self.assertEqual(record["sha256"], _sha256(object_path))
                    self.assertEqual(record["size_bytes"], object_path.stat().st_size)
                frame_rows = _assert_canonical_jsonl_bytes(self, target / clip["frames"]["logical_path"])
                sample_rows = _assert_canonical_jsonl_bytes(
                    self,
                    target / clip["motion_samples"]["logical_path"],
                )
                _assert_canonical_json_bytes(self, target / clip["track_diagnostics"]["logical_path"])
                self.assertEqual(clip["frames"]["row_count"], len(frame_rows))
                self.assertEqual(clip["motion_samples"]["row_count"], len(sample_rows))
                self.assertEqual(clip["track_diagnostics"]["row_count"], 1)
            self.assertEqual(source_config.read_bytes(), protected_before["source_config"])
            self.assertEqual(_tree_state(source), protected_before["source"])
            self.assertEqual(
                _tree_state(source.parent / "historical_bytetrack"),
                protected_before["historical"],
            )

    def test_formal_verify_existing_is_read_only_and_detects_noncanonical_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, _, _, target = _write_formal_pack_fixture(root)
            build_derived_pack(config)
            before = _tree_state(root)
            with (
                patch.object(
                    build_pack_module,
                    "build_samples",
                    side_effect=_SentinelCalled("tracker"),
                ) as tracker_probe,
                patch.object(
                    build_pack_module,
                    "_create_owned_staging",
                    side_effect=_SentinelCalled("staging"),
                    create=True,
                ) as staging_probe,
            ):
                verified = build_derived_pack(config, verify_existing=True)
            tracker_probe.assert_not_called()
            staging_probe.assert_not_called()
            self.assertTrue(verified["verified_existing"])
            self.assertEqual(_tree_state(root), before)

            manifest_path = target / "manifest.json"
            manifest_path.write_bytes(manifest_path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "canonical"):
                build_derived_pack(config, verify_existing=True)

    def test_verify_rejects_extra_directories_and_any_link_or_reparse_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config, _, _, target = _write_formal_pack_fixture(Path(tmp))
            build_derived_pack(config)
            (target / "extra_empty_directory").mkdir()
            with self.assertRaisesRegex(ValueError, "tree|directory|entry"):
                build_derived_pack(config, verify_existing=True)

        for broken in (False, True):
            with self.subTest(broken=broken), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config, _, _, target = _write_formal_pack_fixture(root)
                build_derived_pack(config)
                external = root / "external_directory"
                external.mkdir()
                link = target / "unexpected_link"
                _make_directory_link(link, external)
                if broken:
                    external.rmdir()
                try:
                    with self.assertRaisesRegex(ValueError, "link|reparse|entry|tree"):
                        build_derived_pack(config, verify_existing=True)
                finally:
                    _remove_directory_link(link)

    def test_broken_canonical_target_link_fails_before_contract_and_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, _, _, target = _write_formal_pack_fixture(root)
            external = root / "external_target"
            external.mkdir()
            _make_directory_link(target, external)
            external.rmdir()
            try:
                with (
                    patch.object(
                        build_pack_module,
                        "get_byte_track_contract",
                        side_effect=_SentinelCalled("contract"),
                    ) as contract_probe,
                    patch.object(
                        build_pack_module,
                        "_create_owned_staging",
                        side_effect=_SentinelCalled("staging"),
                    ) as staging_probe,
                ):
                    with self.assertRaises((FileNotFoundError, ValueError)):
                        build_derived_pack(config, dry_run=True)
                contract_probe.assert_not_called()
                staging_probe.assert_not_called()
            finally:
                _remove_directory_link(target)

    def test_formal_verify_existing_rejects_hash_count_usage_contract_and_path_tampering(self) -> None:
        mutations = {
            "hash": lambda manifest: manifest["clips"][0]["frames"].__setitem__("sha256", "0" * 64),
            "count": lambda manifest: manifest["clips"][0]["frames"].__setitem__("row_count", 999),
            "size": lambda manifest: manifest["clips"][0]["frames"].__setitem__("size_bytes", 999),
            "schema": lambda manifest: manifest["clips"][0]["frames"].__setitem__("schema", "wrong_v0"),
            "source_inventory": lambda manifest: manifest["clips"][0]["source_frames"].__setitem__(
                "sha256", "0" * 64
            ),
            "usage": lambda manifest: manifest["clips"][0].__setitem__("usage", "test"),
            "contract": lambda manifest: manifest["tracker_contract"].__setitem__(
                "backend_package_version", "0.0.0"
            ),
            "path": lambda manifest: manifest["clips"][0]["frames"].__setitem__(
                "logical_path", r"C:\host\frames.jsonl"
            ),
            "recipe_path": lambda manifest: manifest["recipe"].__setitem__(
                "logical_path", "wrong-recipe.yaml"
            ),
            "recipe_extra_key": lambda manifest: manifest["recipe"].__setitem__(
                "unexpected", "field"
            ),
            "source_config_hash": lambda manifest: manifest["source_pack"]["config"].__setitem__(
                "sha256", "0" * 64
            ),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                config, _, _, target = _write_formal_pack_fixture(Path(tmp))
                build_derived_pack(config)
                manifest_path = target / "manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                mutate(manifest)
                manifest_path.write_bytes(
                    json.dumps(
                        manifest,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    ).encode("utf-8")
                    + b"\n"
                )
                envelope_path = target / "build_envelope.json"
                envelope = json.loads(envelope_path.read_text(encoding="utf-8"))
                envelope["manifest"]["sha256"] = _sha256(manifest_path)
                envelope["manifest"]["size_bytes"] = manifest_path.stat().st_size
                envelope_path.write_bytes(
                    json.dumps(
                        envelope,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    ).encode("utf-8")
                    + b"\n"
                )
                with self.assertRaises((ValueError, FileNotFoundError)):
                    build_derived_pack(config, verify_existing=True)

    def test_verify_rejects_synchronized_published_frame_manifest_and_envelope_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config, _, _, target = _write_formal_pack_fixture(Path(tmp))
            build_derived_pack(config)
            manifest_path = target / "manifest.json"
            envelope_path = target / "build_envelope.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            clip = manifest["clips"][0]
            frames_path = target / clip["frames"]["logical_path"]
            frame_rows = [json.loads(line) for line in frames_path.read_bytes().splitlines()]
            frame_rows[0]["model_version"] = "tampered_detector"
            frames_path.write_bytes(
                build_pack_module._canonical_jsonl_bytes(
                    frame_rows,
                    sort_key=build_pack_module._frame_sort_key,
                )
            )
            clip["frames"]["sha256"] = _sha256(frames_path)
            clip["frames"]["size_bytes"] = frames_path.stat().st_size

            diagnostics_path = target / clip["track_diagnostics"]["logical_path"]
            diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
            diagnostics["object_lineage"]["frames"] = dict(clip["frames"])
            diagnostics_path.write_bytes(build_pack_module._canonical_json_bytes(diagnostics))
            clip["track_diagnostics"]["sha256"] = _sha256(diagnostics_path)
            clip["track_diagnostics"]["size_bytes"] = diagnostics_path.stat().st_size

            manifest_path.write_bytes(build_pack_module._canonical_json_bytes(manifest))
            envelope = json.loads(envelope_path.read_text(encoding="utf-8"))
            envelope["manifest"]["sha256"] = _sha256(manifest_path)
            envelope["manifest"]["size_bytes"] = manifest_path.stat().st_size
            envelope_path.write_bytes(build_pack_module._canonical_json_bytes(envelope))

            with self.assertRaisesRegex(ValueError, "frozen|canonical frames|source frames"):
                build_derived_pack(config, verify_existing=True)

    def test_verify_rejects_bool_for_every_integer_one_contract(self) -> None:
        mutations = {
            "envelope_schema": (
                "envelope",
                lambda payload: payload.__setitem__("schema_version", True),
            ),
            "envelope_manifest_row_count": (
                "envelope",
                lambda payload: payload["manifest"].__setitem__("row_count", True),
            ),
            "usage_count": (
                "manifest",
                lambda payload: payload["usage_counts"].__setitem__("train", True),
            ),
            "recipe_row_count": (
                "manifest",
                lambda payload: payload["recipe"].__setitem__("row_count", True),
            ),
            "source_config_row_count": (
                "manifest",
                lambda payload: payload["source_pack"]["config"].__setitem__(
                    "row_count", True
                ),
            ),
            "diagnostics_row_count": (
                "manifest",
                lambda payload: payload["clips"][0]["track_diagnostics"].__setitem__(
                    "row_count", True
                ),
            ),
        }
        for label, (location, mutate) in mutations.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                config, _, _, target = _write_formal_pack_fixture(Path(tmp))
                build_derived_pack(config)
                manifest_path = target / "manifest.json"
                envelope_path = target / "build_envelope.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                envelope = json.loads(envelope_path.read_text(encoding="utf-8"))
                mutate(manifest if location == "manifest" else envelope)
                if location == "manifest":
                    manifest_path.write_bytes(build_pack_module._canonical_json_bytes(manifest))
                    envelope["manifest"]["sha256"] = _sha256(manifest_path)
                    envelope["manifest"]["size_bytes"] = manifest_path.stat().st_size
                envelope_path.write_bytes(build_pack_module._canonical_json_bytes(envelope))

                with self.assertRaisesRegex(ValueError, "integer|count|identity"):
                    build_derived_pack(config, verify_existing=True)

    def test_recursive_portable_payload_guard_rejects_host_and_staging_paths(self) -> None:
        bad_values = (
            r"C:\host\file.json",
            r"\\server\share\file.json",
            "/home/user/file.json",
            r"clips\session\frames.jsonl",
            ".idsafe_v2.staging-deadbeef/clips",
        )
        for value in bad_values:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "portable|path"):
                build_pack_module._validate_portable_payload(
                    {"diagnostics": {"track_diagnostics": {"nested": value}}},
                    forbidden_physical_paths=(),
                )

    def test_recursive_portable_payload_guard_rejects_host_and_staging_paths_in_keys(self) -> None:
        bad_keys = (
            r"C:\host\file.json",
            "C:secret.json",
            "C:folder/file.json",
            r"\\server\share\file.json",
            "/home/user/file.json",
            "file:///C:/host/file.json",
            "file:///home/user/file.json",
            "error at /home/user/file.json",
            "prefix C:/host/file.json",
            ".idsafe_v2.staging-deadbeef/clips",
        )
        for nesting in ("top_level", "nested"):
            for key in bad_keys:
                payload = {key: "safe"} if nesting == "top_level" else {"outer": {key: "safe"}}
                with self.subTest(nesting=nesting, key=key), self.assertRaisesRegex(
                    ValueError,
                    "portable|path.*key|key.*path",
                ):
                    build_pack_module._validate_portable_payload(
                        payload,
                        forbidden_physical_paths=(),
                    )

    def test_recursive_portable_payload_guard_rejects_embedded_host_paths_in_values(self) -> None:
        bad_values = (
            "file:///C:/host/file.json",
            "file:///home/user/file.json",
            "error at /home/user/file.json",
            "prefix C:/host/file.json",
            "C:secret.json",
            "C:folder/file.json",
        )
        for value in bad_values:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "portable|path"):
                build_pack_module._validate_portable_payload(
                    {"outer": {"nested": value}},
                    forbidden_physical_paths=(),
                )

    def test_recursive_portable_payload_guard_allows_https_urls_in_keys_and_values(self) -> None:
        urls = (
            "https://example.test/source/video?id=42",
            "https://example.test/assets/clip.mp4?next=/home/user",
            "https://example.test/watch?asset=C:/media/clip.mp4#section=/docs/start",
            "http://example.test/redirect?next=http://other.test/a/b",
            "https://user:pass@example.test:8443/a?mirror=//server/share",
        )
        for url in urls:
            with self.subTest(url=url):
                build_pack_module._validate_portable_payload(
                    {url: {"source_page": url}},
                    forbidden_physical_paths=(),
                )

    def test_recursive_portable_payload_guard_rejects_unsafe_or_malformed_urls(self) -> None:
        unsafe_urls = (
            r"https://example.test/path\host",
            "https://example.test/.idsafe_v2.staging-deadbeef/file",
            "file:///home/user/file.json",
            "https:///home/user/file.json",
            "http:/redirect/path",
            "https://",
            "https://user@/path",
            " https://example.test/path",
            "https://example.test/path ",
            "https://bad host.test/path",
            "https://-bad.example.test/path",
            "https://example.test:not-a-port/path",
            "https://[not-an-ip]/path",
            "\x00https://example.test/path",
            "https://example.test/\x7fasset",
            " file://server/share",
        )
        for url in unsafe_urls:
            for location in ("key", "value"):
                payload = {url: "safe"} if location == "key" else {"source_page": url}
                with self.subTest(url=url, location=location), self.assertRaisesRegex(
                    ValueError,
                    "portable|path|URL|url",
                ):
                    build_pack_module._validate_portable_payload(
                        payload,
                        forbidden_physical_paths=(),
                    )

    def test_recursive_portable_payload_guard_never_exempts_forbidden_path_in_url(self) -> None:
        url = "https://example.test/watch?asset=C:/secret/media/clip.mp4"
        for location in ("key", "value"):
            payload = {url: "safe"} if location == "key" else {"source_page": url}
            with self.subTest(location=location), self.assertRaisesRegex(
                ValueError,
                "portable|path",
            ):
                build_pack_module._validate_portable_payload(
                    payload,
                    forbidden_physical_paths=(r"C:\secret",),
                )

    def test_recursive_portable_payload_guard_rejects_non_string_keys_with_location(self) -> None:
        cases = (
            ({1: "safe"}, r"\$"),
            ({"outer": {True: "safe"}}, r"\$\['outer'\]"),
        )
        for payload, expected_location in cases:
            with self.subTest(payload=payload), self.assertRaisesRegex(
                TypeError,
                rf"key.*{expected_location}|{expected_location}.*key",
            ):
                build_pack_module._validate_portable_payload(
                    payload,
                    forbidden_physical_paths=(),
                )

    def test_formal_output_is_independent_of_source_clip_traversal_order(self) -> None:
        outputs: list[dict[str, object]] = []
        for clip_ids in (("clip_z", "clip_a"), ("clip_a", "clip_z")):
            with tempfile.TemporaryDirectory() as tmp:
                config, _, _, target = _write_formal_pack_fixture(
                    Path(tmp),
                    clip_ids=clip_ids,
                )
                build_derived_pack(config)
                manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
                outputs.append(
                    {
                        "clip_order": [clip["session_id"] for clip in manifest["clips"]],
                        "clip_objects": [
                            {
                                key: clip[key]["sha256"]
                                for key in ("frames", "motion_samples", "track_diagnostics")
                            }
                            for clip in manifest["clips"]
                        ],
                        "merged": manifest["merged_samples"]["sha256"],
                    }
                )
        self.assertEqual(outputs[0], outputs[1])

    def test_test_usage_defers_quality_diagnostics_until_final_test_grant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, source_config, _, target = _write_formal_pack_fixture(
                root,
                clip_ids=("clip_train", "clip_test"),
            )
            source_payload = json.loads(source_config.read_text(encoding="utf-8"))
            source_payload["clips"][1]["usage"] = "test"
            source_config.write_text(json.dumps(source_payload), encoding="utf-8")
            original_summary = build_pack_module._summarize_formal_track_diagnostics
            summarized_sessions: list[str] = []

            def forbid_test_summary(
                frames_path: Path,
                samples_path: Path,
                params: object,
            ) -> dict[str, object]:
                summarized_sessions.append(frames_path.parent.name)
                if frames_path.parent.name == "clip_test":
                    raise _SentinelCalled("test diagnostics leaked")
                return original_summary(frames_path, samples_path, params)

            with patch.object(
                build_pack_module,
                "_summarize_formal_track_diagnostics",
                side_effect=forbid_test_summary,
            ):
                build_derived_pack(config)

            self.assertEqual(summarized_sessions, ["clip_train"])
            manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
            test_clip = next(clip for clip in manifest["clips"] if clip["usage"] == "test")
            self.assertNotIn("usable_frame_count", test_clip)
            diagnostics = json.loads(
                (target / test_clip["track_diagnostics"]["logical_path"]).read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                set(diagnostics),
                {
                    "artifact_kind",
                    "status",
                    "derived_statistics_status",
                    "object_lineage",
                },
            )
            self.assertEqual(diagnostics["artifact_kind"], "track_diagnostics")
            self.assertEqual(diagnostics["status"], "deferred")
            self.assertEqual(
                diagnostics["derived_statistics_status"],
                "deferred_until_final_test_grant",
            )
            self.assertEqual(set(diagnostics["object_lineage"]), {"frames", "motion_samples"})
            for record in diagnostics["object_lineage"].values():
                self.assertEqual(
                    set(record),
                    {"logical_path", "sha256", "size_bytes", "row_count", "schema"},
                )
            forbidden_fields = {
                "class_counts",
                "num_tracks",
                "short_track_ratio",
                "average_track_age",
                "velocity_jump_count",
                "id_switch_proxy_count",
                "max_bbox_area_ratio",
            }
            self.assertTrue(forbidden_fields.isdisjoint(diagnostics))
            verified = build_derived_pack(config, verify_existing=True)
            self.assertTrue(verified["verified_existing"])

    def test_formal_failure_cleans_only_owned_staging_and_leaves_foreign_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config, _, _, target = _write_formal_pack_fixture(Path(tmp))
            foreign = target.parent / f".{target.name}.staging-foreign"
            foreign.mkdir()
            (foreign / ".idsafe-staging-owner.json").write_text(
                json.dumps({"nonce": "foreign"}),
                encoding="utf-8",
            )
            with patch.object(
                build_pack_module,
                "build_samples",
                side_effect=RuntimeError("fixture failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                    build_derived_pack(config)
            self.assertTrue(foreign.is_dir())
            self.assertFalse(target.exists())
            owned = [path for path in target.parent.glob(f".{target.name}.staging-*") if path != foreign]
            self.assertEqual(owned, [])

    def test_formal_staging_marker_write_failure_does_not_leave_unowned_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config, _, _, target = _write_formal_pack_fixture(Path(tmp))
            with patch.object(
                build_pack_module,
                "_write_canonical_json",
                side_effect=RuntimeError("marker write failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "marker write failed"):
                    build_derived_pack(config)
            self.assertFalse(target.exists())
            self.assertEqual(list(target.parent.glob(f".{target.name}.staging-*")), [])

    def test_staging_cleanup_never_deletes_replacement_directory_with_foreign_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config, _, _, target = _write_formal_pack_fixture(Path(tmp))
            foreign_sentinel: Path | None = None

            def replace_during_marker_write(path: Path, _payload: object, **_kwargs: object) -> None:
                nonlocal foreign_sentinel
                staging = Path(path).parent
                shutil.rmtree(staging)
                staging.mkdir()
                foreign_sentinel = staging / "foreign.txt"
                foreign_sentinel.write_text("foreign", encoding="utf-8")
                raise RuntimeError("marker replacement race")

            with patch.object(
                build_pack_module,
                "_write_canonical_json",
                side_effect=replace_during_marker_write,
            ):
                with self.assertRaisesRegex(RuntimeError, "marker replacement race"):
                    build_derived_pack(config)
            self.assertIsNotNone(foreign_sentinel)
            self.assertTrue(foreign_sentinel.is_file())

        with tempfile.TemporaryDirectory() as tmp:
            config, _, _, target = _write_formal_pack_fixture(Path(tmp))
            foreign_sentinel = None

            def replace_before_rename(source: object, _destination: object) -> None:
                nonlocal foreign_sentinel
                staging = Path(source)
                shutil.rmtree(staging)
                staging.mkdir()
                foreign_sentinel = staging / "foreign.txt"
                foreign_sentinel.write_text("foreign", encoding="utf-8")
                raise FileExistsError("rename replacement race")

            with patch.object(build_pack_module.os, "rename", side_effect=replace_before_rename):
                with self.assertRaisesRegex(FileExistsError, "rename replacement race"):
                    build_derived_pack(config)
            self.assertIsNotNone(foreign_sentinel)
            self.assertTrue(foreign_sentinel.is_file())
            self.assertFalse(target.exists())

    def test_build_envelope_records_the_owned_staging_nonce(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config, _, _, target = _write_formal_pack_fixture(Path(tmp))
            nonce = "a" * 32
            with patch.object(
                build_pack_module.uuid,
                "uuid4",
                return_value=SimpleNamespace(hex=nonce),
            ):
                build_derived_pack(config)
            envelope = json.loads((target / "build_envelope.json").read_text(encoding="utf-8"))
            self.assertEqual(envelope["staging_ownership"], {"nonce": nonce})
            verified = build_derived_pack(config, verify_existing=True)
            self.assertTrue(verified["verified_existing"])

    def test_formal_build_detects_source_drift_and_target_race_before_publication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config, _, source, target = _write_formal_pack_fixture(Path(tmp))
            frames = source / "clips" / "clip_train" / "frames.jsonl"
            original_check = build_pack_module._assert_input_snapshot

            def drift_then_check(snapshot: object) -> None:
                frames.write_bytes(frames.read_bytes() + b"\n")
                original_check(snapshot)

            with patch.object(
                build_pack_module,
                "_assert_input_snapshot",
                side_effect=drift_then_check,
            ):
                with self.assertRaisesRegex(RuntimeError, "source.*changed|input.*changed"):
                    build_derived_pack(config)
            self.assertFalse(target.exists())
            self.assertEqual(list(target.parent.glob(f".{target.name}.staging-*")), [])

        with tempfile.TemporaryDirectory() as tmp:
            config, _, _, target = _write_formal_pack_fixture(Path(tmp))
            original_check = build_pack_module._assert_input_snapshot

            def drift_recipe_then_check(snapshot: object) -> None:
                config.write_bytes(config.read_bytes() + b"\n")
                original_check(snapshot)

            with patch.object(
                build_pack_module,
                "_assert_input_snapshot",
                side_effect=drift_recipe_then_check,
            ):
                with self.assertRaisesRegex(RuntimeError, "source.*changed|input.*changed"):
                    build_derived_pack(config)
            self.assertFalse(target.exists())
            self.assertEqual(list(target.parent.glob(f".{target.name}.staging-*")), [])

        with tempfile.TemporaryDirectory() as tmp:
            config, _, _, target = _write_formal_pack_fixture(Path(tmp))

            def target_race(_source: object, destination: object) -> None:
                Path(destination).mkdir()
                raise FileExistsError("racing publisher")

            with patch.object(build_pack_module.os, "rename", side_effect=target_race):
                with self.assertRaisesRegex(FileExistsError, "racing publisher|canonical target"):
                    build_derived_pack(config)
            self.assertTrue(target.is_dir())
            self.assertEqual(list(target.parent.glob(f".{target.name}.staging-*")), [])

    def test_legacy_recipe_semantics_and_bytes_remain_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config, output = _write_pack_fixture(Path(tmp))
            source_config = Path(tmp) / "source.yaml"
            source_frames = Path(tmp) / "public_video_v2" / "clips" / "clip_train" / "frames.jsonl"
            before = {
                "config": source_config.read_bytes(),
                "frames": source_frames.read_bytes(),
            }
            manifest = build_derived_pack(config)
            self.assertEqual(manifest["schema_version"], 1)
            self.assertIn("generated_at", manifest)
            self.assertEqual(manifest["clips"][0]["status"], "derived_from_frames")
            self.assertEqual((output / "clips" / "clip_train" / "frames.jsonl").read_bytes(), before["frames"])
            self.assertEqual(source_config.read_bytes(), before["config"])
            self.assertEqual(source_frames.read_bytes(), before["frames"])


if __name__ == "__main__":
    unittest.main()
