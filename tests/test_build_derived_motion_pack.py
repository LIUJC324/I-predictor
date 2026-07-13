from __future__ import annotations

import hashlib
import json
import os
import subprocess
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
                    with self.assertRaisesRegex(ValueError, "collision"):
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
            self.assertEqual(manifest["recipe_sha256"], _sha256(config))
            self.assertEqual(manifest["source_pack"]["config_sha256"], _sha256(source_config))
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
            config, _, _, target = _write_formal_pack_fixture(Path(tmp))
            build_derived_pack(config)
            before = _tree_state(target)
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
            self.assertEqual(_tree_state(target), before)

            manifest_path = target / "manifest.json"
            manifest_path.write_bytes(manifest_path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "canonical"):
                build_derived_pack(config, verify_existing=True)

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
