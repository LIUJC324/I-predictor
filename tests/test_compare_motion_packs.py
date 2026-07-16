from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import yaml

from scripts import compare_motion_packs as comparison


SESSIONS = {
    "mixkit_2026_dark_tunnel": "test",
    "mixkit_3428_street_people_dusk": "train",
    "mixkit_4000_busy_street_fast": "train",
    "mixkit_40917_junction_movement": "qualitative_only",
    "mixkit_42039_night_traffic_car_view": "val",
    "mixkit_42368_highway_sunny": "train",
    "mixkit_4331_traffic_rainy_night": "train",
    "mixkit_4332_times_square_rainy_night": "train",
    "mixkit_4401_crosswalk_crowd": "val",
    "mixkit_4442_times_square_sunny": "test",
}

TRACKER_PROJECTION = {
    "tracker_type": "byte_track",
    "byte_track_frame_rate": 30,
    "byte_track_high_threshold": 0.25,
    "byte_track_low_threshold": 0.10,
    "byte_track_new_track_threshold": 0.25,
    "byte_track_buffer": 30,
    "byte_track_match_threshold": 0.80,
    "byte_track_fuse_score": True,
    "adapter_scope": "legacy_unbound",
    "backend_scope": "legacy_unbound",
    "assignment_scope": "legacy_unbound",
    "instance_scope": "legacy_unbound",
}


def _canonical(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _write_json(path: Path, value: object) -> bytes:
    raw = _canonical(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return raw


def _write_yaml(path: Path, value: object) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8", newline="\n")
    return path.read_bytes()


def _safe(logical_path: str, raw: bytes, rows: int, schema: str) -> dict[str, object]:
    return {
        "logical_path": logical_path,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
        "row_count": rows,
        "schema": schema,
    }


def _split(logical_path: str, raw: bytes, rows: int, usage: str) -> dict[str, object]:
    return {
        **_safe(logical_path, raw, rows, "motion_prediction_samples_jsonl_v1"),
        "usage": usage,
    }


def _sample(session_id: str, class_name: str = "car") -> bytes:
    return _canonical(
        {
            "future": [{"center_x": 2.0}, {"center_x": 3.0}],
            "history": [{"class_name": class_name}, {"class_name": class_name}],
            "session_id": session_id,
        }
    )


def _noncanonical_jsonl(raw: bytes) -> bytes:
    return b"".join(
        json.dumps(
            json.loads(line),
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
        + b"\n"
        for line in raw.splitlines()
    )


@dataclass
class Fixture:
    root: Path
    config: Path
    output_root: Path
    pack_root: Path
    raw_source_root: Path
    legacy_test: Path
    idsafe_test: Path
    idsafe_manifest: Path
    split_manifest: Path

    def cli(self, *, run_id: str = "fixture_run", owner: str = "standalone_pretraining") -> list[str]:
        return [
            "--config",
            str(self.config.relative_to(self.root)).replace("\\", "/"),
            "--run-id",
            run_id,
            "--output-root",
            str(self.output_root.relative_to(self.root)).replace("\\", "/"),
            "--run-owner-mode",
            owner,
        ]


def _make_fixture(root: Path) -> Fixture:
    configs = root / "configs"
    raw_source_root = root / "datasets/motion_samples/public_video_v2"
    legacy_root = root / "datasets/motion_samples/public_video_v2_bytetrack"
    idsafe_root = root / "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2"
    output_root = root / "outputs/test_runs"
    output_root.mkdir(parents=True)

    source_config_payload = {
        "pack": {
            "name": "public_video_v2",
            "output_root": "datasets/motion_samples/public_video_v2",
        },
        "clips": [
            {"id": sid, "usage": usage, "scene_tags": [f"scene_{usage}"]}
            for sid, usage in sorted(SESSIONS.items())
        ],
    }
    source_config_path = configs / "public_video_v2.yaml"
    source_config_raw = _write_yaml(source_config_path, source_config_payload)

    legacy_recipe_payload = {
        "derived_pack": {
            "tracker_type": "byte_track",
            "byte_track_frame_rate": 30,
            "byte_track_high_threshold": 0.25,
            "byte_track_low_threshold": 0.10,
            "byte_track_new_track_threshold": 0.25,
            "byte_track_buffer": 30,
            "byte_track_match_threshold": 0.80,
            "byte_track_fuse_score": True,
        }
    }
    legacy_recipe_path = configs / "public_video_v2_bytetrack.yaml"
    legacy_recipe_raw = _write_yaml(legacy_recipe_path, legacy_recipe_payload)

    tracker_contract = {
        "python_version": "3.11",
        "tracker_type": "byte_track",
        "adapter_version": "fixture_instance_scoped_v2",
        "backend_package": "ultralytics",
        "backend_package_version": "8.4.37",
        "assignment_package": "lap",
        "assignment_package_version": "0.5.13",
        "assignment_package_min_version": "0.5.12",
        "byte_track_instance_scoped_ids": True,
    }
    idsafe_recipe_payload = {
        "derived_pack": {
            "name": "public_video_v2_bytetrack_idsafe_v2",
            "manifest_schema_version": 2,
            "logical_root": "public_video_v2_bytetrack_idsafe_v2",
            "source_pack_config": "configs/public_video_v2.yaml",
            "source_root": "datasets/motion_samples/public_video_v2",
            "canonical_target": "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2",
            "historical_canonical_roots": [
                "datasets/motion_samples/public_video_v2",
                "datasets/motion_samples/public_video_v2_bytetrack",
            ],
            "tracker_type": "byte_track",
            "expected_tracker_contract": tracker_contract,
        }
    }
    idsafe_recipe_path = configs / "public_video_v2_bytetrack_idsafe_v2.yaml"
    idsafe_recipe_raw = _write_yaml(idsafe_recipe_path, idsafe_recipe_payload)

    clips: list[dict[str, object]] = []
    frozen_frames: list[dict[str, object]] = []
    source_frames: dict[str, dict[str, object]] = {}
    role_rows: dict[str, list[bytes]] = {"train": [], "val": [], "test": []}
    for index, (sid, usage) in enumerate(sorted(SESSIONS.items())):
        raw_frame = f"RAW-FRAME-{sid}\n".encode()
        raw_path = raw_source_root / f"clips/{sid}/frames.jsonl"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(raw_frame)
        old_path = legacy_root / f"clips/{sid}/frames.jsonl"
        old_path.parent.mkdir(parents=True, exist_ok=True)
        old_path.write_bytes(raw_frame)
        canonical_frame = _canonical({"frame_index": index, "session_id": sid})
        canonical_path = idsafe_root / f"clips/{sid}/frames.jsonl"
        canonical_path.parent.mkdir(parents=True, exist_ok=True)
        canonical_path.write_bytes(canonical_frame)

        source_record = _safe(
            f"clips/{sid}/frames.jsonl", raw_frame, 1, "frame_detections_jsonl_v1"
        )
        source_frames[sid] = source_record
        frozen_frames.append(
            {
                "session_id": sid,
                "object": _safe(
                    f"datasets/motion_samples/public_video_v2_bytetrack/clips/{sid}/frames.jsonl",
                    raw_frame,
                    1,
                    "frame_detections_jsonl_v1",
                ),
            }
        )
        sample_raw = (
            b""
            if usage == "qualitative_only"
            else _sample(sid, "person" if index % 2 else "car")
        )
        if usage in role_rows:
            role_rows[usage].append(sample_raw)
        motion_record = _safe(
            f"clips/{sid}/motion_samples.jsonl",
            sample_raw,
            0 if usage == "qualitative_only" else 1,
            "motion_prediction_samples_jsonl_v1",
        )
        clips.append(
            {
                "id": sid,
                "session_id": sid,
                "usage": usage,
                "scene_tags": [f"scene_{usage}"],
                "source_frames": source_record,
                "tracker_contract": tracker_contract,
                "parameters": {"history_size": 2, "future_steps": 2},
                "frames": _safe(
                    f"clips/{sid}/frames.jsonl",
                    canonical_frame,
                    1,
                    "frame_detections_jsonl_v1",
                ),
                "motion_samples": motion_record,
                "track_diagnostics": _safe(
                    f"clips/{sid}/track_diagnostics.json",
                    b"{}\n",
                    1,
                    "track_diagnostics_json_v1",
                ),
                "status": "derived_from_frozen_frames",
            }
        )

    idsafe_split_raw = {
        "train": b"".join(role_rows["train"]),
        "val": b"".join(role_rows["val"]),
        # Invalid UTF-8 and no LF: any decoding, JSONL iteration or newline-counting is a bug.
        "test": b"\xffNEW-TEST-OPAQUE",
    }
    legacy_train_raw = _noncanonical_jsonl(idsafe_split_raw["train"])
    legacy_val_raw = _noncanonical_jsonl(idsafe_split_raw["val"])
    assert legacy_train_raw != idsafe_split_raw["train"]
    assert legacy_val_raw != idsafe_split_raw["val"]
    idsafe_merged_raw = b"IDSAFE-MERGED-OPAQUE"
    (idsafe_root / "merged_motion_samples.jsonl").write_bytes(idsafe_merged_raw)
    for usage, raw in idsafe_split_raw.items():
        path = idsafe_root / f"splits/motion_samples_{usage}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    manifest = {
        "schema_version": 2,
        "logical_root": "public_video_v2_bytetrack_idsafe_v2",
        "name": "public_video_v2_bytetrack_idsafe_v2",
        "recipe": _safe(
            "configs/public_video_v2_bytetrack_idsafe_v2.yaml",
            idsafe_recipe_raw,
            1,
            "derived_pack_recipe_yaml_v1",
        ),
        "tracker_type": "byte_track",
        "tracker_contract": tracker_contract,
        "source_pack": {
            "name": "public_video_v2",
            "config": _safe(
                "configs/public_video_v2.yaml",
                source_config_raw,
                1,
                "source_pack_config_yaml_v1",
            ),
        },
        "include_qualitative": True,
        "usage_counts": {
            "qualitative_only": 1,
            "test": 2,
            "train": 5,
            "val": 2,
        },
        "clips": clips,
        "merged_samples": _safe(
            "merged_motion_samples.jsonl",
            idsafe_merged_raw,
            9,
            "motion_prediction_samples_jsonl_v1",
        ),
    }
    manifest_raw = _write_json(idsafe_root / "manifest.json", manifest)
    envelope = {
        "schema_version": 1,
        "logical_root": "public_video_v2_bytetrack_idsafe_v2",
        "staging_ownership": {"nonce": "a" * 32},
        "manifest": _safe(
            "manifest.json", manifest_raw, 1, "idsafe_motion_pack_manifest_v2"
        ),
    }
    _write_json(idsafe_root / "build_envelope.json", envelope)

    split_outputs = {
        usage: _split(
            f"splits/motion_samples_{usage}.jsonl",
            idsafe_split_raw[usage],
            len(role_rows[usage]),
            usage,
        )
        for usage in ("train", "val", "test")
    }
    split_manifest = {
        "artifact_kind": "idsafe_motion_samples_split_manifest",
        "count_closure": {
            "merged_row_count": 9,
            "train_row_count": 5,
            "val_row_count": 2,
            "test_row_count": 2,
            "excluded_row_count": 0,
        },
        "data_manifest": envelope["manifest"],
        "include_qualitative": True,
        "logical_root": "public_video_v2_bytetrack_idsafe_v2",
        "outputs": split_outputs,
        "pack_config": manifest["source_pack"]["config"],
        "schema_version": 1,
        "sessions": [
            {
                "session_id": sid,
                "usage": usage,
                "source_motion_samples": clips[index]["motion_samples"],
                "input_row_count": 0 if usage == "qualitative_only" else 1,
                "excluded_row_count": 0,
            }
            for index, (sid, usage) in enumerate(sorted(SESSIONS.items()))
        ],
        "source_merged": manifest["merged_samples"],
    }
    split_manifest_raw = _write_json(
        idsafe_root / "splits/motion_samples_split_manifest.json", split_manifest
    )

    old_manifest_raw = b"\xffOLD-MANIFEST-OPAQUE"
    old_split_manifest_raw = b"\xffOLD-SPLIT-MANIFEST-OPAQUE"
    old_merged_raw = b"LEGACY-MERGED-DIFFERENT"
    old_test_raw = b"\xffOLD-TEST-OPAQUE"
    legacy_objects = {
        "source_config": _safe(
            "configs/public_video_v2.yaml",
            source_config_raw,
            1,
            "source_pack_config_yaml_v1",
        ),
        "recipe": _safe(
            "configs/public_video_v2_bytetrack.yaml",
            legacy_recipe_raw,
            1,
            "derived_pack_recipe_yaml_v1",
        ),
        "pack_manifest": _safe(
            "datasets/motion_samples/public_video_v2_bytetrack/manifest.json",
            old_manifest_raw,
            1,
            "legacy_motion_pack_manifest_v1",
        ),
        "merged_samples": _safe(
            "datasets/motion_samples/public_video_v2_bytetrack/merged_motion_samples.jsonl",
            old_merged_raw,
            9,
            "motion_prediction_samples_jsonl_v1",
        ),
        "split_manifest": _safe(
            "datasets/motion_samples/public_video_v2_bytetrack/splits/motion_samples_split_manifest.json",
            old_split_manifest_raw,
            1,
            "legacy_motion_split_manifest_v1",
        ),
        "splits": {
            "train": _split(
                "datasets/motion_samples/public_video_v2_bytetrack/splits/motion_samples_train.jsonl",
                legacy_train_raw,
                5,
                "train",
            ),
            "val": _split(
                "datasets/motion_samples/public_video_v2_bytetrack/splits/motion_samples_val.jsonl",
                legacy_val_raw,
                2,
                "val",
            ),
            "test": _split(
                "datasets/motion_samples/public_video_v2_bytetrack/splits/motion_samples_test.jsonl",
                old_test_raw,
                2,
                "test",
            ),
        },
    }
    physical_legacy = {
        legacy_root / "manifest.json": old_manifest_raw,
        legacy_root / "merged_motion_samples.jsonl": old_merged_raw,
        legacy_root / "splits/motion_samples_split_manifest.json": old_split_manifest_raw,
        legacy_root / "splits/motion_samples_train.jsonl": legacy_train_raw,
        legacy_root / "splits/motion_samples_val.jsonl": legacy_val_raw,
        legacy_root / "splits/motion_samples_test.jsonl": old_test_raw,
    }
    for path, raw in physical_legacy.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    legacy_lock = {
        "artifact_kind": "idsafe_legacy_inventory_lock",
        "schema_version": 1,
        "logical_root": "public_video_v2_bytetrack",
        "objects": legacy_objects,
        "frozen_frames": frozen_frames,
        "session_usage": dict(sorted(SESSIONS.items())),
        "tracker_projection": TRACKER_PROJECTION,
        "legacy_checkpoint_input_provenance": "legacy_unbound",
    }
    _write_yaml(configs / "idsafe_legacy_inventory_lock.yaml", legacy_lock)

    compare_config = {
        "artifact_kind": "idsafe_pack_comparison_config",
        "schema_version": 1,
        "legacy_inventory_lock": "configs/idsafe_legacy_inventory_lock.yaml",
        "idsafe_recipe": "configs/public_video_v2_bytetrack_idsafe_v2.yaml",
        "idsafe_data_manifest": "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json",
        "idsafe_split_manifest": "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/splits/motion_samples_split_manifest.json",
        "expected_legacy_logical_root": "public_video_v2_bytetrack",
        "expected_idsafe_logical_root": "public_video_v2_bytetrack_idsafe_v2",
        "legacy_checkpoint_input_provenance": "legacy_unbound",
    }
    config_path = configs / "idsafe_pack_comparison.yaml"
    _write_yaml(config_path, compare_config)

    return Fixture(
        root=root,
        config=config_path,
        output_root=output_root,
        pack_root=idsafe_root,
        raw_source_root=raw_source_root,
        legacy_test=legacy_root / "splits/motion_samples_test.jsonl",
        idsafe_test=idsafe_root / "splits/motion_samples_test.jsonl",
        idsafe_manifest=idsafe_root / "manifest.json",
        split_manifest=idsafe_root / "splits/motion_samples_split_manifest.json",
    )


def _fake_git_state() -> dict[str, object]:
    return {
        "git_revision": "1" * 40,
        "git_dirty": False,
        "git_dirty_paths": [],
        "git_dirty_content_sha256": hashlib.sha256(b"[]\n").hexdigest(),
    }


class CompareMotionPacksTests(unittest.TestCase):
    def test_relaxed_legacy_rows_still_reject_duplicate_and_nonfinite_json(self) -> None:
        for raw in (
            b'{"value":1,"value":2}\n',
            b'{"value":NaN}\n',
            b'{"value":1e999}\n',
        ):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(
                    ValueError, "duplicate|non-finite|NaN|Infinity|strict"
                ):
                    comparison._parse_strict_json(raw, label="legacy row fixture")

    def _run(self, fixture: Fixture, *, run_id: str = "fixture_run") -> Path:
        with (
            patch.object(comparison, "PROJECT_ROOT", fixture.root),
            patch.object(comparison, "_capture_git_state", return_value=_fake_git_state()),
        ):
            comparison.main(fixture.cli(run_id=run_id))
        return fixture.output_root / run_id / "pack_comparison"

    def test_emits_exact_five_canonical_files_and_never_parses_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _make_fixture(Path(tmp))
            parsed: list[tuple[str, str]] = []
            original = comparison._parse_jsonl_statistics

            def guarded(raw: bytes, *, usage: str, label: str) -> dict[str, object]:
                self.assertIn(usage, {"train", "val"})
                self.assertNotIn(raw, {fixture.legacy_test.read_bytes(), fixture.idsafe_test.read_bytes()})
                parsed.append((label, usage))
                return original(raw, usage=usage, label=label)

            with patch.object(comparison, "_parse_jsonl_statistics", side_effect=guarded):
                component = self._run(fixture)

            self.assertEqual(
                {item.name for item in component.iterdir()},
                {
                    "pack_comparison.json",
                    "selection_pack_view.json",
                    "initial_lineage_state.json",
                    "control_record.json",
                    "run_envelope.json",
                },
            )
            self.assertEqual(len(parsed), 4)
            for path in component.iterdir():
                payload = json.loads(path.read_bytes())
                self.assertEqual(path.read_bytes(), _canonical(payload))
            full = json.loads((component / "pack_comparison.json").read_bytes())
            self.assertEqual(full["test_policy"]["rows_decoded"], False)
            self.assertEqual(set(full["train_val_statistics"]["idsafe"]), {"train", "val"})
            self.assertEqual(len(full["legacy"]["frozen_frames"]), 10)
            self.assertEqual(len(full["idsafe"]["source_frames"]), 10)
            view = json.loads((component / "selection_pack_view.json").read_bytes())
            serialized_view = json.dumps(view, sort_keys=True)
            for forbidden in ("test", "mixkit_2026_dark_tunnel", "selection_pack_view_sha256"):
                self.assertNotIn(forbidden, serialized_view)

    def test_rejects_substituting_canonical_frames_for_raw_source_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _make_fixture(Path(tmp))
            manifest = json.loads(fixture.idsafe_manifest.read_bytes())
            manifest["clips"][0]["source_frames"] = dict(manifest["clips"][0]["frames"])
            manifest_raw = _write_json(fixture.idsafe_manifest, manifest)
            envelope_path = fixture.pack_root / "build_envelope.json"
            envelope = json.loads(envelope_path.read_bytes())
            envelope["manifest"] = _safe(
                "manifest.json", manifest_raw, 1, "idsafe_motion_pack_manifest_v2"
            )
            _write_json(envelope_path, envelope)
            split = json.loads(fixture.split_manifest.read_bytes())
            split["data_manifest"] = envelope["manifest"]
            _write_json(fixture.split_manifest, split)
            with self.assertRaisesRegex(ValueError, "source_frames|raw source"):
                self._run(fixture)
            self.assertFalse((fixture.output_root / "fixture_run").exists())

    def test_rejects_manifest_usage_drift_from_authenticated_source_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _make_fixture(Path(tmp))
            manifest = json.loads(fixture.idsafe_manifest.read_bytes())
            manifest["clips"][0]["usage"] = "train"
            manifest["usage_counts"] = {
                "qualitative_only": 1,
                "test": 1,
                "train": 6,
                "val": 2,
            }
            manifest_raw = _write_json(fixture.idsafe_manifest, manifest)
            envelope_path = fixture.pack_root / "build_envelope.json"
            envelope = json.loads(envelope_path.read_bytes())
            envelope["manifest"] = _safe(
                "manifest.json", manifest_raw, 1, "idsafe_motion_pack_manifest_v2"
            )
            _write_json(envelope_path, envelope)
            with self.assertRaisesRegex(ValueError, "usage/scene tags drifted"):
                self._run(fixture)
            self.assertFalse((fixture.output_root / "fixture_run").exists())

    def test_terminal_input_drift_fails_closed_and_removes_owned_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _make_fixture(Path(tmp))

            def mutate() -> None:
                fixture.idsafe_test.write_bytes(b"changed-after-materialization")

            with (
                patch.object(comparison, "PROJECT_ROOT", fixture.root),
                patch.object(comparison, "_capture_git_state", return_value=_fake_git_state()),
                patch.object(comparison, "_before_publication_hook", side_effect=mutate),
                self.assertRaisesRegex(RuntimeError, "changed|drift"),
            ):
                comparison.main(fixture.cli())
            self.assertFalse((fixture.output_root / "fixture_run").exists())

    def test_terminal_git_state_drift_fails_before_component_publication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _make_fixture(Path(tmp))
            clean = _fake_git_state()
            dirty = {
                **clean,
                "git_dirty": True,
                "git_dirty_paths": ["src/drift.py"],
                "git_dirty_content_sha256": "d" * 64,
            }
            with (
                patch.object(comparison, "PROJECT_ROOT", fixture.root),
                patch.object(
                    comparison,
                    "_capture_git_state",
                    side_effect=[clean, dirty],
                ),
                self.assertRaisesRegex(RuntimeError, "git state.*drift"),
            ):
                comparison.main(fixture.cli())
            self.assertFalse((fixture.output_root / "fixture_run").exists())

    def test_same_bytes_different_inode_is_terminal_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _make_fixture(Path(tmp))
            original = fixture.idsafe_test.read_bytes()

            def replace() -> None:
                replacement = fixture.idsafe_test.with_suffix(".replacement")
                replacement.write_bytes(original)
                replacement.replace(fixture.idsafe_test)

            with (
                patch.object(comparison, "PROJECT_ROOT", fixture.root),
                patch.object(comparison, "_capture_git_state", return_value=_fake_git_state()),
                patch.object(comparison, "_before_publication_hook", side_effect=replace),
                self.assertRaisesRegex(RuntimeError, "changed|drift"),
            ):
                comparison.main(fixture.cli())
            self.assertFalse((fixture.output_root / "fixture_run").exists())

    def test_confused_root_never_falls_back_to_canonical_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _make_fixture(Path(tmp))
            manifest = json.loads(fixture.idsafe_manifest.read_bytes())
            first = manifest["clips"][0]
            raw_path = fixture.raw_source_root / first["source_frames"]["logical_path"]
            canonical_path = fixture.pack_root / first["frames"]["logical_path"]
            canonical_path.write_bytes(raw_path.read_bytes())
            raw_path.unlink()
            with self.assertRaises(FileNotFoundError):
                self._run(fixture)
            self.assertFalse((fixture.output_root / "fixture_run").exists())

    def test_foreign_run_entry_is_preserved_when_bootstrap_later_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _make_fixture(Path(tmp))
            run_root = fixture.output_root / "fixture_run"

            def mutate_and_add_foreign() -> None:
                (run_root / "foreign.txt").write_text("keep", encoding="utf-8")
                fixture.idsafe_test.write_bytes(b"drift")

            with (
                patch.object(comparison, "PROJECT_ROOT", fixture.root),
                patch.object(comparison, "_capture_git_state", return_value=_fake_git_state()),
                patch.object(
                    comparison, "_before_publication_hook", side_effect=mutate_and_add_foreign
                ),
                self.assertRaisesRegex(RuntimeError, "changed|drift"),
            ):
                comparison.main(fixture.cli())
            self.assertEqual((run_root / "foreign.txt").read_text(encoding="utf-8"), "keep")
            self.assertFalse((run_root / "pack_comparison").exists())

    def test_owner_mode_context_mismatch_and_existing_component_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _make_fixture(Path(tmp))
            self._run(fixture)
            with self.assertRaises(FileExistsError):
                self._run(fixture)
            with (
                patch.object(comparison, "PROJECT_ROOT", fixture.root),
                patch.object(comparison, "_capture_git_state", return_value=_fake_git_state()),
                self.assertRaisesRegex(ValueError, "owner_mode"),
            ):
                comparison.main(fixture.cli(run_id="fixture_run", owner="selection_staging"))

    def test_authority_parent_never_bootstraps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _make_fixture(Path(tmp))
            with (
                patch.object(comparison, "PROJECT_ROOT", fixture.root),
                patch.object(comparison, "_capture_git_state", return_value=_fake_git_state()),
                self.assertRaisesRegex(FileNotFoundError, "authority_parent"),
            ):
                comparison.main(fixture.cli(owner="authority_parent"))
            self.assertFalse((fixture.output_root / "fixture_run").exists())

    def test_joins_exact_selection_staging_context_without_rewriting_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _make_fixture(Path(tmp))
            run_root = fixture.output_root / "joined_run"
            run_root.mkdir()
            context = comparison._run_context(
                "joined_run", "selection_staging", _fake_git_state()
            )
            context_raw = _write_json(run_root / "run_context.json", context)
            with (
                patch.object(comparison, "PROJECT_ROOT", fixture.root),
                patch.object(comparison, "_capture_git_state", return_value=_fake_git_state()),
            ):
                comparison.main(fixture.cli(run_id="joined_run", owner="selection_staging"))
            self.assertEqual((run_root / "run_context.json").read_bytes(), context_raw)
            self.assertTrue((run_root / "pack_comparison/control_record.json").is_file())

    def test_joins_release_parent_selection_context_without_rewriting_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _make_fixture(Path(tmp))
            run_root = fixture.output_root / "joined_release_run"
            run_root.mkdir()
            context = {
                "artifact_kind": "idsafe_release_run_context",
                "environment": {"python": "fixture"},
                "mode": "selection_staging",
                "run_id": "joined_release_run",
                "schema_version": 1,
                "source": _fake_git_state(),
            }
            context_raw = _write_json(run_root / "run_context.json", context)
            with (
                patch.object(comparison, "PROJECT_ROOT", fixture.root),
                patch.object(comparison, "_capture_git_state", return_value=_fake_git_state()),
            ):
                comparison.main(
                    fixture.cli(run_id="joined_release_run", owner="selection_staging")
                )
            self.assertEqual((run_root / "run_context.json").read_bytes(), context_raw)
            self.assertTrue((run_root / "pack_comparison/control_record.json").is_file())

    def test_same_inputs_produce_identical_four_canonical_data_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            left_fixture = _make_fixture(Path(first))
            right_fixture = _make_fixture(Path(second))
            left = self._run(left_fixture)
            right = self._run(right_fixture)
            for name in (
                "pack_comparison.json",
                "selection_pack_view.json",
                "initial_lineage_state.json",
                "control_record.json",
            ):
                self.assertEqual((left / name).read_bytes(), (right / name).read_bytes())

    def test_config_schema_and_paired_cli_are_strict(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        direct_help = subprocess.run(
            [
                sys.executable,
                str(project_root / "scripts" / "compare_motion_packs.py"),
                "--help",
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(direct_help.returncode, 0, direct_help.stderr)
        parser = comparison.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--config", "configs/idsafe_pack_comparison.yaml"])
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _make_fixture(Path(tmp))
            payload = yaml.safe_load(fixture.config.read_text(encoding="utf-8"))
            payload["unexpected"] = True
            _write_yaml(fixture.config, payload)
            with self.assertRaisesRegex(ValueError, "comparison config.*keys"):
                self._run(fixture)
        for unsafe in (
            "outputs/bad?",
            "outputs/bad*",
            "outputs/bad<name>",
            'outputs/bad"name',
            "outputs/bad|name",
        ):
            with self.subTest(unsafe=unsafe):
                with self.assertRaisesRegex(ValueError, "portable"):
                    comparison._portable_path(unsafe, label="unsafe fixture")

    def test_tracked_lock_freezes_known_aggregate_and_frame_inventory(self) -> None:
        root = Path(__file__).resolve().parents[1]
        config = yaml.safe_load(
            (root / "configs/idsafe_pack_comparison.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(
            set(config),
            {
                "artifact_kind",
                "schema_version",
                "legacy_inventory_lock",
                "idsafe_recipe",
                "idsafe_data_manifest",
                "idsafe_split_manifest",
                "expected_legacy_logical_root",
                "expected_idsafe_logical_root",
                "legacy_checkpoint_input_provenance",
            },
        )
        lock = yaml.safe_load(
            (root / "configs/idsafe_legacy_inventory_lock.yaml").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(lock["tracker_projection"], TRACKER_PROJECTION)
        self.assertEqual(lock["session_usage"], dict(sorted(SESSIONS.items())))
        self.assertEqual(len(lock["frozen_frames"]), 10)
        self.assertEqual(
            lock["objects"]["merged_samples"]["sha256"],
            "9d262495c6355a397c0a1d837ee143c766e031dd9a1c3e451cf391065499b1ef",
        )
        self.assertEqual(
            {
                role: (
                    lock["objects"]["splits"][role]["sha256"],
                    lock["objects"]["splits"][role]["row_count"],
                )
                for role in ("train", "val", "test")
            },
            {
                "train": (
                    "ada4d75d0d5e5fd48614330f5aa23e7ced57634644c4bb64811c32a7600528ec",
                    10649,
                ),
                "val": (
                    "0fe6fb2625ad46f609963588057e0f01a7ac50ef9429e9b13d96a95158a7c51e",
                    975,
                ),
                "test": (
                    "6e541f09641ab25271ddc5f7ca7687e9536a6bbf3b78aa3788c47933b0df5617",
                    2038,
                ),
            },
        )


if __name__ == "__main__":
    unittest.main()
