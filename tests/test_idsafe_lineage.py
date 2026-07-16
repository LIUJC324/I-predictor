from __future__ import annotations

import copy
import hashlib
import importlib
import json
import unittest
from typing import Any


SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
SHA_D = "d" * 64


def _module():
    try:
        return importlib.import_module("src.prediction.idsafe_lineage")
    except ModuleNotFoundError as exc:  # RED should be an assertion failure, not an import error.
        raise AssertionError("idsafe lineage module is not implemented") from exc


def _canonical_bytes(payload: object) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _safe_object(
    logical_path: str,
    schema: str,
    *,
    sha256: str = SHA_A,
    size_bytes: int = 101,
    row_count: int = 1,
) -> dict[str, object]:
    return {
        "logical_path": logical_path,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "row_count": row_count,
        "schema": schema,
    }


def _split_object(
    usage: str,
    *,
    sha256: str = SHA_A,
    size_bytes: int = 101,
    row_count: int = 2,
) -> dict[str, object]:
    return {
        **_safe_object(
            f"splits/motion_samples_{usage}.jsonl",
            "motion_prediction_samples_jsonl_v1",
            sha256=sha256,
            size_bytes=size_bytes,
            row_count=row_count,
        ),
        "usage": usage,
    }


def _initial_payload(*, equivalent: bool = False) -> dict[str, object]:
    return {
        "artifact_kind": "idsafe_initial_lineage_state",
        "schema_version": 1,
        "initial_state": (
            "equivalent_unbound_retrain_required"
            if equivalent
            else "data_changed_retrain_required"
        ),
        "allowed_next_states": ["candidate_trained_selection_required"],
        "pack_comparison": _safe_object(
            "pack_comparison/pack_comparison.json",
            "idsafe_pack_comparison_v1",
            sha256=SHA_A,
        ),
        "selection_pack_view": _safe_object(
            "pack_comparison/selection_pack_view.json",
            "val_only_selection_view_v1",
            sha256=SHA_B,
        ),
        "legacy_inventory_lock_sha256": SHA_C,
        "data_manifest_sha256": SHA_D,
        "split_manifest_sha256": SHA_A,
        "data_equivalence": equivalent,
        "legacy_checkpoint_input_provenance": "legacy_unbound",
    }


def _identities() -> tuple[dict[str, object], dict[str, object]]:
    legacy: dict[str, object] = {
        "merged_samples": _safe_object(
            "legacy/merged.jsonl",
            "motion_prediction_samples_jsonl_v1",
            sha256=SHA_A,
            size_bytes=500,
            row_count=10,
        ),
        "splits": {
            "train": _split_object("train", sha256=SHA_A, size_bytes=300, row_count=7),
            "val": _split_object("val", sha256=SHA_B, size_bytes=100, row_count=2),
            "test": _split_object("test", sha256=SHA_C, size_bytes=100, row_count=1),
        },
        "session_usage": {
            "session_test": "test",
            "session_train": "train",
            "session_val": "val",
        },
        "legacy_checkpoint_input_provenance": "legacy_unbound",
    }
    idsafe = copy.deepcopy(legacy)
    idsafe.pop("legacy_checkpoint_input_provenance")
    idsafe["merged_samples"]["logical_path"] = "idsafe/merged.jsonl"  # type: ignore[index]
    idsafe["merged_samples"]["row_count"] = 999  # type: ignore[index]
    for usage in ("train", "val", "test"):
        idsafe["splits"][usage]["logical_path"] = (  # type: ignore[index]
            f"idsafe/splits/{usage}.jsonl"
        )
        idsafe["splits"][usage]["row_count"] = 999  # type: ignore[index]
    return legacy, idsafe


def _summary(
    *, row_count: int, session_ids: list[str], class_name: str
) -> dict[str, object]:
    return {
        "row_count": row_count,
        "session_count": len(session_ids),
        "session_ids": session_ids,
        "class_counts": {class_name: row_count},
        "history_length_counts": {"4": row_count},
        "future_length_counts": {"2": row_count},
    }


def _view_and_control(
    *, val_scene_tags: list[str] | None = None
) -> tuple[
    dict[str, object],
    bytes,
    dict[str, object],
    bytes,
    bytes,
    bytes,
]:
    source_config = _safe_object(
        "configs/public_video_v2.yaml", "source_pack_config_yaml_v1", sha256=SHA_A
    )
    recipe = _safe_object(
        "configs/public_video_v2_bytetrack_idsafe_v2.yaml",
        "derived_pack_recipe_yaml_v1",
        sha256=SHA_B,
    )
    tracker_contract = {"adapter_version": "fixture_instance_scoped_v2"}
    val_scene_tags = val_scene_tags or ["crowded", "pedestrian", "vehicle"]
    usages = [
        ("train_a", "train", ["day"], 1, SHA_A),
        ("val_a", "val", val_scene_tags, 2, SHA_D),
        ("test_a", "test", ["night"], 1, SHA_B),
        ("qual_a", "qualitative_only", ["junction"], 1, SHA_C),
    ]
    clips: list[dict[str, object]] = []
    for session_id, usage, scene_tags, rows, digest in usages:
        clips.append(
            {
                "id": session_id,
                "session_id": session_id,
                "usage": usage,
                "scene_tags": scene_tags,
                "source_frames": _safe_object(
                    f"clips/{session_id}/frames.jsonl",
                    "frame_detections_jsonl_v1",
                    sha256=digest,
                ),
                "tracker_contract": tracker_contract,
                "parameters": {"history_size": 4, "future_steps": 2},
                "frames": _safe_object(
                    f"clips/{session_id}/frames.jsonl",
                    "frame_detections_jsonl_v1",
                    sha256=digest,
                ),
                "motion_samples": _safe_object(
                    f"clips/{session_id}/motion_samples.jsonl",
                    "motion_prediction_samples_jsonl_v1",
                    sha256=digest,
                    row_count=rows,
                ),
                "track_diagnostics": _safe_object(
                    f"clips/{session_id}/track_diagnostics.json",
                    "track_diagnostics_json_v1",
                    sha256=digest,
                ),
                "status": "derived_from_frozen_frames",
            }
        )
    merged_samples = _safe_object(
        "merged_motion_samples.jsonl",
        "motion_prediction_samples_jsonl_v1",
        sha256=SHA_C,
        row_count=5,
    )
    data_manifest_payload = {
        "schema_version": 2,
        "logical_root": "public_video_v2_bytetrack_idsafe_v2",
        "name": "public_video_v2_bytetrack_idsafe_v2",
        "recipe": recipe,
        "tracker_type": "byte_track",
        "tracker_contract": tracker_contract,
        "source_pack": {"name": "public_video_v2", "config": source_config},
        "include_qualitative": True,
        "usage_counts": {"qualitative_only": 1, "test": 1, "train": 1, "val": 1},
        "clips": clips,
        "merged_samples": merged_samples,
    }
    data_manifest_raw = _canonical_bytes(data_manifest_payload)
    data_manifest = _safe_object(
        "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json",
        "idsafe_motion_pack_manifest_v2",
        sha256=hashlib.sha256(data_manifest_raw).hexdigest(),
        size_bytes=len(data_manifest_raw),
    )
    embedded_data_manifest = dict(data_manifest)
    embedded_data_manifest["logical_path"] = "manifest.json"

    split_outputs = {
        "train": _split_object("train", sha256=SHA_A, row_count=1),
        "val": _split_object("val", sha256=SHA_D, size_bytes=201, row_count=2),
        "test": _split_object("test", sha256=SHA_B, row_count=1),
    }
    split_manifest_payload = {
        "artifact_kind": "idsafe_motion_samples_split_manifest",
        "count_closure": {
            "merged_row_count": 5,
            "train_row_count": 1,
            "val_row_count": 2,
            "test_row_count": 1,
            "excluded_row_count": 1,
        },
        "data_manifest": embedded_data_manifest,
        "include_qualitative": True,
        "logical_root": "public_video_v2_bytetrack_idsafe_v2",
        "outputs": split_outputs,
        "pack_config": source_config,
        "schema_version": 1,
        "sessions": [
            {
                "session_id": clip["session_id"],
                "usage": clip["usage"],
                "source_motion_samples": clip["motion_samples"],
                "input_row_count": clip["motion_samples"]["row_count"],
                "excluded_row_count": 1 if clip["usage"] == "qualitative_only" else 0,
            }
            for clip in clips
        ],
        "source_merged": merged_samples,
    }
    split_manifest_raw = _canonical_bytes(split_manifest_payload)
    split_manifest = _safe_object(
        "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/splits/motion_samples_split_manifest.json",
        "idsafe_motion_samples_split_manifest_v1",
        sha256=hashlib.sha256(split_manifest_raw).hexdigest(),
        size_bytes=len(split_manifest_raw),
    )

    val_summary = _summary(row_count=2, session_ids=["val_a"], class_name="pedestrian")
    train_summary = _summary(row_count=1, session_ids=["train_a"], class_name="vehicle")
    comparison_config = _safe_object(
        "configs/idsafe_pack_comparison.yaml",
        "idsafe_pack_comparison_config_yaml_v1",
        sha256=SHA_D,
    )
    legacy_lock = _safe_object(
        "configs/idsafe_legacy_inventory_lock.yaml",
        "idsafe_legacy_inventory_lock_yaml_v1",
        sha256=SHA_A,
    )
    session_usage = {session_id: usage for session_id, usage, *_ in usages}
    pack_comparison_payload = {
        "artifact_kind": "idsafe_pack_comparison",
        "schema_version": 1,
        "comparison_config": comparison_config,
        "legacy_inventory_lock": legacy_lock,
        "legacy": {
            "logical_root": "public_video_v2_bytetrack",
            "source_config": source_config,
            "recipe": _safe_object(
                "configs/public_video_v2_bytetrack.yaml",
                "derived_pack_recipe_yaml_v1",
                sha256=SHA_C,
            ),
            "pack_manifest": _safe_object(
                "datasets/motion_samples/public_video_v2_bytetrack/manifest.json",
                "legacy_motion_pack_manifest_v1",
            ),
            "merged_samples": merged_samples,
            "split_manifest": _safe_object(
                "datasets/motion_samples/public_video_v2_bytetrack/splits/motion_samples_split_manifest.json",
                "legacy_motion_split_manifest_v1",
            ),
            "splits": split_outputs,
            "frozen_frames": [],
            "session_usage": session_usage,
            "tracker_projection": {},
            "legacy_checkpoint_input_provenance": "legacy_unbound",
        },
        "idsafe": {
            "logical_root": "public_video_v2_bytetrack_idsafe_v2",
            "source_config": source_config,
            "recipe": recipe,
            "data_manifest": data_manifest,
            "merged_samples": merged_samples,
            "split_manifest": split_manifest,
            "splits": split_outputs,
            "source_frames": [
                {"session_id": clip["session_id"], "object": clip["source_frames"]}
                for clip in clips
            ],
            "session_usage": session_usage,
            "tracker_contract": tracker_contract,
        },
        "byte_equivalence": {
            "merged_bytes_equal": False,
            "train_bytes_equal": True,
            "val_bytes_equal": True,
            "test_bytes_equal": False,
            "session_usage_equal": True,
            "all_data_bytes_and_sessions_equal": False,
        },
        "train_val_statistics": {
            "legacy": {"train": train_summary, "val": val_summary},
            "idsafe": {"train": train_summary, "val": val_summary},
        },
        "test_policy": {
            "mode": "bounded_binary_structural_only",
            "old_row_count_authority": "legacy_inventory_lock.objects.splits.test.row_count",
            "new_row_count_authority": "data_manifest.clips[].motion_samples.row_count",
            "rows_decoded": False,
        },
    }
    pack_comparison_raw = _canonical_bytes(pack_comparison_payload)
    full_comparison = _safe_object(
        "pack_comparison/pack_comparison.json",
        "idsafe_pack_comparison_v1",
        sha256=hashlib.sha256(pack_comparison_raw).hexdigest(),
        size_bytes=len(pack_comparison_raw),
    )

    val_sessions = [
        {
            "session_id": "val_a",
            "scene_tags": val_scene_tags,
            "source_motion_samples": clips[1]["motion_samples"],
        }
    ]
    view: dict[str, object] = {
        "artifact_kind": "val_only_selection_view",
        "schema_version": 1,
        "full_comparison": full_comparison,
        "data_manifest": data_manifest,
        "split_manifest": split_manifest,
        "val_split": split_outputs["val"],
        "val_sessions": val_sessions,
        "val_session_membership_sha256": hashlib.sha256(
            _canonical_bytes(val_sessions)
        ).hexdigest(),
        "val_class_membership": ["pedestrian"],
        "val_scene_membership": {tag: ["val_a"] for tag in val_scene_tags},
        "val_summary": val_summary,
    }
    raw = _canonical_bytes(view)
    control = {
        "artifact_kind": "idsafe_pack_comparison_control_record",
        "schema_version": 1,
        "status": "pass",
        "comparison_config": comparison_config,
        "legacy_inventory_lock": legacy_lock,
        "data_manifest": data_manifest,
        "split_manifest": split_manifest,
        "pack_comparison": full_comparison,
        "selection_pack_view": _safe_object(
            "pack_comparison/selection_pack_view.json",
            "val_only_selection_view_v1",
            sha256=hashlib.sha256(raw).hexdigest(),
            size_bytes=len(raw),
        ),
        "initial_lineage_state": _safe_object(
            "pack_comparison/initial_lineage_state.json",
            "idsafe_initial_lineage_state_v1",
            sha256=SHA_C,
            size_bytes=151,
        ),
    }
    return (
        view,
        raw,
        control,
        pack_comparison_raw,
        data_manifest_raw,
        split_manifest_raw,
    )


def _validate_view(
    raw: bytes,
    control: dict[str, object],
    pack_comparison_raw: bytes,
    data_manifest_raw: bytes,
    split_manifest_raw: bytes,
) -> dict[str, object]:
    return _module().validate_selection_pack_view(
        raw,
        control,
        pack_comparison_raw=pack_comparison_raw,
        data_manifest_raw=data_manifest_raw,
        split_manifest_raw=split_manifest_raw,
    )


class InitialLineageStateTests(unittest.TestCase):
    def test_accepts_each_exact_initial_state(self) -> None:
        validate = _module().validate_initial_lineage_state
        for equivalent in (False, True):
            with self.subTest(equivalent=equivalent):
                payload = _initial_payload(equivalent=equivalent)
                self.assertEqual(validate(payload), payload)

    def test_accepts_canonical_raw_bytes_but_rejects_noncanonical_bytes(self) -> None:
        validate = _module().validate_initial_lineage_state
        payload = _initial_payload()
        self.assertEqual(validate(_canonical_bytes(payload)), payload)
        with self.assertRaises(ValueError):
            validate(json.dumps(payload, indent=2).encode("utf-8"))

    def test_rejects_schema_shape_type_and_hash_drift(self) -> None:
        validate = _module().validate_initial_lineage_state
        mutations: list[tuple[str, Any]] = [
            ("missing", lambda p: p.pop("data_manifest_sha256")),
            ("extra", lambda p: p.__setitem__("previous_state", "none")),
            ("bool-version", lambda p: p.__setitem__("schema_version", True)),
            ("wrong-kind", lambda p: p.__setitem__("artifact_kind", "lineage")),
            ("uppercase-hash", lambda p: p.__setitem__("data_manifest_sha256", "A" * 64)),
            ("null", lambda p: p.__setitem__("split_manifest_sha256", None)),
            ("tuple-next", lambda p: p.__setitem__("allowed_next_states", ("candidate_trained_selection_required",))),
            ("pseudo-from", lambda p: p.__setitem__("from_state", None)),
        ]
        for label, mutate in mutations:
            with self.subTest(label=label):
                payload = _initial_payload()
                mutate(payload)
                with self.assertRaises((TypeError, ValueError)):
                    validate(payload)

    def test_rejects_state_equivalence_mismatch_and_genesis(self) -> None:
        validate = _module().validate_initial_lineage_state
        for state, equivalent in [
            ("equivalent_unbound_retrain_required", False),
            ("data_changed_retrain_required", True),
            ("genesis", False),
        ]:
            with self.subTest(state=state):
                payload = _initial_payload(equivalent=equivalent)
                payload["initial_state"] = state
                with self.assertRaises(ValueError):
                    validate(payload)

    def test_rejects_string_subclasses_for_constant_fields(self) -> None:
        class StringSubclass(str):
            pass

        validate = _module().validate_initial_lineage_state
        for field in ("artifact_kind", "legacy_checkpoint_input_provenance"):
            with self.subTest(field=field):
                payload = _initial_payload()
                payload[field] = StringSubclass(payload[field])
                with self.assertRaises(TypeError):
                    validate(payload)


class TransitionTests(unittest.TestCase):
    def test_accepts_only_the_frozen_real_transition_table(self) -> None:
        validate = _module().validate_transition
        allowed = [
            ("equivalent_unbound_retrain_required", "candidate_trained_selection_required"),
            ("data_changed_retrain_required", "candidate_trained_selection_required"),
            ("candidate_trained_selection_required", "candidate_configs_frozen_selection_required"),
            ("candidate_configs_frozen_selection_required", "candidate_selected"),
            ("candidate_configs_frozen_selection_required", "candidate_rejected_m2_blocked"),
            ("candidate_selected", "m2_evidence_complete"),
            ("candidate_selected", "candidate_release_blocked_after_frozen_test"),
        ]
        for source, target in allowed:
            with self.subTest(source=source, target=target):
                self.assertEqual(
                    validate(source, target),
                    {"from_state": source, "to_state": target},
                )

    def test_rejects_null_genesis_self_reverse_and_blocked_reentry(self) -> None:
        validate = _module().validate_transition
        rejected = [
            (None, "data_changed_retrain_required"),
            ("genesis", "data_changed_retrain_required"),
            ("candidate_selected", "candidate_selected"),
            ("candidate_selected", "candidate_configs_frozen_selection_required"),
            ("candidate_rejected_m2_blocked", "candidate_configs_frozen_selection_required"),
            ("candidate_release_blocked_after_frozen_test", "candidate_configs_frozen_selection_required"),
        ]
        for source, target in rejected:
            with self.subTest(source=source, target=target):
                with self.assertRaises((TypeError, ValueError)):
                    validate(source, target)


class InitialClassificationTests(unittest.TestCase):
    def test_equivalence_uses_only_all_byte_identities_and_session_usage(self) -> None:
        legacy, idsafe = _identities()
        self.assertEqual(
            _module().classify_initial_lineage(legacy, idsafe),
            "equivalent_unbound_retrain_required",
        )

    def test_any_byte_or_session_difference_requires_retraining(self) -> None:
        classify = _module().classify_initial_lineage
        for label, mutate in [
            ("merged-sha", lambda i: i["merged_samples"].__setitem__("sha256", SHA_D)),
            ("merged-size", lambda i: i["merged_samples"].__setitem__("size_bytes", 501)),
            ("train-sha", lambda i: i["splits"]["train"].__setitem__("sha256", SHA_D)),
            ("val-size", lambda i: i["splits"]["val"].__setitem__("size_bytes", 999)),
            ("test-sha", lambda i: i["splits"]["test"].__setitem__("sha256", SHA_D)),
            ("sessions", lambda i: i["session_usage"].__setitem__("session_val", "train")),
        ]:
            with self.subTest(label=label):
                legacy, idsafe = _identities()
                mutate(idsafe)
                self.assertEqual(
                    classify(legacy, idsafe),
                    "data_changed_retrain_required",
                )

    def test_equal_counts_never_substitute_for_byte_identity(self) -> None:
        legacy, idsafe = _identities()
        idsafe["merged_samples"]["row_count"] = legacy["merged_samples"]["row_count"]  # type: ignore[index]
        idsafe["merged_samples"]["sha256"] = SHA_D  # type: ignore[index]
        self.assertEqual(
            _module().classify_initial_lineage(legacy, idsafe),
            "data_changed_retrain_required",
        )

    def test_rejects_identity_shape_and_nonlegacy_provenance(self) -> None:
        classify = _module().classify_initial_lineage
        legacy, idsafe = _identities()
        legacy["legacy_checkpoint_input_provenance"] = "claimed_known"
        with self.assertRaises(ValueError):
            classify(legacy, idsafe)
        legacy, idsafe = _identities()
        idsafe["extra"] = 1
        with self.assertRaises(ValueError):
            classify(legacy, idsafe)


class SelectionPackViewTests(unittest.TestCase):
    def test_accepts_exact_canonical_val_only_view_bound_to_control_record(self) -> None:
        view, raw, control, pack_raw, data_raw, split_raw = _view_and_control()
        self.assertEqual(
            _validate_view(raw, control, pack_raw, data_raw, split_raw),
            view,
        )

    def test_accepts_closed_authorities_with_legal_contest_scene_tag(self) -> None:
        view, raw, control, pack_raw, data_raw, split_raw = _view_and_control(
            val_scene_tags=["contest"]
        )
        try:
            validated = _validate_view(raw, control, pack_raw, data_raw, split_raw)
        except ValueError as exc:
            self.fail(f"legal contest scene tag was rejected: {exc}")
        self.assertEqual(
            validated,
            view,
        )

    def test_rejects_noncanonical_json_and_external_digest_or_size_drift(self) -> None:
        view, raw, control, pack_raw, data_raw, split_raw = _view_and_control()
        variants = [
            json.dumps(view, indent=2).encode("utf-8"),
            raw[:-1],
            b"\xef\xbb\xbf" + raw,
            raw.replace(b"\n", b"\r\n"),
        ]
        for candidate in variants:
            with self.subTest(candidate=candidate[:12]):
                with self.assertRaises(ValueError):
                    _validate_view(candidate, control, pack_raw, data_raw, split_raw)
        for field, value in [("sha256", SHA_D), ("size_bytes", len(raw) + 1)]:
            with self.subTest(field=field):
                changed = copy.deepcopy(control)
                changed["selection_pack_view"][field] = value
                with self.assertRaises(ValueError):
                    _validate_view(raw, changed, pack_raw, data_raw, split_raw)

    def test_rejects_control_schema_or_cross_record_mismatch(self) -> None:
        _, raw, control, pack_raw, data_raw, split_raw = _view_and_control()
        mutations = [
            lambda c: c.__setitem__("extra", 1),
            lambda c: c.__setitem__("schema_version", True),
            lambda c: c["selection_pack_view"].__setitem__("schema", "arbitrary"),
            lambda c: c["selection_pack_view"].__setitem__("logical_path", "elsewhere/view.json"),
            lambda c: c["pack_comparison"].__setitem__("sha256", SHA_D),
            lambda c: c["data_manifest"].__setitem__("schema", "legacy_motion_pack_manifest_v1"),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                changed = copy.deepcopy(control)
                mutate(changed)
                with self.assertRaises((TypeError, ValueError)):
                    _validate_view(raw, changed, pack_raw, data_raw, split_raw)

    def test_requires_and_authenticates_all_three_authority_byte_objects(self) -> None:
        _, raw, control, pack_raw, data_raw, split_raw = _view_and_control()
        validate = _module().validate_selection_pack_view
        with self.assertRaises(TypeError):
            validate(raw, control)
        for label, authorities in [
            ("comparison", (pack_raw[:-1], data_raw, split_raw)),
            ("data-manifest", (pack_raw, data_raw[:-1], split_raw)),
            ("split-manifest", (pack_raw, data_raw, split_raw[:-1])),
        ]:
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    _validate_view(raw, control, *authorities)

    def test_rejects_synchronously_resigned_view_that_disagrees_with_authority(self) -> None:
        view, _, control, pack_raw, data_raw, split_raw = _view_and_control()
        view["val_summary"]["class_counts"] = {"vehicle": 2}
        view["val_class_membership"] = ["vehicle"]
        resigned = _canonical_bytes(view)
        control["selection_pack_view"]["sha256"] = hashlib.sha256(resigned).hexdigest()
        control["selection_pack_view"]["size_bytes"] = len(resigned)
        with self.assertRaisesRegex(ValueError, "comparison|authority|summary"):
            _validate_view(resigned, control, pack_raw, data_raw, split_raw)

    def test_rejects_fully_resigned_lowercase_testdata_locator(self) -> None:
        view, _, control, pack_raw, data_raw, split_raw = _view_and_control()
        forged_path = "datasets/testdata/public_video_v2_bytetrack_idsafe_v2/manifest.json"
        control["data_manifest"]["logical_path"] = forged_path
        comparison = json.loads(pack_raw)
        comparison["idsafe"]["data_manifest"]["logical_path"] = forged_path
        pack_raw = _canonical_bytes(comparison)
        full_record = _safe_object(
            "pack_comparison/pack_comparison.json",
            "idsafe_pack_comparison_v1",
            sha256=hashlib.sha256(pack_raw).hexdigest(),
            size_bytes=len(pack_raw),
        )
        control["pack_comparison"] = full_record
        view["full_comparison"] = full_record
        view["data_manifest"]["logical_path"] = forged_path
        resigned = _canonical_bytes(view)
        control["selection_pack_view"]["sha256"] = hashlib.sha256(resigned).hexdigest()
        control["selection_pack_view"]["size_bytes"] = len(resigned)
        with self.assertRaisesRegex(ValueError, "logical_path|test"):
            _validate_view(resigned, control, pack_raw, data_raw, split_raw)

    def test_rejects_resigned_view_with_non_val_manifest_projection(self) -> None:
        view, _, control, pack_raw, data_raw, split_raw = _view_and_control()
        forged_session = {
            "session_id": "forged_val",
            "scene_tags": ["crowded"],
            "source_motion_samples": _safe_object(
                "clips/forged_val/motion_samples.jsonl",
                "motion_prediction_samples_jsonl_v1",
                sha256=SHA_D,
                row_count=2,
            ),
        }
        view["val_sessions"] = [forged_session]
        view["val_session_membership_sha256"] = hashlib.sha256(
            _canonical_bytes([forged_session])
        ).hexdigest()
        view["val_scene_membership"] = {"crowded": ["forged_val"]}
        view["val_summary"]["session_ids"] = ["forged_val"]
        resigned = _canonical_bytes(view)
        control["selection_pack_view"]["sha256"] = hashlib.sha256(resigned).hexdigest()
        control["selection_pack_view"]["size_bytes"] = len(resigned)
        with self.assertRaisesRegex(ValueError, "manifest|authority|session"):
            _validate_view(resigned, control, pack_raw, data_raw, split_raw)

    def test_rejects_recursive_test_runtime_and_self_hash_leakage(self) -> None:
        for label, mutate in [
            ("self-hash", lambda v: v.__setitem__("selection_pack_view_sha256", SHA_A)),
            ("test-field", lambda v: v["val_summary"].__setitem__("test_count", 1)),
            ("camel-test-field", lambda v: v["val_summary"].__setitem__("testSession", "x")),
            ("mixed-test-field", lambda v: v["val_summary"].__setitem__("TeStDaTa", "x")),
            ("runtime-field", lambda v: v["val_sessions"][0].__setitem__("run_id", "x")),
            (
                "test-path",
                lambda v: v["val_split"].__setitem__(
                    "logical_path", "splits/motion_samples_test.jsonl"
                ),
            ),
        ]:
            with self.subTest(label=label):
                view, _, control, pack_raw, data_raw, split_raw = _view_and_control()
                mutate(view)
                raw = _canonical_bytes(view)
                control["selection_pack_view"]["sha256"] = hashlib.sha256(raw).hexdigest()
                control["selection_pack_view"]["size_bytes"] = len(raw)
                with self.assertRaises(ValueError):
                    _validate_view(raw, control, pack_raw, data_raw, split_raw)

    def test_rejects_membership_summary_and_partition_inconsistency(self) -> None:
        for label, mutate in [
            ("membership-digest", lambda v: v.__setitem__("val_session_membership_sha256", SHA_A)),
            ("duplicate-tags", lambda v: v["val_sessions"][0].__setitem__("scene_tags", ["crowded", "pedestrian", "pedestrian"])),
            ("class-membership", lambda v: v.__setitem__("val_class_membership", ["vehicle"])),
            ("scene-membership", lambda v: v["val_scene_membership"].__setitem__("crowded", [])),
            ("summary-session", lambda v: v["val_summary"].__setitem__("session_ids", ["forged"])),
            ("summary-count", lambda v: v["val_summary"].__setitem__("row_count", 3)),
            ("usage", lambda v: v["val_split"].__setitem__("usage", "test")),
        ]:
            with self.subTest(label=label):
                view, _, control, pack_raw, data_raw, split_raw = _view_and_control()
                mutate(view)
                raw = _canonical_bytes(view)
                control["selection_pack_view"]["sha256"] = hashlib.sha256(raw).hexdigest()
                control["selection_pack_view"]["size_bytes"] = len(raw)
                with self.assertRaises(ValueError):
                    _validate_view(raw, control, pack_raw, data_raw, split_raw)

    def test_rejects_nonfinite_numbers_duplicate_keys_and_unsafe_paths(self) -> None:
        view, _, control, pack_raw, data_raw, split_raw = _view_and_control()
        nonfinite = _canonical_bytes(view).replace(b'"row_count":2', b'"row_count":NaN', 1)
        control["selection_pack_view"]["sha256"] = hashlib.sha256(nonfinite).hexdigest()
        control["selection_pack_view"]["size_bytes"] = len(nonfinite)
        with self.assertRaises(ValueError):
            _validate_view(nonfinite, control, pack_raw, data_raw, split_raw)

        view, _, control, pack_raw, data_raw, split_raw = _view_and_control()
        raw = _canonical_bytes(view)
        duplicate = raw.replace(
            b'{"artifact_kind":"val_only_selection_view",',
            b'{"artifact_kind":"val_only_selection_view","artifact_kind":"val_only_selection_view",',
            1,
        )
        control["selection_pack_view"]["sha256"] = hashlib.sha256(duplicate).hexdigest()
        control["selection_pack_view"]["size_bytes"] = len(duplicate)
        with self.assertRaises(ValueError):
            _validate_view(duplicate, control, pack_raw, data_raw, split_raw)

        for path in [
            "/abs/view.json",
            "C:/view.json",
            "pack_comparison\\view.json",
            "pack_comparison/../view.json",
            "pack_comparison/bad?.json",
            "pack_comparison/bad*.json",
            "pack_comparison/bad<name>.json",
            'pack_comparison/bad"name.json',
            "pack_comparison/bad|name.json",
            "pack_comparison/trailing. /view.json",
        ]:
            with self.subTest(path=path):
                _, raw, control, pack_raw, data_raw, split_raw = _view_and_control()
                control["selection_pack_view"]["logical_path"] = path
                with self.assertRaises(ValueError):
                    _validate_view(raw, control, pack_raw, data_raw, split_raw)


if __name__ == "__main__":
    unittest.main()
