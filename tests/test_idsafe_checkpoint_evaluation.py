from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _canonical(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


class IdsafeCheckpointEvaluationTests(unittest.TestCase):
    def test_same_run_authority_overrides_are_paired_exact_and_byte_identical(self) -> None:
        from scripts import run_idsafe_checkpoint_evaluation as evaluation

        configured_view = (
            PROJECT_ROOT
            / "outputs/idsafe_pretraining/runs/idsafe_pretrain_20260716T145510Z/pack_comparison/selection_pack_view.json"
        )
        configured_control = configured_view.parent / "control_record.json"
        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            same_run = output_root / "run_a/pack_comparison"
            same_run.mkdir(parents=True)
            view = same_run / "selection_pack_view.json"
            control = same_run / "control_record.json"
            view.write_bytes(configured_view.read_bytes())
            control.write_bytes(configured_control.read_bytes())
            self.assertEqual(
                evaluation.resolve_selection_authority_paths(
                    configured_view=configured_view,
                    configured_control=configured_control,
                    output_root=output_root,
                    run_id="run_a",
                    view_override=view,
                    control_override=control,
                ),
                (view.resolve(), control.resolve()),
            )
            with self.assertRaisesRegex(ValueError, "together|paired"):
                evaluation.resolve_selection_authority_paths(
                    configured_view=configured_view,
                    configured_control=configured_control,
                    output_root=output_root,
                    run_id="run_a",
                    view_override=view,
                    control_override=None,
                )
            wrong = same_run / "wrong.json"
            wrong.write_bytes(view.read_bytes())
            with self.assertRaisesRegex(ValueError, "same-run|path"):
                evaluation.resolve_selection_authority_paths(
                    configured_view=configured_view,
                    configured_control=configured_control,
                    output_root=output_root,
                    run_id="run_a",
                    view_override=wrong,
                    control_override=control,
                )
            view.write_bytes(view.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "frozen|byte"):
                evaluation.resolve_selection_authority_paths(
                    configured_view=configured_view,
                    configured_control=configured_control,
                    output_root=output_root,
                    run_id="run_a",
                    view_override=view,
                    control_override=control,
                )

    def test_existing_evaluation_children_require_paired_same_run_outputs(self) -> None:
        from scripts import calibrate_uncertainty_threshold as calibration
        from scripts import run_baseline_comparison as baseline

        partial = Namespace(run_id="run_a", output_root=None)
        for module in (baseline, calibration):
            with self.subTest(module=module.__name__):
                with self.assertRaisesRegex(ValueError, "together"):
                    module._formal_component(partial)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline_args = Namespace(run_id="run_a", output_root=root)
            calibration_args = Namespace(run_id="run_a", output_root=root)
            self.assertEqual(
                baseline._formal_component(baseline_args),
                root / "run_a/baseline_comparison",
            )
            self.assertEqual(
                calibration._formal_component(calibration_args),
                root / "run_a/uncertainty_calibration",
            )
            with self.assertRaises(FileExistsError):
                baseline._formal_component(baseline_args)

    def test_materialized_config_is_formal_and_unresolved_projection_is_structural_only(self) -> None:
        from scripts import run_idsafe_checkpoint_evaluation as evaluation

        config = evaluation.load_config(
            PROJECT_ROOT / "configs/idsafe_checkpoint_evaluation.yaml"
        )
        evaluation.validate_evaluation_config(config, allow_unresolved=False)
        structural = dict(config)
        structural["candidate_binding"] = "unresolved"
        evaluation.validate_evaluation_config(structural, allow_unresolved=True)
        with self.assertRaisesRegex(ValueError, "unresolved"):
            evaluation.validate_evaluation_config(structural, allow_unresolved=False)

    def test_selection_authority_never_opens_full_comparison_or_test(self) -> None:
        from scripts import run_idsafe_checkpoint_evaluation as evaluation

        source = (
            PROJECT_ROOT
            / "outputs/idsafe_pretraining/runs/idsafe_pretrain_20260716T145510Z/pack_comparison"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            view = root / "selection_pack_view.json"
            control = root / "control_record.json"
            data = root / "manifest.json"
            split = root / "split_manifest.json"
            view.write_bytes((source / "selection_pack_view.json").read_bytes())
            control.write_bytes((source / "control_record.json").read_bytes())
            data.write_bytes(
                (
                    PROJECT_ROOT
                    / "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json"
                ).read_bytes()
            )
            split.write_bytes(
                (
                    PROJECT_ROOT
                    / "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/splits/motion_samples_split_manifest.json"
                ).read_bytes()
            )
            forbidden_full = root / "pack_comparison.json"
            forbidden_test = root / "motion_samples_test.jsonl"
            forbidden_full.write_bytes(b"must-not-open")
            forbidden_test.write_bytes(b"must-not-open")
            real_open = Path.open

            def guarded_open(path: Path, *args: object, **kwargs: object):
                if path.resolve() in {forbidden_full.resolve(), forbidden_test.resolve()}:
                    raise AssertionError("selection phase opened forbidden evidence")
                return real_open(path, *args, **kwargs)

            with patch.object(Path, "open", guarded_open):
                authority = evaluation.load_selection_authority(
                    selection_pack_view=view,
                    comparison_control_record=control,
                    data_manifest=data,
                    split_manifest=split,
                )
            self.assertEqual(authority["view"]["artifact_kind"], "val_only_selection_view")
            self.assertFalse(authority["test_rows_decoded"])
            self.assertNotIn("test", json.dumps(authority["view"]))

    def test_selection_view_rejects_self_hash_and_test_injection(self) -> None:
        from scripts import run_idsafe_checkpoint_evaluation as evaluation

        source = (
            PROJECT_ROOT
            / "outputs/idsafe_pretraining/runs/idsafe_pretrain_20260716T145510Z/pack_comparison"
        )
        view = json.loads((source / "selection_pack_view.json").read_bytes())
        for key, value in (
            ("selection_pack_view_sha256", "a" * 64),
            ("test_metric", {"fde": 1.0}),
            ("overall_test", {}),
            ("test_path", "splits/motion_samples_test.jsonl"),
        ):
            tampered = dict(view)
            tampered[key] = value
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "forbidden|keys|test|self"):
                    evaluation.validate_selection_view_payload(tampered)

    def test_slice_membership_discloses_overlap_without_double_counting(self) -> None:
        from scripts import run_idsafe_checkpoint_evaluation as evaluation

        view = json.loads(
            (
                PROJECT_ROOT
                / "outputs/idsafe_pretraining/runs/idsafe_pretrain_20260716T145510Z/pack_comparison/selection_pack_view.json"
            ).read_bytes()
        )
        samples = [
            {"sample_id": "n1", "session_id": "mixkit_42039_night_traffic_car_view", "class_name": "car"},
            {"sample_id": "n2", "session_id": "mixkit_42039_night_traffic_car_view", "class_name": "person"},
            {"sample_id": "c1", "session_id": "mixkit_4401_crosswalk_crowd", "class_name": "car"},
            {"sample_id": "c2", "session_id": "mixkit_4401_crosswalk_crowd", "class_name": "person"},
        ]
        disclosure = evaluation.build_slice_membership(samples, view)
        self.assertEqual(disclosure["unique_sample_count"], 4)
        self.assertEqual(disclosure["slice_assignment_count"], 8)
        self.assertEqual(disclosure["duplicate_assignment_count"], 4)
        self.assertEqual(disclosure["overlap_matrix"]["night"]["low_light"], 2)
        self.assertEqual(disclosure["overlap_matrix"]["crowded"]["mixed_traffic"], 2)
        self.assertIn(["low_light", "night"], disclosure["duplicate_groups"])
        self.assertIn(["crowded", "mixed_traffic"], disclosure["duplicate_groups"])
        self.assertEqual(
            disclosure["slice_membership_sha256"],
            hashlib.sha256(_canonical(disclosure["sample_membership"])).hexdigest(),
        )

    def test_selection_manifest_is_finite_complete_and_test_blind(self) -> None:
        from scripts import run_idsafe_checkpoint_evaluation as evaluation

        view = json.loads(
            (
                PROJECT_ROOT
                / "outputs/idsafe_pretraining/runs/idsafe_pretrain_20260716T145510Z/pack_comparison/selection_pack_view.json"
            ).read_bytes()
        )
        samples = [
            {"sample_id": "n1", "session_id": "mixkit_42039_night_traffic_car_view", "class_name": "car"},
            {"sample_id": "n2", "session_id": "mixkit_42039_night_traffic_car_view", "class_name": "person"},
            {"sample_id": "c1", "session_id": "mixkit_4401_crosswalk_crowd", "class_name": "car"},
            {"sample_id": "c2", "session_id": "mixkit_4401_crosswalk_crowd", "class_name": "person"},
        ]
        model_ids = [
            "kitti_v2_20260420",
            "target_domain_v1_20260624",
            "public_v2_bytetrack_20260710",
            "candidate",
            "constant_velocity",
        ]
        rows = {}
        for offset, model_id in enumerate(model_ids):
            rows[model_id] = [
                {
                    **sample,
                    "ade": 1.0 + offset,
                    "fde": 2.0 + offset,
                    "velocity_l1": 3.0 + offset,
                    "point_rmse": 4.0 + offset,
                    "mean_uncertainty": 0.1 * index,
                }
                for index, sample in enumerate(samples)
            ]
        manifest = evaluation.build_selection_evaluation_manifest(
            view=view,
            view_sha256="a" * 64,
            config_sha256="b" * 64,
            effective_config_sha256="c" * 64,
            data_manifest_sha256="d" * 64,
            split_manifest_sha256="e" * 64,
            checkpoint_rows=rows,
            expected_checkpoint_ids=model_ids,
            candidate_lineage={
                "candidate_bundle_sha256": "f" * 64,
                "checkpoint_sha256": "1" * 64,
                "input_provenance_sha256": "2" * 64,
            },
            retention_target=0.8,
            retention_tolerance=0.01,
        )
        self.assertEqual(manifest["artifact_kind"], "idsafe_selection_evaluation")
        self.assertEqual(set(manifest["models"]), set(model_ids))
        self.assertFalse(manifest["test_policy"]["rows_decoded"])
        encoded = json.dumps(manifest).lower()
        self.assertNotIn("overall_test", encoded)
        self.assertNotIn("motion_samples_test", encoded)
        self.assertEqual(manifest["models"]["candidate"]["overall"]["sample_count"], 4)
        self.assertTrue(
            abs(manifest["models"]["candidate"]["matched_retention"]["retention_rate"] - 0.75)
            <= 0.06
        )

        broken = {key: list(value) for key, value in rows.items()}
        broken["candidate"] = [dict(item) for item in broken["candidate"]]
        broken["candidate"][0]["fde"] = math.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            evaluation.build_selection_evaluation_manifest(
                view=view,
                view_sha256="a" * 64,
                config_sha256="b" * 64,
                effective_config_sha256="c" * 64,
                data_manifest_sha256="d" * 64,
                split_manifest_sha256="e" * 64,
                checkpoint_rows=broken,
                expected_checkpoint_ids=model_ids,
                candidate_lineage={
                    "candidate_bundle_sha256": "f" * 64,
                    "checkpoint_sha256": "1" * 64,
                    "input_provenance_sha256": "2" * 64,
                },
                retention_target=0.8,
                retention_tolerance=0.01,
            )

    def test_final_test_phase_requires_frozen_selection_and_parent_grant(self) -> None:
        from scripts import run_idsafe_checkpoint_evaluation as evaluation

        frozen = {
            "artifact_kind": "idsafe_selection_decision",
            "state": "candidate_selected",
            "candidate_bundle_sha256": "a" * 64,
            "evaluation_manifest_sha256": "b" * 64,
        }
        grant = {
            "artifact_kind": "idsafe_test_access_grant",
            "candidate_bundle_sha256": "a" * 64,
            "selection_decision_sha256": "c" * 64,
            "split_sha256": "d" * 64,
            "status": "granted",
        }
        evaluation.validate_final_test_authority(frozen, grant)
        with self.assertRaisesRegex(ValueError, "selected|frozen"):
            evaluation.validate_final_test_authority({**frozen, "state": "candidate_rejected_m2_blocked"}, grant)
        with self.assertRaisesRegex(ValueError, "grant|candidate"):
            evaluation.validate_final_test_authority(frozen, {**grant, "candidate_bundle_sha256": "e" * 64})


if __name__ == "__main__":
    unittest.main()
