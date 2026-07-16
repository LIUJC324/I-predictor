from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch


def _canonical(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def _record(path: str, raw: bytes, schema: str, rows: int = 1) -> dict[str, object]:
    return {
        "logical_path": path,
        "row_count": rows,
        "schema": schema,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
    }


def _sample(session_id: str) -> bytes:
    def observation(center: float) -> dict[str, object]:
        return {
            "angle": 0.0,
            "center_x": center,
            "center_y": center,
            "confidence": 0.9,
            "height": 2.0,
            "quality": {
                "association_score": 1.0,
                "modality_quality": 1.0,
                "occlusion_score": 0.0,
            },
            "velocity_x": 1.0,
            "velocity_y": 1.0,
            "width": 2.0,
        }

    return _canonical(
        {
            "class_name": "car",
            "future": [observation(2.0)],
            "history": [observation(1.0)],
            "sample_id": f"{session_id}_1",
            "session_id": session_id,
        }
    )


class _Fixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.train_raw = _sample("train_session")
        self.val_raw = _sample("val_session")
        self.test_raw = b"TEST-MUST-STAY-OPAQUE"
        split_dir = root / "datasets/pack/splits"
        split_dir.mkdir(parents=True)
        self.train = split_dir / "train.jsonl"
        self.val = split_dir / "val.jsonl"
        self.test = split_dir / "test.jsonl"
        self.train.write_bytes(self.train_raw)
        self.val.write_bytes(self.val_raw)
        self.test.write_bytes(self.test_raw)

        config_stub = root / "configs/public.yaml"
        config_stub.parent.mkdir(parents=True)
        config_stub.write_bytes(b"name: fixture\n")
        config_record = _record(
            "configs/public.yaml", config_stub.read_bytes(), "source_pack_config_yaml_v1"
        )
        self.manifest = root / "datasets/pack/manifest.json"
        manifest_payload = {
            "clips": [
                {
                    "motion_samples": _record(
                        "clips/train_session/motion_samples.jsonl",
                        self.train_raw,
                        "motion_prediction_samples_jsonl_v1",
                        1,
                    ),
                    "session_id": "train_session",
                    "usage": "train",
                },
                {
                    "motion_samples": _record(
                        "clips/val_session/motion_samples.jsonl",
                        self.val_raw,
                        "motion_prediction_samples_jsonl_v1",
                        1,
                    ),
                    "session_id": "val_session",
                    "usage": "val",
                },
                {
                    "motion_samples": _record(
                        "clips/test_session/motion_samples.jsonl",
                        self.test_raw,
                        "motion_prediction_samples_jsonl_v1",
                        1,
                    ),
                    "session_id": "test_session",
                    "usage": "test",
                },
            ],
            "logical_root": "pack",
            "schema_version": 2,
            "source_pack": {"config": config_record, "name": "fixture"},
            "tracker_contract": {
                "adapter_version": "ultralytics_instance_scoped_ids_v2",
                "assignment_package": "lap",
                "assignment_package_min_version": "0.5.12",
                "assignment_package_version": "0.5.13",
                "backend_package": "ultralytics",
                "backend_package_version": "8.4.37",
                "byte_track_instance_scoped_ids": True,
                "python_version": "3.11",
                "tracker_type": "byte_track",
            },
        }
        manifest_raw = _canonical(manifest_payload)
        self.manifest.write_bytes(manifest_raw)

        self.split_manifest = split_dir / "manifest.json"
        split_payload = {
            "artifact_kind": "idsafe_motion_samples_split_manifest",
            "data_manifest": _record(
                "manifest.json", manifest_raw, "idsafe_motion_pack_manifest_v2"
            ),
            "logical_root": "pack",
            "outputs": {
                "test": {
                    **_record(
                        "splits/test.jsonl",
                        self.test_raw,
                        "motion_prediction_samples_jsonl_v1",
                        1,
                    ),
                    "usage": "test",
                },
                "train": {
                    **_record(
                        "splits/train.jsonl",
                        self.train_raw,
                        "motion_prediction_samples_jsonl_v1",
                        1,
                    ),
                    "usage": "train",
                },
                "val": {
                    **_record(
                        "splits/val.jsonl",
                        self.val_raw,
                        "motion_prediction_samples_jsonl_v1",
                        1,
                    ),
                    "usage": "val",
                },
            },
            "pack_config": config_record,
            "schema_version": 1,
            "sessions": [
                {"input_row_count": 1, "session_id": "train_session", "usage": "train"},
                {"input_row_count": 1, "session_id": "val_session", "usage": "val"},
                {"input_row_count": 1, "session_id": "test_session", "usage": "test"},
            ],
        }
        self.split_manifest.write_bytes(_canonical(split_payload))

        self.lineage = (
            root
            / "outputs/idsafe_pretraining/runs/pretrain_fixture/pack_comparison/initial_lineage_state.json"
        )
        self.lineage.parent.mkdir(parents=True)
        lineage_raw = _canonical(
            {
                    "allowed_next_states": ["candidate_trained_selection_required"],
                    "artifact_kind": "idsafe_initial_lineage_state",
                    "data_equivalence": False,
                    "data_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
                    "initial_state": "data_changed_retrain_required",
                    "legacy_checkpoint_input_provenance": "legacy_unbound",
                    "legacy_inventory_lock_sha256": "1" * 64,
                    "pack_comparison": _record(
                        "pack_comparison/pack_comparison.json",
                        b"comparison",
                        "idsafe_pack_comparison_v1",
                    ),
                    "schema_version": 1,
                    "selection_pack_view": _record(
                        "pack_comparison/selection_pack_view.json",
                        b"view",
                        "val_only_selection_view_v1",
                    ),
                    "split_manifest_sha256": hashlib.sha256(
                        self.split_manifest.read_bytes()
                    ).hexdigest(),
            }
        )
        self.lineage.write_bytes(lineage_raw)
        index = root / "outputs/idsafe_pretraining/pack_comparison_index.json"
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_bytes(
            _canonical(
                {
                    "artifact_kind": "idsafe_pack_comparison_index",
                    "control_record": _record(
                        "runs/pretrain_fixture/pack_comparison/control_record.json",
                        b"control",
                        "idsafe_pack_comparison_control_record_v1",
                    ),
                    "initial_lineage_state": _record(
                        "runs/pretrain_fixture/pack_comparison/initial_lineage_state.json",
                        lineage_raw,
                        "idsafe_initial_lineage_state_v1",
                    ),
                    "pack_comparison": _record(
                        "runs/pretrain_fixture/pack_comparison/pack_comparison.json",
                        b"comparison",
                        "idsafe_pack_comparison_v1",
                    ),
                    "schema_version": 1,
                    "selection_pack_view": _record(
                        "runs/pretrain_fixture/pack_comparison/selection_pack_view.json",
                        b"view",
                        "val_only_selection_view_v1",
                    ),
                }
            )
        )

        self.config = root / "configs/train.yaml"
        self.config.write_text(
            "\n".join(
                (
                    "project_name: fixture",
                    "seed: 42",
                    "data:",
                    "  train_samples_path: ./datasets/pack/splits/train.jsonl",
                    "  val_samples_path: ./datasets/pack/splits/val.jsonl",
                    "  split_manifest: ./datasets/pack/splits/manifest.json",
                    "  data_version_manifest: ./datasets/pack/manifest.json",
                    "  pack_config: ./configs/public.yaml",
                    "model:",
                    "  architecture: transformer_fusion",
                    "  future_steps: 1",
                    "  state_dim: 10",
                    "  quality_dim: 6",
                    "  error_dim: 4",
                    "  hidden_dim: 8",
                    "  spatial_channels: 6",
                    "  transformer_layers: 1",
                    "  transformer_heads: 1",
                    "  transformer_ff_dim: 16",
                    "  dropout: 0.0",
                    "  max_history_len: 4",
                    "train:",
                    "  epochs: 1",
                    "  batch_size: 1",
                    "  num_workers: 0",
                    "  lr: 0.001",
                    "  output_dir: ./outputs/legacy",
                    "  resume_from: null",
                    "  device: cpu",
                )
            )
            + "\n",
            encoding="utf-8",
        )

    def args(self) -> Namespace:
        return Namespace(
            config=self.config,
            device="cpu",
            epochs=1,
            lineage_decision=self.lineage,
            output_root=self.root / "outputs/candidate_runs",
            reinit_schedule=True,
            require_clean_source=True,
            resume_from=None,
            run_id="fixture_run",
        )


class TrainingProvenanceTests(unittest.TestCase):
    def _git_state(self, dirty: bool = False) -> dict[str, object]:
        return {
            "git_dirty": dirty,
            "git_dirty_content_sha256": "d" * 64 if dirty else hashlib.sha256(b"[]\n").hexdigest(),
            "git_dirty_paths": ["src/drift.py"] if dirty else [],
            "git_revision": "a" * 40,
        }

    def test_eval_dynamic_loader_can_import_training_helpers(self) -> None:
        from scripts.eval_motion_predictor import _load_train_helpers

        helpers = _load_train_helpers()
        self.assertTrue(callable(helpers.build_train_val_datasets))

    def test_formal_preflight_never_opens_test_and_binds_transition(self) -> None:
        from scripts import train_motion_predictor as training

        with tempfile.TemporaryDirectory() as tmp:
            fixture = _Fixture(Path(tmp))
            cfg = training.load_config(fixture.config)
            real_open = Path.open

            def guarded_open(path: Path, *args: object, **kwargs: object):
                if path.resolve() == fixture.test.resolve():
                    raise AssertionError("formal preflight opened test rows")
                return real_open(path, *args, **kwargs)

            with (
                patch.object(training, "PROJECT_ROOT", fixture.root),
                patch.object(training, "_capture_git_state", return_value=self._git_state()),
                patch.object(Path, "open", guarded_open),
            ):
                plan = training.prepare_formal_training(
                    args=fixture.args(), cfg=cfg, config_raw=fixture.config.read_bytes()
                )

            provenance = plan.input_provenance
            self.assertEqual(
                provenance["lineage"]["transition"],
                {
                    "from_state": "data_changed_retrain_required",
                    "to_state": "candidate_trained_selection_required",
                },
            )
            self.assertEqual(provenance["data"]["train"]["session_ids"], ["train_session"])
            self.assertEqual(provenance["data"]["val"]["session_ids"], ["val_session"])
            self.assertEqual(provenance["data"]["test_reference"]["usage"], "test")
            self.assertFalse(provenance["data"]["test_policy"]["rows_decoded"])
            self.assertNotIn("test_session", json.dumps(provenance["data"]["train"]))

    def test_formal_preflight_rejects_dirty_source_and_hash_drift(self) -> None:
        from scripts import train_motion_predictor as training

        with tempfile.TemporaryDirectory() as tmp:
            fixture = _Fixture(Path(tmp))
            cfg = training.load_config(fixture.config)
            with (
                patch.object(training, "PROJECT_ROOT", fixture.root),
                patch.object(training, "_capture_git_state", return_value=self._git_state(True)),
            ):
                with self.assertRaisesRegex(ValueError, "clean|dirty"):
                    training.prepare_formal_training(
                        args=fixture.args(), cfg=cfg, config_raw=fixture.config.read_bytes()
                    )

            fixture.train.write_bytes(fixture.train_raw + b"drift")
            with (
                patch.object(training, "PROJECT_ROOT", fixture.root),
                patch.object(training, "_capture_git_state", return_value=self._git_state()),
            ):
                with self.assertRaisesRegex(ValueError, "train|SHA-256|size"):
                    training.prepare_formal_training(
                        args=fixture.args(), cfg=cfg, config_raw=fixture.config.read_bytes()
                    )

    def test_formal_preflight_rejects_null_or_genesis_lineage(self) -> None:
        from scripts import train_motion_predictor as training

        with tempfile.TemporaryDirectory() as tmp:
            fixture = _Fixture(Path(tmp))
            cfg = training.load_config(fixture.config)
            for payload in (None, {"initial_state": "genesis"}):
                fixture.lineage.write_bytes(_canonical(payload))
                with self.subTest(payload=payload):
                    with (
                        patch.object(training, "PROJECT_ROOT", fixture.root),
                        patch.object(
                            training,
                            "_capture_git_state",
                            return_value=self._git_state(),
                        ),
                    ):
                        with self.assertRaises((TypeError, ValueError)):
                            training.prepare_formal_training(
                                args=fixture.args(),
                                cfg=cfg,
                                config_raw=fixture.config.read_bytes(),
                            )

    def test_formal_arguments_are_all_or_nothing(self) -> None:
        from scripts import train_motion_predictor as training

        partial = Namespace(
            lineage_decision=None,
            output_root=Path("outputs/runs"),
            require_clean_source=False,
            run_id="partial",
        )
        with self.assertRaisesRegex(ValueError, "requires.*together"):
            training._formal_arguments(partial)

    def test_formal_config_rejects_duplicate_yaml_keys(self) -> None:
        from scripts import train_motion_predictor as training

        with tempfile.TemporaryDirectory() as tmp:
            fixture = _Fixture(Path(tmp))
            fixture.config.write_bytes(
                fixture.config.read_bytes() + b"project_name: duplicate\n"
            )
            cfg = training.load_config(fixture.config)
            with (
                patch.object(training, "PROJECT_ROOT", fixture.root),
                patch.object(training, "_capture_git_state", return_value=self._git_state()),
            ):
                with self.assertRaisesRegex(ValueError, "duplicate YAML key"):
                    training.prepare_formal_training(
                        args=fixture.args(), cfg=cfg, config_raw=fixture.config.read_bytes()
                    )

    def test_formal_resume_requires_embedded_provenance(self) -> None:
        import torch

        from scripts import train_motion_predictor as training

        with tempfile.TemporaryDirectory() as tmp:
            fixture = _Fixture(Path(tmp))
            resume = fixture.root / "outputs/legacy.pt"
            resume.parent.mkdir(exist_ok=True)
            torch.save({"model_state_dict": {}}, resume)
            cfg = training.load_config(fixture.config)
            args = fixture.args()
            args.resume_from = resume
            with (
                patch.object(training, "PROJECT_ROOT", fixture.root),
                patch.object(training, "_capture_git_state", return_value=self._git_state()),
            ):
                with self.assertRaisesRegex(ValueError, "missing embedded"):
                    training.prepare_formal_training(
                        args=args, cfg=cfg, config_raw=fixture.config.read_bytes()
                    )

    def test_data_changed_lineage_disables_configured_legacy_unbound_resume(self) -> None:
        import torch

        from scripts import train_motion_predictor as training

        with tempfile.TemporaryDirectory() as tmp:
            fixture = _Fixture(Path(tmp))
            resume = fixture.root / "outputs/legacy.pt"
            resume.parent.mkdir(exist_ok=True)
            torch.save({"model_state_dict": {}}, resume)
            fixture.config.write_text(
                fixture.config.read_text(encoding="utf-8").replace(
                    "resume_from: null", "resume_from: outputs/legacy.pt"
                ),
                encoding="utf-8",
            )
            cfg = training.load_config(fixture.config)
            with (
                patch.object(training, "PROJECT_ROOT", fixture.root),
                patch.object(training, "_capture_git_state", return_value=self._git_state()),
            ):
                plan = training.prepare_formal_training(
                    args=fixture.args(), cfg=cfg, config_raw=fixture.config.read_bytes()
                )
            self.assertIsNone(plan.resume_path)
            self.assertIsNone(plan.effective_config["train"]["resume_from"])
            self.assertEqual(
                plan.input_provenance["resume"]["resolution"],
                "disabled_data_changed_legacy_unbound",
            )
            self.assertIsNone(
                plan.input_provenance["resume"]["embedded_provenance"]
            )

    def test_candidate_digest_is_external_and_detects_object_tampering(self) -> None:
        from scripts import train_motion_predictor as training

        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / "candidate"
            candidate.mkdir()
            provenance_raw = _canonical({"artifact_kind": "idsafe_training_input_provenance"})
            (candidate / "input_provenance.json").write_bytes(provenance_raw)
            (candidate / "best.pt").write_bytes(b"best")
            (candidate / "last.pt").write_bytes(b"last")
            manifest = training.write_candidate_bundle(
                candidate,
                input_provenance_sha256=hashlib.sha256(provenance_raw).hexdigest(),
                transition={
                    "from_state": "data_changed_retrain_required",
                    "to_state": "candidate_trained_selection_required",
                },
                best_metrics={"fde": 1.0},
            )
            self.assertNotIn("candidate_bundle_sha256", manifest)
            envelope = json.loads((candidate / "sealed_bundle_envelope.json").read_bytes())
            self.assertEqual(
                envelope["candidate_bundle_sha256"],
                hashlib.sha256(_canonical(envelope["digest_payload"])).hexdigest(),
            )
            training.verify_candidate_bundle(candidate)
            (candidate / "best.pt").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "best|SHA-256|size|digest"):
                training.verify_candidate_bundle(candidate)

    def test_checkpoint_fields_embed_identical_provenance(self) -> None:
        from scripts import train_motion_predictor as training

        provenance = {"artifact_kind": "idsafe_training_input_provenance", "schema_version": 1}
        digest = hashlib.sha256(_canonical(provenance)).hexdigest()
        payload = training.build_checkpoint_payload(
            model_state_dict={"weight": 1},
            optimizer_state_dict={"step": 1},
            config={"model": {}},
            epoch=1,
            metrics={"fde": 1.0},
            best_fde=1.0,
            history=[],
            training_provenance=provenance,
            input_provenance_sha256=digest,
        )
        self.assertEqual(payload["training_provenance"], provenance)
        self.assertEqual(payload["input_provenance_sha256"], digest)

    def test_tiny_formal_training_seals_checkpoints_without_test_read(self) -> None:
        import torch

        from scripts import train_motion_predictor as training

        with tempfile.TemporaryDirectory() as tmp:
            fixture = _Fixture(Path(tmp))
            output_root = fixture.root / "outputs/idsafe_candidate_runs"
            argv = [
                "scripts/train_motion_predictor.py",
                "--config",
                str(fixture.config),
                "--device",
                "cpu",
                "--epochs",
                "1",
                "--reinit-schedule",
                "--lineage-decision",
                str(fixture.lineage),
                "--run-id",
                "tiny_formal",
                "--output-root",
                str(output_root),
                "--require-clean-source",
            ]
            real_open = Path.open

            def guarded_open(path: Path, *args: object, **kwargs: object):
                if path.resolve() == fixture.test.resolve():
                    raise AssertionError("formal training opened test rows")
                return real_open(path, *args, **kwargs)

            previous_cwd = Path.cwd()
            try:
                os.chdir(fixture.root)
                with (
                    patch.object(training, "PROJECT_ROOT", fixture.root),
                    patch.object(
                        training,
                        "_capture_git_state",
                        return_value=self._git_state(),
                    ),
                    patch.object(Path, "open", guarded_open),
                    patch.object(sys, "argv", argv),
                ):
                    training.main()
            finally:
                os.chdir(previous_cwd)

            candidate = output_root / "tiny_formal/candidate"
            training.verify_candidate_bundle(candidate)
            provenance = json.loads((candidate / "input_provenance.json").read_bytes())
            provenance_sha256 = hashlib.sha256(
                (candidate / "input_provenance.json").read_bytes()
            ).hexdigest()
            for name in ("best.pt", "last.pt"):
                checkpoint = torch.load(
                    candidate / name, map_location="cpu", weights_only=False
                )
                self.assertEqual(checkpoint["training_provenance"], provenance)
                self.assertEqual(
                    checkpoint["input_provenance_sha256"], provenance_sha256
                )


if __name__ == "__main__":
    unittest.main()
