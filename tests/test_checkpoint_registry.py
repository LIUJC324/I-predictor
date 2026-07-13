from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

import src.prediction as prediction_api

from src.prediction import CheckpointRegistry as PublicCheckpointRegistry
from src.prediction.checkpoint_registry import (
    CheckpointResolutionError,
    CheckpointRegistry,
)


def write_checkpoint(path: Path, *, future_steps: int = 5, agent_centric: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": {"weight": torch.tensor([1.0])},
            "config": {
                "model": {
                    "architecture": "transformer_fusion",
                    "state_dim": 10,
                    "quality_dim": 6,
                    "future_steps": future_steps,
                },
                "data": {
                    "agent_centric": agent_centric,
                    "motion_dt": 0.1,
                    "quality_feature_schema": "legacy_v1",
                },
            },
        },
        path,
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_registry(
    path: Path,
    *,
    primary_path: Path,
    primary_hash: str,
    fallback_path: Path,
    fallback_hash: str,
    primary_trackers: list[str] | None = None,
) -> None:
    payload = {
        "schema_version": 1,
        "checkpoints": {
            "primary": {
                "path": str(primary_path),
                "sha256": primary_hash,
                "lifecycle": "candidate",
                "coordinate_frame": "pixel",
                "agent_centric": False,
                "tracker_types": primary_trackers or ["byte_track"],
                "max_mean_uncertainty": 51.0,
                "model_contract": {
                    "architecture": "transformer_fusion",
                    "state_dim": 10,
                    "quality_dim": 6,
                    "future_steps": 5,
                },
                "data_contract": {
                    "motion_dt": 0.1,
                    "quality_feature_schema": "legacy_v1",
                },
            },
            "fallback": {
                "path": str(fallback_path),
                "sha256": fallback_hash,
                "lifecycle": "stable",
                "coordinate_frame": "pixel",
                "agent_centric": False,
                "tracker_types": ["simple_iou", "byte_track"],
                "max_mean_uncertainty": 43.0,
                "model_contract": {
                    "architecture": "transformer_fusion",
                    "state_dim": 10,
                    "quality_dim": 6,
                    "future_steps": 5,
                },
                "data_contract": {
                    "motion_dt": 0.1,
                    "quality_feature_schema": "legacy_v1",
                },
            },
        },
        "profiles": {
            "bytetrack": {
                "primary": "primary",
                "fallback": "fallback",
                "allow_fallback": True,
                "tracker_type": "byte_track",
                "coordinate_frame": "pixel",
            }
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


class CheckpointRegistryTest(unittest.TestCase):
    def test_registry_is_part_of_public_prediction_api(self) -> None:
        self.assertIs(PublicCheckpointRegistry, CheckpointRegistry)

    def test_runtime_checkpoint_resolver_is_part_of_public_prediction_api(self) -> None:
        self.assertTrue(hasattr(prediction_api, "resolve_runtime_checkpoint"))

    def test_runtime_checkpoint_resolver_applies_profile_defaults_and_release_gate(self) -> None:
        resolver = getattr(prediction_api, "resolve_runtime_checkpoint", None)
        self.assertIsNotNone(resolver)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary = root / "primary.pt"
            fallback = root / "fallback.pt"
            primary_hash = write_checkpoint(primary)
            fallback_hash = write_checkpoint(fallback)
            registry_path = root / "registry.yaml"
            write_registry(
                registry_path,
                primary_path=primary,
                primary_hash=primary_hash,
                fallback_path=fallback,
                fallback_hash=fallback_hash,
            )

            selection = resolver(
                project_root=root,
                checkpoint_profile="bytetrack",
                checkpoint_registry=registry_path,
                expected_checkpoint_id="primary",
                allow_fallback=False,
            )

        self.assertEqual(selection.path, primary.resolve())
        self.assertEqual(selection.tracker_type, "byte_track")
        self.assertEqual(selection.coordinate_frame, "pixel")
        self.assertEqual(selection.max_mean_uncertainty, 51.0)
        self.assertFalse(selection.resolution["fallback_used"])

    def test_runtime_checkpoint_resolver_rejects_fallback_when_release_gate_forbids_it(self) -> None:
        resolver = getattr(prediction_api, "resolve_runtime_checkpoint", None)
        self.assertIsNotNone(resolver)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary = root / "primary.pt"
            fallback = root / "fallback.pt"
            primary_hash = write_checkpoint(primary)
            fallback_hash = write_checkpoint(fallback)
            registry_path = root / "registry.yaml"
            write_registry(
                registry_path,
                primary_path=primary,
                primary_hash=primary_hash,
                fallback_path=fallback,
                fallback_hash=fallback_hash,
            )
            primary.write_bytes(primary.read_bytes() + b"tampered")

            with self.assertRaisesRegex(CheckpointResolutionError, "fallback"):
                resolver(
                    project_root=root,
                    checkpoint_profile="bytetrack",
                    checkpoint_registry=registry_path,
                    expected_checkpoint_id="primary",
                    allow_fallback=False,
                )

    def test_runtime_checkpoint_resolver_keeps_direct_path_compatible_and_unverified(self) -> None:
        resolver = prediction_api.resolve_runtime_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selection = resolver(
                project_root=root,
                checkpoint="legacy.pt",
            )

        self.assertEqual(selection.path, (root / "legacy.pt").resolve())
        self.assertEqual(selection.tracker_type, "simple_iou")
        self.assertEqual(selection.max_mean_uncertainty, 0.0)
        self.assertEqual(selection.resolution["mode"], "direct")
        self.assertFalse(selection.resolution["verified"])

    def test_formal_bytetrack_gates_use_registry_profile_without_duplicate_model_defaults(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for relative_path, section_name in (
            ("configs/serving_regression_public_v2_bytetrack.yaml", "suite"),
            ("configs/stream_stability_public_v2_bytetrack.yaml", "stability"),
            ("configs/multistream_stability_public_v2_bytetrack.yaml", "multistream"),
        ):
            config_path = root / relative_path
            self.assertTrue(config_path.is_file(), relative_path)
            if not config_path.is_file():
                return
            payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            section = dict(payload[section_name])
            self.assertEqual(section.get("checkpoint_profile"), "bytetrack_public_v2")
            self.assertEqual(
                section.get("checkpoint_registry"),
                "configs/checkpoint_registry.yaml",
            )
            self.assertEqual(
                section.get("expected_checkpoint_id"),
                "public_v2_bytetrack_20260710",
            )
            self.assertIs(section.get("allow_checkpoint_fallback"), False)
            self.assertNotIn("checkpoint", section)
            self.assertNotIn("tracker_type", section)
            self.assertNotIn("max_mean_uncertainty", section)
            if section_name == "suite":
                self.assertIn(
                    "byte_track_instance_scoped_ids",
                    section.get("required_quality_fields") or [],
                )
                self.assertEqual(
                    section.get("required_quality_values"),
                    {
                        "tracker_is_byte_track": 1.0,
                        "byte_track_instance_scoped_ids": 1.0,
                    },
                )

    def test_checkpoint_registry_audit_script_exists(self) -> None:
        root = Path(__file__).resolve().parents[1]
        self.assertTrue((root / "scripts" / "audit_checkpoint_registry.py").is_file())

    def test_checkpoint_registry_audit_distinguishes_primary_and_fallback(self) -> None:
        root = Path(__file__).resolve().parents[1]
        script_path = root / "scripts" / "audit_checkpoint_registry.py"
        self.assertTrue(script_path.is_file())
        if not script_path.is_file():
            return
        spec = importlib.util.spec_from_file_location("audit_checkpoint_registry", script_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader if spec is not None else None)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        audit_registry = getattr(module, "audit_registry", None)
        self.assertIsNotNone(audit_registry)

        with tempfile.TemporaryDirectory() as tmp:
            project_root = Path(tmp)
            primary = project_root / "primary.pt"
            fallback = project_root / "fallback.pt"
            primary_hash = write_checkpoint(primary)
            fallback_hash = write_checkpoint(fallback)
            registry_path = project_root / "registry.yaml"
            write_registry(
                registry_path,
                primary_path=primary,
                primary_hash=primary_hash,
                fallback_path=fallback,
                fallback_hash=fallback_hash,
            )
            registry = CheckpointRegistry.from_yaml(
                registry_path,
                project_root=project_root,
            )
            primary_report = audit_registry(registry)
            primary.write_bytes(primary.read_bytes() + b"tampered")
            fallback_report = audit_registry(registry)

        self.assertEqual(primary_report["status"], "pass")
        self.assertEqual(primary_report["profiles"][0]["checkpoint_id"], "primary")
        self.assertFalse(primary_report["profiles"][0]["fallback_used"])
        self.assertEqual(fallback_report["status"], "warning")
        self.assertEqual(fallback_report["profiles"][0]["checkpoint_id"], "fallback")
        self.assertTrue(fallback_report["profiles"][0]["fallback_used"])

    def test_predict_cli_resolves_profile_tracker_threshold_and_checkpoint(self) -> None:
        from scripts.predict_from_frames import parse_args, resolve_checkpoint_selection

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary = root / "primary.pt"
            fallback = root / "fallback.pt"
            primary_hash = write_checkpoint(primary)
            fallback_hash = write_checkpoint(fallback)
            registry_path = root / "registry.yaml"
            write_registry(
                registry_path,
                primary_path=primary,
                primary_hash=primary_hash,
                fallback_path=fallback,
                fallback_hash=fallback_hash,
            )
            argv = [
                "predict_from_frames.py",
                "--frames",
                "frames.jsonl",
                "--checkpoint-profile",
                "bytetrack",
                "--checkpoint-registry",
                str(registry_path),
                "--output",
                "predictions.jsonl",
            ]
            with patch("sys.argv", argv):
                args = parse_args()

            selection = resolve_checkpoint_selection(args)

        self.assertEqual(selection.path, primary.resolve())
        self.assertEqual(selection.tracker_type, "byte_track")
        self.assertEqual(selection.max_mean_uncertainty, 51.0)
        self.assertEqual(selection.resolution["checkpoint_id"], "primary")

    def test_resolves_verified_primary_checkpoint_and_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary = root / "primary.pt"
            fallback = root / "fallback.pt"
            primary_hash = write_checkpoint(primary)
            fallback_hash = write_checkpoint(fallback)
            registry_path = root / "registry.yaml"
            write_registry(
                registry_path,
                primary_path=primary,
                primary_hash=primary_hash,
                fallback_path=fallback,
                fallback_hash=fallback_hash,
            )

            registry = CheckpointRegistry.from_yaml(registry_path, project_root=root)
            resolved = registry.resolve_profile("bytetrack")

        self.assertEqual(resolved.checkpoint_id, "primary")
        self.assertFalse(resolved.fallback_used)
        self.assertEqual(resolved.tracker_type, "byte_track")
        self.assertEqual(resolved.coordinate_frame, "pixel")
        self.assertEqual(resolved.max_mean_uncertainty, 51.0)

    def test_tampered_primary_uses_verified_fallback_and_records_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary = root / "primary.pt"
            fallback = root / "fallback.pt"
            primary_hash = write_checkpoint(primary)
            fallback_hash = write_checkpoint(fallback)
            registry_path = root / "registry.yaml"
            write_registry(
                registry_path,
                primary_path=primary,
                primary_hash=primary_hash,
                fallback_path=fallback,
                fallback_hash=fallback_hash,
            )
            primary.write_bytes(primary.read_bytes() + b"tampered")

            registry = CheckpointRegistry.from_yaml(registry_path, project_root=root)
            resolved = registry.resolve_profile("bytetrack")

        self.assertEqual(resolved.checkpoint_id, "fallback")
        self.assertTrue(resolved.fallback_used)
        self.assertIn("sha256", resolved.fallback_reason)
        self.assertEqual(resolved.max_mean_uncertainty, 43.0)

    def test_incompatible_tracker_fails_when_primary_and_fallback_cannot_serve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary = root / "primary.pt"
            fallback = root / "fallback.pt"
            primary_hash = write_checkpoint(primary)
            fallback_hash = write_checkpoint(fallback)
            registry_path = root / "registry.yaml"
            write_registry(
                registry_path,
                primary_path=primary,
                primary_hash=primary_hash,
                fallback_path=fallback,
                fallback_hash=fallback_hash,
                primary_trackers=["simple_iou"],
            )
            payload = json.loads(registry_path.read_text(encoding="utf-8"))
            payload["checkpoints"]["fallback"]["tracker_types"] = ["simple_iou"]
            registry_path.write_text(json.dumps(payload), encoding="utf-8")

            registry = CheckpointRegistry.from_yaml(registry_path, project_root=root)
            with self.assertRaisesRegex(CheckpointResolutionError, "tracker_type"):
                registry.resolve_profile("bytetrack")

    def test_model_contract_mismatch_uses_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary = root / "primary.pt"
            fallback = root / "fallback.pt"
            primary_hash = write_checkpoint(primary, future_steps=6)
            fallback_hash = write_checkpoint(fallback)
            registry_path = root / "registry.yaml"
            write_registry(
                registry_path,
                primary_path=primary,
                primary_hash=primary_hash,
                fallback_path=fallback,
                fallback_hash=fallback_hash,
            )

            registry = CheckpointRegistry.from_yaml(registry_path, project_root=root)
            resolved = registry.resolve_profile("bytetrack")

        self.assertEqual(resolved.checkpoint_id, "fallback")
        self.assertIn("future_steps", resolved.fallback_reason)


if __name__ == "__main__":
    unittest.main()
