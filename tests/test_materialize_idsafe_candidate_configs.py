from __future__ import annotations

import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

import yaml

from scripts import materialize_idsafe_candidate_configs as materializer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_SHA = "6bcf60fa56b24c7565a64d300609bf3d2952c8e0b5b24ab4c7bb37b653abfb09"
BUNDLE = PROJECT_ROOT / "outputs/idsafe_candidates/sha256" / BUNDLE_SHA


class MaterializeIdsafeCandidateConfigsTests(unittest.TestCase):
    @staticmethod
    def _copy_structural_config(source: str, target: Path) -> None:
        payload = yaml.safe_load((PROJECT_ROOT / "configs" / source).read_text(encoding="utf-8"))
        payload["candidate_binding"] = "unresolved"
        target.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def test_materialization_is_deterministic_bound_and_verifiable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = {}
            for name in (
                "baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml",
                "idsafe_checkpoint_evaluation.yaml",
                "idsafe_checkpoint_selection.yaml",
            ):
                target = root / name
                self._copy_structural_config(name, target)
                paths[name] = target
            lock = root / "idsafe_candidate_config_lock.yaml"
            result = materializer.materialize_configs(
                candidate_bundle=BUNDLE,
                baseline_config=paths["baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml"],
                evaluation_config=paths["idsafe_checkpoint_evaluation.yaml"],
                selection_config=paths["idsafe_checkpoint_selection.yaml"],
                config_lock=lock,
                project_root=PROJECT_ROOT,
            )
            first = {path: path.read_bytes() for path in [*paths.values(), lock]}
            verified = materializer.materialize_configs(
                candidate_bundle=BUNDLE,
                baseline_config=paths["baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml"],
                evaluation_config=paths["idsafe_checkpoint_evaluation.yaml"],
                selection_config=paths["idsafe_checkpoint_selection.yaml"],
                config_lock=lock,
                project_root=PROJECT_ROOT,
                verify_existing=True,
            )
            self.assertEqual(result, verified)
            self.assertEqual(first, {path: path.read_bytes() for path in first})
            self.assertEqual(result["candidate_binding"]["candidate_bundle_sha256"], BUNDLE_SHA)
            self.assertEqual(
                result["candidate_binding"]["checkpoint_id"],
                "public_v2_bytetrack_idsafe_v2_e7054e7e500d",
            )
            self.assertFalse(result["candidate_binding"]["allow_checkpoint_fallback"])
            for config_name, path in paths.items():
                config = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertEqual(
                    config["candidate_binding"]["checkpoint_id"],
                    result["candidate_binding"]["checkpoint_id"],
                )
                if config_name.startswith("baseline"):
                    self.assertFalse(config["candidate_binding"]["allow_checkpoint_fallback"])
                if config_name == "idsafe_checkpoint_evaluation.yaml":
                    self.assertIn("checkpoint_path", config["candidate_binding"])
                    self.assertNotIn("allow_checkpoint_fallback", config["candidate_binding"])
                if config_name == "idsafe_checkpoint_selection.yaml":
                    self.assertNotIn("checkpoint_path", config["candidate_binding"])
                    self.assertNotIn("allow_checkpoint_fallback", config["candidate_binding"])
            lock_payload = yaml.safe_load(lock.read_text(encoding="utf-8"))
            self.assertEqual(
                lock_payload["lineage_transition"],
                {
                    "from_state": "candidate_trained_selection_required",
                    "to_state": "candidate_configs_frozen_selection_required",
                },
            )
            self.assertEqual(set(lock_payload["configs"]), {"baseline", "evaluation", "selection"})

    def test_verify_existing_rejects_config_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = root / "baseline.yaml"
            evaluation = root / "evaluation.yaml"
            selection = root / "selection.yaml"
            for source, target in (
                ("baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml", baseline),
                ("idsafe_checkpoint_evaluation.yaml", evaluation),
                ("idsafe_checkpoint_selection.yaml", selection),
            ):
                self._copy_structural_config(source, target)
            lock = root / "lock.yaml"
            materializer.materialize_configs(
                candidate_bundle=BUNDLE,
                baseline_config=baseline,
                evaluation_config=evaluation,
                selection_config=selection,
                config_lock=lock,
                project_root=PROJECT_ROOT,
            )
            selection.write_bytes(selection.read_bytes() + b"# tampered\n")
            with self.assertRaisesRegex(ValueError, "existing|mismatch|tamper"):
                materializer.materialize_configs(
                    candidate_bundle=BUNDLE,
                    baseline_config=baseline,
                    evaluation_config=evaluation,
                    selection_config=selection,
                    config_lock=lock,
                    project_root=PROJECT_ROOT,
                    verify_existing=True,
                )

    def test_candidate_bundle_verification_rejects_object_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            copied = Path(tmp) / BUNDLE_SHA
            shutil.copytree(BUNDLE, copied)
            manifest = copied / "candidate_bundle_manifest.json"
            manifest.write_bytes(manifest.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "bundle|manifest|object|digest"):
                materializer.load_candidate_binding(copied, project_root=PROJECT_ROOT)


if __name__ == "__main__":
    unittest.main()
