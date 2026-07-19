from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def canonical(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


class ResearchReleaseTests(unittest.TestCase):
    def test_direct_release_script_bootstraps_project_imports(self) -> None:
        root = Path(__file__).resolve().parents[1]
        process = subprocess.run(
            [
                sys.executable,
                str(root / "scripts/build_research_release.py"),
                "--release-profile",
                str(root / "missing-release-profile.yaml"),
                "--run-id",
                "import-probe",
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertNotEqual(process.returncode, 0)
        self.assertNotIn("ModuleNotFoundError", process.stderr)
        self.assertIn("FileNotFoundError", process.stderr)

    def test_tracked_release_profile_keeps_rejected_candidate_out_of_default(self) -> None:
        from scripts.build_research_release import load_release_profile

        root = Path(__file__).resolve().parents[1]
        profile = load_release_profile(root / "release/release_profile.yaml")
        self.assertEqual(profile["default_checkpoint_profile"], "bytetrack_public_v2")
        self.assertEqual(profile["expected_checkpoint_id"], "public_v2_bytetrack_20260710")
        self.assertEqual(profile["idsafe_candidate_state"], "candidate_rejected_m2_blocked")
        self.assertEqual(profile["feature_contract"], "legacy_zero_context_v1")

    def test_bundle_verifier_checks_complete_inventory_hash_and_size(self) -> None:
        from scripts.verify_research_release import verify_release_bundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "wheel/package.whl"
            artifact.parent.mkdir()
            artifact.write_bytes(b"wheel")
            manifest = {
                "artifact_kind": "research_prototype_release_manifest",
                "artifacts": {
                    "wheel/package.whl": {
                        "sha256": hashlib.sha256(b"wheel").hexdigest(),
                        "size_bytes": 5,
                    }
                },
                "boundary": {
                    "included": "research_prototype",
                    "excluded": ["production_autonomy", "safety_certification"],
                },
                "release_version": "0.1.0",
                "run_id": "release-fixture",
                "schema_version": 1,
                "source": {"git_dirty": False, "git_revision": "a" * 40},
                "status": "pass",
            }
            path = root / "release_manifest.json"
            path.write_bytes(canonical(manifest))
            report = verify_release_bundle(path)
            self.assertEqual(report["status"], "pass")
            artifact.write_bytes(b"tamper")
            report = verify_release_bundle(path)
            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["artifacts"][0]["status"], "size_mismatch")

    def test_bundle_verifier_rejects_extra_or_escaping_objects(self) -> None:
        from scripts.verify_research_release import verify_release_bundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = {
                "artifact_kind": "research_prototype_release_manifest",
                "artifacts": {"../escape": {"sha256": "0" * 64, "size_bytes": 0}},
                "boundary": {
                    "included": "research_prototype",
                    "excluded": ["production_autonomy", "safety_certification"],
                },
                "release_version": "0.1.0",
                "run_id": "release-fixture",
                "schema_version": 1,
                "source": {"git_dirty": False, "git_revision": "a" * 40},
                "status": "pass",
            }
            path = root / "release_manifest.json"
            path.write_bytes(canonical(manifest))
            with self.assertRaisesRegex(ValueError, "escape|portable"):
                verify_release_bundle(path)
