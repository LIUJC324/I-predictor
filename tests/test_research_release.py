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
    def test_release_bundle_materializes_ready_to_open_demo_and_reports(self) -> None:
        from scripts.build_research_release import build_demo_assets

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acceptance = root / "acceptance.json"
            health = root / "health.json"
            selection = root / "selection.json"
            manual = root / "manual.json"
            acceptance.write_text(
                json.dumps(
                    {
                        "status": "ready_with_warnings",
                        "checks": {
                            "baseline_comparison": {"fde": 14.9, "cv_fde": 64.6},
                            "serving_regression": {"num_scenarios": 3},
                        },
                    }
                ),
                encoding="utf-8",
            )
            health.write_text(
                json.dumps({"status": "ok", "profile": "full", "summary": {"ok": 9}}),
                encoding="utf-8",
            )
            selection.write_text(
                json.dumps(
                    {
                        "state": "candidate_rejected_m2_blocked",
                        "checkpoint_id": "candidate",
                        "rules": [{"name": "overall", "passed": False}],
                    }
                ),
                encoding="utf-8",
            )
            manual.write_text(
                json.dumps(
                    {"status": "pending", "num_cases": 60, "reviewed_cases": 0}
                ),
                encoding="utf-8",
            )

            build_demo_assets(
                acceptance_path=acceptance,
                health_path=health,
                selection_path=selection,
                manual_review_path=manual,
                run_root=root / "release",
            )

            self.assertTrue((root / "release/demo/index.html").is_file())
            self.assertTrue((root / "release/demo/demo_summary.json").is_file())
            self.assertEqual(
                (root / "release/audit/acceptance_report.json").read_bytes(),
                acceptance.read_bytes(),
            )
            self.assertEqual(
                (root / "release/audit/health_check_full.json").read_bytes(),
                health.read_bytes(),
            )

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
