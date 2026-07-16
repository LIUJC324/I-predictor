from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import sys
from pathlib import Path
from unittest.mock import patch

from scripts import run_release_evidence as release


EMPTY_DIRTY_SHA256 = hashlib.sha256(b"[]\n").hexdigest()


def _write(path: Path, payload: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = release.canonical_json_bytes(payload)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _clean_state(revision: str = "a" * 40) -> dict[str, object]:
    return {
        "git_revision": revision,
        "git_dirty": False,
        "git_dirty_paths": [],
        "git_dirty_content_sha256": EMPTY_DIRTY_SHA256,
    }


def _materialize_selection_run(run_root: Path, revision: str = "a" * 40) -> None:
    context = {
        "artifact_kind": "idsafe_release_run_context",
        "environment": {},
        "mode": "selection_staging",
        "run_id": run_root.name,
        "schema_version": 1,
        "source": _clean_state(revision),
    }
    _write(run_root / "run_context.json", context)
    comparison_sha = _write(
        run_root / "pack_comparison/pack_comparison.json",
        {"artifact_kind": "idsafe_pack_comparison", "schema_version": 1},
    )
    view = {
        "artifact_kind": "val_only_selection_view",
        "full_comparison": {"sha256": comparison_sha},
        "schema_version": 1,
    }
    view_sha = _write(run_root / "pack_comparison/selection_pack_view.json", view)
    _write(
        run_root / "pack_comparison/control_record.json",
        {
            "artifact_kind": "idsafe_pack_comparison_control_record",
            "pack_comparison": {"sha256": comparison_sha},
            "schema_version": 1,
            "selection_pack_view": {"sha256": view_sha},
            "status": "pass",
        },
    )
    _write(
        run_root / "formal_split_audit/split_audit.json",
        {"artifact_kind": "idsafe_formal_split_audit", "schema_version": 1, "status": "pass"},
    )
    evaluation_sha = _write(
        run_root / "idsafe_evaluation/selection_evaluation_manifest.json",
        {
            "artifact_kind": "idsafe_selection_evaluation",
            "schema_version": 1,
            "selection_pack_view_sha256": view_sha,
            "source_pack_comparison_sha256": comparison_sha,
            "test_policy": {"phase": "selection", "rows_decoded": False, "usage": "val"},
        },
    )
    _write(
        run_root / "selection/selection_decision.json",
        {
            "artifact_kind": "idsafe_selection_decision",
            "evaluation_manifest_sha256": evaluation_sha,
            "schema_version": 1,
            "selection_pack_view_sha256": view_sha,
            "source_pack_comparison_sha256": comparison_sha,
            "state": "candidate_selected",
        },
    )


class ReleaseEvidenceTests(unittest.TestCase):
    def test_child_runner_requires_same_run_and_declared_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp) / "runs"
            run_root = output_root / "run-001"
            run_root.mkdir(parents=True)
            _write(
                run_root / "run_context.json",
                {
                    "artifact_kind": "idsafe_release_run_context",
                    "environment": {},
                    "mode": "authority",
                    "run_id": "run-001",
                    "schema_version": 1,
                    "source": _clean_state(),
                },
            )
            report = run_root / "fixture/report.json"
            code = (
                "import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); "
                "p.parent.mkdir(parents=True); "
                "p.write_text(json.dumps({'run_id':'run-001','status':'pass'}))"
            )
            argv = [
                sys.executable,
                "-c",
                code,
                str(report),
                "--run-id",
                "run-001",
                "--output-root",
                str(output_root),
            ]
            result = release.run_child(
                output_root=output_root,
                run_id="run-001",
                component="fixture",
                argv=argv,
                expected_outputs={"report": "fixture/report.json"},
            )
            self.assertEqual(result["status"], "pass")
            self.assertEqual(result["outputs"]["report"]["logical_path"], "fixture/report.json")

            missing_argv = [
                sys.executable,
                "-c",
                "pass",
                "--run-id",
                "run-001",
                "--output-root",
                str(output_root),
            ]
            with self.assertRaisesRegex(RuntimeError, "missing expected output"):
                release.run_child(
                    output_root=output_root,
                    run_id="run-001",
                    component="missing",
                    argv=missing_argv,
                    expected_outputs={"report": "missing/report.json"},
                )
            with self.assertRaisesRegex(ValueError, "same --run-id"):
                release.run_child(
                    output_root=output_root,
                    run_id="run-001",
                    component="other",
                    argv=[sys.executable, "-c", "pass"],
                    expected_outputs={},
                )

    def test_selection_staging_seals_one_clean_revision_and_closes_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp) / "runs"
            run_root = output_root / "stage-001"
            run_root.mkdir(parents=True)
            _materialize_selection_run(run_root)
            with patch.object(release, "capture_source_state", return_value=_clean_state()):
                manifest = release.seal_selection_staging(
                    output_root=output_root,
                    run_id="stage-001",
                    expected_git_revision="a" * 40,
                )
            self.assertEqual(manifest["status"], "sealed_selection_staging")
            self.assertTrue((run_root / "selection_staging_manifest.json").is_file())
            self.assertTrue((run_root / "run_manifest.json").is_file())
            with self.assertRaisesRegex(FileExistsError, "closed"):
                release.assert_run_open(run_root)
            with self.assertRaises(FileExistsError):
                release.initialize_run(
                    output_root=output_root,
                    run_id="stage-001",
                    mode="selection_staging",
                    source_state=_clean_state(),
                )

    def test_selection_staging_rejects_missing_mixed_or_forged_evidence(self) -> None:
        mutations = ("missing", "mixed_view", "forged_decision")
        for mutation in mutations:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                output_root = Path(tmp) / "runs"
                run_root = output_root / "stage-001"
                run_root.mkdir(parents=True)
                _materialize_selection_run(run_root)
                if mutation == "missing":
                    (run_root / "formal_split_audit/split_audit.json").unlink()
                elif mutation == "mixed_view":
                    payload = json.loads(
                        (run_root / "idsafe_evaluation/selection_evaluation_manifest.json").read_text()
                    )
                    payload["selection_pack_view_sha256"] = "f" * 64
                    _write(
                        run_root / "idsafe_evaluation/selection_evaluation_manifest.json",
                        payload,
                    )
                else:
                    payload = json.loads(
                        (run_root / "selection/selection_decision.json").read_text()
                    )
                    payload["evaluation_manifest_sha256"] = "f" * 64
                    _write(run_root / "selection/selection_decision.json", payload)
                with patch.object(release, "capture_source_state", return_value=_clean_state()):
                    with self.assertRaises((FileNotFoundError, ValueError)):
                        release.seal_selection_staging(
                            output_root=output_root,
                            run_id="stage-001",
                            expected_git_revision="a" * 40,
                        )

    def test_initialize_run_is_exclusive_and_requires_clean_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp) / "runs"
            dirty = {**_clean_state(), "git_dirty": True, "git_dirty_paths": [" M x"]}
            with self.assertRaisesRegex(RuntimeError, "clean"):
                release.initialize_run(
                    output_root=output_root,
                    run_id="stage-001",
                    mode="selection_staging",
                    source_state=dirty,
                )
            context = release.initialize_run(
                output_root=output_root,
                run_id="stage-001",
                mode="selection_staging",
                source_state=_clean_state(),
            )
            self.assertEqual(context["run_id"], "stage-001")
            with self.assertRaises(FileExistsError):
                release.initialize_run(
                    output_root=output_root,
                    run_id="stage-001",
                    mode="selection_staging",
                    source_state=_clean_state(),
                )


if __name__ == "__main__":
    unittest.main()
