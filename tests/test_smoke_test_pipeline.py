from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from scripts import smoke_test_pipeline as smoke


class SmokeTestPipelineIsolationTests(unittest.TestCase):
    def test_formal_smoke_is_run_local_and_preserves_legacy_latest_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = root / "legacy"
            legacy.mkdir()
            sentinels = {
                legacy / "latest_frames.jsonl": b"frames-sentinel",
                legacy / "latest_predictions.jsonl": b"predictions-sentinel",
            }
            for path, raw in sentinels.items():
                path.write_bytes(raw)
            before = {
                path: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
                for path in sentinels
            }

            component = smoke.resolve_output_dir(
                run_id="release-001",
                output_root=root / "runs",
                no_publish_latest=True,
                legacy_output_dir=legacy,
            )
            report = smoke.run_smoke(component, run_id="release-001")

            self.assertEqual(report["status"], "pass")
            self.assertEqual(component, (root / "runs/release-001/smoke").resolve())
            for raw_path in report["artifacts"].values():
                Path(raw_path).resolve().relative_to(component)
            for path in sentinels:
                self.assertEqual(
                    (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns),
                    before[path],
                )

    def test_formal_arguments_are_paired_and_component_is_exclusive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "paired"):
                smoke.resolve_output_dir(
                    run_id="release-001",
                    output_root=None,
                    no_publish_latest=True,
                    legacy_output_dir=root / "legacy",
                )
            with self.assertRaisesRegex(ValueError, "no-publish-latest"):
                smoke.resolve_output_dir(
                    run_id="release-001",
                    output_root=root,
                    no_publish_latest=False,
                    legacy_output_dir=root / "legacy",
                )
            component = smoke.resolve_output_dir(
                run_id="release-001",
                output_root=root,
                no_publish_latest=True,
                legacy_output_dir=root / "legacy",
            )
            component.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                smoke.run_smoke(component, run_id="release-001")


if __name__ == "__main__":
    unittest.main()
