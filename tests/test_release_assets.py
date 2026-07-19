from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import yaml


class ReleaseAssetTests(unittest.TestCase):
    def test_installed_cli_infers_project_root_from_release_manifest(self) -> None:
        from scripts.verify_release_assets import infer_project_root

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "release/asset_manifest.yaml"
            manifest.parent.mkdir()
            manifest.write_text("fixture", encoding="utf-8")
            self.assertEqual(infer_project_root(manifest, explicit=None), root.resolve())
            explicit = root / "explicit"
            self.assertEqual(
                infer_project_root(manifest, explicit=explicit), explicit.resolve()
            )
    def _manifest(self, root: Path, *, logical_path: str, digest: str, size: int) -> Path:
        path = root / "asset_manifest.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "artifact_kind": "research_prototype_asset_manifest",
                    "schema_version": 1,
                    "assets": [
                        {
                            "id": "fixture",
                            "path": logical_path,
                            "sha256": digest,
                            "size_bytes": size,
                            "required_for": ["serving_demo", "strict"],
                            "redistribution": "local_only",
                            "restore": {
                                "kind": "local_backup",
                                "instruction": "restore the fixture",
                            },
                        }
                    ],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        return path

    def test_scope_verification_binds_size_and_sha256(self) -> None:
        from scripts.verify_release_assets import verify_assets

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset = root / "assets/model.bin"
            asset.parent.mkdir()
            asset.write_bytes(b"checkpoint")
            manifest = self._manifest(
                root,
                logical_path="assets/model.bin",
                digest=hashlib.sha256(asset.read_bytes()).hexdigest(),
                size=asset.stat().st_size,
            )
            report = verify_assets(manifest, project_root=root, scope="serving_demo")
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["verified"], 1)
            asset.write_bytes(b"checkpoinu")
            report = verify_assets(manifest, project_root=root, scope="strict")
            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["assets"][0]["status"], "hash_mismatch")

    def test_manifest_rejects_escape_absolute_duplicate_and_unknown_scope(self) -> None:
        from scripts.verify_release_assets import verify_assets

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._manifest(
                root,
                logical_path="../outside.bin",
                digest="0" * 64,
                size=0,
            )
            with self.assertRaisesRegex(ValueError, "portable|escape"):
                verify_assets(manifest, project_root=root, scope="strict")
            with self.assertRaisesRegex(ValueError, "scope"):
                verify_assets(manifest, project_root=root, scope="unknown")


if __name__ == "__main__":
    unittest.main()
