from __future__ import annotations

import tomllib
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PackagingMetadataTests(unittest.TestCase):
    def test_predict_cli_prefers_runtime_repo_over_installed_module_root(self) -> None:
        from scripts.predict_from_frames import infer_runtime_project_root

        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / "configs/checkpoint_registry.yaml").write_text(
                "schema_version: 1\n", encoding="utf-8"
            )
            package_root = root / "venv/Lib/site-packages"
            self.assertEqual(
                infer_runtime_project_root(cwd=root, package_root=package_root),
                root.resolve(),
            )

    def test_pyproject_exposes_installable_research_cli_contract(self) -> None:
        payload = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project = payload["project"]
        self.assertEqual(project["name"], "i-predictor-research")
        self.assertEqual(project["requires-python"], ">=3.11,<3.12")
        self.assertEqual(
            set(project["scripts"]),
            {"i-predictor-preflight", "i-predictor-predict", "i-predictor-assets"},
        )
        include = payload["tool"]["setuptools"]["packages"]["find"]["include"]
        self.assertEqual(set(include), {"src*", "scripts*"})


if __name__ == "__main__":
    unittest.main()
