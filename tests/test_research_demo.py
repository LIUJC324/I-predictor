from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path


class ResearchDemoTests(unittest.TestCase):
    def test_demo_summary_preserves_warning_rejection_and_non_safety_boundary(self) -> None:
        from scripts.generate_research_demo import generate_demo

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
                            "baseline_comparison": {
                                "status": "pass",
                                "fde": 14.9,
                                "cv_fde": 64.6,
                            },
                            "serving_regression": {"status": "pass", "num_scenarios": 3},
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
                        "rules": [
                            {"name": "overall", "passed": False, "detail": {}},
                            {"name": "finite", "passed": True, "detail": {}},
                        ],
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
            output = generate_demo(
                acceptance_path=acceptance,
                health_path=health,
                selection_path=selection,
                manual_review_path=manual,
                output_dir=root / "demo",
            )
            summary = json.loads((output / "demo_summary.json").read_bytes())
            html = (output / "index.html").read_text(encoding="utf-8")
            self.assertEqual(summary["candidate_selection"]["state"], "candidate_rejected_m2_blocked")
            self.assertEqual(summary["manual_review"]["reviewed_cases"], 0)
            self.assertIn("不包含生产级智驾部署或安全认证", html)
            self.assertIn("candidate_rejected_m2_blocked", html)


if __name__ == "__main__":
    unittest.main()
