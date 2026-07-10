from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


def load_acceptance_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "generate_acceptance_report.py"
    spec = importlib.util.spec_from_file_location("generate_acceptance_report", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load acceptance report script from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AcceptanceReportTest(unittest.TestCase):
    def test_tracker_tuning_accepts_a_nonbaseline_candidate_that_passed_fixed_rule(self) -> None:
        module = load_acceptance_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_dir = root / "outputs" / "diagnostics" / "tracker_lifecycle_tuning"
            report_dir.mkdir(parents=True)
            (report_dir / "tracker_lifecycle_tuning.json").write_text(
                json.dumps(
                    {
                        "recommendation": {
                            "selected_label": "byte_track_default",
                            "should_update_config": True,
                            "evaluations": [
                                {"label": "simple_iou_baseline", "passed": False},
                                {"label": "byte_track_default", "passed": True},
                            ],
                        }
                    }
                ),
                encoding="utf-8",
            )

            summary = module.summarize_tracker_tuning(root)

        self.assertEqual(summary["status"], "pass")
        self.assertTrue(summary["selected_candidate_passed"])

    def test_build_report_summarizes_core_evidence_and_warnings(self) -> None:
        module = load_acceptance_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "outputs" / "diagnostics").mkdir(parents=True)
            (root / "outputs" / "diagnostics" / "tracker_lifecycle_tuning").mkdir(parents=True)
            (root / "datasets" / "motion_samples" / "public_video_v2" / "splits").mkdir(parents=True)
            (root / "outputs" / "train_runs" / "run_20260624_010107").mkdir(parents=True)
            (root / "docs").mkdir(parents=True)
            (root / "outputs" / "train_runs" / "run_20260624_010107" / "best.pt").write_text("stub")
            for rel in ["README.md", "AGENTS.md", "docs/STATUS.md", "docs/TESTING.md", "docs/PLANNING.md"]:
                (root / rel).write_text("stub", encoding="utf-8")

            (root / "outputs" / "diagnostics" / "health_check.json").write_text(
                json.dumps({"status": "ok", "checks": [{"name": "unit_tests", "status": "ok"}]}),
                encoding="utf-8",
            )
            (root / "outputs" / "diagnostics" / "baseline_comparison.json").write_text(
                json.dumps(
                    {
                        "runs": [
                            {
                                "label": "target_domain_finetune",
                                "status": "ok",
                                "metrics": {"fde": 12.0, "cv_fde": 30.0},
                                "delta_vs_cv": {"fde_improvement_pct": 60.0},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (root / "datasets" / "motion_samples" / "public_video_v2" / "splits" / "motion_samples_split_manifest.json").write_text(
                json.dumps(
                    {
                        "counts": {"train": 100, "val": 20, "test": 30},
                        "summary": {
                            "val": {"class_counts": {"car": 10, "person": 10}, "num_sessions": 2},
                            "test": {"class_counts": {"car": 15, "person": 15}, "num_sessions": 2},
                        },
                    }
                ),
                encoding="utf-8",
            )
            (root / "outputs" / "diagnostics" / "tracker_lifecycle_tuning" / "tracker_lifecycle_tuning.json").write_text(
                json.dumps(
                    {
                        "recommendation": {
                            "selected_label": "simple_iou_baseline",
                            "should_update_config": False,
                        }
                    }
                ),
                encoding="utf-8",
            )
            (root / "outputs" / "diagnostics" / "manual_review_cases.json").write_text(
                json.dumps({"summary": {"num_cases": 12, "status_counts": {"ok": 8, "history_too_short": 4}}}),
                encoding="utf-8",
            )
            (root / "outputs" / "diagnostics" / "manual_review_summary.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "num_cases": 12,
                        "reviewed_cases": 10,
                        "reviewed_ratio": 0.8333,
                        "critical_error_count": 2,
                        "invalid_label_count": 0,
                    }
                ),
                encoding="utf-8",
            )
            (root / "outputs" / "diagnostics" / "manual_review_sheet.html").write_text(
                "<!doctype html><title>人工核验可视化清单</title>",
                encoding="utf-8",
            )

            report = module.build_acceptance_report(root)

        self.assertEqual(report["status"], "ready_with_warnings")
        self.assertEqual(report["checks"]["health_check"]["status"], "pass")
        self.assertGreater(report["checks"]["baseline_comparison"]["fde_improvement_pct"], 0)
        self.assertEqual(report["checks"]["public_video_v2_split"]["status"], "pass")
        self.assertEqual(report["checks"]["tracker_tuning"]["selected_label"], "simple_iou_baseline")
        self.assertEqual(report["checks"]["manual_review_packet"]["status"], "pass")
        self.assertEqual(report["checks"]["manual_review_packet"]["num_cases"], 12)
        self.assertEqual(report["checks"]["manual_review_results"]["status"], "pass")
        self.assertEqual(report["checks"]["manual_review_results"]["reviewed_cases"], 10)
        self.assertEqual(report["checks"]["manual_review_results"]["invalid_label_count"], 0)
        self.assertEqual(report["checks"]["manual_review_sheet"]["status"], "pass")
        self.assertTrue(any("公开视频伪标签" in item for item in report["risks"]))

    def test_markdown_contains_acceptance_sections(self) -> None:
        module = load_acceptance_module()
        markdown = module.render_markdown(
            {
                "status": "ready_with_warnings",
                "checks": {
                    "health_check": {"status": "pass", "source": "health_check.json"},
                    "baseline_comparison": {"status": "pass", "fde_improvement_pct": 60.0},
                },
                "risks": ["公开视频伪标签不是人工真值。"],
                "next_actions": ["补充人工标注测试集。"],
            }
        )

        self.assertIn("# 项目验收就绪报告", markdown)
        self.assertIn("## 检查项", markdown)
        self.assertIn("## 风险", markdown)
        self.assertIn("## 下一步", markdown)


if __name__ == "__main__":
    unittest.main()
