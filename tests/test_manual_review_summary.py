from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


def load_summary_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "summarize_manual_review_results.py"
    spec = importlib.util.spec_from_file_location("summarize_manual_review_results", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load manual review summary script from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "case_id",
        "session_id",
        "prediction_status",
        "reason",
        "manual_label",
        "review_status",
        "reviewer",
        "review_notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


class ManualReviewSummaryTest(unittest.TestCase):
    def test_summarize_review_rows_counts_labels_and_critical_errors(self) -> None:
        module = load_summary_module()
        rows = [
            {"case_id": "a", "session_id": "day", "prediction_status": "ok", "reason": "routine_sample", "manual_label": "correct", "review_status": "reviewed"},
            {"case_id": "b", "session_id": "night", "prediction_status": "ok", "reason": "low_confidence", "manual_label": "wrong_direction", "review_status": "reviewed"},
            {"case_id": "c", "session_id": "crosswalk", "prediction_status": "history_too_short", "reason": "no_predict", "manual_label": "bad_no_predict", "review_status": "reviewed"},
            {"case_id": "d", "session_id": "crosswalk", "prediction_status": "ok", "reason": "crowding", "manual_label": "", "review_status": "unreviewed"},
        ]

        summary = module.summarize_review_rows(rows, min_reviewed_cases=3, min_reviewed_ratio=0.75)

        self.assertEqual(summary["status"], "complete")
        self.assertEqual(summary["num_cases"], 4)
        self.assertEqual(summary["reviewed_cases"], 3)
        self.assertEqual(summary["label_counts"]["correct"], 1)
        self.assertEqual(summary["label_counts"]["wrong_direction"], 1)
        self.assertEqual(summary["critical_error_count"], 2)
        self.assertAlmostEqual(summary["critical_error_ratio_reviewed"], 2 / 3)
        self.assertEqual(summary["pending_cases"], 1)
        self.assertEqual(summary["invalid_label_count"], 0)

    def test_invalid_manual_labels_block_complete_status(self) -> None:
        module = load_summary_module()
        rows = [
            {"case_id": "a", "session_id": "day", "prediction_status": "ok", "reason": "routine_sample", "manual_label": "correct", "review_status": "reviewed"},
            {"case_id": "b", "session_id": "night", "prediction_status": "ok", "reason": "low_confidence", "manual_label": "looks_good", "review_status": "reviewed"},
            {"case_id": "c", "session_id": "crosswalk", "prediction_status": "ok", "reason": "crowding", "manual_label": "", "review_status": "reviewed"},
        ]

        summary = module.summarize_review_rows(rows, min_reviewed_cases=3, min_reviewed_ratio=1.0)

        self.assertEqual(summary["status"], "invalid_labels")
        self.assertEqual(summary["reviewed_cases"], 3)
        self.assertEqual(summary["invalid_label_count"], 2)
        self.assertIn("looks_good", summary["invalid_label_counts"])
        self.assertIn("missing_label", summary["invalid_label_counts"])
        self.assertIn("correct", summary["allowed_manual_labels"])

    def test_write_summary_outputs_json_and_markdown(self) -> None:
        module = load_summary_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "manual_review_cases.csv"
            write_csv(
                csv_path,
                [
                    {"case_id": "a", "session_id": "day", "prediction_status": "ok", "reason": "routine_sample", "manual_label": "correct", "review_status": "reviewed"},
                    {"case_id": "b", "session_id": "night", "prediction_status": "ok", "reason": "low_confidence", "manual_label": "", "review_status": "unreviewed"},
                ],
            )

            rows = module.load_review_rows(csv_path)
            summary = module.summarize_review_rows(rows, min_reviewed_cases=2, min_reviewed_ratio=1.0)
            module.write_summary_outputs(
                summary,
                output_json=root / "manual_review_summary.json",
                output_md=root / "manual_review_summary.md",
            )

            payload = json.loads((root / "manual_review_summary.json").read_text(encoding="utf-8"))
            markdown = (root / "manual_review_summary.md").read_text(encoding="utf-8")

        self.assertEqual(payload["status"], "partial")
        self.assertIn("# 人工核验结果汇总", markdown)
        self.assertIn("reviewed_ratio", markdown)


if __name__ == "__main__":
    unittest.main()
