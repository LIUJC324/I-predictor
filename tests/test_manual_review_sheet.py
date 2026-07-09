from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


def load_sheet_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "render_manual_review_sheet.py"
    spec = importlib.util.spec_from_file_location("render_manual_review_sheet", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load manual review sheet script from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ManualReviewSheetTest(unittest.TestCase):
    def test_render_html_contains_cases_labels_and_svg_paths(self) -> None:
        module = load_sheet_module()
        payload = {
            "summary": {
                "num_cases": 1,
                "allowed_manual_labels": ["correct", "wrong_direction"],
            },
            "cases": [
                {
                    "case_id": "case_a",
                    "session_id": "session_a",
                    "frame_index": 12,
                    "frame_timestamp": 1.2,
                    "track_id": 7,
                    "class_name": "person",
                    "prediction_status": "ok",
                    "reason": "crowding",
                    "risk_score": 42.5,
                    "history_points": [[10, 10], [20, 20], [30, 20]],
                    "future_points": [[40, 25], [50, 30]],
                }
            ],
        }

        html = module.render_review_sheet(payload, video_root=Path("datasets/motion_samples/public_video_v2/clips"))

        self.assertIn("人工核验可视化清单", html)
        self.assertIn("case_a", html)
        self.assertIn("correct", html)
        self.assertIn("wrong_direction", html)
        self.assertIn("<svg", html)
        self.assertIn("polyline", html)
        self.assertIn("history", html)
        self.assertIn("future", html)
        self.assertIn("source.mp4#t=1.200", html)

    def test_write_review_sheet_outputs_html(self) -> None:
        module = load_sheet_module()
        payload = {
            "summary": {"num_cases": 0, "allowed_manual_labels": ["correct"]},
            "cases": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "manual_review_sheet.html"
            module.write_review_sheet(payload, output=output, video_root=None)
            html = output.read_text(encoding="utf-8")

        self.assertIn("<!doctype html>", html)
        self.assertIn("manual_review_cases.csv", html)


if __name__ == "__main__":
    unittest.main()
