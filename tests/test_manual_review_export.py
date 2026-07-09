from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


def load_review_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "export_manual_review_cases.py"
    spec = importlib.util.spec_from_file_location("export_manual_review_cases", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load manual review exporter from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prediction(
    *,
    session_id: str,
    frame_index: int,
    track_id: int,
    status: str,
    class_name: str,
    uncertainty: list[float] | None = None,
    confidence: float = 0.8,
    bbox_area_ratio: float = 0.02,
    crowding_overlap: float = 0.0,
    velocity_jump: float = 0.0,
) -> dict:
    return {
        "session_id": session_id,
        "frame_index": frame_index,
        "frame_timestamp": frame_index * 0.1,
        "track_id": track_id,
        "prediction_status": status,
        "coordinate_frame": "pixel",
        "history_points": [[1.0, 2.0], [2.0, 3.0]],
        "future_points": [[3.0, 4.0]] if status == "ok" else [],
        "uncertainty": uncertainty or [],
        "metadata": {"class_name": class_name, "tracker_type": "simple_iou"},
        "quality_diagnostics": {
            "confidence": confidence,
            "bbox_area_ratio": bbox_area_ratio,
            "crowding_overlap": crowding_overlap,
            "velocity_jump": velocity_jump,
            "track_age": 8.0,
        },
    }


class ManualReviewExportTest(unittest.TestCase):
    def test_select_review_cases_prioritizes_risky_and_diverse_predictions(self) -> None:
        module = load_review_module()
        rows = [
            prediction(session_id="day", frame_index=1, track_id=1, status="ok", class_name="car", uncertainty=[8.0]),
            prediction(
                session_id="crosswalk",
                frame_index=2,
                track_id=2,
                status="ok",
                class_name="person",
                uncertainty=[90.0, 70.0],
                crowding_overlap=0.5,
            ),
            prediction(
                session_id="night",
                frame_index=3,
                track_id=3,
                status="history_too_short",
                class_name="car",
                confidence=0.3,
            ),
            prediction(
                session_id="day",
                frame_index=4,
                track_id=4,
                status="ok",
                class_name="car",
                bbox_area_ratio=0.2,
                velocity_jump=3200.0,
            ),
        ]

        cases = module.select_review_cases(rows, limit=3, per_session_limit=1)

        self.assertEqual(len(cases), 3)
        self.assertEqual({case["session_id"] for case in cases}, {"crosswalk", "night", "day"})
        self.assertEqual(cases[0]["review_status"], "unreviewed")
        self.assertIn(cases[0]["reason"], {"no_predict", "high_uncertainty", "large_bbox", "velocity_jump"})
        self.assertGreaterEqual(cases[0]["risk_score"], cases[-1]["risk_score"])
        self.assertIn("manual_label", cases[0])
        self.assertIn("review_notes", cases[0])

    def test_write_review_outputs_creates_json_csv_and_markdown(self) -> None:
        module = load_review_module()
        rows = [
            prediction(
                session_id="crosswalk",
                frame_index=2,
                track_id=2,
                status="ok",
                class_name="person",
                uncertainty=[90.0, 70.0],
                crowding_overlap=0.5,
            )
        ]
        cases = module.select_review_cases(rows, limit=5, per_session_limit=5)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            summary = module.write_review_outputs(
                cases,
                output_json=out_dir / "manual_review_cases.json",
                output_csv=out_dir / "manual_review_cases.csv",
                output_md=out_dir / "manual_review_cases.md",
                source_files=["predictions.jsonl"],
            )

            payload = json.loads((out_dir / "manual_review_cases.json").read_text(encoding="utf-8"))
            csv_text = (out_dir / "manual_review_cases.csv").read_text(encoding="utf-8")
            md_text = (out_dir / "manual_review_cases.md").read_text(encoding="utf-8")

        self.assertEqual(summary["num_cases"], 1)
        self.assertEqual(payload["cases"][0]["manual_label"], "")
        self.assertIn("allowed_manual_labels", payload["summary"])
        self.assertIn("correct", payload["summary"]["allowed_manual_labels"])
        self.assertIn("review_status", csv_text)
        self.assertIn("# 人工核验样本清单", md_text)
        self.assertIn("correct", md_text)

    def test_reason_cap_keeps_review_packet_from_becoming_only_no_predict(self) -> None:
        module = load_review_module()
        rows = [
            prediction(session_id="a", frame_index=1, track_id=1, status="history_too_short", class_name="person"),
            prediction(session_id="b", frame_index=2, track_id=2, status="high_uncertainty", class_name="car"),
            prediction(session_id="c", frame_index=3, track_id=3, status="ok", class_name="person", uncertainty=[90.0]),
        ]

        cases = module.select_review_cases(rows, limit=3, per_session_limit=3, per_reason_limit=1)

        self.assertEqual(len(cases), 3)
        self.assertIn("high_uncertainty", {case["reason"] for case in cases})


if __name__ == "__main__":
    unittest.main()
