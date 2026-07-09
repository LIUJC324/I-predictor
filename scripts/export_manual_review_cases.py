#!/usr/bin/env python3
"""Export a small manual-review packet from prediction JSONL files."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_MANUAL_LABELS = [
    "correct",
    "acceptable",
    "minor_drift",
    "wrong_direction",
    "large_drift",
    "false_positive_track",
    "bad_no_predict",
    "unsafe_prediction",
    "unclear",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, nargs="+", required=True, help="Prediction JSONL file(s).")
    p.add_argument("--output-json", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "manual_review_cases.json")
    p.add_argument("--output-csv", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "manual_review_cases.csv")
    p.add_argument("--output-md", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "manual_review_cases.md")
    p.add_argument("--limit", type=int, default=80, help="Maximum number of cases to export.")
    p.add_argument("--per-session-limit", type=int, default=20, help="Maximum cases per session.")
    p.add_argument("--per-reason-limit", type=int, default=20, help="Soft cap per risk reason before backfilling.")
    p.add_argument("--high-uncertainty-threshold", type=float, default=43.215626)
    p.add_argument("--large-bbox-threshold", type=float, default=0.12)
    p.add_argument("--low-confidence-threshold", type=float, default=0.5)
    p.add_argument("--velocity-jump-threshold", type=float, default=2500.0)
    p.add_argument("--crowding-overlap-threshold", type=float, default=0.25)
    return p.parse_args()


def load_predictions(paths: Iterable[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in paths:
        with path.resolve().open("r", encoding="utf-8") as fp:
            for line in fp:
                raw = line.strip()
                if raw:
                    row = json.loads(raw)
                    row["_source_file"] = str(path)
                    rows.append(row)
    return rows


def _mean(values: Iterable[Any]) -> float:
    nums = [float(value) for value in values if value is not None]
    return sum(nums) / len(nums) if nums else 0.0


def _quality(row: Dict[str, Any]) -> Dict[str, Any]:
    return dict(row.get("quality_diagnostics") or {})


def _metadata(row: Dict[str, Any]) -> Dict[str, Any]:
    return dict(row.get("metadata") or {})


def mean_uncertainty(row: Dict[str, Any]) -> float:
    quality = _quality(row)
    if "mean_uncertainty" in quality:
        return float(quality["mean_uncertainty"])
    return _mean(row.get("uncertainty") or [])


def primary_reason(
    row: Dict[str, Any],
    *,
    high_uncertainty_threshold: float,
    large_bbox_threshold: float,
    low_confidence_threshold: float,
    velocity_jump_threshold: float,
    crowding_overlap_threshold: float,
) -> str:
    quality = _quality(row)
    status = str(row.get("prediction_status", "unknown"))
    if status != "ok":
        return "no_predict"
    if mean_uncertainty(row) >= high_uncertainty_threshold:
        return "high_uncertainty"
    if float(quality.get("bbox_area_ratio", 0.0)) >= large_bbox_threshold:
        return "large_bbox"
    if float(quality.get("velocity_jump", 0.0)) >= velocity_jump_threshold:
        return "velocity_jump"
    if float(quality.get("confidence", 1.0)) < low_confidence_threshold:
        return "low_confidence"
    if float(quality.get("crowding_overlap", 0.0)) >= crowding_overlap_threshold:
        return "crowding"
    return "routine_sample"


def risk_score(
    row: Dict[str, Any],
    *,
    high_uncertainty_threshold: float,
    large_bbox_threshold: float,
    low_confidence_threshold: float,
    velocity_jump_threshold: float,
    crowding_overlap_threshold: float,
) -> float:
    quality = _quality(row)
    score = 0.0
    if str(row.get("prediction_status", "unknown")) != "ok":
        score += 100.0

    uncertainty = mean_uncertainty(row)
    if high_uncertainty_threshold > 0:
        score += min(60.0, 30.0 * uncertainty / high_uncertainty_threshold)

    bbox_ratio = float(quality.get("bbox_area_ratio", 0.0))
    if large_bbox_threshold > 0:
        score += min(35.0, 25.0 * bbox_ratio / large_bbox_threshold)

    velocity_jump = float(quality.get("velocity_jump", 0.0))
    if velocity_jump_threshold > 0:
        score += min(45.0, 35.0 * velocity_jump / velocity_jump_threshold)

    confidence = float(quality.get("confidence", 1.0))
    if confidence < low_confidence_threshold:
        score += min(25.0, 25.0 * (low_confidence_threshold - confidence) / max(low_confidence_threshold, 1e-6))

    crowding = float(quality.get("crowding_overlap", 0.0))
    if crowding_overlap_threshold > 0:
        score += min(25.0, 15.0 * crowding / crowding_overlap_threshold)
    return round(score, 6)


def _case_id(row: Dict[str, Any]) -> str:
    return "{sid}_f{frame}_t{track}".format(
        sid=str(row.get("session_id", "unknown")),
        frame=int(row.get("frame_index", -1)),
        track=int(row.get("track_id", -1)),
    )


def normalize_case(
    row: Dict[str, Any],
    *,
    high_uncertainty_threshold: float = 43.215626,
    large_bbox_threshold: float = 0.12,
    low_confidence_threshold: float = 0.5,
    velocity_jump_threshold: float = 2500.0,
    crowding_overlap_threshold: float = 0.25,
) -> Dict[str, Any]:
    quality = _quality(row)
    metadata = _metadata(row)
    reason = primary_reason(
        row,
        high_uncertainty_threshold=high_uncertainty_threshold,
        large_bbox_threshold=large_bbox_threshold,
        low_confidence_threshold=low_confidence_threshold,
        velocity_jump_threshold=velocity_jump_threshold,
        crowding_overlap_threshold=crowding_overlap_threshold,
    )
    score = risk_score(
        row,
        high_uncertainty_threshold=high_uncertainty_threshold,
        large_bbox_threshold=large_bbox_threshold,
        low_confidence_threshold=low_confidence_threshold,
        velocity_jump_threshold=velocity_jump_threshold,
        crowding_overlap_threshold=crowding_overlap_threshold,
    )
    return {
        "case_id": _case_id(row),
        "session_id": str(row.get("session_id", "")),
        "frame_index": int(row.get("frame_index", -1)),
        "frame_timestamp": float(row.get("frame_timestamp", 0.0)),
        "track_id": int(row.get("track_id", -1)),
        "class_name": str(metadata.get("class_name", row.get("class_name", "unknown"))),
        "prediction_status": str(row.get("prediction_status", "unknown")),
        "coordinate_frame": str(row.get("coordinate_frame", "unknown")),
        "tracker_type": str(metadata.get("tracker_type", "unknown")),
        "reason": reason,
        "risk_score": score,
        "mean_uncertainty": round(mean_uncertainty(row), 6),
        "confidence": round(float(quality.get("confidence", 0.0)), 6),
        "bbox_area_ratio": round(float(quality.get("bbox_area_ratio", 0.0)), 6),
        "velocity_jump": round(float(quality.get("velocity_jump", 0.0)), 6),
        "crowding_overlap": round(float(quality.get("crowding_overlap", 0.0)), 6),
        "track_age": round(float(quality.get("track_age", 0.0)), 6),
        "history_points": row.get("history_points") or [],
        "future_points": row.get("future_points") or [],
        "source_file": str(row.get("_source_file", "")),
        "review_status": "unreviewed",
        "manual_label": "",
        "reviewer": "",
        "review_notes": "",
    }


def select_review_cases(
    rows: Iterable[Dict[str, Any]],
    *,
    limit: int,
    per_session_limit: int,
    per_reason_limit: int | None = 20,
    high_uncertainty_threshold: float = 43.215626,
    large_bbox_threshold: float = 0.12,
    low_confidence_threshold: float = 0.5,
    velocity_jump_threshold: float = 2500.0,
    crowding_overlap_threshold: float = 0.25,
) -> List[Dict[str, Any]]:
    cases = [
        normalize_case(
            row,
            high_uncertainty_threshold=high_uncertainty_threshold,
            large_bbox_threshold=large_bbox_threshold,
            low_confidence_threshold=low_confidence_threshold,
            velocity_jump_threshold=velocity_jump_threshold,
            crowding_overlap_threshold=crowding_overlap_threshold,
        )
        for row in rows
    ]
    cases.sort(
        key=lambda item: (
            -float(item["risk_score"]),
            str(item["session_id"]),
            int(item["frame_index"]),
            int(item["track_id"]),
        )
    )

    selected: List[Dict[str, Any]] = []
    session_counts: Dict[str, int] = {}
    reason_counts: Dict[str, int] = {}
    reason_deferred: List[Dict[str, Any]] = []
    for case in cases:
        if len(selected) >= limit:
            break
        session_id = str(case["session_id"])
        if session_counts.get(session_id, 0) >= per_session_limit:
            continue
        reason = str(case["reason"])
        if per_reason_limit is not None and per_reason_limit > 0 and reason_counts.get(reason, 0) >= per_reason_limit:
            reason_deferred.append(case)
            continue
        selected.append(case)
        session_counts[session_id] = session_counts.get(session_id, 0) + 1
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

    for case in reason_deferred:
        if len(selected) >= limit:
            break
        session_id = str(case["session_id"])
        if session_counts.get(session_id, 0) >= per_session_limit:
            continue
        selected.append(case)
        session_counts[session_id] = session_counts.get(session_id, 0) + 1
    return selected


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def write_review_outputs(
    cases: List[Dict[str, Any]],
    *,
    output_json: Path,
    output_csv: Path,
    output_md: Path,
    source_files: List[str],
) -> Dict[str, Any]:
    generated_at = datetime.now(timezone.utc).isoformat()
    summary = {
        "generated_at": generated_at,
        "source_files": source_files,
        "num_cases": len(cases),
        "status_counts": {},
        "reason_counts": {},
        "allowed_manual_labels": ALLOWED_MANUAL_LABELS,
    }
    for case in cases:
        status = str(case.get("prediction_status", "unknown"))
        reason = str(case.get("reason", "unknown"))
        summary["status_counts"][status] = summary["status_counts"].get(status, 0) + 1
        summary["reason_counts"][reason] = summary["reason_counts"].get(reason, 0) + 1

    output_json.resolve().parent.mkdir(parents=True, exist_ok=True)
    output_json.resolve().write_text(
        json.dumps({"summary": summary, "cases": cases}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fieldnames = [
        "case_id",
        "session_id",
        "frame_index",
        "track_id",
        "class_name",
        "prediction_status",
        "reason",
        "risk_score",
        "mean_uncertainty",
        "confidence",
        "bbox_area_ratio",
        "velocity_jump",
        "crowding_overlap",
        "track_age",
        "coordinate_frame",
        "tracker_type",
        "review_status",
        "manual_label",
        "reviewer",
        "review_notes",
        "history_points",
        "future_points",
        "source_file",
    ]
    output_csv.resolve().parent.mkdir(parents=True, exist_ok=True)
    with output_csv.resolve().open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for case in cases:
            writer.writerow({key: _csv_value(case.get(key, "")) for key in fieldnames})

    lines = [
        "# 人工核验样本清单",
        "",
        f"- 生成时间: `{generated_at}`",
        f"- 样本数: `{len(cases)}`",
        f"- 来源: `{', '.join(source_files)}`",
        "",
        "## 允许的 manual_label",
        "",
        ", ".join(f"`{label}`" for label in ALLOWED_MANUAL_LABELS),
        "",
        "| case_id | session | frame | track | class | status | reason | risk | manual_label | notes |",
        "|---|---|---:|---:|---|---|---|---:|---|---|",
    ]
    for case in cases:
        lines.append(
            "| {case_id} | {session_id} | {frame_index} | {track_id} | {class_name} | {status} | {reason} | {risk:.2f} |  |  |".format(
                case_id=case["case_id"],
                session_id=case["session_id"],
                frame_index=int(case["frame_index"]),
                track_id=int(case["track_id"]),
                class_name=case["class_name"],
                status=case["prediction_status"],
                reason=case["reason"],
                risk=float(case["risk_score"]),
            )
        )
    output_md.resolve().parent.mkdir(parents=True, exist_ok=True)
    output_md.resolve().write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    rows = load_predictions(args.predictions)
    cases = select_review_cases(
        rows,
        limit=max(0, int(args.limit)),
        per_session_limit=max(1, int(args.per_session_limit)),
        per_reason_limit=max(1, int(args.per_reason_limit)),
        high_uncertainty_threshold=float(args.high_uncertainty_threshold),
        large_bbox_threshold=float(args.large_bbox_threshold),
        low_confidence_threshold=float(args.low_confidence_threshold),
        velocity_jump_threshold=float(args.velocity_jump_threshold),
        crowding_overlap_threshold=float(args.crowding_overlap_threshold),
    )
    summary = write_review_outputs(
        cases,
        output_json=args.output_json,
        output_csv=args.output_csv,
        output_md=args.output_md,
        source_files=[str(path.resolve()) for path in args.predictions],
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
