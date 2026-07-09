#!/usr/bin/env python3
"""Summarize filled manual-review CSV labels into acceptance evidence."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CRITICAL_ERROR_LABELS = {
    "wrong_direction",
    "large_drift",
    "false_positive_track",
    "bad_no_predict",
    "unsafe_prediction",
}

ALLOWED_MANUAL_LABELS = {
    "correct",
    "acceptable",
    "minor_drift",
    "wrong_direction",
    "large_drift",
    "false_positive_track",
    "bad_no_predict",
    "unsafe_prediction",
    "unclear",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review-csv", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "manual_review_cases.csv")
    p.add_argument("--output-json", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "manual_review_summary.json")
    p.add_argument("--output-md", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "manual_review_summary.md")
    p.add_argument("--min-reviewed-cases", type=int, default=30)
    p.add_argument("--min-reviewed-ratio", type=float, default=0.8)
    return p.parse_args()


def load_review_rows(path: Path) -> List[Dict[str, str]]:
    with path.resolve().open("r", encoding="utf-8", newline="") as fp:
        return [dict(row) for row in csv.DictReader(fp)]


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _count(mapping: Dict[str, int], key: str) -> None:
    normalized = key or "missing"
    mapping[normalized] = mapping.get(normalized, 0) + 1


def _is_reviewed(row: Dict[str, str]) -> bool:
    label = _clean(row.get("manual_label"))
    status = _clean(row.get("review_status")).lower()
    return bool(label) or status not in {"", "unreviewed", "pending"}


def summarize_review_rows(
    rows: Iterable[Dict[str, str]],
    *,
    min_reviewed_cases: int,
    min_reviewed_ratio: float,
) -> Dict[str, Any]:
    rows_list = list(rows)
    label_counts: Dict[str, int] = {}
    reason_counts: Dict[str, int] = {}
    status_counts: Dict[str, int] = {}
    session_counts: Dict[str, int] = {}
    invalid_label_counts: Dict[str, int] = {}
    reviewed_cases = 0
    critical_error_count = 0

    for row in rows_list:
        _count(reason_counts, _clean(row.get("reason")))
        _count(status_counts, _clean(row.get("prediction_status")))
        _count(session_counts, _clean(row.get("session_id")))
        if not _is_reviewed(row):
            continue
        reviewed_cases += 1
        label = _clean(row.get("manual_label")) or "missing_label"
        if label not in ALLOWED_MANUAL_LABELS:
            _count(invalid_label_counts, label)
        _count(label_counts, label)
        if label in CRITICAL_ERROR_LABELS:
            critical_error_count += 1

    num_cases = len(rows_list)
    reviewed_ratio = 0.0 if num_cases == 0 else reviewed_cases / num_cases
    invalid_label_count = sum(invalid_label_counts.values())
    if invalid_label_count > 0:
        status = "invalid_labels"
    elif reviewed_cases >= int(min_reviewed_cases) and reviewed_ratio >= float(min_reviewed_ratio):
        status = "complete"
    elif reviewed_cases > 0:
        status = "partial"
    else:
        status = "pending"
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "num_cases": num_cases,
        "reviewed_cases": reviewed_cases,
        "pending_cases": max(0, num_cases - reviewed_cases),
        "reviewed_ratio": reviewed_ratio,
        "min_reviewed_cases": int(min_reviewed_cases),
        "min_reviewed_ratio": float(min_reviewed_ratio),
        "label_counts": dict(sorted(label_counts.items())),
        "allowed_manual_labels": sorted(ALLOWED_MANUAL_LABELS),
        "invalid_label_counts": dict(sorted(invalid_label_counts.items())),
        "invalid_label_count": invalid_label_count,
        "reason_counts": dict(sorted(reason_counts.items())),
        "prediction_status_counts": dict(sorted(status_counts.items())),
        "session_counts": dict(sorted(session_counts.items())),
        "critical_error_labels": sorted(CRITICAL_ERROR_LABELS),
        "critical_error_count": critical_error_count,
        "critical_error_ratio_reviewed": 0.0 if reviewed_cases == 0 else critical_error_count / reviewed_cases,
    }


def render_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "# 人工核验结果汇总",
        "",
        f"- status: `{summary.get('status', 'unknown')}`",
        f"- reviewed_cases: `{summary.get('reviewed_cases', 0)}` / `{summary.get('num_cases', 0)}`",
        f"- reviewed_ratio: `{float(summary.get('reviewed_ratio', 0.0)):.4f}`",
        f"- critical_error_count: `{summary.get('critical_error_count', 0)}`",
        f"- critical_error_ratio_reviewed: `{float(summary.get('critical_error_ratio_reviewed', 0.0)):.4f}`",
        f"- invalid_label_count: `{summary.get('invalid_label_count', 0)}`",
        "",
        "## Allowed Manual Labels",
        "",
        ", ".join(f"`{label}`" for label in summary.get("allowed_manual_labels", [])),
        "",
        "## Manual Labels",
        "",
        "| label | count |",
        "|---|---:|",
    ]
    for label, count in (summary.get("label_counts") or {}).items():
        lines.append(f"| {label} | {int(count)} |")
    lines.extend(["", "## Reasons", "", "| reason | count |", "|---|---:|"])
    for reason, count in (summary.get("reason_counts") or {}).items():
        lines.append(f"| {reason} | {int(count)} |")
    lines.extend(["", "## Prediction Status", "", "| status | count |", "|---|---:|"])
    for status, count in (summary.get("prediction_status_counts") or {}).items():
        lines.append(f"| {status} | {int(count)} |")
    return "\n".join(lines) + "\n"


def write_summary_outputs(summary: Dict[str, Any], *, output_json: Path, output_md: Path) -> None:
    output_json.resolve().parent.mkdir(parents=True, exist_ok=True)
    output_json.resolve().write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    output_md.resolve().parent.mkdir(parents=True, exist_ok=True)
    output_md.resolve().write_text(render_markdown(summary), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = load_review_rows(args.review_csv)
    summary = summarize_review_rows(
        rows,
        min_reviewed_cases=max(0, int(args.min_reviewed_cases)),
        min_reviewed_ratio=max(0.0, float(args.min_reviewed_ratio)),
    )
    summary["source_csv"] = str(args.review_csv.resolve())
    write_summary_outputs(summary, output_json=args.output_json, output_md=args.output_md)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "reviewed_cases": summary["reviewed_cases"],
                "num_cases": summary["num_cases"],
                "output_json": str(args.output_json.resolve()),
                "output_md": str(args.output_md.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
