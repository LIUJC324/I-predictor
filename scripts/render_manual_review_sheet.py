#!/usr/bin/env python3
"""Render manual-review cases into a self-contained HTML review sheet."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases-json", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "manual_review_cases.json")
    p.add_argument("--output-html", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "manual_review_sheet.html")
    p.add_argument(
        "--video-root",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "motion_samples" / "public_video_v2" / "clips",
        help="Directory containing per-session source.mp4 files. Use an empty value to omit video links.",
    )
    return p.parse_args()


def load_cases(path: Path) -> Dict[str, Any]:
    with path.resolve().open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _points(raw: Iterable[Any]) -> List[Tuple[float, float]]:
    points: List[Tuple[float, float]] = []
    for item in raw or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            points.append((float(item[0]), float(item[1])))
    return points


def _scale_points(points: List[Tuple[float, float]], bounds: Tuple[float, float, float, float]) -> str:
    min_x, min_y, max_x, max_y = bounds
    width = max(1.0, max_x - min_x)
    height = max(1.0, max_y - min_y)
    scaled = []
    for x, y in points:
        sx = 10.0 + (x - min_x) / width * 180.0
        sy = 110.0 - (y - min_y) / height * 100.0
        scaled.append(f"{sx:.2f},{sy:.2f}")
    return " ".join(scaled)


def _bounds(*point_sets: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    all_points = [point for points in point_sets for point in points]
    if not all_points:
        return (0.0, 0.0, 1.0, 1.0)
    xs = [point[0] for point in all_points]
    ys = [point[1] for point in all_points]
    pad_x = max(10.0, (max(xs) - min(xs)) * 0.1)
    pad_y = max(10.0, (max(ys) - min(ys)) * 0.1)
    return (min(xs) - pad_x, min(ys) - pad_y, max(xs) + pad_x, max(ys) + pad_y)


def render_svg(case: Dict[str, Any]) -> str:
    history = _points(case.get("history_points") or [])
    future = _points(case.get("future_points") or [])
    bounds = _bounds(history, future)
    history_polyline = _scale_points(history, bounds)
    future_polyline = _scale_points(future, bounds)
    layers = [
        '<rect x="0" y="0" width="200" height="120" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]
    if history_polyline:
        layers.append(f'<polyline class="history" points="{history_polyline}" fill="none" stroke="#2563eb" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
    if future_polyline:
        layers.append(f'<polyline class="future" points="{future_polyline}" fill="none" stroke="#dc2626" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
    if history:
        sx, sy = _scale_points([history[-1]], bounds).split(",")
        layers.append(f'<circle cx="{sx}" cy="{sy}" r="4" fill="#1d4ed8"/>')
    return '<svg viewBox="0 0 200 120" role="img" aria-label="trajectory preview">' + "".join(layers) + "</svg>"


def _video_href(case: Dict[str, Any], video_root: Path | None) -> str:
    if video_root is None:
        return ""
    session_id = str(case.get("session_id", ""))
    if not session_id:
        return ""
    timestamp = float(case.get("frame_timestamp", 0.0))
    video_path = video_root / session_id / "source.mp4"
    return f"{video_path.as_posix()}#t={timestamp:.3f}"


def _cell(value: Any) -> str:
    return html.escape(str(value))


def render_case(case: Dict[str, Any], *, video_root: Path | None) -> str:
    href = _video_href(case, video_root)
    link = f'<a href="{html.escape(href)}">source.mp4#t={float(case.get("frame_timestamp", 0.0)):.3f}</a>' if href else ""
    return f"""
    <article class="case-card">
      <div class="preview">{render_svg(case)}</div>
      <div class="meta">
        <h2>{_cell(case.get("case_id", ""))}</h2>
        <p><b>session</b> {_cell(case.get("session_id", ""))} · <b>frame</b> {_cell(case.get("frame_index", ""))} · <b>track</b> {_cell(case.get("track_id", ""))}</p>
        <p><b>class</b> {_cell(case.get("class_name", ""))} · <b>status</b> {_cell(case.get("prediction_status", ""))} · <b>reason</b> {_cell(case.get("reason", ""))}</p>
        <p><b>risk</b> {_cell(case.get("risk_score", ""))} · <b>uncertainty</b> {_cell(case.get("mean_uncertainty", ""))} · {link}</p>
        <p class="fields">manual_label: ________ &nbsp; reviewer: ________ &nbsp; notes: ______________________________</p>
      </div>
    </article>
    """


def render_review_sheet(payload: Dict[str, Any], *, video_root: Path | None) -> str:
    summary = dict(payload.get("summary") or {})
    cases = list(payload.get("cases") or [])
    labels = [str(label) for label in summary.get("allowed_manual_labels", [])]
    label_text = ", ".join(f"<code>{html.escape(label)}</code>" for label in labels)
    case_html = "\n".join(render_case(case, video_root=video_root) for case in cases)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>人工核验可视化清单</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #111827; background: #ffffff; }}
    header {{ max-width: 1100px; margin-bottom: 20px; }}
    .legend span {{ display: inline-block; margin-right: 16px; }}
    .history {{ stroke: #2563eb; }}
    .future {{ stroke: #dc2626; }}
    .case-card {{ display: grid; grid-template-columns: 220px 1fr; gap: 16px; padding: 14px 0; border-top: 1px solid #e5e7eb; }}
    .preview svg {{ width: 200px; height: 120px; }}
    .meta h2 {{ margin: 0 0 8px; font-size: 18px; }}
    .meta p {{ margin: 4px 0; }}
    .fields {{ color: #374151; }}
    code {{ background: #f3f4f6; padding: 1px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
  <header>
    <h1>人工核验可视化清单</h1>
    <p>样本数: <b>{int(summary.get("num_cases", len(cases)))}</b>。回填结果请写入 <code>manual_review_cases.csv</code>，再运行 <code>summarize_manual_review_results.py</code>。</p>
    <p>允许的 manual_label: {label_text}</p>
    <p class="legend"><span style="color:#2563eb">history</span><span style="color:#dc2626">future</span></p>
  </header>
  <main>
    {case_html}
  </main>
</body>
</html>
"""


def write_review_sheet(payload: Dict[str, Any], *, output: Path, video_root: Path | None) -> None:
    output.resolve().parent.mkdir(parents=True, exist_ok=True)
    output.resolve().write_text(render_review_sheet(payload, video_root=video_root), encoding="utf-8")


def main() -> None:
    args = parse_args()
    raw_video_root = str(args.video_root) if args.video_root is not None else ""
    video_root = None if not raw_video_root.strip() else args.video_root
    payload = load_cases(args.cases_json)
    write_review_sheet(payload, output=args.output_html, video_root=video_root)
    print(
        json.dumps(
            {
                "cases_json": str(args.cases_json.resolve()),
                "output_html": str(args.output_html.resolve()),
                "num_cases": len(payload.get("cases") or []),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
