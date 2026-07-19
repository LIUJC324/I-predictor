#!/usr/bin/env python3
"""Generate a self-contained research-prototype demonstration dashboard."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def canonical_json_bytes(payload: object) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def _read(path: Path, label: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if type(value) is not dict:
        raise ValueError(f"{label} must be a JSON object")
    return dict(value)


def _status_class(value: object) -> str:
    text = str(value).lower()
    return "good" if text in {"pass", "ok", "ready"} else "warn"


def generate_demo(
    *,
    acceptance_path: Path,
    health_path: Path,
    selection_path: Path,
    manual_review_path: Path,
    output_dir: Path,
) -> Path:
    acceptance = _read(acceptance_path, "acceptance report")
    health = _read(health_path, "health report")
    selection = _read(selection_path, "selection decision")
    manual = _read(manual_review_path, "manual review summary")
    checks = dict(acceptance.get("checks") or {})
    failed_rules = [
        str(item.get("name"))
        for item in selection.get("rules") or []
        if type(item) is dict and item.get("passed") is False
    ]
    baseline = dict(checks.get("baseline_comparison") or {})
    serving = dict(checks.get("serving_regression") or {})
    summary = {
        "artifact_kind": "research_prototype_demo_summary",
        "schema_version": 1,
        "boundary": {
            "included": "installable_reproducible_auditable_integrable_demo_research_prototype",
            "excluded": ["production_autonomy", "safety_certification"],
        },
        "acceptance": {
            "status": acceptance.get("status"),
            "baseline_fde": baseline.get("fde"),
            "constant_velocity_fde": baseline.get("cv_fde"),
            "serving_scenarios": serving.get("num_scenarios"),
        },
        "health": {
            "status": health.get("status"),
            "profile": health.get("profile"),
            "summary": health.get("summary"),
        },
        "candidate_selection": {
            "state": selection.get("state"),
            "checkpoint_id": selection.get("checkpoint_id"),
            "failed_rules": failed_rules,
        },
        "manual_review": {
            "status": manual.get("status"),
            "num_cases": manual.get("num_cases"),
            "reviewed_cases": manual.get("reviewed_cases"),
            "pending_cases": manual.get("pending_cases"),
        },
        "feature_contract": {
            "id": "legacy_zero_context_v1",
            "disclosure": "spatial context and recent error are unavailable legacy zero inputs",
        },
        "coordinate_contract": {
            "default": "pixel",
            "ground_plane": "requires camera-specific validated homography",
        },
    }
    output = output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "demo_summary.json").write_bytes(canonical_json_bytes(summary))
    cards = [
        ("自动验收", summary["acceptance"]["status"]),
        ("严格健康检查", summary["health"]["status"]),
        ("idsafe 候选", summary["candidate_selection"]["state"]),
        (
            "人工核验",
            f"{summary['manual_review']['reviewed_cases']}/{summary['manual_review']['num_cases']}",
        ),
    ]
    card_html = "".join(
        f'<section class="card {_status_class(value)}"><h2>{html.escape(label)}</h2>'
        f"<p>{html.escape(str(value))}</p></section>"
        for label, value in cards
    )
    failed = ", ".join(failed_rules) if failed_rules else "无"
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>i-predictor 研究原型答辩面板</title>
<style>
body{{margin:0;background:#0b1020;color:#e8edf7;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}}
main{{max-width:1120px;margin:auto;padding:40px 24px}}h1{{font-size:36px;margin-bottom:8px}}.lead{{color:#b7c3dc}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;margin:28px 0}}
.card,.panel{{background:#151d33;border:1px solid #2a3658;border-radius:14px;padding:20px}}.card p{{font-weight:700;font-size:18px;word-break:break-word}}
.good{{border-color:#2b9b73}}.warn{{border-color:#c18b32}}code{{color:#8fd3ff}}.boundary{{border-left:5px solid #e0a33a}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border-bottom:1px solid #2a3658;text-align:left}}
</style></head><body><main>
<h1>i-predictor 完整研究原型</h1><p class="lead">人车轨迹预测：数据版本化、模型推理、no-predict、多流隔离与审计证据。</p>
<div class="grid">{card_html}</div>
<section class="panel"><h2>证据结论</h2><table>
<tr><th>历史模型 FDE</th><td>{html.escape(str(summary['acceptance']['baseline_fde']))}</td></tr>
<tr><th>常速度 FDE</th><td>{html.escape(str(summary['acceptance']['constant_velocity_fde']))}</td></tr>
<tr><th>正式 serving 场景</th><td>{html.escape(str(summary['acceptance']['serving_scenarios']))}</td></tr>
<tr><th>idsafe 候选未通过规则</th><td>{html.escape(failed)}</td></tr></table></section>
<section class="panel"><h2>接口语义</h2><p>默认输出是 <code>pixel</code>；ground-plane 必须绑定相机专属标定。旧 checkpoint 明确声明 <code>legacy_zero_context_v1</code>，不把零空间输入包装成真实交互特征。</p></section>
<section class="panel boundary"><h2>交付边界</h2><p><strong>可安装、可复现、可审计、可接入、可展示/答辩的研究原型；明确不包含生产级智驾部署或安全认证。</strong></p><p>公开视频伪标签、proxy 指标和自动门禁均不能替代真实道路安全验证。人工核验未完成时保持 warning。</p></section>
</main></body></html>"""
    (output / "index.html").write_text(document, encoding="utf-8", newline="\n")
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--acceptance", type=Path, default=PROJECT_ROOT / "outputs/diagnostics/acceptance_report.json"
    )
    parser.add_argument(
        "--health", type=Path, default=PROJECT_ROOT / "outputs/diagnostics/health_check.json"
    )
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument(
        "--manual-review",
        type=Path,
        default=PROJECT_ROOT / "outputs/diagnostics/manual_review_summary.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = generate_demo(
        acceptance_path=args.acceptance.resolve(),
        health_path=args.health.resolve(),
        selection_path=args.selection.resolve(),
        manual_review_path=args.manual_review.resolve(),
        output_dir=args.output_dir,
    )
    print(json.dumps({"output": str(output), "status": "pass"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
