#!/usr/bin/env python3
"""Generate a lightweight acceptance-readiness report from existing artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-json", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "acceptance_report.json")
    p.add_argument("--output-md", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "acceptance_report.md")
    return p.parse_args()


def _load_json(path: Path) -> Dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _rel(root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _source(path: Path, root: Path) -> str:
    return _rel(root, path)


def summarize_health_check(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "diagnostics" / "health_check.json"
    payload = _load_json(path)
    if payload is None:
        return {"status": "missing", "source": _source(path, root), "summary": "未找到 health_check.json"}
    checks = list(payload.get("checks") or [])
    failed = [str(item.get("name", "unknown")) for item in checks if item.get("status") == "failed"]
    return {
        "status": "pass" if payload.get("status") == "ok" and not failed else "fail",
        "source": _source(path, root),
        "profile": payload.get("profile", "unknown"),
        "num_checks": len(checks),
        "failed_checks": failed,
        "summary": f"{payload.get('status', 'unknown')} / {len(checks)} checks",
    }


def summarize_baseline(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "diagnostics" / "baseline_comparison.json"
    payload = _load_json(path)
    if payload is None:
        return {"status": "missing", "source": _source(path, root), "summary": "未找到 baseline_comparison.json"}
    runs = list(payload.get("runs") or [])
    target = next((run for run in runs if run.get("label") == "target_domain_finetune"), None)
    if target is None and runs:
        target = runs[-1]
    if target is None:
        return {"status": "fail", "source": _source(path, root), "summary": "baseline comparison 无有效 run"}
    metrics = dict(target.get("metrics") or {})
    delta = dict(target.get("delta_vs_cv") or {})
    improvement = float(delta.get("fde_improvement_pct", 0.0))
    fde = float(metrics.get("fde", 0.0))
    cv_fde = float(metrics.get("cv_fde", 0.0))
    return {
        "status": "pass" if str(target.get("status", "ok")) == "ok" and improvement > 0 else "fail",
        "source": _source(path, root),
        "label": target.get("label", "unknown"),
        "fde": fde,
        "cv_fde": cv_fde,
        "fde_improvement_pct": improvement,
        "summary": f"{target.get('label', 'unknown')}: FDE {fde:.4f} vs CV {cv_fde:.4f}, gain {improvement:.2f}%",
    }


def _has_classes(summary: Dict[str, Any], split: str, required: Iterable[str]) -> bool:
    split_summary = dict((summary.get(split) or {}))
    counts = dict(split_summary.get("class_counts") or {})
    return all(int(counts.get(name, 0)) > 0 for name in required)


def summarize_public_v2_split(root: Path) -> Dict[str, Any]:
    path = root / "datasets" / "motion_samples" / "public_video_v2" / "splits" / "motion_samples_split_manifest.json"
    payload = _load_json(path)
    if payload is None:
        return {"status": "missing", "source": _source(path, root), "summary": "未找到 public_video_v2 split manifest"}
    counts = dict(payload.get("counts") or {})
    summary = dict(payload.get("summary") or {})
    required_counts = all(int(counts.get(split, 0)) > 0 for split in ("train", "val", "test"))
    val_ok = _has_classes(summary, "val", ("car", "person"))
    test_ok = _has_classes(summary, "test", ("car", "person"))
    test_sessions = int((summary.get("test") or {}).get("num_sessions", 0))
    status = "pass" if required_counts and val_ok and test_ok and test_sessions >= 2 else "warning"
    return {
        "status": status,
        "source": _source(path, root),
        "counts": counts,
        "val_has_car_person": val_ok,
        "test_has_car_person": test_ok,
        "test_sessions": test_sessions,
        "summary": f"train {counts.get('train', 0)}, val {counts.get('val', 0)}, test {counts.get('test', 0)}",
    }


def summarize_tracker_tuning(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "diagnostics" / "tracker_lifecycle_tuning" / "tracker_lifecycle_tuning.json"
    payload = _load_json(path)
    if payload is None:
        return {"status": "missing", "source": _source(path, root), "summary": "未找到 tracker lifecycle tuning 报告"}
    recommendation = dict(payload.get("recommendation") or {})
    selected = str(recommendation.get("selected_label", "unknown"))
    should_update = bool(recommendation.get("should_update_config", False))
    evaluations = {
        str(item.get("label", "")): item
        for item in recommendation.get("evaluations") or []
    }
    selected_passed = bool((evaluations.get(selected) or {}).get("passed", False))
    baseline_safe = selected == "simple_iou_baseline" and not should_update
    return {
        "status": "pass" if selected_passed or baseline_safe else "warning",
        "source": _source(path, root),
        "selected_label": selected,
        "should_update_config": should_update,
        "selected_candidate_passed": selected_passed,
        "summary": f"selected={selected}, update_config={should_update}",
    }


def summarize_manual_review_packet(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "diagnostics" / "manual_review_cases.json"
    payload = _load_json(path)
    if payload is None:
        return {"status": "missing", "source": _source(path, root), "summary": "未找到 manual review cases"}
    summary = dict(payload.get("summary") or {})
    num_cases = int(summary.get("num_cases", len(payload.get("cases") or [])))
    status_counts = dict(summary.get("status_counts") or {})
    return {
        "status": "pass" if num_cases > 0 else "warning",
        "source": _source(path, root),
        "num_cases": num_cases,
        "status_counts": status_counts,
        "summary": f"{num_cases} manual-review cases",
    }


def summarize_manual_review_results(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "diagnostics" / "manual_review_summary.json"
    payload = _load_json(path)
    if payload is None:
        return {"status": "warning", "source": _source(path, root), "summary": "人工核验结果尚未汇总"}
    review_status = str(payload.get("status", "pending"))
    reviewed_cases = int(payload.get("reviewed_cases", 0))
    num_cases = int(payload.get("num_cases", 0))
    reviewed_ratio = float(payload.get("reviewed_ratio", 0.0))
    critical_errors = int(payload.get("critical_error_count", 0))
    invalid_labels = int(payload.get("invalid_label_count", 0))
    return {
        "status": "pass" if review_status == "complete" else "warning",
        "source": _source(path, root),
        "review_status": review_status,
        "reviewed_cases": reviewed_cases,
        "num_cases": num_cases,
        "reviewed_ratio": reviewed_ratio,
        "critical_error_count": critical_errors,
        "invalid_label_count": invalid_labels,
        "summary": f"{reviewed_cases}/{num_cases} reviewed, status={review_status}, invalid_labels={invalid_labels}",
    }


def summarize_manual_review_sheet(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "diagnostics" / "manual_review_sheet.html"
    if not path.is_file():
        return {"status": "warning", "source": _source(path, root), "summary": "人工核验可视化清单尚未生成"}
    text = path.read_text(encoding="utf-8", errors="ignore")
    has_title = "人工核验可视化清单" in text
    return {
        "status": "pass" if has_title else "warning",
        "source": _source(path, root),
        "bytes": path.stat().st_size,
        "summary": "manual review HTML sheet ready" if has_title else "manual review HTML sheet missing expected title",
    }


def summarize_checkpoint(root: Path) -> Dict[str, Any]:
    path = root / "outputs" / "train_runs" / "run_20260624_010107" / "best.pt"
    return {
        "status": "pass" if path.is_file() else "missing",
        "source": _source(path, root),
        "summary": "target-domain checkpoint exists" if path.is_file() else "缺少 target-domain checkpoint",
    }


def summarize_docs(root: Path) -> Dict[str, Any]:
    required = [
        root / "README.md",
        root / "AGENTS.md",
        root / "docs" / "STATUS.md",
        root / "docs" / "TESTING.md",
        root / "docs" / "PLANNING.md",
    ]
    missing = [_source(path, root) for path in required if not path.is_file()]
    return {
        "status": "pass" if not missing else "missing",
        "source": ", ".join(_source(path, root) for path in required),
        "missing": missing,
        "summary": "关键文档齐全" if not missing else "缺少关键文档: " + ", ".join(missing),
    }


def build_acceptance_report(root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    root = root.resolve()
    checks = {
        "health_check": summarize_health_check(root),
        "baseline_comparison": summarize_baseline(root),
        "public_video_v2_split": summarize_public_v2_split(root),
        "tracker_tuning": summarize_tracker_tuning(root),
        "manual_review_packet": summarize_manual_review_packet(root),
        "manual_review_results": summarize_manual_review_results(root),
        "manual_review_sheet": summarize_manual_review_sheet(root),
        "target_checkpoint": summarize_checkpoint(root),
        "docs": summarize_docs(root),
    }
    hard_statuses = {item["status"] for item in checks.values()}
    status = "needs_attention" if hard_statuses.intersection({"fail", "missing"}) else "ready_with_warnings"
    risks = [
        "公开视频伪标签不是人工真值，不能作为安全认证指标。",
        "像素平面轨迹未标定时不能解释为米制驾驶轨迹。",
        "ByteTrack 已通过 proxy 门禁，但局部场景的 ID switch 和速度跳变仍需人工核验。",
    ]
    next_actions = [
        "打开 manual_review_sheet.html 辅助核验，回填 manual_review_cases.csv 后运行 summarize_manual_review_results.py。",
        "从既有 frames 构建独立 ByteTrack 数据版本，保留 public-v2 历史包不变。",
        "对 ByteTrack 数据版本做 session split、短轮微调和同域 val/test 对比。",
        "把拥挤、白天和低光 serving 回归纳入硬门禁，并补长视频性能测试。",
    ]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root),
        "status": status,
        "checks": checks,
        "risks": risks,
        "next_actions": next_actions,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# 项目验收就绪报告",
        "",
        f"- 总体状态: `{report.get('status', 'unknown')}`",
        f"- 生成时间: `{report.get('generated_at', 'unknown')}`",
        "",
        "## 检查项",
        "",
        "| 项目 | 状态 | 摘要 | 来源 |",
        "|---|---|---|---|",
    ]
    for key, item in (report.get("checks") or {}).items():
        lines.append(
            "| {key} | {status} | {summary} | `{source}` |".format(
                key=key,
                status=item.get("status", "unknown"),
                summary=str(item.get("summary", "")),
                source=str(item.get("source", "")),
            )
        )
    lines.extend(["", "## 风险", ""])
    for risk in report.get("risks", []):
        lines.append(f"- {risk}")
    lines.extend(["", "## 下一步", ""])
    for action in report.get("next_actions", []):
        lines.append(f"- {action}")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    report = build_acceptance_report(PROJECT_ROOT)
    args.output_json.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output_json.resolve().write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_md.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output_md.resolve().write_text(render_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "output_json": str(args.output_json.resolve()),
                "output_md": str(args.output_md.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
