#!/usr/bin/env python3
"""Calibrate no-predict thresholds from validation uncertainty and errors."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True, help="Training/eval config.")
    p.add_argument("--checkpoint", type=Path, required=True, help="Model checkpoint best.pt or last.pt.")
    p.add_argument("--device", type=str, default=None, help="Override train.device.")
    p.add_argument("--output-json", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "uncertainty_calibration.json")
    p.add_argument("--output-md", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "uncertainty_calibration.md")
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--output-root", type=Path, default=None)
    return p.parse_args()


def _formal_component(args: argparse.Namespace) -> Path | None:
    if (args.run_id is None) != (args.output_root is None):
        raise ValueError("--run-id and --output-root must be provided together")
    if args.run_id is None:
        return None
    if not str(args.run_id).strip() or any(char in str(args.run_id) for char in "/\\:"):
        raise ValueError("run_id is not portable")
    component = args.output_root.resolve() / args.run_id / "uncertainty_calibration"
    component.parent.mkdir(parents=True, exist_ok=True)
    component.mkdir(exist_ok=False)
    return component


def _git_revision() -> str:
    result = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def load_config(path: Path) -> Dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def load_train_helpers():
    path = PROJECT_ROOT / "scripts" / "train_motion_predictor.py"
    spec = importlib.util.spec_from_file_location("train_motion_predictor", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load training helpers from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def percentile(values: List[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * max(0.0, min(1.0, q))
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def mean(values: List[float]) -> float:
    return float("nan") if not values else sum(values) / len(values)


def threshold_row(records: List[Dict[str, float]], threshold: float) -> Dict[str, Any]:
    kept = [row for row in records if row["mean_uncertainty"] <= threshold]
    rejected = [row for row in records if row["mean_uncertainty"] > threshold]
    return {
        "threshold": threshold,
        "kept": len(kept),
        "rejected": len(rejected),
        "retention_rate": 0.0 if not records else len(kept) / len(records),
        "no_predict_rate": 0.0 if not records else len(rejected) / len(records),
        "kept_ade": mean([row["ade"] for row in kept]),
        "kept_fde": mean([row["fde"] for row in kept]),
        "rejected_ade": mean([row["ade"] for row in rejected]),
        "rejected_fde": mean([row["fde"] for row in rejected]),
    }


def recommend_threshold(rows: List[Dict[str, Any]], overall_fde: float) -> Dict[str, Any]:
    eligible = [
        row for row in rows
        if float(row["retention_rate"]) >= 0.75 and float(row["kept_fde"]) <= overall_fde
    ]
    if eligible:
        return dict(min(eligible, key=lambda item: float(item["threshold"])))
    fallback = min(rows, key=lambda item: abs(float(item["retention_rate"]) - 0.85))
    return dict(fallback)


def write_markdown(report: Dict[str, Any], path: Path) -> None:
    rec = report["recommended"]
    lines = [
        "# Uncertainty 阈值校准",
        "",
        f"- 配置: `{report['config']}`",
        f"- Checkpoint: `{report['checkpoint']}`",
        f"- 验证样本数: `{report['num_samples']}`",
        f"- 推荐 `max_mean_uncertainty`: `{rec['threshold']:.6f}`",
        "",
        "## 总体指标",
        "",
        "| ADE | FDE | mean uncertainty | p50 | p75 | p90 | p95 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        "| {ade:.4f} | {fde:.4f} | {unc:.4f} | {p50:.4f} | {p75:.4f} | {p90:.4f} | {p95:.4f} |".format(
            ade=float(report["overall"]["ade"]),
            fde=float(report["overall"]["fde"]),
            unc=float(report["overall"]["mean_uncertainty"]),
            p50=float(report["uncertainty_percentiles"]["p50"]),
            p75=float(report["uncertainty_percentiles"]["p75"]),
            p90=float(report["uncertainty_percentiles"]["p90"]),
            p95=float(report["uncertainty_percentiles"]["p95"]),
        ),
        "",
        "## 候选阈值",
        "",
        "| Threshold | Retention | No Predict | Kept ADE | Kept FDE | Rejected ADE | Rejected FDE |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["thresholds"]:
        lines.append(
            "| {threshold:.6f} | {retention:.2%} | {reject:.2%} | {kept_ade:.4f} | {kept_fde:.4f} | {rejected_ade:.4f} | {rejected_fde:.4f} |".format(
                threshold=float(row["threshold"]),
                retention=float(row["retention_rate"]),
                reject=float(row["no_predict_rate"]),
                kept_ade=float(row["kept_ade"]),
                kept_fde=float(row["kept_fde"]),
                rejected_ade=float(row["rejected_ade"]),
                rejected_fde=float(row["rejected_fde"]),
            )
        )
    lines.extend(
        [
            "",
            "## 使用建议",
            "",
            "该阈值只用于 serving no-predict 策略的初始建议，不改变训练目标或模型结构。后续应结合定性视频和真实标注继续校准。",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    started = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    component = _formal_component(args)
    cfg = load_config(args.config.resolve())
    cfg.setdefault("train", {})
    if args.device is not None:
        cfg["train"]["device"] = args.device

    helpers = load_train_helpers()
    torch = helpers.ensure_torch()
    build_train_val_datasets = helpers.build_train_val_datasets
    resolve_device = helpers.resolve_device
    ensure_cuda_required = helpers.ensure_cuda_required

    from torch.utils.data import DataLoader

    from src.prediction.dataset import motion_collate_fn
    from src.prediction.models import build_motion_predictor

    _train_set, val_set, _subset = build_train_val_datasets(torch=torch, cfg=cfg)
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    requested_device = str(train_cfg.get("device", "cuda:0"))
    device, device_note = resolve_device(torch=torch, requested_device=requested_device)
    ensure_cuda_required(torch=torch, requested_device=requested_device, resolved_device=device)
    pin_memory = device.type == "cuda"
    loader = DataLoader(
        val_set,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=motion_collate_fn,
        pin_memory=pin_memory,
    )

    model = build_motion_predictor(model_cfg).to(device)
    checkpoint = torch.load(args.checkpoint.resolve(), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    records: List[Dict[str, float]] = []
    amp_enabled = bool(train_cfg.get("amp", device.type == "cuda")) and device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            history_states = batch["history_states"].to(device, non_blocking=pin_memory)
            spatial_tensor = batch["spatial_tensor"].to(device, non_blocking=pin_memory)
            quality_features = batch["quality_features"].to(device, non_blocking=pin_memory)
            recent_error = batch["recent_error"].to(device, non_blocking=pin_memory)
            target_points = batch["target_points"].to(device, non_blocking=pin_memory)
            if amp_enabled:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output = model(history_states, spatial_tensor, quality_features, recent_error)
            else:
                output = model(history_states, spatial_tensor, quality_features, recent_error)
            distances = torch.linalg.norm(output.future_points - target_points, dim=-1)
            ade = distances.mean(dim=1)
            fde = distances[:, -1]
            mean_uncertainty = output.uncertainty.mean(dim=1)
            for i in range(int(ade.shape[0])):
                records.append(
                    {
                        "ade": float(ade[i].detach().float().cpu().item()),
                        "fde": float(fde[i].detach().float().cpu().item()),
                        "mean_uncertainty": float(mean_uncertainty[i].detach().float().cpu().item()),
                    }
                )

    if not records:
        raise RuntimeError("No validation records were produced.")

    uncertainties = [row["mean_uncertainty"] for row in records]
    thresholds = [
        threshold_row(records, percentile(uncertainties, q))
        for q in (0.5, 0.75, 0.85, 0.9, 0.95)
    ]
    overall = {
        "ade": mean([row["ade"] for row in records]),
        "fde": mean([row["fde"] for row in records]),
        "mean_uncertainty": mean(uncertainties),
    }
    report: Dict[str, Any] = {
        "config": str(args.config.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "device": str(device),
        "device_note": device_note,
        "num_samples": len(records),
        "overall": overall,
        "uncertainty_percentiles": {
            "p50": percentile(uncertainties, 0.5),
            "p75": percentile(uncertainties, 0.75),
            "p85": percentile(uncertainties, 0.85),
            "p90": percentile(uncertainties, 0.9),
            "p95": percentile(uncertainties, 0.95),
        },
        "thresholds": thresholds,
        "recommended": recommend_threshold(thresholds, float(overall["fde"])),
    }
    output_json = (
        component / "uncertainty_calibration.json"
        if component is not None
        else args.output_json.resolve()
    )
    output_md = (
        component / "uncertainty_calibration.md"
        if component is not None
        else args.output_md.resolve()
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, output_md)
    if component is not None:
        envelope = {
            "artifact_kind": "uncertainty_calibration_run_envelope",
            "command": list(sys.argv),
            "component": "uncertainty_calibration",
            "completed_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "git_revision": _git_revision(),
            "output": str(output_json),
            "run_id": args.run_id,
            "schema_version": 1,
            "started_at_utc": started,
            "status": "pass",
        }
        (component / "run_envelope.json").write_text(
            json.dumps(envelope, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({"json": str(output_json), "markdown": str(output_md), "recommended": report["recommended"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
