#!/usr/bin/env python3
"""Audit diagnostic clips, checkpoints, and configs for domain/scale mismatches."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def resolve_path(raw: str | Path | None) -> Path | None:
    if raw is None or str(raw).strip() == "":
        return None
    path = Path(str(raw))
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def read_jsonl(path: Path | None) -> Iterable[Dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sample_lengths(path: Path | None) -> Dict[str, Any]:
    rows = list(read_jsonl(path))
    history_lengths = sorted({len(row.get("history", [])) for row in rows})
    future_lengths = sorted({len(row.get("future", [])) for row in rows})
    return {
        "path": None if path is None else str(path),
        "exists": bool(path is not None and path.is_file()),
        "num_samples": len(rows),
        "history_lengths": history_lengths,
        "future_lengths": future_lengths,
    }


def frame_timing(path: Path | None) -> Dict[str, Any]:
    rows = list(read_jsonl(path))
    timestamps = [float(row.get("frame_timestamp", 0.0)) for row in rows]
    if len(timestamps) < 2:
        return {"path": None if path is None else str(path), "exists": bool(path and path.is_file()), "num_frames": len(rows)}
    duration = max(timestamps) - min(timestamps)
    fps = (len(timestamps) - 1) / duration if duration > 1e-6 else 0.0
    return {
        "path": str(path),
        "exists": True,
        "num_frames": len(rows),
        "estimated_fps": fps,
        "estimated_motion_dt": 1.0 / fps if fps > 1e-6 else None,
    }


def inspect_yaml_config(path: Path | None) -> Dict[str, Any]:
    if path is None:
        return {"path": None, "exists": False}
    if not path.is_file():
        return {"path": str(path), "exists": False}
    cfg = load_yaml(path)
    data_cfg = cfg.get("data") or {}
    model_cfg = cfg.get("model") or {}
    return {
        "path": str(path),
        "exists": True,
        "data": {
            "samples_path": data_cfg.get("samples_path"),
            "train_samples_path": data_cfg.get("train_samples_path"),
            "val_samples_path": data_cfg.get("val_samples_path"),
            "agent_centric": bool(data_cfg.get("agent_centric", False)),
            "motion_dt": data_cfg.get("motion_dt"),
            "quality_feature_schema": data_cfg.get("quality_feature_schema", "legacy_v1"),
        },
        "model": {
            "architecture": model_cfg.get("architecture"),
            "future_steps": model_cfg.get("future_steps"),
            "hidden_dim": model_cfg.get("hidden_dim"),
            "quality_dim": model_cfg.get("quality_dim"),
        },
    }


def inspect_checkpoint(path: Path | None) -> Dict[str, Any]:
    if path is None:
        return {"path": None, "exists": False, "status": "empty"}
    if not path.is_file():
        return {"path": str(path), "exists": False, "status": "missing"}
    try:
        import torch

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return {"path": str(path), "exists": True, "status": "unreadable", "error": str(exc)}
    cfg = ckpt.get("config") or {}
    data_cfg = cfg.get("data") or {}
    model_cfg = cfg.get("model") or {}
    return {
        "path": str(path),
        "exists": True,
        "status": "loaded",
        "data": {
            "agent_centric": bool(data_cfg.get("agent_centric", False)),
            "motion_dt": data_cfg.get("motion_dt"),
            "quality_feature_schema": data_cfg.get("quality_feature_schema", "legacy_v1"),
            "samples_path": data_cfg.get("samples_path"),
        },
        "model": {
            "architecture": model_cfg.get("architecture"),
            "future_steps": model_cfg.get("future_steps"),
            "hidden_dim": model_cfg.get("hidden_dim"),
            "quality_dim": model_cfg.get("quality_dim"),
        },
    }


def add_warning(warnings: List[str], text: str) -> None:
    if text not in warnings:
        warnings.append(text)


def audit_clip(defaults: Dict[str, Any], clip: Dict[str, Any]) -> Dict[str, Any]:
    output_dir = resolve_path(clip.get("output_dir"))
    frames_path = None if output_dir is None else output_dir / "frames.jsonl"
    samples_path = None if output_dir is None else output_dir / "motion_samples.jsonl"
    expected_future = int(clip.get("future_steps", defaults.get("future_steps", 5)))
    expected_history = int(clip.get("history_size", defaults.get("history_size", 8)))
    samples = sample_lengths(samples_path)
    timing = frame_timing(frames_path)
    warnings: List[str] = []
    if not bool(resolve_path(clip.get("video")) and resolve_path(clip.get("video")).is_file()):
        add_warning(warnings, "source video is missing")
    if not timing.get("exists", False):
        add_warning(warnings, "frames.jsonl has not been built")
    if not samples.get("exists", False):
        add_warning(warnings, "motion_samples.jsonl has not been built")
    if samples["exists"] and samples["future_lengths"] and samples["future_lengths"] != [expected_future]:
        add_warning(warnings, f"sample future lengths {samples['future_lengths']} do not match expected {expected_future}")
    if samples["exists"] and samples["history_lengths"] and samples["history_lengths"] != [expected_history]:
        add_warning(warnings, f"sample history lengths {samples['history_lengths']} do not match expected {expected_history}")
    if timing.get("estimated_motion_dt") is not None:
        expected_dt = defaults.get("motion_dt")
        if expected_dt is not None and not math.isclose(float(expected_dt), float(timing["estimated_motion_dt"]), rel_tol=0.1):
            add_warning(warnings, "video-derived motion_dt differs from configured motion_dt")
    return {
        "id": clip.get("id"),
        "video": str(resolve_path(clip.get("video"))),
        "output_dir": None if output_dir is None else str(output_dir),
        "frames": timing,
        "samples": samples,
        "warnings": warnings,
    }


def audit_checkpoint(diag: Dict[str, Any], defaults: Dict[str, Any], item: Dict[str, Any]) -> Dict[str, Any]:
    expected_future = int(item.get("future_steps", defaults.get("future_steps", 5)))
    expected_coordinate = str(item.get("coordinate_frame", diag.get("coordinate_frame", "pixel")))
    cfg = inspect_yaml_config(resolve_path(item.get("config")))
    ckpt = inspect_checkpoint(resolve_path(item.get("checkpoint")))
    warnings: List[str] = []
    if expected_coordinate != str(diag.get("coordinate_frame", "pixel")):
        add_warning(warnings, "checkpoint coordinate frame differs from diagnostic set")
    if bool(item.get("agent_centric", False)) and str(diag.get("coordinate_frame", "pixel")) == "pixel":
        add_warning(warnings, "agent-centric checkpoint requires explicit mapping before pixel video overlay")
    for source_name, source in (("config", cfg), ("checkpoint", ckpt)):
        model = source.get("model") or {}
        if source.get("exists") and not model.get("architecture"):
            add_warning(warnings, f"{source_name} is missing model.architecture")
        future = model.get("future_steps")
        if future is not None and int(future) != expected_future:
            add_warning(warnings, f"{source_name} future_steps={future} differs from matrix expected {expected_future}")
        data = source.get("data") or {}
        schema = str(data.get("quality_feature_schema", "legacy_v1"))
        if schema != str(defaults.get("quality_feature_schema", "legacy_v1")):
            add_warning(warnings, f"{source_name} quality_feature_schema={schema} differs from diagnostic default")
    return {
        "label": item.get("label"),
        "domain": item.get("domain"),
        "expected_coordinate_frame": expected_coordinate,
        "config": cfg,
        "checkpoint": ckpt,
        "warnings": warnings,
    }


def write_markdown(report: Dict[str, Any], path: Path) -> None:
    lines = ["# Prediction Artifact Audit", ""]
    lines.append("## Clips")
    for clip in report["clips"]:
        status = "OK" if not clip["warnings"] else "WARN"
        lines.append(f"- **{clip['id']}** [{status}]: samples={clip['samples'].get('num_samples', 0)}, frames={clip['frames'].get('num_frames', 0)}")
        for warning in clip["warnings"]:
            lines.append(f"  - {warning}")
    lines.append("")
    lines.append("## Checkpoints")
    for ckpt in report["checkpoints"]:
        status = "OK" if not ckpt["warnings"] else "WARN"
        lines.append(f"- **{ckpt['label']}** [{status}]: domain={ckpt.get('domain')}, frame={ckpt.get('expected_coordinate_frame')}")
        for warning in ckpt["warnings"]:
            lines.append(f"  - {warning}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "diagnostic_set.yaml")
    p.add_argument("--output-json", type=Path, default=None)
    p.add_argument("--output-md", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config.resolve())
    diag = dict(cfg.get("diagnostic_set") or {})
    defaults = dict(cfg.get("defaults") or {})
    report = {
        "config": str(args.config.resolve()),
        "diagnostic_set": diag,
        "clips": [audit_clip(defaults, clip) for clip in cfg.get("clips", [])],
        "checkpoints": [audit_checkpoint(diag, defaults, item) for item in cfg.get("checkpoints", [])],
    }
    if args.output_json is not None:
        out_json = args.output_json.resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.output_md is not None:
        write_markdown(report, args.output_md.resolve())
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
