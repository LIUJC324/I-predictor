#!/usr/bin/env python3
"""Evaluate a checkpoint by class, scene tag, and quality slices."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--pack-config", type=Path, default=None, help="Optional public-video pack config for scene tags.")
    p.add_argument("--split", choices=("val", "test"), default="val", help="Dataset split to evaluate.")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--output-json", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "scene_slice_metrics.json")
    p.add_argument("--output-md", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "scene_slice_metrics.md")
    p.add_argument("--large-bbox-threshold", type=float, default=0.12)
    p.add_argument("--low-confidence-threshold", type=float, default=0.5)
    p.add_argument("--short-track-age", type=float, default=8.0)
    return p.parse_args()


def load_yaml(path: Path) -> Dict[str, Any]:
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


def raw_samples_from_dataset(dataset: Any) -> List[Dict[str, Any]]:
    if hasattr(dataset, "samples"):
        return list(dataset.samples)
    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        base = dataset.dataset
        return [base.samples[int(index)] for index in dataset.indices]
    raise TypeError("Cannot recover raw samples from validation dataset.")


def scene_tags_by_session(pack_config: Path | None) -> Dict[str, List[str]]:
    if pack_config is None:
        return {}
    cfg = load_yaml(pack_config.resolve())
    mapping: Dict[str, List[str]] = {}
    for clip in cfg.get("clips", []):
        sid = str(clip.get("session_id") or clip.get("id") or "").strip()
        if sid:
            mapping[sid] = [str(tag) for tag in clip.get("scene_tags", [])]
    return mapping


def sample_session(sample: Dict[str, Any]) -> str:
    return str(sample.get("session_id", sample.get("sessionId", "__missing_session__")))


def sample_class(sample: Dict[str, Any]) -> str:
    history = sample.get("history") or []
    if not history:
        return "unknown"
    return str(history[-1].get("class_name", "unknown"))


def sample_quality(sample: Dict[str, Any]) -> Dict[str, float]:
    history = sample.get("history") or []
    if not history:
        return {}
    return dict(history[-1].get("quality") or {})


def group_names(
    sample: Dict[str, Any],
    *,
    tags_by_session: Dict[str, List[str]],
    large_bbox_threshold: float,
    low_confidence_threshold: float,
    short_track_age: float,
) -> List[str]:
    sid = sample_session(sample)
    labels = ["all", f"session:{sid}", f"class:{sample_class(sample)}"]
    for tag in tags_by_session.get(sid, ["unknown_scene"]):
        labels.append(f"scene:{tag}")
    quality = sample_quality(sample)
    bbox_ratio = float(quality.get("bbox_area_ratio", 0.0))
    confidence = float((sample.get("history") or [{}])[-1].get("confidence", 0.0))
    track_age = float(quality.get("track_age", 0.0))
    if "bbox_area_ratio" in quality and bbox_ratio >= large_bbox_threshold:
        labels.append("quality:large_bbox")
    if confidence < low_confidence_threshold:
        labels.append("quality:low_confidence")
    if "track_age" in quality and track_age < short_track_age:
        labels.append("quality:short_track")
    return labels


def new_bucket() -> Dict[str, float]:
    return {
        "n": 0.0,
        "ade": 0.0,
        "fde": 0.0,
        "velocity_l1": 0.0,
        "point_rmse": 0.0,
        "cv_ade": 0.0,
        "cv_fde": 0.0,
    }


def update_bucket(bucket: Dict[str, float], values: Dict[str, float]) -> None:
    bucket["n"] += 1.0
    for key, value in values.items():
        bucket[key] += float(value)


def finalize_bucket(bucket: Dict[str, float]) -> Dict[str, Any]:
    n = int(bucket["n"])
    if n <= 0:
        return {"n": 0}
    return {
        "n": n,
        "ade": bucket["ade"] / n,
        "fde": bucket["fde"] / n,
        "velocity_l1": bucket["velocity_l1"] / n,
        "point_rmse": bucket["point_rmse"] / n,
        "cv_ade": bucket["cv_ade"] / n,
        "cv_fde": bucket["cv_fde"] / n,
        "fde_gain": (bucket["cv_fde"] - bucket["fde"]) / n,
    }


def write_markdown(report: Dict[str, Any], path: Path) -> None:
    rows = sorted(report["groups"].items(), key=lambda item: (item[0] != "all", item[0]))
    lines = [
        "# Scene Slice Metrics",
        "",
        f"- Config: `{report['config']}`",
        f"- Checkpoint: `{report['checkpoint']}`",
        f"- Split: `{report['split']}`",
        f"- Samples: `{report['num_samples']}`",
        "",
        "| group | n | ADE | FDE | CV ADE | CV FDE | FDE gain |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in rows:
        lines.append(
            "| {name} | {n} | {ade:.4f} | {fde:.4f} | {cv_ade:.4f} | {cv_fde:.4f} | {gain:.4f} |".format(
                name=name,
                n=int(item.get("n", 0)),
                ade=float(item.get("ade", math.nan)),
                fde=float(item.get("fde", math.nan)),
                cv_ade=float(item.get("cv_ade", math.nan)),
                cv_fde=float(item.get("cv_fde", math.nan)),
                gain=float(item.get("fde_gain", math.nan)),
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config.resolve())
    cfg.setdefault("train", {})
    if args.device is not None:
        cfg["train"]["device"] = args.device

    helpers = load_train_helpers()
    torch = helpers.ensure_torch()
    build_train_val_datasets = helpers.build_train_val_datasets
    resolve_device = helpers.resolve_device
    ensure_cuda_required = helpers.ensure_cuda_required
    _parse_max_samples_cap = helpers._parse_max_samples_cap

    from torch.utils.data import DataLoader

    from src.prediction.dataset import MotionPredictionDataset, motion_collate_fn
    from src.prediction.models import build_motion_predictor

    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    train_path = data_cfg.get("train_samples_path")
    val_path = data_cfg.get("val_samples_path")
    test_path = data_cfg.get("test_samples_path")
    if isinstance(train_path, str) and train_path.strip() and isinstance(val_path, str) and val_path.strip():
        if args.split == "test":
            if not isinstance(test_path, str) or not test_path.strip():
                raise ValueError("--split test requires data.test_samples_path in the config.")
            sample_path = test_path
            max_samples = _parse_max_samples_cap(data_cfg.get("max_samples_test"))
        else:
            sample_path = val_path
            max_samples = _parse_max_samples_cap(data_cfg.get("max_samples_val"))
        val_set = MotionPredictionDataset(
            sample_path=sample_path,
            spatial_size=int(data_cfg.get("spatial_size", 32)),
            default_spatial_channels=int(data_cfg.get("spatial_channels", 6)),
            max_samples=max_samples,
            max_samples_seed=int(cfg.get("seed", 42)),
            agent_centric=bool(data_cfg.get("agent_centric", False)),
            quality_feature_schema=str(data_cfg.get("quality_feature_schema", "legacy_v1")),
        )
    else:
        if args.split == "test":
            raise ValueError("--split test requires explicit data.test_samples_path.")
        _train_set, val_set, _subset = build_train_val_datasets(torch=torch, cfg=cfg)
    raw_samples = raw_samples_from_dataset(val_set)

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

    pack_config_path = args.pack_config or (Path(data_cfg["pack_config"]) if data_cfg.get("pack_config") else None)
    tags_by_session = scene_tags_by_session(pack_config_path)
    buckets: Dict[str, Dict[str, float]] = defaultdict(new_bucket)
    motion_dt = float(data_cfg.get("motion_dt", 0.1))
    amp_enabled = bool(train_cfg.get("amp", device.type == "cuda")) and device.type == "cuda"
    sample_offset = 0

    with torch.no_grad():
        for batch in loader:
            batch_size = int(batch["target_points"].shape[0])
            history_states = batch["history_states"].to(device, non_blocking=pin_memory)
            spatial_tensor = batch["spatial_tensor"].to(device, non_blocking=pin_memory)
            quality_features = batch["quality_features"].to(device, non_blocking=pin_memory)
            recent_error = batch["recent_error"].to(device, non_blocking=pin_memory)
            target_points = batch["target_points"].to(device, non_blocking=pin_memory)
            target_velocities = batch["target_velocities"].to(device, non_blocking=pin_memory)
            if amp_enabled:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output = model(history_states, spatial_tensor, quality_features, recent_error)
            else:
                output = model(history_states, spatial_tensor, quality_features, recent_error)

            distances = torch.linalg.norm(output.future_points - target_points, dim=-1)
            ade = distances.mean(dim=1)
            fde = distances[:, -1]
            velocity_l1 = torch.mean(torch.abs(output.future_velocities - target_velocities), dim=(1, 2))
            point_rmse = torch.sqrt(torch.mean((output.future_points - target_points) ** 2, dim=(1, 2)))
            last_xy = history_states[:, -1, 0:2]
            last_vxy = history_states[:, -1, 2:4]
            steps = int(target_points.shape[1])
            k = torch.arange(1, steps + 1, device=device, dtype=target_points.dtype).view(1, -1, 1)
            cv_points = last_xy.unsqueeze(1) + k * motion_dt * last_vxy.unsqueeze(1)
            cv_distances = torch.linalg.norm(cv_points - target_points, dim=-1)
            cv_ade = cv_distances.mean(dim=1)
            cv_fde = cv_distances[:, -1]

            for i in range(batch_size):
                sample = raw_samples[sample_offset + i]
                values = {
                    "ade": float(ade[i].detach().float().cpu().item()),
                    "fde": float(fde[i].detach().float().cpu().item()),
                    "velocity_l1": float(velocity_l1[i].detach().float().cpu().item()),
                    "point_rmse": float(point_rmse[i].detach().float().cpu().item()),
                    "cv_ade": float(cv_ade[i].detach().float().cpu().item()),
                    "cv_fde": float(cv_fde[i].detach().float().cpu().item()),
                }
                for group in group_names(
                    sample,
                    tags_by_session=tags_by_session,
                    large_bbox_threshold=args.large_bbox_threshold,
                    low_confidence_threshold=args.low_confidence_threshold,
                    short_track_age=args.short_track_age,
                ):
                    update_bucket(buckets[group], values)
            sample_offset += batch_size

    report = {
        "config": str(args.config.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "split": args.split,
        "pack_config": None if pack_config_path is None else str(pack_config_path.resolve()),
        "device": str(device),
        "device_note": device_note,
        "num_samples": len(raw_samples),
        "groups": {name: finalize_bucket(bucket) for name, bucket in sorted(buckets.items())},
        "thresholds": {
            "large_bbox_threshold": float(args.large_bbox_threshold),
            "low_confidence_threshold": float(args.low_confidence_threshold),
            "short_track_age": float(args.short_track_age),
        },
    }
    args.output_json.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output_json.resolve().write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, args.output_md.resolve())
    print(json.dumps({"json": str(args.output_json.resolve()), "markdown": str(args.output_md.resolve()), "groups": len(report["groups"])}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
