"""Offline validation: load checkpoint and report ADE/FDE (and optional CV baseline) on val split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate motion predictor on val split.")
    p.add_argument("--config", type=Path, required=True, help="Same YAML as training.")
    p.add_argument("--checkpoint", type=Path, required=True, help="best.pt or last.pt")
    p.add_argument("--device", type=str, default=None, help="Override train.device, e.g. cuda:0 / cpu / auto.")
    return p.parse_args()


def load_config(path: Path) -> Dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def _load_train_helpers():
    import importlib.util

    path = PROJECT_ROOT / "scripts" / "train_motion_predictor.py"
    spec = importlib.util.spec_from_file_location("train_motion_predictor", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load training helpers from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config.resolve())
    cfg.setdefault("train", {})
    if args.device is not None:
        cfg["train"]["device"] = args.device

    tm = _load_train_helpers()
    build_train_val_datasets = tm.build_train_val_datasets
    _parse_max_samples_cap = tm._parse_max_samples_cap
    ensure_cuda_required = tm.ensure_cuda_required
    ensure_torch = tm.ensure_torch
    resolve_device = tm.resolve_device
    from torch.utils.data import DataLoader

    from src.prediction.dataset import MotionPredictionDataset, motion_collate_fn
    from src.prediction.metrics import summarize_cv_baseline_metrics, summarize_prediction_metrics
    from src.prediction.models import build_motion_predictor

    torch = ensure_torch()
    train_cfg = cfg["train"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    train_path_raw = data_cfg.get("train_samples_path")
    val_path_raw = data_cfg.get("val_samples_path")
    train_path = train_path_raw.strip() if isinstance(train_path_raw, str) else ""
    val_path = val_path_raw.strip() if isinstance(val_path_raw, str) else ""
    if train_path and val_path:
        spatial_size = int(data_cfg.get("spatial_size", 32))
        spatial_channels = int(data_cfg.get("spatial_channels", 6))
        agent_centric = bool(data_cfg.get("agent_centric", False))
        quality_feature_schema = str(data_cfg.get("quality_feature_schema", "legacy_v1"))
        seed = int(cfg.get("seed", 42))
        max_val_n = _parse_max_samples_cap(data_cfg.get("max_samples_val"))
        val_set = MotionPredictionDataset(
            sample_path=val_path,
            spatial_size=spatial_size,
            default_spatial_channels=spatial_channels,
            max_samples=max_val_n,
            max_samples_seed=seed,
            agent_centric=agent_centric,
            quality_feature_schema=quality_feature_schema,
        )
    else:
        train_set, val_set, _subset = build_train_val_datasets(torch=torch, cfg=cfg)

    requested_device = str(train_cfg.get("device", "cuda:0"))
    device, device_note = resolve_device(torch=torch, requested_device=requested_device)
    ensure_cuda_required(torch=torch, requested_device=requested_device, resolved_device=device)
    pin_memory = device.type == "cuda"

    val_loader = DataLoader(
        val_set,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=motion_collate_fn,
        pin_memory=pin_memory,
    )

    model = build_motion_predictor(model_cfg).to(device)

    ckpt = torch.load(args.checkpoint.resolve(), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    motion_dt = float(data_cfg.get("motion_dt", 0.1))
    log_cv = bool(data_cfg.get("log_constant_velocity_baseline", True))

    agg: Dict[str, float] = {
        "ade": 0.0,
        "fde": 0.0,
        "velocity_l1": 0.0,
        "point_rmse": 0.0,
        "cv_ade": 0.0,
        "cv_fde": 0.0,
    }
    n_batches = 0
    amp_enabled = bool(train_cfg.get("amp", device.type == "cuda")) and device.type == "cuda"

    with torch.no_grad():
        for batch in val_loader:
            history_states = batch["history_states"].to(device, non_blocking=pin_memory)
            spatial_tensor = batch["spatial_tensor"].to(device, non_blocking=pin_memory)
            quality_features = batch["quality_features"].to(device, non_blocking=pin_memory)
            recent_error = batch["recent_error"].to(device, non_blocking=pin_memory)
            target_points = batch["target_points"].to(device, non_blocking=pin_memory)
            target_velocities = batch["target_velocities"].to(device, non_blocking=pin_memory)

            if amp_enabled:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output = model(
                        history_states=history_states,
                        spatial_tensor=spatial_tensor,
                        quality_features=quality_features,
                        recent_error=recent_error,
                    )
            else:
                output = model(
                    history_states=history_states,
                    spatial_tensor=spatial_tensor,
                    quality_features=quality_features,
                    recent_error=recent_error,
                )
            m = summarize_prediction_metrics(
                pred_points=output.future_points,
                target_points=target_points,
                pred_velocities=output.future_velocities,
                target_velocities=target_velocities,
            )
            for k, v in m.items():
                agg[k] += float(v)
            if log_cv:
                last_xy = history_states[:, -1, 0:2]
                last_vxy = history_states[:, -1, 2:4]
                cv_m = summarize_cv_baseline_metrics(
                    last_xy=last_xy,
                    last_vxy=last_vxy,
                    target_points=target_points,
                    dt=motion_dt,
                )
                agg["cv_ade"] += cv_m["cv_ade"]
                agg["cv_fde"] += cv_m["cv_fde"]
            n_batches += 1

    if n_batches == 0:
        raise RuntimeError("Validation loader is empty.")
    for k in list(agg.keys()):
        agg[k] /= n_batches
    if not log_cv:
        agg["cv_ade"] = float("nan")
        agg["cv_fde"] = float("nan")

    out = {
        "checkpoint": str(args.checkpoint.resolve()),
        "config": str(args.config.resolve()),
        "device": str(device),
        "device_note": device_note,
        "val_batches": n_batches,
        "val_samples": len(val_set),
        "metrics": agg,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
