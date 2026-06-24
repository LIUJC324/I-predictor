from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from datetime import datetime
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the i-predictor motion predictor.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default_motion_predictor.yaml")
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional checkpoint path (best.pt or last.pt) to resume training from.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override train.device in config, e.g. auto/cpu/cuda/cuda:0.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override total train.epochs in config.",
    )
    parser.add_argument(
        "--reinit-schedule",
        action="store_true",
        help=(
            "After loading --resume-from weights, start at epoch 1 for this run's epoch budget "
            "(fresh optimizer; use for finetune when checkpoint epoch would otherwise skip early epochs)."
        ),
    )
    return parser.parse_args()


def load_config(path: Path) -> Dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("train_motion_predictor.py requires PyYAML to read YAML configs.") from exc
    with path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "train_motion_predictor.py requires PyTorch. Install torch in this environment first."
        ) from exc
    return torch


def ensure_run_dir(base_dir: Path) -> Path:
    run_dir = base_dir / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)


def init_metric_log_files(run_dir: Path) -> Tuple[Path, Path]:
    metrics_jsonl_path = run_dir / "metrics.jsonl"
    metrics_csv_path = run_dir / "metrics.csv"
    with metrics_csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=(
            "epoch",
            "lr",
            "train_loss",
            "ade",
            "fde",
            "velocity_l1",
            "point_rmse",
            "cv_ade",
            "cv_fde",
        ),
        )
        writer.writeheader()
    return metrics_jsonl_path, metrics_csv_path


def append_metric_logs(metrics_jsonl_path: Path, metrics_csv_path: Path, epoch_row: Dict) -> None:
    with metrics_jsonl_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(epoch_row, ensure_ascii=False) + "\n")
    with metrics_csv_path.open("a", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=(
                "epoch",
                "lr",
                "train_loss",
                "ade",
                "fde",
                "velocity_l1",
                "point_rmse",
                "cv_ade",
                "cv_fde",
            ),
        )
        writer.writerow(epoch_row)


def lr_factor_cosine_warmup(
    epoch: int,
    total_epochs: int,
    warmup_epochs: int,
    eta_min_ratio: float,
) -> float:
    """Per-epoch multiplicative factor on base lr: linear warmup then cosine decay to eta_min_ratio."""
    if total_epochs < 1:
        return 1.0
    w = max(0, int(warmup_epochs))
    if w > 0 and epoch <= w:
        return epoch / float(w)
    post = total_epochs - w
    if post <= 1:
        return float(eta_min_ratio)
    t = (epoch - w - 1) / float(post - 1)
    t = min(1.0, max(0.0, t))
    return float(eta_min_ratio) + (1.0 - float(eta_min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * t))


def init_text_log(run_dir: Path) -> Path:
    text_log_path = run_dir / "training.log"
    text_log_path.write_text("", encoding="utf-8")
    return text_log_path


def emit_log(text_log_path: Path, payload: str | Dict) -> None:
    if isinstance(payload, dict):
        line = json.dumps(payload, ensure_ascii=False)
    else:
        line = str(payload)
    print(line)
    with text_log_path.open("a", encoding="utf-8") as fp:
        fp.write(line + "\n")


def ensure_tensorboard_writer(run_dir: Path, enabled: bool) -> Tuple[Optional[object], Optional[Path], Optional[str]]:
    if not enabled:
        return None, None, None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception as exc:  # pragma: no cover - optional dependency
        return None, None, f"TensorBoard unavailable, fallback to CSV/JSONL only: {exc}"
    tensorboard_dir = run_dir / "tensorboard"
    writer = SummaryWriter(log_dir=str(tensorboard_dir))
    return writer, tensorboard_dir, None


def resolve_device(torch, requested_device: str) -> Tuple[object, str]:
    normalized = requested_device.strip().lower()
    if normalized in {"auto", "gpu"}:
        if torch.cuda.is_available():
            return torch.device("cuda"), "auto->cuda"
        return torch.device("cpu"), "auto->cpu (cuda not available)"

    if normalized.startswith("cuda"):
        if torch.cuda.is_available():
            try:
                return torch.device(requested_device), f"manual->{requested_device}"
            except Exception:
                return torch.device("cuda"), f"manual->{requested_device} (fallback cuda)"
        return torch.device("cpu"), f"manual->{requested_device} (fallback cpu, cuda unavailable)"

    try:
        return torch.device(requested_device), f"manual->{requested_device}"
    except Exception:
        return torch.device("cpu"), f"manual->{requested_device} (fallback cpu, invalid device)"


def ensure_cuda_required(torch, requested_device: str, resolved_device) -> None:
    normalized = requested_device.strip().lower()
    requires_cuda = normalized == "gpu" or normalized.startswith("cuda")
    if not requires_cuda:
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was explicitly requested for training, but no GPU is available. "
            "Install a CUDA-enabled torch build and verify `torch.cuda.is_available()` is True, "
            "or run with `--device cpu` only when intentionally using CPU."
        )
    if resolved_device.type != "cuda":
        raise RuntimeError(
            f"CUDA was requested with device='{requested_device}', but resolved device is '{resolved_device}'. "
            "Please use a valid CUDA device such as cuda or cuda:0."
        )


def _sample_session_id(row: Dict[str, Any]) -> str:
    sid = row.get("session_id", row.get("sessionId"))
    if isinstance(sid, str) and sid.strip():
        return sid.strip()
    sample_id = row.get("sample_id", "")
    if isinstance(sample_id, str) and "_" in sample_id:
        return sample_id.split("_", 1)[0]
    return "__missing_session__"


def compute_session_split_indices(
    samples: List[Dict[str, Any]],
    val_ratio: float,
    seed: int,
    *,
    val_sessions: Optional[List[str]] = None,
    train_sessions: Optional[List[str]] = None,
) -> Tuple[List[int], List[int], Dict[str, Any]]:
    """Assign whole sessions to train or val so no session spans both splits.

    If `val_sessions` is provided, those session_ids are used as validation sessions
    (and all others become training sessions). If `train_sessions` is provided, those
    session_ids are used as training sessions (and all others become validation sessions).
    """
    by_session: Dict[str, List[int]] = defaultdict(list)
    for i, row in enumerate(samples):
        by_session[_sample_session_id(row)].append(i)
    sessions = sorted(by_session.keys(), key=lambda s: (s == "__missing_session__", s))
    n_sessions = len(sessions)
    if n_sessions < 2:
        raise ValueError(
            "split_mode=by_session requires at least 2 distinct session_id values; "
            f"found {n_sessions}. Use split_mode=random or fix JSONL session_id fields."
        )
    if val_sessions and train_sessions:
        raise ValueError("Provide only one of data.val_sessions or data.train_sessions, not both.")

    if val_sessions:
        val_session_set = {str(s).strip() for s in val_sessions if str(s).strip()}
        unknown = sorted(val_session_set - set(sessions))
        if unknown:
            raise ValueError(f"Unknown val_sessions not present in data: {unknown}")
        if len(val_session_set) >= n_sessions:
            raise ValueError("val_sessions covers all sessions; need at least 1 train session.")
        n_val_sessions = len(val_session_set)
    elif train_sessions:
        train_session_set = {str(s).strip() for s in train_sessions if str(s).strip()}
        unknown = sorted(train_session_set - set(sessions))
        if unknown:
            raise ValueError(f"Unknown train_sessions not present in data: {unknown}")
        if len(train_session_set) >= n_sessions:
            raise ValueError("train_sessions covers all sessions; need at least 1 val session.")
        val_session_set = set(sessions) - train_session_set
        n_val_sessions = len(val_session_set)
    else:
        vr = min(0.95, max(0.05, float(val_ratio)))
        n_val_sessions = max(1, int(round(n_sessions * vr)))
        n_val_sessions = min(n_val_sessions, n_sessions - 1)
        rng = random.Random(int(seed))
        shuffled = sessions[:]
        rng.shuffle(shuffled)
        val_session_set = set(shuffled[:n_val_sessions])
    train_indices: List[int] = []
    val_indices: List[int] = []
    for sid in sessions:
        bucket = sorted(by_session[sid])
        if sid in val_session_set:
            val_indices.extend(bucket)
        else:
            train_indices.extend(bucket)
    train_indices.sort()
    val_indices.sort()
    info: Dict[str, Any] = {
        "mode": "by_session",
        "num_sessions": n_sessions,
        "num_val_sessions": n_val_sessions,
        "num_train_sessions": n_sessions - n_val_sessions,
        "val_sessions": sorted(val_session_set),
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
    }
    return train_indices, val_indices, info


def _parse_max_samples_cap(raw: object) -> Optional[int]:
    if raw is None:
        return None
    t = int(raw)
    return t if t > 0 else None


def resolve_resume_path(args: argparse.Namespace, train_cfg: Dict) -> Optional[Path]:
    if args.resume_from is not None:
        return args.resume_from.resolve()
    resume_raw = train_cfg.get("resume_from")
    if not resume_raw:
        return None
    return Path(str(resume_raw)).resolve()


def build_train_val_datasets(torch, cfg: Dict[str, Any]) -> Tuple[Any, Any, Optional[Dict[str, Any]]]:
    """Construct train/val datasets from cfg['data']. Mutates cfg['data']['split_detail'] and optionally ['subset']."""
    from torch.utils.data import Subset, random_split

    from src.prediction.dataset import MotionPredictionDataset

    data_cfg = cfg["data"]
    seed = int(cfg.get("seed", 42))
    spatial_size = int(data_cfg.get("spatial_size", 32))
    spatial_channels = int(data_cfg.get("spatial_channels", 6))
    agent_centric = bool(data_cfg.get("agent_centric", False))
    quality_feature_schema = str(data_cfg.get("quality_feature_schema", "legacy_v1"))

    train_path_raw = data_cfg.get("train_samples_path")
    val_path_raw = data_cfg.get("val_samples_path")
    train_path = train_path_raw.strip() if isinstance(train_path_raw, str) else ""
    val_path = val_path_raw.strip() if isinstance(val_path_raw, str) else ""

    subset_detail: Optional[Dict[str, Any]] = None

    if train_path or val_path:
        if not train_path or not val_path:
            raise ValueError(
                "Explicit split requires both data.train_samples_path and data.val_samples_path (non-empty). "
                "Otherwise use data.samples_path with split_mode random/by_session."
            )
        max_train_n = _parse_max_samples_cap(
            data_cfg.get("max_samples_train", data_cfg.get("max_samples"))
        )
        max_val_n = _parse_max_samples_cap(data_cfg.get("max_samples_val"))
        train_dataset = MotionPredictionDataset(
            sample_path=train_path,
            spatial_size=spatial_size,
            default_spatial_channels=spatial_channels,
            max_samples=max_train_n,
            max_samples_seed=seed,
            agent_centric=agent_centric,
            quality_feature_schema=quality_feature_schema,
        )
        val_dataset = MotionPredictionDataset(
            sample_path=val_path,
            spatial_size=spatial_size,
            default_spatial_channels=spatial_channels,
            max_samples=max_val_n,
            max_samples_seed=seed,
            agent_centric=agent_centric,
            quality_feature_schema=quality_feature_schema,
        )
        train_set = train_dataset
        val_set = val_dataset
        sub_parts: Dict[str, Any] = {}
        if max_train_n is not None and getattr(
            train_dataset, "source_total_jsonl_rows", len(train_dataset)
        ) > len(train_dataset):
            sub_parts["train"] = {
                "original_samples": int(train_dataset.source_total_jsonl_rows),
                "kept_samples": len(train_dataset),
                "method": "reservoir_sample_streaming",
            }
        if max_val_n is not None and getattr(
            val_dataset, "source_total_jsonl_rows", len(val_dataset)
        ) > len(val_dataset):
            sub_parts["val"] = {
                "original_samples": int(val_dataset.source_total_jsonl_rows),
                "kept_samples": len(val_dataset),
                "method": "reservoir_sample_streaming",
            }
        if sub_parts:
            subset_detail = sub_parts
            data_cfg["subset"] = subset_detail
        split_info = {
            "mode": "explicit_files",
            "train_samples_path": train_path,
            "val_samples_path": val_path,
            "train_samples": len(train_set),
            "val_samples": len(val_set),
        }
    else:
        samples_path = data_cfg.get("samples_path")
        if not samples_path:
            raise ValueError("data.samples_path is required when train_samples_path/val_samples_path are not set.")
        max_n = _parse_max_samples_cap(data_cfg.get("max_samples"))
        dataset = MotionPredictionDataset(
            sample_path=samples_path,
            spatial_size=spatial_size,
            default_spatial_channels=spatial_channels,
            max_samples=max_n,
            max_samples_seed=seed,
            agent_centric=agent_centric,
            quality_feature_schema=quality_feature_schema,
        )
        if max_n is not None and getattr(dataset, "source_total_jsonl_rows", len(dataset)) > len(
            dataset
        ):
            subset_detail = {
                "original_samples": int(dataset.source_total_jsonl_rows),
                "kept_samples": len(dataset),
                "method": "reservoir_sample_streaming",
            }
            data_cfg["subset"] = subset_detail
        val_ratio = float(data_cfg.get("val_ratio", 0.2))
        split_mode = str(data_cfg.get("split_mode", "random")).strip().lower()
        if split_mode == "by_session":
            val_sessions = data_cfg.get("val_sessions")
            train_sessions = data_cfg.get("train_sessions")
            train_indices, val_indices, split_info = compute_session_split_indices(
                dataset.samples,
                val_ratio=val_ratio,
                seed=seed,
                val_sessions=None if val_sessions is None else list(val_sessions),
                train_sessions=None if train_sessions is None else list(train_sessions),
            )
            train_set = Subset(dataset, train_indices)
            val_set = Subset(dataset, val_indices)
        elif split_mode in {"", "random"}:
            val_size = max(1, int(len(dataset) * val_ratio))
            train_size = max(1, len(dataset) - val_size)
            if train_size + val_size > len(dataset):
                val_size = len(dataset) - train_size
            train_set, val_set = random_split(
                dataset,
                [train_size, val_size],
                generator=torch.Generator().manual_seed(seed),
            )
            split_info = {
                "mode": "random",
                "train_samples": int(train_size),
                "val_samples": int(val_size),
            }
        else:
            raise ValueError(
                f"Unknown data.split_mode={split_mode!r}. Use 'random' or 'by_session'."
            )
    data_cfg["split_detail"] = split_info
    return train_set, val_set, subset_detail


def load_resume_checkpoint(torch, resume_path: Path, model, optimizer) -> Tuple[int, float, list, bool]:
    checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer_loaded = False
    optimizer_state = checkpoint.get("optimizer_state_dict")
    if isinstance(optimizer_state, dict):
        try:
            optimizer.load_state_dict(optimizer_state)
            optimizer_loaded = True
        except Exception:
            optimizer_loaded = False
    start_epoch = int(checkpoint.get("epoch", 0)) + 1
    metrics = checkpoint.get("metrics", {}) if isinstance(checkpoint.get("metrics"), dict) else {}
    best_fde = float(checkpoint.get("best_fde", metrics.get("fde", float("inf"))))
    history = checkpoint.get("history", [])
    if not isinstance(history, list):
        history = []
    return start_epoch, best_fde, history, optimizer_loaded


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config.resolve())
    cfg.setdefault("train", {})
    if args.device is not None:
        cfg["train"]["device"] = args.device
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.resume_from is not None:
        cfg["train"]["resume_from"] = str(args.resume_from)
    torch = ensure_torch()

    from torch.utils.data import DataLoader

    from src.prediction.dataset import motion_collate_fn
    from src.prediction.metrics import summarize_cv_baseline_metrics, summarize_prediction_metrics
    from src.prediction.models import build_motion_predictor

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]

    train_set, val_set, subset_detail = build_train_val_datasets(torch=torch, cfg=cfg)

    requested_device = str(train_cfg.get("device", "cuda:0"))
    device, device_note = resolve_device(torch=torch, requested_device=requested_device)
    ensure_cuda_required(torch=torch, requested_device=requested_device, resolved_device=device)
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_set,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=motion_collate_fn,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=motion_collate_fn,
        pin_memory=pin_memory,
    )
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = bool(train_cfg.get("cudnn_benchmark", True))

    model = build_motion_predictor(model_cfg).to(device)

    base_lr = float(train_cfg.get("lr", 1e-3))
    lr_scheduler_name = str(train_cfg.get("lr_scheduler", "")).strip().lower()
    warmup_epochs = int(train_cfg.get("warmup_epochs", 0))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.05))
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 0.0))
    early_stop_patience = int(train_cfg.get("early_stop_patience", 0))
    motion_dt = float(data_cfg.get("motion_dt", 0.1))
    log_cv_baseline = bool(data_cfg.get("log_constant_velocity_baseline", True))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    point_loss_weight = float(train_cfg.get("point_loss_weight", 1.0))
    velocity_loss_weight = float(train_cfg.get("velocity_loss_weight", 0.2))
    uncertainty_loss_weight = float(train_cfg.get("uncertainty_loss_weight", 0.0))
    epochs = int(train_cfg.get("epochs", 20))
    amp_enabled = bool(train_cfg.get("amp", device.type == "cuda")) and device.type == "cuda"
    scaler = None
    if amp_enabled:
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda", enabled=True)
        else:
            scaler = torch.cuda.amp.GradScaler(enabled=True)
    resume_path = resolve_resume_path(args=args, train_cfg=train_cfg)

    run_dir = ensure_run_dir(Path(train_cfg.get("output_dir", PROJECT_ROOT / "outputs" / "train_runs")))
    write_json(run_dir / "resolved_config.json", cfg)
    metrics_jsonl_path, metrics_csv_path = init_metric_log_files(run_dir)
    text_log_path = init_text_log(run_dir)
    tensorboard_enabled = bool(train_cfg.get("tensorboard", False))
    tb_writer, tensorboard_dir, tensorboard_warning = ensure_tensorboard_writer(
        run_dir=run_dir,
        enabled=tensorboard_enabled,
    )

    best_fde = float("inf")
    history = []
    start_epoch = 1
    optimizer_state_loaded = False
    if resume_path is not None:
        start_epoch, best_fde, history, optimizer_state_loaded = load_resume_checkpoint(
            torch=torch,
            resume_path=resume_path,
            model=model,
            optimizer=optimizer,
        )
        if start_epoch > epochs:
            emit_log(
                text_log_path=text_log_path,
                payload={
                    "type": "warning",
                    "message": (
                        "Checkpoint would start beyond this run's epoch budget; "
                        "restarting the schedule at epoch 1 while keeping loaded weights "
                        "(e.g. KITTI finetune after a longer MOT pretrain)."
                    ),
                    "checkpoint_next_epoch": start_epoch,
                    "configured_epochs": epochs,
                },
            )
            start_epoch = 1
            best_fde = float("inf")
            history = []
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=base_lr,
                weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
            )
            optimizer_state_loaded = False

    if resume_path is not None and bool(args.reinit_schedule):
        emit_log(
            text_log_path=text_log_path,
            payload={
                "type": "warning",
                "message": (
                    "--reinit-schedule: starting at epoch 1 for this run while keeping loaded weights; "
                    "optimizer state reset."
                ),
                "checkpoint_next_epoch": start_epoch,
                "configured_epochs": epochs,
            },
        )
        start_epoch = 1
        best_fde = float("inf")
        history = []
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=base_lr,
            weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        )
        optimizer_state_loaded = False

    if resume_path is not None:
        # New run_dir: track best FDE only on this run's val split / config (weights still loaded).
        best_fde = float("inf")

    run_started_payload: Dict[str, Any] = {
        "type": "run_started",
        "run_dir": str(run_dir),
        "device": str(device),
        "device_note": device_note,
        "amp_enabled": amp_enabled,
        "epochs": epochs,
        "start_epoch": start_epoch,
        "resume_from": None if resume_path is None else str(resume_path),
        "optimizer_state_loaded": optimizer_state_loaded,
        "split": data_cfg.get("split_detail", {}),
        "base_lr": base_lr,
        "lr_scheduler": lr_scheduler_name or None,
        "warmup_epochs": warmup_epochs,
        "min_lr_ratio": min_lr_ratio,
        "grad_clip_norm": grad_clip_norm,
        "early_stop_patience": early_stop_patience,
        "motion_dt": motion_dt,
        "log_constant_velocity_baseline": log_cv_baseline,
        "agent_centric": bool(data_cfg.get("agent_centric", False)),
    }
    if subset_detail is not None:
        run_started_payload["subset"] = subset_detail
    emit_log(
        text_log_path=text_log_path,
        payload=run_started_payload,
    )
    if tensorboard_warning:
        emit_log(
            text_log_path=text_log_path,
            payload={
                "type": "warning",
                "message": tensorboard_warning,
            },
        )

    if start_epoch > epochs:
        emit_log(
            text_log_path=text_log_path,
            payload={
                "type": "warning",
                "message": "start_epoch is greater than total epochs; no training steps were run.",
                "start_epoch": start_epoch,
                "epochs": epochs,
            },
        )
    epochs_without_improve = 0
    stopped_early_at: Optional[int] = None
    last_epoch_done = start_epoch - 1
    for epoch in range(start_epoch, epochs + 1):
        if lr_scheduler_name == "cosine":
            lr_factor = lr_factor_cosine_warmup(
                epoch=epoch,
                total_epochs=epochs,
                warmup_epochs=warmup_epochs,
                eta_min_ratio=min_lr_ratio,
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = base_lr * lr_factor
        current_lr = float(optimizer.param_groups[0]["lr"])

        model.train()
        train_loss_sum = 0.0
        train_batches = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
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
                    point_loss = torch.nn.functional.smooth_l1_loss(output.future_points, target_points)
                    velocity_loss = torch.nn.functional.smooth_l1_loss(output.future_velocities, target_velocities)
                    uncertainty_reg = output.uncertainty.mean()
                    loss = (
                        point_loss_weight * point_loss
                        + velocity_loss_weight * velocity_loss
                        + uncertainty_loss_weight * uncertainty_reg
                    )
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_clip_norm > 0.0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()
            else:
                output = model(
                    history_states=history_states,
                    spatial_tensor=spatial_tensor,
                    quality_features=quality_features,
                    recent_error=recent_error,
                )
                point_loss = torch.nn.functional.smooth_l1_loss(output.future_points, target_points)
                velocity_loss = torch.nn.functional.smooth_l1_loss(output.future_velocities, target_velocities)
                uncertainty_reg = output.uncertainty.mean()
                loss = (
                    point_loss_weight * point_loss
                    + velocity_loss_weight * velocity_loss
                    + uncertainty_loss_weight * uncertainty_reg
                )
                loss.backward()
                if grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

            train_loss_sum += float(loss.item())
            train_batches += 1

        model.eval()
        eval_metrics = {
            "ade": 0.0,
            "fde": 0.0,
            "velocity_l1": 0.0,
            "point_rmse": 0.0,
            "cv_ade": 0.0,
            "cv_fde": 0.0,
        }
        val_batches = 0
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
                metrics = summarize_prediction_metrics(
                    pred_points=output.future_points,
                    target_points=target_points,
                    pred_velocities=output.future_velocities,
                    target_velocities=target_velocities,
                )
                for key, value in metrics.items():
                    eval_metrics[key] += float(value)
                if log_cv_baseline:
                    last_xy = history_states[:, -1, 0:2]
                    last_vxy = history_states[:, -1, 2:4]
                    cv_m = summarize_cv_baseline_metrics(
                        last_xy=last_xy,
                        last_vxy=last_vxy,
                        target_points=target_points,
                        dt=motion_dt,
                    )
                    eval_metrics["cv_ade"] += cv_m["cv_ade"]
                    eval_metrics["cv_fde"] += cv_m["cv_fde"]
                val_batches += 1

        if val_batches > 0:
            eval_metrics = {key: value / val_batches for key, value in eval_metrics.items()}
        if not log_cv_baseline:
            eval_metrics["cv_ade"] = None
            eval_metrics["cv_fde"] = None
        epoch_row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss_sum / max(train_batches, 1),
            **eval_metrics,
        }
        history.append(epoch_row)
        append_metric_logs(
            metrics_jsonl_path=metrics_jsonl_path,
            metrics_csv_path=metrics_csv_path,
            epoch_row=epoch_row,
        )
        if tb_writer is not None:
            tb_writer.add_scalar("train/loss", epoch_row["train_loss"], epoch)
            tb_writer.add_scalar("train/lr", epoch_row["lr"], epoch)
            tb_writer.add_scalar("val/ade", epoch_row["ade"], epoch)
            tb_writer.add_scalar("val/fde", epoch_row["fde"], epoch)
            tb_writer.add_scalar("val/velocity_l1", epoch_row["velocity_l1"], epoch)
            tb_writer.add_scalar("val/point_rmse", epoch_row["point_rmse"], epoch)
            if log_cv_baseline and eval_metrics.get("cv_ade") is not None:
                tb_writer.add_scalar("val/cv_ade", float(eval_metrics["cv_ade"]), epoch)
                tb_writer.add_scalar("val/cv_fde", float(eval_metrics["cv_fde"]), epoch)
        emit_log(text_log_path=text_log_path, payload=epoch_row)

        checkpoint_payload = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg,
            "epoch": epoch,
            "metrics": eval_metrics,
            "best_fde": best_fde,
            "history": history,
        }

        if eval_metrics["fde"] < best_fde:
            best_fde = eval_metrics["fde"]
            epochs_without_improve = 0
            checkpoint_payload["best_fde"] = best_fde
            torch.save(checkpoint_payload, run_dir / "best.pt")
        else:
            epochs_without_improve += 1
        checkpoint_payload["best_fde"] = best_fde
        torch.save(checkpoint_payload, run_dir / "last.pt")
        if tb_writer is not None:
            tb_writer.add_scalar("meta/best_fde", best_fde, epoch)
            tb_writer.flush()

        last_epoch_done = int(epoch)

        if early_stop_patience > 0 and epochs_without_improve >= early_stop_patience:
            stopped_early_at = int(epoch)
            emit_log(
                text_log_path=text_log_path,
                payload={
                    "type": "early_stop",
                    "epoch": epoch,
                    "patience": early_stop_patience,
                    "epochs_without_improve": epochs_without_improve,
                    "best_fde": best_fde,
                },
            )
            break

    epochs_ran = max(0, last_epoch_done - start_epoch + 1) if last_epoch_done >= start_epoch else 0
    emit_log(
        text_log_path=text_log_path,
        payload={
            "type": "run_finished",
            "best_fde": best_fde,
            "epochs_ran": epochs_ran,
            "stopped_early_at_epoch": stopped_early_at,
        },
    )
    write_json(
        run_dir / "training_summary.json",
        {
            "run_dir": str(run_dir),
            "best_fde": best_fde,
            "history": history,
            "num_train": len(train_set),
            "num_val": len(val_set),
            "training_log": str(text_log_path),
            "metrics_jsonl": str(metrics_jsonl_path),
            "metrics_csv": str(metrics_csv_path),
            "tensorboard_dir": None if tensorboard_dir is None else str(tensorboard_dir),
            "resume_from": None if resume_path is None else str(resume_path),
            "device": str(device),
            "amp_enabled": amp_enabled,
            "stopped_early_at_epoch": stopped_early_at,
            "epochs_ran": epochs_ran,
        },
    )
    if tb_writer is not None:
        tb_writer.close()


if __name__ == "__main__":
    main()
