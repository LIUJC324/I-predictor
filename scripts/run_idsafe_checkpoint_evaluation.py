#!/usr/bin/env python3
"""Build test-blind idsafe checkpoint evaluation evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_SHA256 = re.compile(r"[0-9a-f]{64}")
_VIEW_KEYS = {
    "artifact_kind",
    "data_manifest",
    "full_comparison",
    "schema_version",
    "split_manifest",
    "val_class_membership",
    "val_scene_membership",
    "val_session_membership_sha256",
    "val_sessions",
    "val_split",
    "val_summary",
}
_CONFIG_KEYS = {
    "artifact_kind",
    "candidate_binding",
    "candidate_index",
    "checkpoints",
    "class_slices",
    "comparison_control_record",
    "data_manifest",
    "matched_retention",
    "partitions",
    "scene_slices",
    "schema_version",
    "selection_pack_view",
    "split_manifest",
    "training_config",
}
_METRICS = ("ade", "fde", "velocity_l1", "point_rmse")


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


def _parse_canonical(raw: bytes, *, label: str) -> dict[str, Any]:
    def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} contains duplicate key: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"invalid {label}: {exc}") from exc
    if type(value) is not dict or canonical_json_bytes(value) != raw:
        raise ValueError(f"{label} must be canonical JSON")
    return dict(value)


def load_config(path: Path) -> dict[str, Any]:
    import yaml

    with Path(path).open("r", encoding="utf-8") as fp:
        value = yaml.safe_load(fp)
    if type(value) is not dict:
        raise ValueError("evaluation config must be an object")
    return dict(value)


def _sha(value: object, *, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _safe_record(value: object, *, label: str, schema: str | None = None) -> dict[str, Any]:
    if type(value) is not dict or set(value) != {
        "logical_path", "row_count", "schema", "sha256", "size_bytes"
    }:
        raise ValueError(f"{label} safe-object keys mismatch")
    if type(value["logical_path"]) is not str or not value["logical_path"]:
        raise ValueError(f"{label}.logical_path is invalid")
    _sha(value["sha256"], label=f"{label}.sha256")
    for key in ("row_count", "size_bytes"):
        if type(value[key]) is not int or value[key] < 0:
            raise ValueError(f"{label}.{key} must be a nonnegative exact integer")
    if schema is not None and value["schema"] != schema:
        raise ValueError(f"{label}.schema mismatch")
    return dict(value)


def validate_evaluation_config(
    config: object, *, allow_unresolved: bool = False
) -> dict[str, Any]:
    if type(config) is not dict or set(config) != _CONFIG_KEYS:
        raise ValueError("evaluation config keys mismatch")
    if (
        config["artifact_kind"] != "idsafe_checkpoint_evaluation_config"
        or config["schema_version"] != 1
    ):
        raise ValueError("evaluation config header mismatch")
    binding = config["candidate_binding"]
    if binding == "unresolved":
        if not allow_unresolved:
            raise ValueError("candidate_binding is unresolved")
    elif type(binding) is not dict or set(binding) != {
        "candidate_bundle_sha256",
        "checkpoint_id",
        "checkpoint_path",
        "checkpoint_sha256",
        "input_provenance_sha256",
    }:
        raise ValueError("candidate_binding schema mismatch")
    else:
        for key in (
            "candidate_bundle_sha256",
            "checkpoint_sha256",
            "input_provenance_sha256",
        ):
            _sha(binding[key], label=f"candidate_binding.{key}")
        if type(binding["checkpoint_id"]) is not str or type(binding["checkpoint_path"]) is not str:
            raise ValueError("candidate binding ID/path mismatch")
    partitions = config["partitions"]
    expected_partitions = {
        "selection": {
            "usage": "val",
            "allowed_evidence": [
                "overall",
                "class_slices",
                "scene_slices",
                "matched_retention",
            ],
        },
        "final_regression": {
            "usage": "test",
            "policy": "regression_not_sealed_holdout",
            "requires_frozen_selection": True,
        },
    }
    if partitions != expected_partitions:
        raise ValueError("evaluation partitions contract mismatch")
    if config["scene_slices"] != ["night", "low_light", "crowded", "mixed_traffic"]:
        raise ValueError("scene slices contract mismatch")
    if config["class_slices"] != ["car", "person"]:
        raise ValueError("class slices contract mismatch")
    retention = config["matched_retention"]
    if type(retention) is not dict or set(retention) != {"target", "tolerance"}:
        raise ValueError("matched retention schema mismatch")
    if float(retention["target"]) != 0.8 or float(retention["tolerance"]) != 0.01:
        raise ValueError("matched retention contract mismatch")
    checkpoints = config["checkpoints"]
    if type(checkpoints) is not list or len(checkpoints) != 3:
        raise ValueError("three historical checkpoints are required")
    ids: set[str] = set()
    for item in checkpoints:
        if type(item) is not dict or set(item) != {
            "allow_checkpoint_fallback", "checkpoint_id", "path", "sha256"
        }:
            raise ValueError("historical checkpoint entry schema mismatch")
        if item["allow_checkpoint_fallback"] is not False:
            raise ValueError("checkpoint fallback is forbidden")
        _sha(item["sha256"], label="historical checkpoint sha256")
        if type(item["checkpoint_id"]) is not str or item["checkpoint_id"] in ids:
            raise ValueError("checkpoint IDs must be unique")
        ids.add(item["checkpoint_id"])
    return dict(config)


def _forbidden_key_walk(value: object, *, path: str = "view") -> None:
    if type(value) is dict:
        for key, child in value.items():
            lowered = str(key).lower()
            if "test" in lowered or lowered == "selection_pack_view_sha256":
                raise ValueError(f"forbidden test/self-hash field at {path}.{key}")
            _forbidden_key_walk(child, path=f"{path}.{key}")
    elif type(value) is list:
        for index, child in enumerate(value):
            _forbidden_key_walk(child, path=f"{path}[{index}]")


def validate_selection_view_payload(view: object) -> dict[str, Any]:
    if type(view) is not dict or set(view) != _VIEW_KEYS:
        raise ValueError("selection view keys mismatch or forbidden field present")
    _forbidden_key_walk(view)
    if view["artifact_kind"] != "val_only_selection_view" or view["schema_version"] != 1:
        raise ValueError("selection view header mismatch")
    _safe_record(
        view["full_comparison"],
        label="view.full_comparison",
        schema="idsafe_pack_comparison_v1",
    )
    _safe_record(
        view["data_manifest"],
        label="view.data_manifest",
        schema="idsafe_motion_pack_manifest_v2",
    )
    _safe_record(
        view["split_manifest"],
        label="view.split_manifest",
        schema="idsafe_motion_samples_split_manifest_v1",
    )
    split = view["val_split"]
    if type(split) is not dict or split.get("usage") != "val":
        raise ValueError("selection view val split mismatch")
    return dict(view)


def _verify_raw_record(raw: bytes, record: Mapping[str, Any], *, label: str) -> None:
    if hashlib.sha256(raw).hexdigest() != record["sha256"] or len(raw) != record["size_bytes"]:
        raise ValueError(f"{label} SHA-256/size mismatch")


def load_selection_authority(
    *,
    selection_pack_view: Path,
    comparison_control_record: Path,
    data_manifest: Path,
    split_manifest: Path,
) -> dict[str, Any]:
    view_raw = Path(selection_pack_view).read_bytes()
    control_raw = Path(comparison_control_record).read_bytes()
    data_raw = Path(data_manifest).read_bytes()
    split_raw = Path(split_manifest).read_bytes()
    view = validate_selection_view_payload(
        _parse_canonical(view_raw, label="selection pack view")
    )
    control = _parse_canonical(control_raw, label="comparison control record")
    if type(control) is not dict or control.get("artifact_kind") != "idsafe_pack_comparison_control_record":
        raise ValueError("comparison control record header mismatch")
    view_record = _safe_record(
        control.get("selection_pack_view"),
        label="control.selection_pack_view",
        schema="val_only_selection_view_v1",
    )
    _verify_raw_record(view_raw, view_record, label="selection pack view")
    _verify_raw_record(data_raw, view["data_manifest"], label="data manifest")
    _verify_raw_record(split_raw, view["split_manifest"], label="split manifest")
    return {
        "control_record_sha256": hashlib.sha256(control_raw).hexdigest(),
        "data_manifest_sha256": hashlib.sha256(data_raw).hexdigest(),
        "selection_pack_view_sha256": hashlib.sha256(view_raw).hexdigest(),
        "split_manifest_sha256": hashlib.sha256(split_raw).hexdigest(),
        "test_rows_decoded": False,
        "view": view,
    }


def _sample_id(sample: Mapping[str, Any], index: int) -> str:
    value = sample.get("sample_id")
    if type(value) is not str or not value:
        return f"row_{index:08d}"
    return value


def build_slice_membership(
    samples: Sequence[Mapping[str, Any]], view: Mapping[str, Any]
) -> dict[str, Any]:
    sessions: dict[str, set[str]] = {}
    for item in view.get("val_sessions", []):
        if type(item) is not dict or type(item.get("session_id")) is not str:
            raise ValueError("view val session schema mismatch")
        tags = item.get("scene_tags")
        if type(tags) is not list or any(type(tag) is not str for tag in tags):
            raise ValueError("view scene tags mismatch")
        sessions[item["session_id"]] = set(tags)
    slice_names = ["night", "low_light", "crowded", "mixed_traffic"]
    membership: list[dict[str, Any]] = []
    groups: Counter[tuple[str, ...]] = Counter()
    for index, sample in enumerate(samples):
        session_id = sample.get("session_id")
        if session_id not in sessions:
            raise ValueError("sample session is absent from the val-only view")
        tags = sessions[str(session_id)]
        slices = [name for name in ("night", "low_light", "crowded") if name in tags]
        if "pedestrian" in tags and "vehicle" in tags:
            slices.append("mixed_traffic")
        slices = sorted(slices)
        groups[tuple(slices)] += 1
        membership.append(
            {
                "sample_id": _sample_id(sample, index),
                "session_id": session_id,
                "slices": slices,
            }
        )
    overlap = {
        left: {
            right: sum(
                1
                for item in membership
                if left in item["slices"] and right in item["slices"]
            )
            for right in slice_names
        }
        for left in slice_names
    }
    duplicate_groups = [
        list(group)
        for group, count in sorted(groups.items())
        if len(group) > 1 and count > 0
    ]
    assignment_count = sum(len(item["slices"]) for item in membership)
    return {
        "duplicate_assignment_count": assignment_count - len(membership),
        "duplicate_groups": duplicate_groups,
        "overlap_disclosure": [
            "night equals low_light for mixkit_42039_night_traffic_car_view",
            "crowded overlaps derived mixed_traffic for mixkit_4401_crosswalk_crowd",
            "overlapping slice counts are not independent and must not be summed",
        ],
        "overlap_matrix": overlap,
        "sample_membership": membership,
        "slice_assignment_count": assignment_count,
        "slice_membership_sha256": hashlib.sha256(
            canonical_json_bytes(membership)
        ).hexdigest(),
        "unique_sample_count": len(membership),
    }


def _mean(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError(f"{key} values must be finite and non-empty")
    return sum(values) / len(values)


def _metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {"sample_count": len(rows), **{key: _mean(rows, key) for key in _METRICS}}


def _matched_retention(
    rows: Sequence[Mapping[str, Any]], target: float, tolerance: float
) -> dict[str, Any]:
    if not rows:
        raise ValueError("matched retention rows are empty")
    ordered = sorted(
        rows,
        key=lambda row: (
            float(row["mean_uncertainty"]),
            str(row["sample_id"]),
        ),
    )
    if any(not math.isfinite(float(row["mean_uncertainty"])) for row in ordered):
        raise ValueError("mean_uncertainty must be finite")
    keep = max(1, min(len(ordered), round(target * len(ordered))))
    kept = ordered[:keep]
    retention = keep / len(ordered)
    threshold = float(kept[-1]["mean_uncertainty"])
    return {
        "kept_metrics": _metrics(kept),
        "kept_sample_count": keep,
        "retention_rate": retention,
        "self_calibrated_threshold": threshold,
        "target": target,
        "tolerance": tolerance,
        "within_tolerance": abs(retention - target) <= tolerance,
    }


def build_selection_evaluation_manifest(
    *,
    view: Mapping[str, Any],
    view_sha256: str,
    config_sha256: str,
    effective_config_sha256: str,
    data_manifest_sha256: str,
    split_manifest_sha256: str,
    checkpoint_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    expected_checkpoint_ids: Sequence[str],
    candidate_lineage: Mapping[str, Any],
    retention_target: float,
    retention_tolerance: float,
) -> dict[str, Any]:
    validate_selection_view_payload(dict(view))
    for digest, label in (
        (view_sha256, "view"),
        (config_sha256, "config"),
        (effective_config_sha256, "effective config"),
        (data_manifest_sha256, "data manifest"),
        (split_manifest_sha256, "split manifest"),
    ):
        _sha(digest, label=label)
    expected = list(expected_checkpoint_ids)
    if len(expected) != len(set(expected)) or set(checkpoint_rows) != set(expected):
        raise ValueError("checkpoint evaluation set is missing or duplicated")
    first_rows = list(checkpoint_rows[expected[0]])
    sample_projection = [
        {
            "class_name": row.get("class_name"),
            "sample_id": row.get("sample_id"),
            "session_id": row.get("session_id"),
        }
        for row in first_rows
    ]
    disclosure = build_slice_membership(sample_projection, view)
    expected_sample_ids = [str(item["sample_id"]) for item in sample_projection]
    membership_by_id = {
        item["sample_id"]: item["slices"] for item in disclosure["sample_membership"]
    }
    models: dict[str, Any] = {}
    for model_id in expected:
        rows = [dict(row) for row in checkpoint_rows[model_id]]
        if [str(row.get("sample_id")) for row in rows] != expected_sample_ids:
            raise ValueError("checkpoint rows have missing/reordered samples")
        for row in rows:
            for key in (*_METRICS, "mean_uncertainty"):
                if key not in row or not math.isfinite(float(row[key])):
                    raise ValueError(f"all model metrics must be finite: {model_id}.{key}")
        class_slices = {
            class_name: _metrics(
                [row for row in rows if row.get("class_name") == class_name]
            )
            for class_name in ("car", "person")
        }
        scene_slices = {
            scene: _metrics(
                [row for row in rows if scene in membership_by_id[str(row["sample_id"])]]
            )
            for scene in ("night", "low_light", "crowded", "mixed_traffic")
        }
        models[model_id] = {
            "class_slices": class_slices,
            "matched_retention": _matched_retention(
                rows, retention_target, retention_tolerance
            ),
            "overall": _metrics(rows),
            "scene_slices": scene_slices,
            "status": "ok",
        }
    lineage = dict(candidate_lineage)
    for key in (
        "candidate_bundle_sha256",
        "checkpoint_sha256",
        "input_provenance_sha256",
    ):
        _sha(lineage.get(key), label=f"candidate lineage {key}")
    return {
        "artifact_kind": "idsafe_selection_evaluation",
        "candidate_lineage": lineage,
        "config_sha256": config_sha256,
        "data_manifest_sha256": data_manifest_sha256,
        "effective_config_sha256": effective_config_sha256,
        "models": models,
        "schema_version": 1,
        "selection_pack_view_sha256": view_sha256,
        "slice_membership": disclosure,
        "source_pack_comparison_sha256": view["full_comparison"]["sha256"],
        "split_manifest_sha256": split_manifest_sha256,
        "test_policy": {
            "phase": "selection",
            "rows_decoded": False,
            "usage": "val",
        },
    }


def validate_final_test_authority(
    frozen_selection: object, grant: object
) -> tuple[dict[str, Any], dict[str, Any]]:
    if type(frozen_selection) is not dict or frozen_selection.get("state") != "candidate_selected":
        raise ValueError("final test requires a frozen candidate_selected decision")
    if frozen_selection.get("artifact_kind") != "idsafe_selection_decision":
        raise ValueError("final test requires a frozen selection artifact")
    if type(grant) is not dict or grant.get("artifact_kind") != "idsafe_test_access_grant" or grant.get("status") != "granted":
        raise ValueError("final test requires a parent-issued grant")
    if grant.get("candidate_bundle_sha256") != frozen_selection.get("candidate_bundle_sha256"):
        raise ValueError("test grant candidate binding mismatch")
    for key in ("candidate_bundle_sha256", "evaluation_manifest_sha256"):
        _sha(frozen_selection.get(key), label=f"selection {key}")
    for key in ("selection_decision_sha256", "split_sha256"):
        _sha(grant.get(key), label=f"grant {key}")
    return dict(frozen_selection), dict(grant)


def _resolve(raw: str | Path) -> Path:
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_config_lock(path: Path, config_path: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    import yaml

    lock = yaml.safe_load(path.read_text(encoding="utf-8"))
    if type(lock) is not dict or lock.get("artifact_kind") != "idsafe_candidate_config_lock":
        raise ValueError("candidate config lock header mismatch")
    record = dict(dict(lock.get("configs") or {}).get("evaluation") or {})
    raw = config_path.read_bytes()
    if (
        record.get("raw_sha256") != hashlib.sha256(raw).hexdigest()
        or record.get("effective_sha256") != hashlib.sha256(
            canonical_json_bytes(dict(config))
        ).hexdigest()
        or record.get("size_bytes") != len(raw)
    ):
        raise ValueError("evaluation config does not match frozen config lock")
    if lock.get("candidate_binding", {}).get("checkpoint_id") != config["candidate_binding"]["checkpoint_id"]:
        raise ValueError("evaluation config-lock candidate mismatch")
    return dict(lock)


def resolve_selection_authority_paths(
    *,
    configured_view: Path,
    configured_control: Path,
    output_root: Path,
    run_id: str,
    view_override: Path | None,
    control_override: Path | None,
) -> tuple[Path, Path]:
    configured = (configured_view.resolve(), configured_control.resolve())
    if view_override is None and control_override is None:
        return configured
    if view_override is None or control_override is None:
        raise ValueError("selection authority overrides must be provided together as a paired input")
    expected_root = output_root.resolve() / run_id / "pack_comparison"
    expected = (
        (expected_root / "selection_pack_view.json").resolve(),
        (expected_root / "control_record.json").resolve(),
    )
    actual = (view_override.resolve(), control_override.resolve())
    if actual != expected:
        raise ValueError("selection authority override is not the exact same-run component path")
    for frozen, reproduced, label in zip(
        configured, actual, ("selection view", "comparison control")
    ):
        if frozen.read_bytes() != reproduced.read_bytes():
            raise ValueError(f"same-run {label} is not byte-identical to frozen authority")
    return actual


def _per_sample_metrics(
    *,
    torch: Any,
    pred_points: Any,
    target_points: Any,
    pred_velocities: Any,
    target_velocities: Any,
    uncertainty: Any,
) -> list[dict[str, float]]:
    distances = torch.linalg.norm(pred_points - target_points, dim=-1)
    ade = distances.mean(dim=1)
    fde = distances[:, -1]
    velocity = torch.mean(torch.abs(pred_velocities - target_velocities), dim=(1, 2))
    rmse = torch.sqrt(torch.mean((pred_points - target_points) ** 2, dim=(1, 2)))
    mean_uncertainty = uncertainty.reshape(uncertainty.shape[0], -1).mean(dim=1)
    return [
        {
            "ade": float(ade[index].detach().float().cpu().item()),
            "fde": float(fde[index].detach().float().cpu().item()),
            "mean_uncertainty": float(
                mean_uncertainty[index].detach().float().cpu().item()
            ),
            "point_rmse": float(rmse[index].detach().float().cpu().item()),
            "velocity_l1": float(velocity[index].detach().float().cpu().item()),
        }
        for index in range(int(ade.shape[0]))
    ]


def evaluate_selection_phase(
    *,
    config_path: Path,
    config_lock_path: Path,
    output_root: Path,
    run_id: str,
    device_override: str | None = None,
    selection_pack_view_override: Path | None = None,
    comparison_control_override: Path | None = None,
) -> Path:
    import yaml
    import torch
    from torch.utils.data import DataLoader

    from src.prediction.dataset import MotionPredictionDataset, motion_collate_fn
    from src.prediction.metrics import constant_velocity_future_points
    from src.prediction.models import build_motion_predictor

    config_path = config_path.resolve()
    config = validate_evaluation_config(load_config(config_path), allow_unresolved=False)
    _load_config_lock(config_lock_path.resolve(), config_path, config)
    view_path, control_path = resolve_selection_authority_paths(
        configured_view=_resolve(config["selection_pack_view"]),
        configured_control=_resolve(config["comparison_control_record"]),
        output_root=output_root,
        run_id=run_id,
        view_override=selection_pack_view_override,
        control_override=comparison_control_override,
    )
    authority = load_selection_authority(
        selection_pack_view=view_path,
        comparison_control_record=control_path,
        data_manifest=_resolve(config["data_manifest"]),
        split_manifest=_resolve(config["split_manifest"]),
    )
    view = authority["view"]
    data_manifest_path = _resolve(config["data_manifest"])
    val_path = data_manifest_path.parent / view["val_split"]["logical_path"]
    val_raw = val_path.read_bytes()
    _verify_raw_record(val_raw, view["val_split"], label="val split")

    training = yaml.safe_load(_resolve(config["training_config"]).read_text(encoding="utf-8"))
    data_cfg = dict(training.get("data") or {})
    train_cfg = dict(training.get("train") or {})
    dataset = MotionPredictionDataset(
        sample_path=val_path,
        spatial_size=int(data_cfg.get("spatial_size", 32)),
        default_spatial_channels=int(data_cfg.get("spatial_channels", 6)),
        agent_centric=bool(data_cfg.get("agent_centric", False)),
        quality_feature_schema=str(data_cfg.get("quality_feature_schema", "legacy_v1")),
    )
    requested = str(device_override or train_cfg.get("device", "auto"))
    if requested == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested)
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg.get("batch_size", 16)),
        shuffle=False,
        num_workers=0,
        collate_fn=motion_collate_fn,
        pin_memory=device.type == "cuda",
    )
    model_specs = [dict(item) for item in config["checkpoints"]]
    binding = dict(config["candidate_binding"])
    model_specs.append(
        {
            "allow_checkpoint_fallback": False,
            "checkpoint_id": binding["checkpoint_id"],
            "path": binding["checkpoint_path"],
            "sha256": binding["checkpoint_sha256"],
        }
    )
    checkpoint_rows: dict[str, list[dict[str, Any]]] = {}
    cv_rows: list[dict[str, Any]] | None = None
    samples = list(dataset.samples)
    for spec in model_specs:
        checkpoint_path = _resolve(spec["path"])
        if _file_sha256(checkpoint_path) != spec["sha256"]:
            raise ValueError(f"checkpoint hash mismatch: {spec['checkpoint_id']}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        checkpoint_config = dict(checkpoint.get("config") or {})
        model = build_motion_predictor(dict(checkpoint_config.get("model") or {})).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        rows: list[dict[str, Any]] = []
        cv_candidate: list[dict[str, Any]] = []
        offset = 0
        with torch.no_grad():
            for batch in loader:
                history = batch["history_states"].to(device)
                spatial = batch["spatial_tensor"].to(device)
                quality = batch["quality_features"].to(device)
                recent = batch["recent_error"].to(device)
                target_points = batch["target_points"].to(device)
                target_velocities = batch["target_velocities"].to(device)
                output = model(history, spatial, quality, recent)
                metrics = _per_sample_metrics(
                    torch=torch,
                    pred_points=output.future_points,
                    target_points=target_points,
                    pred_velocities=output.future_velocities,
                    target_velocities=target_velocities,
                    uncertainty=output.uncertainty,
                )
                cv_points = constant_velocity_future_points(
                    history[:, -1, 0:2],
                    history[:, -1, 2:4],
                    int(target_points.shape[1]),
                    float(data_cfg.get("motion_dt", 0.1)),
                )
                cv_velocities = history[:, -1, 2:4].unsqueeze(1).expand_as(target_velocities)
                cv_metrics = _per_sample_metrics(
                    torch=torch,
                    pred_points=cv_points,
                    target_points=target_points,
                    pred_velocities=cv_velocities,
                    target_velocities=target_velocities,
                    uncertainty=torch.zeros((target_points.shape[0], 1), device=device),
                )
                for index, values in enumerate(metrics):
                    sample = samples[offset + index]
                    identity = {
                        "class_name": sample.get("class_name")
                        or dict(sample.get("metadata") or {}).get("class_name"),
                        "sample_id": _sample_id(sample, offset + index),
                        "session_id": sample.get("session_id"),
                    }
                    rows.append({**identity, **values})
                    cv_candidate.append({**identity, **cv_metrics[index]})
                offset += len(metrics)
        if offset != len(dataset):
            raise RuntimeError("evaluation did not produce one row per val sample")
        checkpoint_rows[str(spec["checkpoint_id"])] = rows
        if cv_rows is None:
            cv_rows = cv_candidate
    assert cv_rows is not None
    checkpoint_rows["constant_velocity"] = cv_rows
    expected_ids = [str(item["checkpoint_id"]) for item in model_specs] + [
        "constant_velocity"
    ]
    config_raw = config_path.read_bytes()
    manifest = build_selection_evaluation_manifest(
        view=view,
        view_sha256=authority["selection_pack_view_sha256"],
        config_sha256=hashlib.sha256(config_raw).hexdigest(),
        effective_config_sha256=hashlib.sha256(
            canonical_json_bytes(config)
        ).hexdigest(),
        data_manifest_sha256=authority["data_manifest_sha256"],
        split_manifest_sha256=authority["split_manifest_sha256"],
        checkpoint_rows=checkpoint_rows,
        expected_checkpoint_ids=expected_ids,
        candidate_lineage={
            "candidate_bundle_sha256": binding["candidate_bundle_sha256"],
            "checkpoint_sha256": binding["checkpoint_sha256"],
            "input_provenance_sha256": binding["input_provenance_sha256"],
        },
        retention_target=float(config["matched_retention"]["target"]),
        retention_tolerance=float(config["matched_retention"]["tolerance"]),
    )
    component = output_root.resolve() / run_id / "idsafe_evaluation"
    component.mkdir(parents=True, exist_ok=False)
    manifest_path = component / "selection_evaluation_manifest.json"
    manifest_raw = canonical_json_bytes(manifest)
    manifest_path.write_bytes(manifest_raw)
    (component / "run_envelope.json").write_bytes(
        canonical_json_bytes(
            {
                "artifact_kind": "idsafe_selection_evaluation_run",
                "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
                "run_id": run_id,
                "schema_version": 1,
                "status": "pass",
                "test_rows_decoded": False,
            }
        )
    )
    return manifest_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--phase", choices=("selection", "final-test"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--config-lock",
        type=Path,
        default=PROJECT_ROOT / "configs/idsafe_candidate_config_lock.yaml",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--selection-pack-view", type=Path)
    parser.add_argument("--comparison-control-record", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.phase != "selection":
        raise RuntimeError("final-test execution requires the parent grant and is not a selection command")
    output = evaluate_selection_phase(
        config_path=args.config,
        config_lock_path=args.config_lock,
        output_root=args.output_root,
        run_id=args.run_id,
        device_override=args.device,
        selection_pack_view_override=args.selection_pack_view,
        comparison_control_override=args.comparison_control_record,
    )
    print(json.dumps({"output": str(output), "run_id": args.run_id, "status": "pass"}, indent=2))


if __name__ == "__main__":
    main()
