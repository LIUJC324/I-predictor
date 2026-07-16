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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--phase", choices=("selection", "final-test"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = validate_evaluation_config(load_config(args.config), allow_unresolved=False)
    del config
    raise RuntimeError(
        "formal evaluation execution is enabled only after Task 10 freezes candidate-bound configs"
    )


if __name__ == "__main__":
    main()
