#!/usr/bin/env python3
"""Select one idsafe checkpoint from frozen validation-only evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_SHA256 = re.compile(r"[0-9a-f]{64}")
_CONFIG_KEYS = {
    "allow_checkpoint_fallback",
    "artifact_kind",
    "candidate_binding",
    "constant_velocity_id",
    "evaluation_config",
    "historical_checkpoint_id",
    "required_class_slices",
    "required_scene_slices",
    "rules",
    "schema_version",
}
_EVALUATION_KEYS = {
    "artifact_kind",
    "candidate_lineage",
    "config_sha256",
    "data_manifest_sha256",
    "effective_config_sha256",
    "models",
    "schema_version",
    "selection_pack_view_sha256",
    "slice_membership",
    "source_pack_comparison_sha256",
    "split_manifest_sha256",
    "test_policy",
}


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


def load_config(path: Path) -> dict[str, Any]:
    import yaml

    with Path(path).open("r", encoding="utf-8") as fp:
        value = yaml.safe_load(fp)
    if type(value) is not dict:
        raise ValueError("selection config must be an object")
    return dict(value)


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


def _load_config_lock(
    path: Path, config_path: Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    import yaml

    lock = yaml.safe_load(path.read_text(encoding="utf-8"))
    if type(lock) is not dict or lock.get("artifact_kind") != "idsafe_candidate_config_lock":
        raise ValueError("candidate config lock header mismatch")
    record = dict(dict(lock.get("configs") or {}).get("selection") or {})
    raw = config_path.read_bytes()
    if (
        record.get("raw_sha256") != hashlib.sha256(raw).hexdigest()
        or record.get("effective_sha256")
        != hashlib.sha256(canonical_json_bytes(dict(config))).hexdigest()
        or record.get("size_bytes") != len(raw)
    ):
        raise ValueError("selection config does not match frozen config lock")
    binding = dict(lock.get("candidate_binding") or {})
    if any(binding.get(key) != config["candidate_binding"].get(key) for key in (
        "candidate_bundle_sha256",
        "checkpoint_id",
        "checkpoint_sha256",
        "input_provenance_sha256",
    )):
        raise ValueError("selection config-lock candidate mismatch")
    return dict(lock)


def _sha(value: object, *, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def validate_selection_config(
    config: object, *, allow_unresolved: bool = False
) -> dict[str, Any]:
    if type(config) is not dict or set(config) != _CONFIG_KEYS:
        raise ValueError("selection config keys mismatch")
    if (
        config["artifact_kind"] != "idsafe_checkpoint_selection_config"
        or config["schema_version"] != 1
    ):
        raise ValueError("selection config header mismatch")
    if config["allow_checkpoint_fallback"] is not False:
        raise ValueError("checkpoint fallback is forbidden")
    binding = config["candidate_binding"]
    if binding == "unresolved":
        if not allow_unresolved:
            raise ValueError("candidate binding is unresolved")
    elif type(binding) is not dict or set(binding) != {
        "candidate_bundle_sha256",
        "checkpoint_id",
        "checkpoint_sha256",
        "input_provenance_sha256",
    }:
        raise ValueError("candidate binding schema mismatch")
    else:
        for key in (
            "candidate_bundle_sha256",
            "checkpoint_sha256",
            "input_provenance_sha256",
        ):
            _sha(binding[key], label=f"candidate binding {key}")
        if type(binding["checkpoint_id"]) is not str or not binding["checkpoint_id"]:
            raise ValueError("candidate checkpoint ID is invalid")
    expected_rules = {
        "candidate_better_than_constant_velocity_fde",
        "matched_retention_target",
        "matched_retention_tolerance",
        "max_matched_retention_fde_ratio_vs_historical",
        "max_overall_fde_ratio_vs_historical",
        "max_scene_fde_ratio_vs_historical",
        "minimum_class_sample_count",
        "minimum_scene_sample_count",
    }
    if type(config["rules"]) is not dict or set(config["rules"]) != expected_rules:
        raise ValueError("selection rules schema mismatch")
    if config["rules"]["candidate_better_than_constant_velocity_fde"] is not True:
        raise ValueError("constant-velocity comparison rule is required")
    if config["required_class_slices"] != ["car", "person"]:
        raise ValueError("class slice contract mismatch")
    if config["required_scene_slices"] != [
        "night", "low_light", "crowded", "mixed_traffic"
    ]:
        raise ValueError("scene slice contract mismatch")
    return dict(config)


def _finite_number(value: object) -> bool:
    return type(value) in {int, float} and math.isfinite(float(value))


def _rule(name: str, passed: bool, detail: Mapping[str, Any]) -> dict[str, Any]:
    return {"detail": dict(detail), "name": name, "passed": bool(passed)}


def _model_metric(model: Mapping[str, Any], section: str, key: str = "fde") -> float:
    value = model.get(section)
    if type(value) is not dict or not _finite_number(value.get(key)):
        return float("nan")
    return float(value[key])


def _validate_evaluation_shape(evaluation: object) -> dict[str, Any]:
    if type(evaluation) is not dict or set(evaluation) != _EVALUATION_KEYS:
        extra = set(evaluation) - _EVALUATION_KEYS if type(evaluation) is dict else set()
        if any("test" in str(key).lower() or "full" in str(key).lower() for key in extra):
            raise ValueError("forbidden test/full-report field in selection evidence")
        raise ValueError("selection evaluation keys mismatch")
    if (
        evaluation["artifact_kind"] != "idsafe_selection_evaluation"
        or evaluation["schema_version"] != 1
        or evaluation["test_policy"]
        != {"phase": "selection", "rows_decoded": False, "usage": "val"}
    ):
        raise ValueError("selection evaluation header/test isolation mismatch")
    return dict(evaluation)


def select_candidate(
    *,
    config: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    view: Mapping[str, Any],
    view_raw: bytes,
    comparison_control: Mapping[str, Any],
    evaluation_manifest_sha256: str,
    raw_config_sha256: str,
    effective_config_sha256: str,
    selector_source_sha256: str,
) -> dict[str, Any]:
    from scripts.run_idsafe_checkpoint_evaluation import (
        validate_selection_view_payload,
    )
    from src.prediction.idsafe_lineage import validate_transition

    cfg = validate_selection_config(dict(config), allow_unresolved=False)
    evidence = _validate_evaluation_shape(dict(evaluation))
    checked_view = validate_selection_view_payload(dict(view))
    actual_view_sha256 = hashlib.sha256(view_raw).hexdigest()
    if evidence["selection_pack_view_sha256"] != actual_view_sha256:
        raise ValueError("selection view SHA-256 digest mismatch")
    if type(comparison_control) is not dict:
        raise ValueError("comparison control record must be an object")
    control_view = comparison_control.get("selection_pack_view")
    if (
        type(control_view) is not dict
        or control_view.get("sha256") != actual_view_sha256
        or control_view.get("size_bytes") != len(view_raw)
        or control_view.get("schema") != "val_only_selection_view_v1"
    ):
        raise ValueError("comparison control view binding mismatch")
    if evidence["source_pack_comparison_sha256"] != checked_view["full_comparison"]["sha256"]:
        raise ValueError("source pack comparison lineage mismatch")

    binding = cfg["candidate_binding"]
    if evidence["candidate_lineage"] != {
        "candidate_bundle_sha256": binding["candidate_bundle_sha256"],
        "checkpoint_sha256": binding["checkpoint_sha256"],
        "input_provenance_sha256": binding["input_provenance_sha256"],
    }:
        raise ValueError("candidate lineage binding mismatch")
    for digest, label in (
        (evaluation_manifest_sha256, "evaluation manifest"),
        (raw_config_sha256, "selection raw config"),
        (effective_config_sha256, "selection effective config"),
        (selector_source_sha256, "selector source"),
    ):
        _sha(digest, label=label)

    models = evidence["models"]
    if type(models) is not dict:
        raise ValueError("evaluation models must be an object")
    candidate_id = binding["checkpoint_id"]
    historical_id = cfg["historical_checkpoint_id"]
    cv_id = cfg["constant_velocity_id"]
    if any(type(item) is not str for item in (candidate_id, historical_id, cv_id)):
        raise ValueError("selection model IDs are invalid")
    if not {candidate_id, historical_id, cv_id}.issubset(models):
        raise ValueError("selection evaluation is missing a required model")
    candidate = models[candidate_id]
    historical = models[historical_id]
    cv = models[cv_id]
    if any(type(item) is not dict for item in (candidate, historical, cv)):
        raise ValueError("selection model evidence must be an object")

    rules_cfg = cfg["rules"]
    rules: list[dict[str, Any]] = []
    statuses_ok = all(item.get("status") == "ok" for item in (candidate, historical, cv))
    finite_overall = all(
        _finite_number(item.get("overall", {}).get(metric))
        for item in (candidate, historical, cv)
        for metric in ("ade", "fde", "velocity_l1", "point_rmse")
    )
    rules.append(_rule("models_complete_finite", statuses_ok and finite_overall, {}))

    candidate_fde = _model_metric(candidate, "overall")
    historical_fde = _model_metric(historical, "overall")
    cv_fde = _model_metric(cv, "overall")
    rules.append(
        _rule(
            "candidate_fde_better_than_constant_velocity",
            math.isfinite(candidate_fde) and math.isfinite(cv_fde) and candidate_fde < cv_fde,
            {"candidate_fde": candidate_fde, "constant_velocity_fde": cv_fde},
        )
    )
    overall_limit = float(rules_cfg["max_overall_fde_ratio_vs_historical"])
    rules.append(
        _rule(
            "candidate_overall_fde_ratio",
            math.isfinite(candidate_fde)
            and math.isfinite(historical_fde)
            and candidate_fde <= overall_limit * historical_fde,
            {"candidate_fde": candidate_fde, "historical_fde": historical_fde, "limit": overall_limit},
        )
    )

    class_min = int(rules_cfg["minimum_class_sample_count"])
    for name in cfg["required_class_slices"]:
        item = candidate.get("class_slices", {}).get(name, {})
        count = item.get("sample_count")
        finite = all(_finite_number(item.get(metric)) for metric in ("ade", "fde", "velocity_l1", "point_rmse"))
        rules.append(
            _rule(
                f"class_slice_{name}",
                type(count) is int and count >= class_min and finite,
                {"minimum": class_min, "sample_count": count},
            )
        )

    scene_min = int(rules_cfg["minimum_scene_sample_count"])
    scene_limit = float(rules_cfg["max_scene_fde_ratio_vs_historical"])
    for name in cfg["required_scene_slices"]:
        candidate_slice = candidate.get("scene_slices", {}).get(name, {})
        historical_slice = historical.get("scene_slices", {}).get(name, {})
        count = candidate_slice.get("sample_count")
        candidate_slice_fde = candidate_slice.get("fde")
        historical_slice_fde = historical_slice.get("fde")
        passed = (
            type(count) is int
            and count >= scene_min
            and _finite_number(candidate_slice_fde)
            and _finite_number(historical_slice_fde)
            and float(candidate_slice_fde) <= scene_limit * float(historical_slice_fde)
        )
        rules.append(
            _rule(
                f"scene_slice_{name}",
                passed,
                {
                    "candidate_fde": candidate_slice_fde,
                    "historical_fde": historical_slice_fde,
                    "minimum": scene_min,
                    "ratio_limit": scene_limit,
                    "sample_count": count,
                },
            )
        )

    candidate_retention = candidate.get("matched_retention", {})
    historical_retention = historical.get("matched_retention", {})
    target = float(rules_cfg["matched_retention_target"])
    tolerance = float(rules_cfg["matched_retention_tolerance"])
    candidate_rate = candidate_retention.get("retention_rate")
    candidate_kept_fde = candidate_retention.get("kept_metrics", {}).get("fde")
    historical_kept_fde = historical_retention.get("kept_metrics", {}).get("fde")
    retention_ratio = float(
        rules_cfg["max_matched_retention_fde_ratio_vs_historical"]
    )
    rules.append(
        _rule(
            "matched_retention_rate",
            candidate_retention.get("within_tolerance") is True
            and _finite_number(candidate_rate)
            and abs(float(candidate_rate) - target) <= tolerance,
            {"rate": candidate_rate, "target": target, "tolerance": tolerance},
        )
    )
    rules.append(
        _rule(
            "matched_retention_fde_ratio",
            _finite_number(candidate_kept_fde)
            and _finite_number(historical_kept_fde)
            and float(candidate_kept_fde)
            <= retention_ratio * float(historical_kept_fde),
            {
                "candidate_fde": candidate_kept_fde,
                "historical_fde": historical_kept_fde,
                "limit": retention_ratio,
            },
        )
    )

    selected = all(item["passed"] for item in rules)
    state = "candidate_selected" if selected else "candidate_rejected_m2_blocked"
    transition = validate_transition(
        "candidate_configs_frozen_selection_required", state
    )
    slice_membership = evidence.get("slice_membership")
    if type(slice_membership) is not dict:
        raise ValueError("slice membership disclosure is missing")
    slice_sha = _sha(
        slice_membership.get("slice_membership_sha256"),
        label="slice membership SHA-256",
    )
    return {
        "artifact_kind": "idsafe_selection_decision",
        "candidate_bundle_sha256": binding["candidate_bundle_sha256"],
        "checkpoint_id": candidate_id,
        "checkpoint_sha256": binding["checkpoint_sha256"],
        "effective_config_sha256": effective_config_sha256,
        "evaluation_manifest_sha256": evaluation_manifest_sha256,
        "input_provenance_sha256": binding["input_provenance_sha256"],
        "lineage_transition": transition,
        "overlap_disclosure": slice_membership.get("overlap_disclosure", []),
        "overlap_matrix": slice_membership.get("overlap_matrix", {}),
        "raw_config_sha256": raw_config_sha256,
        "rules": rules,
        "schema_version": 1,
        "selection_pack_view_sha256": actual_view_sha256,
        "selector_source_sha256": selector_source_sha256,
        "slice_membership_sha256": slice_sha,
        "source_pack_comparison_sha256": checked_view["full_comparison"]["sha256"],
        "state": state,
    }


def execute_selection(
    *,
    config_path: Path,
    config_lock_path: Path,
    evaluation_path: Path,
    selection_pack_view: Path,
    comparison_control_record: Path,
    output_root: Path,
    run_id: str,
) -> Path:
    config_path = config_path.resolve()
    config = validate_selection_config(load_config(config_path), allow_unresolved=False)
    _load_config_lock(config_lock_path.resolve(), config_path, config)
    run_root = output_root.resolve() / run_id
    expected = {
        "evaluation": run_root / "idsafe_evaluation/selection_evaluation_manifest.json",
        "view": run_root / "pack_comparison/selection_pack_view.json",
        "control": run_root / "pack_comparison/control_record.json",
    }
    actual = {
        "evaluation": evaluation_path.resolve(),
        "view": selection_pack_view.resolve(),
        "control": comparison_control_record.resolve(),
    }
    if actual != {key: value.resolve() for key, value in expected.items()}:
        raise ValueError("formal selector inputs must use the exact same-run component paths")
    evaluation_raw = actual["evaluation"].read_bytes()
    view_raw = actual["view"].read_bytes()
    control_raw = actual["control"].read_bytes()
    evaluation = _parse_canonical(evaluation_raw, label="selection evaluation")
    view = _parse_canonical(view_raw, label="selection pack view")
    control = _parse_canonical(control_raw, label="comparison control record")
    config_raw = config_path.read_bytes()
    decision = select_candidate(
        config=config,
        evaluation=evaluation,
        view=view,
        view_raw=view_raw,
        comparison_control=control,
        evaluation_manifest_sha256=hashlib.sha256(evaluation_raw).hexdigest(),
        raw_config_sha256=hashlib.sha256(config_raw).hexdigest(),
        effective_config_sha256=hashlib.sha256(canonical_json_bytes(config)).hexdigest(),
        selector_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    component = run_root / "selection"
    component.mkdir(parents=True, exist_ok=False)
    output = component / "selection_decision.json"
    decision_raw = canonical_json_bytes(decision)
    output.write_bytes(decision_raw)
    (component / "run_envelope.json").write_bytes(
        canonical_json_bytes(
            {
                "artifact_kind": "idsafe_selection_run",
                "decision_sha256": hashlib.sha256(decision_raw).hexdigest(),
                "run_id": run_id,
                "schema_version": 1,
                "state": decision["state"],
                "status": "pass",
            }
        )
    )
    return output


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--selection-pack-view", type=Path, required=True)
    parser.add_argument("--comparison-control-record", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--config-lock",
        type=Path,
        default=PROJECT_ROOT / "configs/idsafe_candidate_config_lock.yaml",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output = execute_selection(
        config_path=args.config,
        config_lock_path=args.config_lock,
        evaluation_path=args.evaluation,
        selection_pack_view=args.selection_pack_view,
        comparison_control_record=args.comparison_control_record,
        output_root=args.output_root,
        run_id=args.run_id,
    )
    print(json.dumps({"output": str(output), "run_id": args.run_id, "status": "pass"}, indent=2))


if __name__ == "__main__":
    main()
