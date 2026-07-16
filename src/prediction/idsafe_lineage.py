"""Pure validators for the idsafe data and checkpoint lineage state machine.

This module deliberately performs no filesystem access.  Producers authenticate
files first, then pass their exact records or canonical bytes through these
validators before publication or consumption.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any


class LineageValidationError(ValueError):
    """Raised when a lineage payload violates the frozen idsafe contract."""


INITIAL_STATES = frozenset(
    {
        "equivalent_unbound_retrain_required",
        "data_changed_retrain_required",
    }
)
INITIAL_NEXT_STATE = "candidate_trained_selection_required"

ALLOWED_TRANSITIONS = frozenset(
    {
        ("equivalent_unbound_retrain_required", INITIAL_NEXT_STATE),
        ("data_changed_retrain_required", INITIAL_NEXT_STATE),
        (INITIAL_NEXT_STATE, "candidate_configs_frozen_selection_required"),
        ("candidate_configs_frozen_selection_required", "candidate_selected"),
        (
            "candidate_configs_frozen_selection_required",
            "candidate_rejected_m2_blocked",
        ),
        ("candidate_selected", "m2_evidence_complete"),
        (
            "candidate_selected",
            "candidate_release_blocked_after_frozen_test",
        ),
    }
)

_LOWER_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PORTABLE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_WINDOWS_DEVICE_NAMES = {
    "aux",
    "con",
    "nul",
    "prn",
    *(f"com{index}" for index in range(1, 10)),
    *(f"lpt{index}" for index in range(1, 10)),
}

_SAFE_OBJECT_KEYS = {
    "logical_path",
    "row_count",
    "schema",
    "sha256",
    "size_bytes",
}
_SPLIT_OBJECT_KEYS = _SAFE_OBJECT_KEYS | {"usage"}
_MOTION_SCHEMA = "motion_prediction_samples_jsonl_v1"

_CONTROL_RECORD_SCHEMAS = {
    "comparison_config": "idsafe_pack_comparison_config_yaml_v1",
    "legacy_inventory_lock": "idsafe_legacy_inventory_lock_yaml_v1",
    "data_manifest": "idsafe_motion_pack_manifest_v2",
    "split_manifest": "idsafe_motion_samples_split_manifest_v1",
    "pack_comparison": "idsafe_pack_comparison_v1",
    "selection_pack_view": "val_only_selection_view_v1",
    "initial_lineage_state": "idsafe_initial_lineage_state_v1",
}
_CONTROL_RECORD_PATHS = {
    "comparison_config": "configs/idsafe_pack_comparison.yaml",
    "legacy_inventory_lock": "configs/idsafe_legacy_inventory_lock.yaml",
    "data_manifest": (
        "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json"
    ),
    "split_manifest": (
        "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/"
        "splits/motion_samples_split_manifest.json"
    ),
    "pack_comparison": "pack_comparison/pack_comparison.json",
    "selection_pack_view": "pack_comparison/selection_pack_view.json",
    "initial_lineage_state": "pack_comparison/initial_lineage_state.json",
}


def _canonical_json_bytes(payload: object) -> bytes:
    try:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise LineageValidationError("payload is not canonical-JSON encodable") from exc
    return (encoded + "\n").encode("utf-8")


def _reject_constant(token: str) -> object:
    raise LineageValidationError(f"non-finite JSON number is forbidden: {token}")


def _pairs_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise LineageValidationError(f"duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


def _parse_canonical_json(raw: bytes, *, label: str) -> dict[str, object]:
    if type(raw) is not bytes:
        raise TypeError(f"{label} must be exact bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LineageValidationError(f"{label} must be UTF-8") from exc
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_pairs_without_duplicates,
            parse_constant=_reject_constant,
        )
    except LineageValidationError:
        raise
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise LineageValidationError(f"{label} is not valid JSON") from exc
    if type(payload) is not dict:
        raise LineageValidationError(f"{label} must contain a JSON object")
    if _canonical_json_bytes(payload) != raw:
        raise LineageValidationError(
            f"{label} must use sorted compact canonical JSON with one trailing LF"
        )
    return payload


def _mapping(value: object, expected_keys: set[str], *, label: str) -> dict[str, object]:
    if type(value) is not dict:
        raise TypeError(f"{label} must be an exact mapping")
    if set(value) != expected_keys:
        missing = sorted(expected_keys - set(value))
        extra = sorted(set(value) - expected_keys)
        raise LineageValidationError(
            f"{label} keys mismatch; missing={missing}, extra={extra}"
        )
    return value


def _exact_int(value: object, *, label: str, minimum: int = 0) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be an exact integer")
    if value < minimum:
        raise LineageValidationError(f"{label} must be >= {minimum}")
    return value


def _exact_bool(value: object, *, label: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{label} must be an exact boolean")
    return value


def _exact_string(value: object, *, label: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{label} must be an exact string")
    if not value:
        raise LineageValidationError(f"{label} must be non-empty")
    return value


def _sha256(value: object, *, label: str) -> str:
    text = _exact_string(value, label=label)
    if _LOWER_SHA256_RE.fullmatch(text) is None:
        raise LineageValidationError(f"{label} must be lowercase 64-hex SHA-256")
    return text


def _portable_component(value: object, *, label: str) -> str:
    component = _exact_string(value, label=label)
    if _PORTABLE_COMPONENT_RE.fullmatch(component) is None:
        raise LineageValidationError(f"{label} is not a portable component")
    stem = component.split(".", 1)[0].lower()
    if stem in _WINDOWS_DEVICE_NAMES:
        raise LineageValidationError(f"{label} uses a reserved device name")
    return component


def _portable_path(value: object, *, label: str) -> str:
    path = _exact_string(value, label=label)
    if (
        "\\" in path
        or ":" in path
        or path.startswith("/")
        or "\x00" in path
        or any(character in path for character in '?*<>"|')
    ):
        raise LineageValidationError(f"{label} is not a portable relative POSIX path")
    parts = path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise LineageValidationError(f"{label} contains an empty or dot segment")
    for index, part in enumerate(parts):
        if any(ord(character) < 32 for character in part):
            raise LineageValidationError(f"{label} contains a control character")
        if part.endswith((".", " ")):
            raise LineageValidationError(
                f"{label} segment {index} has a forbidden trailing dot or space"
            )
        stem = part.split(".", 1)[0].rstrip(" .").lower()
        if stem in _WINDOWS_DEVICE_NAMES:
            raise LineageValidationError(
                f"{label} segment {index} uses a reserved device name"
            )
    return path


def _validate_safe_object(
    value: object,
    *,
    label: str,
    expected_schema: str,
    expected_path: str | None = None,
    expected_row_count: int | None = None,
) -> dict[str, object]:
    record = _mapping(value, _SAFE_OBJECT_KEYS, label=label)
    logical_path = _portable_path(record["logical_path"], label=f"{label}.logical_path")
    _sha256(record["sha256"], label=f"{label}.sha256")
    _exact_int(record["size_bytes"], label=f"{label}.size_bytes")
    row_count = _exact_int(record["row_count"], label=f"{label}.row_count")
    schema = _exact_string(record["schema"], label=f"{label}.schema")
    if schema != expected_schema:
        raise LineageValidationError(
            f"{label}.schema must be {expected_schema!r}"
        )
    if expected_path is not None and logical_path != expected_path:
        raise LineageValidationError(
            f"{label}.logical_path must be {expected_path!r}"
        )
    if expected_row_count is not None and row_count != expected_row_count:
        raise LineageValidationError(
            f"{label}.row_count must be {expected_row_count}"
        )
    return record


def _validate_split_object(
    value: object,
    *,
    usage: str,
    label: str,
    expected_path: str | None = None,
) -> dict[str, object]:
    record = _mapping(value, _SPLIT_OBJECT_KEYS, label=label)
    _validate_safe_object(
        {key: record[key] for key in _SAFE_OBJECT_KEYS},
        label=label,
        expected_schema=_MOTION_SCHEMA,
        expected_path=expected_path,
    )
    actual_usage = _exact_string(record["usage"], label=f"{label}.usage")
    if actual_usage != usage:
        raise LineageValidationError(f"{label}.usage must be {usage!r}")
    return record


def _validate_session_usage(value: object, *, label: str) -> dict[str, object]:
    if type(value) is not dict:
        raise TypeError(f"{label} must be an exact mapping")
    if not value:
        raise LineageValidationError(f"{label} must be non-empty")
    allowed = {"train", "val", "test", "qualitative_only"}
    for session_id, usage in value.items():
        _portable_component(session_id, label=f"{label} session_id")
        if type(usage) is not str or usage not in allowed:
            raise LineageValidationError(f"{label}[{session_id!r}] has invalid usage")
    return value


def validate_initial_lineage_state(payload: object) -> dict[str, object]:
    """Validate and return one initial lineage-state object.

    Canonical raw bytes are accepted for consumers that need byte-level
    validation; in-memory producers may pass a plain ``dict``.
    """

    if type(payload) is bytes:
        state = _parse_canonical_json(payload, label="initial lineage state")
    elif type(payload) is dict:
        state = payload
    else:
        raise TypeError("initial lineage state must be a mapping or canonical bytes")

    expected_keys = {
        "allowed_next_states",
        "artifact_kind",
        "data_equivalence",
        "data_manifest_sha256",
        "initial_state",
        "legacy_checkpoint_input_provenance",
        "legacy_inventory_lock_sha256",
        "pack_comparison",
        "schema_version",
        "selection_pack_view",
        "split_manifest_sha256",
    }
    _mapping(state, expected_keys, label="initial lineage state")
    if (
        _exact_string(state["artifact_kind"], label="artifact_kind")
        != "idsafe_initial_lineage_state"
    ):
        raise LineageValidationError("initial lineage artifact_kind mismatch")
    if _exact_int(state["schema_version"], label="schema_version") != 1:
        raise LineageValidationError("initial lineage schema_version must be 1")
    initial_state = _exact_string(state["initial_state"], label="initial_state")
    if initial_state not in INITIAL_STATES:
        raise LineageValidationError("initial_state is not a frozen initial state")
    allowed_next = state["allowed_next_states"]
    if type(allowed_next) is not list or len(allowed_next) != 1:
        raise LineageValidationError(
            "allowed_next_states must contain only candidate_trained_selection_required"
        )
    if (
        _exact_string(allowed_next[0], label="allowed_next_states[0]")
        != INITIAL_NEXT_STATE
    ):
        raise LineageValidationError(
            "allowed_next_states must contain only candidate_trained_selection_required"
        )

    _validate_safe_object(
        state["pack_comparison"],
        label="pack_comparison",
        expected_schema="idsafe_pack_comparison_v1",
        expected_path="pack_comparison/pack_comparison.json",
        expected_row_count=1,
    )
    _validate_safe_object(
        state["selection_pack_view"],
        label="selection_pack_view",
        expected_schema="val_only_selection_view_v1",
        expected_path="pack_comparison/selection_pack_view.json",
        expected_row_count=1,
    )
    for field in (
        "legacy_inventory_lock_sha256",
        "data_manifest_sha256",
        "split_manifest_sha256",
    ):
        _sha256(state[field], label=field)
    equivalent = _exact_bool(state["data_equivalence"], label="data_equivalence")
    if (
        _exact_string(
            state["legacy_checkpoint_input_provenance"],
            label="legacy_checkpoint_input_provenance",
        )
        != "legacy_unbound"
    ):
        raise LineageValidationError(
            "legacy_checkpoint_input_provenance must be 'legacy_unbound'"
        )
    expected_state = (
        "equivalent_unbound_retrain_required"
        if equivalent
        else "data_changed_retrain_required"
    )
    if initial_state != expected_state:
        raise LineageValidationError(
            "initial_state does not match the data_equivalence decision"
        )
    return state


def validate_transition(from_state: object, to_state: object) -> dict[str, str]:
    """Validate one real transition; absence/genesis is never a transition."""

    source = _exact_string(from_state, label="from_state")
    target = _exact_string(to_state, label="to_state")
    if (source, target) not in ALLOWED_TRANSITIONS:
        raise LineageValidationError(
            f"forbidden idsafe lineage transition: {source!r} -> {target!r}"
        )
    return {"from_state": source, "to_state": target}


def _validate_identity(value: object, *, legacy: bool) -> dict[str, object]:
    expected_keys = {"merged_samples", "session_usage", "splits"}
    if legacy:
        expected_keys.add("legacy_checkpoint_input_provenance")
    identity = _mapping(
        value,
        expected_keys,
        label="legacy identity" if legacy else "idsafe identity",
    )
    label = "legacy" if legacy else "idsafe"
    _validate_safe_object(
        identity["merged_samples"],
        label=f"{label}.merged_samples",
        expected_schema=_MOTION_SCHEMA,
    )
    splits = _mapping(
        identity["splits"],
        {"train", "val", "test"},
        label=f"{label}.splits",
    )
    for usage in ("train", "val", "test"):
        _validate_split_object(
            splits[usage],
            usage=usage,
            label=f"{label}.splits.{usage}",
        )
    _validate_session_usage(identity["session_usage"], label=f"{label}.session_usage")
    if legacy:
        provenance = _exact_string(
            identity["legacy_checkpoint_input_provenance"],
            label="legacy_checkpoint_input_provenance",
        )
        if provenance != "legacy_unbound":
            raise LineageValidationError(
                "legacy checkpoint input provenance must be 'legacy_unbound'"
            )
    return identity


def _byte_identity(record: object) -> tuple[str, int]:
    assert type(record) is dict  # validated before this internal projection
    return record["sha256"], record["size_bytes"]  # type: ignore[return-value]


def classify_initial_lineage(
    legacy_identity: object,
    idsafe_identity: object,
) -> str:
    """Classify initial lineage from bytes and session usage, never counts."""

    legacy = _validate_identity(legacy_identity, legacy=True)
    idsafe = _validate_identity(idsafe_identity, legacy=False)
    legacy_splits = legacy["splits"]
    idsafe_splits = idsafe["splits"]
    assert type(legacy_splits) is dict and type(idsafe_splits) is dict

    equal = _byte_identity(legacy["merged_samples"]) == _byte_identity(
        idsafe["merged_samples"]
    )
    for usage in ("train", "val", "test"):
        equal = equal and _byte_identity(legacy_splits[usage]) == _byte_identity(
            idsafe_splits[usage]
        )
    equal = equal and legacy["session_usage"] == idsafe["session_usage"]
    return (
        "equivalent_unbound_retrain_required"
        if equal
        else "data_changed_retrain_required"
    )


def _validate_control_record(value: object) -> dict[str, object]:
    expected_keys = {
        "artifact_kind",
        "comparison_config",
        "data_manifest",
        "initial_lineage_state",
        "legacy_inventory_lock",
        "pack_comparison",
        "schema_version",
        "selection_pack_view",
        "split_manifest",
        "status",
    }
    control = _mapping(value, expected_keys, label="comparison control record")
    if (
        _exact_string(control["artifact_kind"], label="control.artifact_kind")
        != "idsafe_pack_comparison_control_record"
    ):
        raise LineageValidationError("comparison control artifact_kind mismatch")
    if _exact_int(control["schema_version"], label="control.schema_version") != 1:
        raise LineageValidationError("comparison control schema_version must be 1")
    if _exact_string(control["status"], label="control.status") != "pass":
        raise LineageValidationError("comparison control status must be 'pass'")
    for field, schema in _CONTROL_RECORD_SCHEMAS.items():
        _validate_safe_object(
            control[field],
            label=f"control.{field}",
            expected_schema=schema,
            expected_path=_CONTROL_RECORD_PATHS.get(field),
            expected_row_count=1,
        )
    return control


def _forbidden_view_token(value: str) -> bool:
    camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1-\2", value)
    tokens = [
        token
        for token in re.split(
            r"[^a-z0-9]+", camel_split.lower().replace("_", "-")
        )
        if token
    ]
    compact = "".join(tokens)
    return any(token.startswith("test") for token in tokens) or compact.startswith(
        "test"
    )


def _reject_view_leakage(value: object, *, trail: str = "view") -> None:
    runtime_keys = {
        "command",
        "completed_at_utc",
        "git_dirty",
        "git_revision",
        "host",
        "hostname",
        "physical_path",
        "run_id",
        "runtime",
        "staging_path",
        "started_at_utc",
        "timestamp",
    }
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise LineageValidationError(f"{trail} contains a non-string key")
            lowered = key.lower()
            if (
                _forbidden_view_token(key)
                or lowered in runtime_keys
                or lowered == "selection_pack_view_sha256"
                or "self_hash" in lowered
            ):
                raise LineageValidationError(f"forbidden val-view field: {trail}.{key}")
            _reject_view_leakage(child, trail=f"{trail}.{key}")
    elif type(value) is list:
        for index, child in enumerate(value):
            _reject_view_leakage(child, trail=f"{trail}[{index}]")
    elif type(value) is str and _forbidden_view_token(value):
        raise LineageValidationError(f"forbidden test marker in {trail}")


def _sorted_unique_strings(value: object, *, label: str) -> list[str]:
    if type(value) is not list:
        raise TypeError(f"{label} must be an exact list")
    strings = [_exact_string(item, label=f"{label}[]") for item in value]
    if strings != sorted(set(strings)):
        raise LineageValidationError(f"{label} must be sorted and unique")
    return strings


def _unique_strings(value: object, *, label: str) -> list[str]:
    if type(value) is not list:
        raise TypeError(f"{label} must be an exact list")
    strings = [_exact_string(item, label=f"{label}[]") for item in value]
    if len(strings) != len(set(strings)):
        raise LineageValidationError(f"{label} must be unique")
    return strings


def _count_mapping(
    value: object,
    *,
    label: str,
    numeric_keys: bool = False,
) -> dict[str, object]:
    if type(value) is not dict:
        raise TypeError(f"{label} must be an exact mapping")
    for key, count in value.items():
        _exact_string(key, label=f"{label} key")
        if numeric_keys and (not key.isascii() or not key.isdigit()):
            raise LineageValidationError(f"{label} keys must be decimal integer strings")
        _exact_int(count, label=f"{label}[{key!r}]")
    return value


def _same_file_identity(
    left: dict[str, object],
    right: dict[str, object],
) -> bool:
    return all(
        left[field] == right[field]
        for field in ("sha256", "size_bytes", "row_count", "schema")
    )


def _require_raw_binding(
    raw: bytes,
    record: object,
    *,
    label: str,
    expected_schema: str,
) -> dict[str, object]:
    safe = _validate_safe_object(
        record,
        label=f"{label} record",
        expected_schema=expected_schema,
        expected_row_count=1,
    )
    if safe["sha256"] != hashlib.sha256(raw).hexdigest():
        raise LineageValidationError(f"{label} authority SHA-256 mismatch")
    if safe["size_bytes"] != len(raw):
        raise LineageValidationError(f"{label} authority size mismatch")
    return safe


def _validate_partition_summary(
    value: object,
    *,
    label: str,
) -> dict[str, object]:
    summary = _mapping(
        value,
        {
            "class_counts",
            "future_length_counts",
            "history_length_counts",
            "row_count",
            "session_count",
            "session_ids",
        },
        label=label,
    )
    row_count = _exact_int(summary["row_count"], label=f"{label}.row_count")
    session_count = _exact_int(
        summary["session_count"], label=f"{label}.session_count"
    )
    session_ids = _sorted_unique_strings(
        summary["session_ids"], label=f"{label}.session_ids"
    )
    if session_count != len(session_ids):
        raise LineageValidationError(f"{label} session_count mismatch")
    class_counts = _count_mapping(
        summary["class_counts"], label=f"{label}.class_counts"
    )
    history_counts = _count_mapping(
        summary["history_length_counts"],
        label=f"{label}.history_length_counts",
        numeric_keys=True,
    )
    future_counts = _count_mapping(
        summary["future_length_counts"],
        label=f"{label}.future_length_counts",
        numeric_keys=True,
    )
    if any(
        sum(mapping.values()) != row_count
        for mapping in (class_counts, history_counts, future_counts)
    ):
        raise LineageValidationError(f"{label} counts do not close to row_count")
    return summary


def _validate_data_manifest_authority(
    payload: object,
) -> tuple[dict[str, object], list[dict[str, object]], dict[str, dict[str, object]]]:
    manifest = _mapping(
        payload,
        {
            "clips",
            "include_qualitative",
            "logical_root",
            "merged_samples",
            "name",
            "recipe",
            "schema_version",
            "source_pack",
            "tracker_contract",
            "tracker_type",
            "usage_counts",
        },
        label="data manifest authority",
    )
    if _exact_int(manifest["schema_version"], label="data manifest schema_version") != 2:
        raise LineageValidationError("data manifest schema_version must be 2")
    logical_root = _exact_string(
        manifest["logical_root"], label="data manifest logical_root"
    )
    if _exact_string(manifest["name"], label="data manifest name") != logical_root:
        raise LineageValidationError("data manifest name/logical_root mismatch")
    if _exact_string(manifest["tracker_type"], label="data manifest tracker_type") != "byte_track":
        raise LineageValidationError("data manifest tracker_type must be byte_track")
    _exact_bool(
        manifest["include_qualitative"], label="data manifest include_qualitative"
    )
    if type(manifest["tracker_contract"]) is not dict:
        raise TypeError("data manifest tracker_contract must be an exact mapping")
    _validate_safe_object(
        manifest["recipe"],
        label="data manifest recipe",
        expected_schema="derived_pack_recipe_yaml_v1",
        expected_row_count=1,
    )
    source_pack = _mapping(
        manifest["source_pack"], {"config", "name"}, label="data manifest source_pack"
    )
    _exact_string(source_pack["name"], label="data manifest source_pack.name")
    _validate_safe_object(
        source_pack["config"],
        label="data manifest source_pack.config",
        expected_schema="source_pack_config_yaml_v1",
        expected_row_count=1,
    )
    _validate_safe_object(
        manifest["merged_samples"],
        label="data manifest merged_samples",
        expected_schema=_MOTION_SCHEMA,
        expected_path="merged_motion_samples.jsonl",
    )

    roles = {"train", "val", "test", "qualitative_only"}
    usage_counts = _mapping(
        manifest["usage_counts"], roles, label="data manifest usage_counts"
    )
    for role in roles:
        _exact_int(usage_counts[role], label=f"data manifest usage_counts.{role}")
    clips_value = manifest["clips"]
    if type(clips_value) is not list or not clips_value:
        raise LineageValidationError("data manifest clips must be a non-empty exact list")
    clips: list[dict[str, object]] = []
    by_session: dict[str, dict[str, object]] = {}
    observed_counts = {role: 0 for role in roles}
    for index, value in enumerate(clips_value):
        label = f"data manifest clips[{index}]"
        clip = _mapping(
            value,
            {
                "frames",
                "id",
                "motion_samples",
                "parameters",
                "scene_tags",
                "session_id",
                "source_frames",
                "status",
                "track_diagnostics",
                "tracker_contract",
                "usage",
            },
            label=label,
        )
        session_id = _portable_component(clip["session_id"], label=f"{label}.session_id")
        if _portable_component(clip["id"], label=f"{label}.id") != session_id:
            raise LineageValidationError(f"{label} id/session_id mismatch")
        if session_id in by_session:
            raise LineageValidationError("data manifest contains duplicate sessions")
        usage = _exact_string(clip["usage"], label=f"{label}.usage")
        if usage not in roles:
            raise LineageValidationError(f"{label}.usage is invalid")
        scene_tags = _unique_strings(clip["scene_tags"], label=f"{label}.scene_tags")
        for tag in scene_tags:
            _portable_component(tag, label=f"{label}.scene_tags[]")
        if type(clip["tracker_contract"]) is not dict or clip["tracker_contract"] != manifest["tracker_contract"]:
            raise LineageValidationError(f"{label}.tracker_contract mismatch")
        parameters = clip["parameters"]
        if type(parameters) is not dict:
            raise TypeError(f"{label}.parameters must be an exact mapping")
        if not {"future_steps", "history_size"}.issubset(parameters):
            raise LineageValidationError(
                f"{label}.parameters is missing history/future contract fields"
            )
        _exact_int(parameters["history_size"], label=f"{label}.parameters.history_size", minimum=1)
        _exact_int(parameters["future_steps"], label=f"{label}.parameters.future_steps", minimum=1)
        _validate_safe_object(
            clip["source_frames"],
            label=f"{label}.source_frames",
            expected_schema="frame_detections_jsonl_v1",
            expected_path=f"clips/{session_id}/frames.jsonl",
        )
        _validate_safe_object(
            clip["frames"],
            label=f"{label}.frames",
            expected_schema="frame_detections_jsonl_v1",
            expected_path=f"clips/{session_id}/frames.jsonl",
        )
        _validate_safe_object(
            clip["motion_samples"],
            label=f"{label}.motion_samples",
            expected_schema=_MOTION_SCHEMA,
            expected_path=f"clips/{session_id}/motion_samples.jsonl",
        )
        _validate_safe_object(
            clip["track_diagnostics"],
            label=f"{label}.track_diagnostics",
            expected_schema="track_diagnostics_json_v1",
            expected_path=f"clips/{session_id}/track_diagnostics.json",
            expected_row_count=1,
        )
        if _exact_string(clip["status"], label=f"{label}.status") != "derived_from_frozen_frames":
            raise LineageValidationError(f"{label}.status mismatch")
        observed_counts[usage] += 1
        clips.append(clip)
        by_session[session_id] = clip
    if usage_counts != observed_counts:
        raise LineageValidationError("data manifest usage_counts mismatch")
    return manifest, clips, by_session


def _validate_split_manifest_authority(
    payload: object,
    *,
    data_manifest: dict[str, object],
    data_manifest_record: dict[str, object],
    data_clips: list[dict[str, object]],
    data_by_session: dict[str, dict[str, object]],
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    split = _mapping(
        payload,
        {
            "artifact_kind",
            "count_closure",
            "data_manifest",
            "include_qualitative",
            "logical_root",
            "outputs",
            "pack_config",
            "schema_version",
            "sessions",
            "source_merged",
        },
        label="split manifest authority",
    )
    if (
        _exact_string(split["artifact_kind"], label="split manifest artifact_kind")
        != "idsafe_motion_samples_split_manifest"
    ):
        raise LineageValidationError("split manifest artifact_kind mismatch")
    if _exact_int(split["schema_version"], label="split manifest schema_version") != 1:
        raise LineageValidationError("split manifest schema_version must be 1")
    if _exact_string(split["logical_root"], label="split manifest logical_root") != data_manifest["logical_root"]:
        raise LineageValidationError("split/data logical_root mismatch")
    if _exact_bool(split["include_qualitative"], label="split include_qualitative") != data_manifest["include_qualitative"]:
        raise LineageValidationError("split/data include_qualitative mismatch")
    embedded_data = _validate_safe_object(
        split["data_manifest"],
        label="split manifest data_manifest",
        expected_schema="idsafe_motion_pack_manifest_v2",
        expected_path="manifest.json",
        expected_row_count=1,
    )
    if not _same_file_identity(embedded_data, data_manifest_record):
        raise LineageValidationError("split manifest data authority mismatch")
    if split["pack_config"] != data_manifest["source_pack"]["config"]:
        raise LineageValidationError("split manifest pack_config mismatch")
    if split["source_merged"] != data_manifest["merged_samples"]:
        raise LineageValidationError("split manifest source_merged mismatch")

    outputs = _mapping(
        split["outputs"], {"train", "val", "test"}, label="split manifest outputs"
    )
    for usage in ("train", "val", "test"):
        _validate_split_object(
            outputs[usage],
            usage=usage,
            label=f"split manifest outputs.{usage}",
            expected_path=f"splits/motion_samples_{usage}.jsonl",
        )
    sessions_value = split["sessions"]
    if type(sessions_value) is not list:
        raise TypeError("split manifest sessions must be an exact list")
    expected_order = [clip["session_id"] for clip in data_clips]
    observed_order: list[str] = []
    role_rows = {"train": 0, "val": 0, "test": 0}
    excluded_rows = 0
    for index, value in enumerate(sessions_value):
        label = f"split manifest sessions[{index}]"
        session = _mapping(
            value,
            {
                "excluded_row_count",
                "input_row_count",
                "session_id",
                "source_motion_samples",
                "usage",
            },
            label=label,
        )
        session_id = _portable_component(session["session_id"], label=f"{label}.session_id")
        if session_id not in data_by_session:
            raise LineageValidationError(f"{label} is absent from data manifest")
        clip = data_by_session[session_id]
        usage = _exact_string(session["usage"], label=f"{label}.usage")
        if usage != clip["usage"] or session["source_motion_samples"] != clip["motion_samples"]:
            raise LineageValidationError(f"{label} disagrees with data manifest")
        input_rows = _exact_int(session["input_row_count"], label=f"{label}.input_row_count")
        excluded = _exact_int(
            session["excluded_row_count"], label=f"{label}.excluded_row_count"
        )
        declared_rows = clip["motion_samples"]["row_count"]
        expected_input = (
            declared_rows
            if usage != "qualitative_only" or data_manifest["include_qualitative"]
            else 0
        )
        if input_rows != expected_input:
            raise LineageValidationError(f"{label} input row count mismatch")
        expected_excluded = input_rows if usage == "qualitative_only" else 0
        if excluded != expected_excluded:
            raise LineageValidationError(f"{label} excluded row count mismatch")
        if usage in role_rows:
            role_rows[usage] += input_rows
        excluded_rows += excluded
        observed_order.append(session_id)
    if observed_order != expected_order:
        raise LineageValidationError("split sessions do not match data manifest order")
    for usage, expected_rows in role_rows.items():
        if outputs[usage]["row_count"] != expected_rows:
            raise LineageValidationError(f"split {usage} output row count mismatch")
    closure = _mapping(
        split["count_closure"],
        {
            "excluded_row_count",
            "merged_row_count",
            "test_row_count",
            "train_row_count",
            "val_row_count",
        },
        label="split manifest count_closure",
    )
    expected_closure = {
        "merged_row_count": data_manifest["merged_samples"]["row_count"],
        "train_row_count": role_rows["train"],
        "val_row_count": role_rows["val"],
        "test_row_count": role_rows["test"],
        "excluded_row_count": excluded_rows,
    }
    for field, value in closure.items():
        _exact_int(value, label=f"split manifest count_closure.{field}")
    if closure != expected_closure:
        raise LineageValidationError("split manifest count closure mismatch")
    return split, outputs


def _validate_pack_comparison_authority(
    payload: object,
    *,
    control: dict[str, object],
    data_manifest: dict[str, object],
    data_clips: list[dict[str, object]],
    split_manifest: dict[str, object],
    split_outputs: dict[str, dict[str, object]],
) -> dict[str, object]:
    comparison = _mapping(
        payload,
        {
            "artifact_kind",
            "byte_equivalence",
            "comparison_config",
            "idsafe",
            "legacy",
            "legacy_inventory_lock",
            "schema_version",
            "test_policy",
            "train_val_statistics",
        },
        label="pack comparison authority",
    )
    if (
        _exact_string(comparison["artifact_kind"], label="comparison artifact_kind")
        != "idsafe_pack_comparison"
    ):
        raise LineageValidationError("comparison artifact_kind mismatch")
    if _exact_int(comparison["schema_version"], label="comparison schema_version") != 1:
        raise LineageValidationError("comparison schema_version must be 1")
    _validate_safe_object(
        comparison["comparison_config"],
        label="comparison comparison_config",
        expected_schema="idsafe_pack_comparison_config_yaml_v1",
        expected_path="configs/idsafe_pack_comparison.yaml",
        expected_row_count=1,
    )
    _validate_safe_object(
        comparison["legacy_inventory_lock"],
        label="comparison legacy_inventory_lock",
        expected_schema="idsafe_legacy_inventory_lock_yaml_v1",
        expected_path="configs/idsafe_legacy_inventory_lock.yaml",
        expected_row_count=1,
    )
    if comparison["comparison_config"] != control["comparison_config"]:
        raise LineageValidationError("comparison config authority mismatch")
    if comparison["legacy_inventory_lock"] != control["legacy_inventory_lock"]:
        raise LineageValidationError("comparison legacy lock authority mismatch")
    _mapping(
        comparison["legacy"],
        {
            "frozen_frames",
            "legacy_checkpoint_input_provenance",
            "logical_root",
            "merged_samples",
            "pack_manifest",
            "recipe",
            "session_usage",
            "source_config",
            "split_manifest",
            "splits",
            "tracker_projection",
        },
        label="comparison legacy",
    )
    idsafe = _mapping(
        comparison["idsafe"],
        {
            "data_manifest",
            "logical_root",
            "merged_samples",
            "recipe",
            "session_usage",
            "source_config",
            "source_frames",
            "split_manifest",
            "splits",
            "tracker_contract",
        },
        label="comparison idsafe",
    )
    if _exact_string(idsafe["logical_root"], label="comparison idsafe.logical_root") != data_manifest["logical_root"]:
        raise LineageValidationError("comparison/data logical_root mismatch")
    if idsafe["source_config"] != data_manifest["source_pack"]["config"]:
        raise LineageValidationError("comparison/data source_config mismatch")
    if idsafe["recipe"] != data_manifest["recipe"]:
        raise LineageValidationError("comparison/data recipe mismatch")
    if idsafe["data_manifest"] != control["data_manifest"]:
        raise LineageValidationError("comparison data-manifest record mismatch")
    if idsafe["merged_samples"] != data_manifest["merged_samples"]:
        raise LineageValidationError("comparison/data merged-samples mismatch")
    if idsafe["split_manifest"] != control["split_manifest"]:
        raise LineageValidationError("comparison split-manifest record mismatch")
    idsafe_splits = _mapping(
        idsafe["splits"], {"train", "val", "test"}, label="comparison idsafe.splits"
    )
    if idsafe_splits != split_outputs:
        raise LineageValidationError("comparison/split output records mismatch")
    expected_usage = {
        clip["session_id"]: clip["usage"] for clip in data_clips
    }
    _validate_session_usage(idsafe["session_usage"], label="comparison idsafe.session_usage")
    if idsafe["session_usage"] != expected_usage:
        raise LineageValidationError("comparison/data session usage mismatch")
    if type(idsafe["source_frames"]) is not list:
        raise TypeError("comparison idsafe.source_frames must be an exact list")
    if type(idsafe["tracker_contract"]) is not dict or idsafe["tracker_contract"] != data_manifest["tracker_contract"]:
        raise LineageValidationError("comparison/data tracker contract mismatch")

    equivalence = _mapping(
        comparison["byte_equivalence"],
        {
            "all_data_bytes_and_sessions_equal",
            "merged_bytes_equal",
            "session_usage_equal",
            "test_bytes_equal",
            "train_bytes_equal",
            "val_bytes_equal",
        },
        label="comparison byte_equivalence",
    )
    component_flags = [
        _exact_bool(equivalence[field], label=f"comparison byte_equivalence.{field}")
        for field in (
            "merged_bytes_equal",
            "train_bytes_equal",
            "val_bytes_equal",
            "test_bytes_equal",
            "session_usage_equal",
        )
    ]
    all_equal = _exact_bool(
        equivalence["all_data_bytes_and_sessions_equal"],
        label="comparison byte_equivalence.all_data_bytes_and_sessions_equal",
    )
    if all_equal != all(component_flags):
        raise LineageValidationError("comparison byte-equivalence conjunction mismatch")

    statistics = _mapping(
        comparison["train_val_statistics"],
        {"idsafe", "legacy"},
        label="comparison train_val_statistics",
    )
    for generation in ("legacy", "idsafe"):
        partitions = _mapping(
            statistics[generation],
            {"train", "val"},
            label=f"comparison train_val_statistics.{generation}",
        )
        for usage in ("train", "val"):
            _validate_partition_summary(
                partitions[usage],
                label=f"comparison train_val_statistics.{generation}.{usage}",
            )
    test_policy = _mapping(
        comparison["test_policy"],
        {
            "mode",
            "new_row_count_authority",
            "old_row_count_authority",
            "rows_decoded",
        },
        label="comparison test_policy",
    )
    expected_policy = {
        "mode": "bounded_binary_structural_only",
        "old_row_count_authority": "legacy_inventory_lock.objects.splits.test.row_count",
        "new_row_count_authority": "data_manifest.clips[].motion_samples.row_count",
    }
    for field, expected in expected_policy.items():
        if _exact_string(test_policy[field], label=f"comparison test_policy.{field}") != expected:
            raise LineageValidationError(f"comparison test_policy.{field} mismatch")
    if _exact_bool(test_policy["rows_decoded"], label="comparison test_policy.rows_decoded"):
        raise LineageValidationError("comparison test rows must remain undecoded")
    if split_manifest["outputs"] != idsafe_splits:
        raise LineageValidationError("comparison/split authority mismatch")
    return comparison


def validate_selection_pack_view(
    raw: bytes,
    control_record: object,
    *,
    pack_comparison_raw: bytes,
    data_manifest_raw: bytes,
    split_manifest_raw: bytes,
) -> dict[str, object]:
    """Validate canonical val-only selection evidence and its external digest."""

    view = _parse_canonical_json(raw, label="selection pack view")
    comparison_payload = _parse_canonical_json(
        pack_comparison_raw, label="pack comparison authority"
    )
    data_manifest_payload = _parse_canonical_json(
        data_manifest_raw, label="data manifest authority"
    )
    split_manifest_payload = _parse_canonical_json(
        split_manifest_raw, label="split manifest authority"
    )
    control = _validate_control_record(control_record)

    _require_raw_binding(
        pack_comparison_raw,
        control["pack_comparison"],
        label="pack comparison",
        expected_schema="idsafe_pack_comparison_v1",
    )
    data_manifest_record = _require_raw_binding(
        data_manifest_raw,
        control["data_manifest"],
        label="data manifest",
        expected_schema="idsafe_motion_pack_manifest_v2",
    )
    _require_raw_binding(
        split_manifest_raw,
        control["split_manifest"],
        label="split manifest",
        expected_schema="idsafe_motion_samples_split_manifest_v1",
    )
    data_authority, data_clips, data_by_session = _validate_data_manifest_authority(
        data_manifest_payload
    )
    split_authority, split_outputs = _validate_split_manifest_authority(
        split_manifest_payload,
        data_manifest=data_authority,
        data_manifest_record=data_manifest_record,
        data_clips=data_clips,
        data_by_session=data_by_session,
    )
    comparison_authority = _validate_pack_comparison_authority(
        comparison_payload,
        control=control,
        data_manifest=data_authority,
        data_clips=data_clips,
        split_manifest=split_authority,
        split_outputs=split_outputs,
    )

    view_record = control["selection_pack_view"]
    assert type(view_record) is dict
    if view_record["sha256"] != hashlib.sha256(raw).hexdigest():
        raise LineageValidationError("selection view SHA-256 does not match control record")
    if view_record["size_bytes"] != len(raw):
        raise LineageValidationError("selection view size does not match control record")

    expected_keys = {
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
    _mapping(view, expected_keys, label="selection pack view")
    if (
        _exact_string(view["artifact_kind"], label="view.artifact_kind")
        != "val_only_selection_view"
    ):
        raise LineageValidationError("selection view artifact_kind mismatch")
    if _exact_int(view["schema_version"], label="view.schema_version") != 1:
        raise LineageValidationError("selection view schema_version must be 1")

    full_comparison = _validate_safe_object(
        view["full_comparison"],
        label="view.full_comparison",
        expected_schema="idsafe_pack_comparison_v1",
        expected_path="pack_comparison/pack_comparison.json",
        expected_row_count=1,
    )
    data_manifest = _validate_safe_object(
        view["data_manifest"],
        label="view.data_manifest",
        expected_schema="idsafe_motion_pack_manifest_v2",
        expected_row_count=1,
    )
    split_manifest = _validate_safe_object(
        view["split_manifest"],
        label="view.split_manifest",
        expected_schema="idsafe_motion_samples_split_manifest_v1",
        expected_row_count=1,
    )
    for actual, expected, label in (
        (full_comparison, control["pack_comparison"], "full comparison"),
        (data_manifest, control["data_manifest"], "data manifest"),
        (split_manifest, control["split_manifest"], "split manifest"),
    ):
        if actual != expected:
            raise LineageValidationError(
                f"selection view {label} record does not match control record"
            )

    val_split = _validate_split_object(
        view["val_split"],
        usage="val",
        label="view.val_split",
        expected_path="splits/motion_samples_val.jsonl",
    )
    sessions_value = view["val_sessions"]
    if type(sessions_value) is not list or not sessions_value:
        raise LineageValidationError("view.val_sessions must be a non-empty exact list")
    session_ids: list[str] = []
    total_session_rows = 0
    expected_scene_membership: dict[str, list[str]] = {}
    for index, item in enumerate(sessions_value):
        session = _mapping(
            item,
            {"scene_tags", "session_id", "source_motion_samples"},
            label=f"view.val_sessions[{index}]",
        )
        session_id = _portable_component(
            session["session_id"],
            label=f"view.val_sessions[{index}].session_id",
        )
        scene_tags = _unique_strings(
            session["scene_tags"],
            label=f"view.val_sessions[{index}].scene_tags",
        )
        for tag in scene_tags:
            _portable_component(tag, label=f"view.val_sessions[{index}].scene_tags[]")
            expected_scene_membership.setdefault(tag, []).append(session_id)
        source = _validate_safe_object(
            session["source_motion_samples"],
            label=f"view.val_sessions[{index}].source_motion_samples",
            expected_schema=_MOTION_SCHEMA,
            expected_path=f"clips/{session_id}/motion_samples.jsonl",
        )
        total_session_rows += source["row_count"]  # type: ignore[operator]
        session_ids.append(session_id)
    if session_ids != sorted(set(session_ids)):
        raise LineageValidationError("view.val_sessions must be sorted and unique")
    expected_membership_sha = hashlib.sha256(
        _canonical_json_bytes(sessions_value)
    ).hexdigest()
    if _sha256(
        view["val_session_membership_sha256"],
        label="view.val_session_membership_sha256",
    ) != expected_membership_sha:
        raise LineageValidationError("val session membership SHA-256 mismatch")

    summary = _validate_partition_summary(view["val_summary"], label="view.val_summary")
    row_count = summary["row_count"]
    summary_session_ids = summary["session_ids"]
    class_counts = summary["class_counts"]
    if summary_session_ids != session_ids:
        raise LineageValidationError("val summary session membership mismatch")
    if row_count != val_split["row_count"] or row_count != total_session_rows:
        raise LineageValidationError("val row-count authority mismatch")

    class_membership = _sorted_unique_strings(
        view["val_class_membership"], label="view.val_class_membership"
    )
    if class_membership != sorted(class_counts):
        raise LineageValidationError("val class membership does not match class counts")

    scene_membership = view["val_scene_membership"]
    if type(scene_membership) is not dict:
        raise TypeError("view.val_scene_membership must be an exact mapping")
    normalized_scene_membership: dict[str, list[str]] = {}
    for tag, members in scene_membership.items():
        _portable_component(tag, label="view.val_scene_membership key")
        normalized_scene_membership[tag] = _sorted_unique_strings(
            members, label=f"view.val_scene_membership[{tag!r}]"
        )
    expected_scene_membership = {
        tag: sorted(members) for tag, members in sorted(expected_scene_membership.items())
    }
    if normalized_scene_membership != expected_scene_membership:
        raise LineageValidationError("val scene membership does not match val sessions")

    _reject_view_leakage(view)

    authority_val_sessions = sorted(
        [
            {
                "session_id": clip["session_id"],
                "scene_tags": clip["scene_tags"],
                "source_motion_samples": clip["motion_samples"],
            }
            for clip in data_clips
            if clip["usage"] == "val"
        ],
        key=lambda item: item["session_id"],
    )
    if val_split != split_outputs["val"]:
        raise LineageValidationError("view val split disagrees with split authority")
    if sessions_value != authority_val_sessions:
        raise LineageValidationError("view val sessions disagree with data manifest authority")
    comparison_val_summary = comparison_authority["train_val_statistics"]["idsafe"]["val"]
    if summary != comparison_val_summary:
        raise LineageValidationError("view val summary disagrees with comparison authority")
    return view


__all__ = [
    "ALLOWED_TRANSITIONS",
    "INITIAL_NEXT_STATE",
    "INITIAL_STATES",
    "LineageValidationError",
    "classify_initial_lineage",
    "validate_initial_lineage_state",
    "validate_selection_pack_view",
    "validate_transition",
]
