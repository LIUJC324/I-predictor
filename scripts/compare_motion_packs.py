#!/usr/bin/env python3
"""Materialize immutable idsafe-vs-legacy data evidence without observing test rows."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import stat
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction.idsafe_lineage import (
    classify_initial_lineage,
    validate_initial_lineage_state,
    validate_selection_pack_view,
)


_CHUNK = 1024 * 1024
_MAX_METADATA = 32 * 1024 * 1024
_MAX_BINARY = 512 * 1024 * 1024
_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_RUN_MODES = frozenset({"standalone_pretraining", "selection_staging", "authority_parent"})
_USAGES = frozenset({"train", "val", "test", "qualitative_only"})
_WINDOWS_RESERVED = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

_SAFE_KEYS = frozenset({"logical_path", "sha256", "size_bytes", "row_count", "schema"})
_SPLIT_KEYS = _SAFE_KEYS | {"usage"}
_CONFIG_KEYS = frozenset(
    {
        "artifact_kind",
        "schema_version",
        "legacy_inventory_lock",
        "idsafe_recipe",
        "idsafe_data_manifest",
        "idsafe_split_manifest",
        "expected_legacy_logical_root",
        "expected_idsafe_logical_root",
        "legacy_checkpoint_input_provenance",
    }
)
_LOCK_KEYS = frozenset(
    {
        "artifact_kind",
        "schema_version",
        "logical_root",
        "objects",
        "frozen_frames",
        "session_usage",
        "tracker_projection",
        "legacy_checkpoint_input_provenance",
    }
)
_MANIFEST_KEYS = frozenset(
    {
        "schema_version",
        "logical_root",
        "name",
        "recipe",
        "tracker_type",
        "tracker_contract",
        "source_pack",
        "include_qualitative",
        "usage_counts",
        "clips",
        "merged_samples",
    }
)
_CLIP_KEYS = frozenset(
    {
        "id",
        "session_id",
        "usage",
        "scene_tags",
        "source_frames",
        "tracker_contract",
        "parameters",
        "frames",
        "motion_samples",
        "track_diagnostics",
        "status",
    }
)
_FORMAL_SPLIT_KEYS = frozenset(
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
    }
)
_COMPARISON_KEYS = frozenset(
    {
        "artifact_kind",
        "schema_version",
        "comparison_config",
        "legacy_inventory_lock",
        "legacy",
        "idsafe",
        "byte_equivalence",
        "train_val_statistics",
        "test_policy",
    }
)
_SUMMARY_KEYS = frozenset(
    {
        "row_count",
        "session_count",
        "session_ids",
        "class_counts",
        "history_length_counts",
        "future_length_counts",
    }
)
_TRACKER_PROJECTION = {
    "tracker_type": "byte_track",
    "byte_track_frame_rate": 30,
    "byte_track_high_threshold": 0.25,
    "byte_track_low_threshold": 0.10,
    "byte_track_new_track_threshold": 0.25,
    "byte_track_buffer": 30,
    "byte_track_match_threshold": 0.80,
    "byte_track_fuse_score": True,
    "adapter_scope": "legacy_unbound",
    "backend_scope": "legacy_unbound",
    "assignment_scope": "legacy_unbound",
    "instance_scope": "legacy_unbound",
}


def _canonical_json_bytes(value: object) -> bytes:
    _reject_nonfinite(value, label="canonical payload")
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _reject_nonfinite(value: object, *, label: str) -> None:
    if type(value) is float and not math.isfinite(value):
        raise ValueError(f"{label} contains NaN or Infinity")
    if type(value) is list:
        for item in value:
            _reject_nonfinite(item, label=label)
    elif type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError(f"{label} contains a non-string key")
            _reject_nonfinite(item, label=label)


def _same_exact_value(left: object, right: object) -> bool:
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return set(left) == set(right) and all(  # type: ignore[arg-type]
            _same_exact_value(left[key], right[key]) for key in left  # type: ignore[index]
        )
    if type(left) is list:
        return len(left) == len(right) and all(  # type: ignore[arg-type]
            _same_exact_value(a, b) for a, b in zip(left, right, strict=True)  # type: ignore[arg-type]
        )
    return left == right


def _exact_dict(value: object, keys: Iterable[str], *, label: str) -> dict[str, Any]:
    expected = frozenset(keys)
    if type(value) is not dict:
        raise ValueError(f"{label} must be an object")
    if frozenset(value) != expected:
        raise ValueError(
            f"{label} schema keys mismatch: actual={sorted(value)} expected={sorted(expected)}"
        )
    return dict(value)


def _exact_int(value: object, *, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an exact integer >= {minimum}")
    return value


def _portable_component(value: object, *, label: str) -> str:
    if type(value) is not str or not value or "/" in value or "\\" in value or ":" in value:
        raise ValueError(f"{label} must be one portable path component")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value) is None:
        raise ValueError(f"{label} contains non-portable characters")
    if value in {".", ".."} or value.rstrip(" .") != value:
        raise ValueError(f"{label} is not portable")
    if value.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
        raise ValueError(f"{label} uses a reserved device name")
    return value


def _portable_path(value: object, *, label: str) -> str:
    if (
        type(value) is not str
        or not value
        or value != value.strip()
        or "\\" in value
        or ":" in value
    ):
        raise ValueError(f"{label} must be a portable relative path")
    pure = PurePosixPath(value)
    if pure.is_absolute() or str(pure) != value or any(part in {"", ".", ".."} for part in pure.parts):
        raise ValueError(f"{label} must be canonical and relative")
    for index, part in enumerate(pure.parts):
        if (
            any(ord(character) < 32 for character in part)
            or re.search(r'[<>"|?*]', part)
            or part.rstrip(" .") != part
        ):
            raise ValueError(f"{label}[{index}] contains non-portable characters")
        if part.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
            raise ValueError(f"{label}[{index}] uses a reserved device name")
    return value


def _is_link_or_reparse(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _identity(info: os.stat_result) -> tuple[int, int, int]:
    return int(info.st_dev), int(info.st_ino), int(info.st_mode)


def _require_plain_directory(path: Path, *, label: str) -> os.stat_result:
    info = path.lstat()
    if _is_link_or_reparse(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"{label} must be a plain directory: {path}")
    return info


def _require_plain_file(path: Path, *, label: str) -> os.stat_result:
    info = path.lstat()
    if _is_link_or_reparse(info) or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{label} must be a plain file: {path}")
    return info


def _require_plain_chain(root: Path, path: Path, *, file: bool, label: str) -> os.stat_result:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} escaped its authority root") from exc
    _require_plain_directory(root, label=f"{label} authority root")
    current = root
    for part in relative.parts[:-1] if file else relative.parts:
        current = current / part
        _require_plain_directory(current, label=f"{label} ancestor")
    return _require_plain_file(path, label=label) if file else _require_plain_directory(path, label=label)


def _resolve_domain_file(root: Path, logical: object, *, label: str) -> Path:
    token = _portable_path(logical, label=f"{label}.logical_path")
    path = root.absolute().joinpath(*PurePosixPath(token).parts)
    _require_plain_chain(root.absolute(), path, file=True, label=label)
    return path


def _resolve_project_input(logical: object, *, label: str) -> Path:
    return _resolve_domain_file(PROJECT_ROOT, logical, label=f"project input {label}")


def _resolve_idsafe_pack_object(pack_root: Path, logical: object, *, label: str) -> Path:
    return _resolve_domain_file(pack_root, logical, label=f"idsafe pack {label}")


def _resolve_raw_source_object(source_root: Path, logical: object, *, label: str) -> Path:
    return _resolve_domain_file(source_root, logical, label=f"raw source pack {label}")


def _resolve_run_artifact(run_root: Path, logical: object, *, label: str) -> Path:
    token = _portable_path(logical, label=f"{label}.logical_path")
    if not token.startswith("pack_comparison/"):
        raise ValueError(f"{label} must be below pack_comparison/")
    return run_root.joinpath(*PurePosixPath(token).parts)


@dataclass(frozen=True)
class _Binding:
    path: Path
    label: str
    sha256: str
    size_bytes: int
    identity: tuple[int, int, int]
    max_bytes: int


@dataclass(frozen=True)
class _Snapshot:
    binding: _Binding
    raw: bytes | None


class _InputLedger:
    def __init__(self) -> None:
        self._bindings: dict[Path, _Binding] = {}

    def capture(
        self,
        path: Path,
        *,
        label: str,
        load: bool,
        max_bytes: int = _MAX_BINARY,
    ) -> _Snapshot:
        snapshot = _snapshot_file(path, label=label, load=load, max_bytes=max_bytes)
        prior = self._bindings.get(path.absolute())
        if prior is not None:
            if (
                prior.sha256,
                prior.size_bytes,
                prior.identity,
            ) != (
                snapshot.binding.sha256,
                snapshot.binding.size_bytes,
                snapshot.binding.identity,
            ):
                raise RuntimeError(f"{label} changed between authenticated reads")
        else:
            self._bindings[path.absolute()] = snapshot.binding
        return snapshot

    def verify_terminal(self) -> None:
        for expected in sorted(self._bindings.values(), key=lambda item: str(item.path)):
            _require_plain_chain(
                PROJECT_ROOT,
                expected.path,
                file=True,
                label=f"terminal ancestry {expected.label}",
            )
            actual = _snapshot_file(
                expected.path,
                label=f"terminal rehash {expected.label}",
                load=False,
                max_bytes=expected.max_bytes,
            ).binding
            if (
                actual.path,
                actual.sha256,
                actual.size_bytes,
                actual.identity,
            ) != (
                expected.path,
                expected.sha256,
                expected.size_bytes,
                expected.identity,
            ):
                raise RuntimeError(f"input changed or drifted before publication: {expected.label}")


def _snapshot_file(path: Path, *, label: str, load: bool, max_bytes: int) -> _Snapshot:
    before = _require_plain_file(path, label=label)
    before_id = _identity(before)
    digest = hashlib.sha256()
    chunks: list[bytes] | None = [] if load else None
    size = 0
    with path.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        opened_id = _identity(opened)
        if _is_link_or_reparse(opened) or not stat.S_ISREG(opened.st_mode) or opened_id != before_id:
            raise RuntimeError(f"{label} descriptor does not bind the checked path")
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise ValueError(f"{label} exceeds bounded read limit")
            digest.update(chunk)
            if chunks is not None:
                chunks.append(chunk)
        if _identity(os.fstat(handle.fileno())) != opened_id:
            raise RuntimeError(f"{label} descriptor identity changed during read")
    after = _require_plain_file(path, label=label)
    if _identity(after) != opened_id:
        raise RuntimeError(f"{label} path identity changed during read")
    if size <= 0:
        raise ValueError(f"{label} must be a positive-size bounded object")
    binding = _Binding(
        path=path.absolute(),
        label=label,
        sha256=digest.hexdigest(),
        size_bytes=size,
        identity=opened_id,
        max_bytes=max_bytes,
    )
    return _Snapshot(binding=binding, raw=None if chunks is None else b"".join(chunks))


def _parse_strict_json(raw: bytes, *, label: str) -> object:
    def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} contains duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"{label} is not strict canonical JSON: {exc}") from exc
    _reject_nonfinite(payload, label=label)
    return payload


def _parse_canonical_json(raw: bytes, *, label: str) -> object:
    payload = _parse_strict_json(raw, label=label)
    if _canonical_json_bytes(payload) != raw:
        raise ValueError(f"{label} is not canonical JSON bytes")
    return payload


def _parse_yaml(raw: bytes, *, label: str) -> dict[str, Any]:
    class UniqueSafeLoader(yaml.SafeLoader):
        pass

    def construct_unique_mapping(
        loader: yaml.SafeLoader, node: yaml.nodes.MappingNode, deep: bool = False
    ) -> dict[object, object]:
        result: dict[object, object] = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in result:
                raise ValueError(f"{label} contains duplicate YAML key: {key!r}")
            result[key] = loader.construct_object(value_node, deep=deep)
        return result

    UniqueSafeLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_unique_mapping
    )
    try:
        payload = yaml.load(raw.decode("utf-8"), Loader=UniqueSafeLoader)
    except (UnicodeDecodeError, yaml.YAMLError, ValueError) as exc:
        raise ValueError(f"{label} is not valid UTF-8 YAML: {exc}") from exc
    if type(payload) is not dict:
        raise ValueError(f"{label} must be a YAML mapping")
    _reject_nonfinite(payload, label=label)
    return dict(payload)


def _validate_safe_object(
    value: object,
    *,
    label: str,
    expected_schema: str,
    expected_logical_path: str | None = None,
    expected_row_count: int | None = None,
) -> dict[str, Any]:
    record = _exact_dict(value, _SAFE_KEYS, label=label)
    record["logical_path"] = _portable_path(record["logical_path"], label=f"{label}.logical_path")
    if type(record["sha256"]) is not str or _HEX64.fullmatch(record["sha256"]) is None:
        raise ValueError(f"{label}.sha256 must be lowercase 64-hex")
    _exact_int(record["size_bytes"], label=f"{label}.size_bytes")
    _exact_int(record["row_count"], label=f"{label}.row_count")
    if type(record["schema"]) is not str or record["schema"] != expected_schema:
        raise ValueError(f"{label}.schema must equal {expected_schema}")
    if expected_logical_path is not None and record["logical_path"] != expected_logical_path:
        raise ValueError(f"{label}.logical_path mismatch")
    if expected_row_count is not None and record["row_count"] != expected_row_count:
        raise ValueError(f"{label}.row_count mismatch")
    return record


def _validate_split_object(value: object, usage: str, *, label: str) -> dict[str, Any]:
    record = _exact_dict(value, _SPLIT_KEYS, label=label)
    if type(record["usage"]) is not str or record["usage"] != usage:
        raise ValueError(f"{label}.usage mismatch")
    _validate_safe_object(
        {key: record[key] for key in _SAFE_KEYS},
        label=label,
        expected_schema="motion_prediction_samples_jsonl_v1",
    )
    return record


def _record_matches(binding: _Binding, record: Mapping[str, Any], *, label: str) -> None:
    if binding.sha256 != record["sha256"] or binding.size_bytes != record["size_bytes"]:
        raise ValueError(f"{label} SHA-256/size mismatch")


def _record_for_bytes(logical: str, raw: bytes, *, rows: int, schema: str) -> dict[str, Any]:
    return {
        "logical_path": _portable_path(logical, label="generated artifact logical_path"),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
        "row_count": rows,
        "schema": schema,
    }


def _project_record(record: Mapping[str, Any], logical: str) -> dict[str, Any]:
    return {**dict(record), "logical_path": _portable_path(logical, label="project record")}


def _load_configuration(ledger: _InputLedger, config_arg: str) -> tuple[dict[str, Any], bytes, Path]:
    logical = _portable_path(config_arg, label="--config")
    if logical != "configs/idsafe_pack_comparison.yaml":
        raise ValueError("--config must be configs/idsafe_pack_comparison.yaml")
    path = _resolve_project_input(logical, label="comparison config")
    snapshot = ledger.capture(path, label="comparison config", load=True, max_bytes=_MAX_METADATA)
    assert snapshot.raw is not None
    payload = _exact_dict(_parse_yaml(snapshot.raw, label="comparison config"), _CONFIG_KEYS, label="comparison config")
    expected = {
        "artifact_kind": "idsafe_pack_comparison_config",
        "schema_version": 1,
        "legacy_inventory_lock": "configs/idsafe_legacy_inventory_lock.yaml",
        "idsafe_recipe": "configs/public_video_v2_bytetrack_idsafe_v2.yaml",
        "idsafe_data_manifest": "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json",
        "idsafe_split_manifest": "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/splits/motion_samples_split_manifest.json",
        "expected_legacy_logical_root": "public_video_v2_bytetrack",
        "expected_idsafe_logical_root": "public_video_v2_bytetrack_idsafe_v2",
        "legacy_checkpoint_input_provenance": "legacy_unbound",
    }
    if not _same_exact_value(payload, expected):
        raise ValueError("comparison config values do not match the frozen contract")
    return payload, snapshot.raw, path


def _load_idsafe_authority(
    ledger: _InputLedger,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    manifest_path = _resolve_project_input(config["idsafe_data_manifest"], label="idsafe data manifest locator")
    pack_root = manifest_path.parent
    if pack_root.name != config["expected_idsafe_logical_root"]:
        raise ValueError("idsafe manifest locator root mismatch")
    envelope_path = _resolve_idsafe_pack_object(pack_root, "build_envelope.json", label="build envelope")
    envelope_snapshot = ledger.capture(
        envelope_path, label="idsafe build envelope", load=True, max_bytes=_MAX_METADATA
    )
    manifest_snapshot = ledger.capture(
        manifest_path, label="idsafe data manifest", load=True, max_bytes=_MAX_METADATA
    )
    assert envelope_snapshot.raw is not None and manifest_snapshot.raw is not None
    envelope = _exact_dict(
        _parse_canonical_json(envelope_snapshot.raw, label="idsafe build envelope"),
        {"schema_version", "logical_root", "staging_ownership", "manifest"},
        label="idsafe build envelope",
    )
    if type(envelope["schema_version"]) is not int or envelope["schema_version"] != 1:
        raise ValueError("build envelope schema_version mismatch")
    if envelope["logical_root"] != config["expected_idsafe_logical_root"]:
        raise ValueError("build envelope logical_root mismatch")
    ownership = _exact_dict(envelope["staging_ownership"], {"nonce"}, label="build envelope ownership")
    if type(ownership["nonce"]) is not str or re.fullmatch(r"[0-9a-f]{32}", ownership["nonce"]) is None:
        raise ValueError("build envelope nonce mismatch")
    envelope_manifest = _validate_safe_object(
        envelope["manifest"],
        label="build envelope manifest",
        expected_schema="idsafe_motion_pack_manifest_v2",
        expected_logical_path="manifest.json",
        expected_row_count=1,
    )
    _record_matches(manifest_snapshot.binding, envelope_manifest, label="build envelope manifest")

    manifest = _exact_dict(
        _parse_canonical_json(manifest_snapshot.raw, label="idsafe data manifest"),
        _MANIFEST_KEYS,
        label="idsafe data manifest",
    )
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 2:
        raise ValueError("idsafe data manifest schema_version mismatch")
    logical_root = _portable_component(manifest["logical_root"], label="idsafe logical_root")
    if logical_root != config["expected_idsafe_logical_root"] or manifest["name"] != logical_root:
        raise ValueError("idsafe data manifest logical root/name mismatch")
    if manifest["tracker_type"] != "byte_track" or type(manifest["tracker_contract"]) is not dict:
        raise ValueError("idsafe tracker contract is invalid")
    if type(manifest["include_qualitative"]) is not bool:
        raise ValueError("idsafe include_qualitative must be exact bool")
    recipe_record = _validate_safe_object(
        manifest["recipe"],
        label="idsafe recipe record",
        expected_schema="derived_pack_recipe_yaml_v1",
        expected_logical_path=config["idsafe_recipe"],
        expected_row_count=1,
    )
    source_pack = _exact_dict(manifest["source_pack"], {"name", "config"}, label="idsafe source_pack")
    if type(source_pack["name"]) is not str or not source_pack["name"]:
        raise ValueError("idsafe source_pack.name is invalid")
    source_config_record = _validate_safe_object(
        source_pack["config"],
        label="idsafe source config record",
        expected_schema="source_pack_config_yaml_v1",
        expected_logical_path="configs/public_video_v2.yaml",
        expected_row_count=1,
    )
    merged_record = _validate_safe_object(
        manifest["merged_samples"],
        label="idsafe merged record",
        expected_schema="motion_prediction_samples_jsonl_v1",
        expected_logical_path="merged_motion_samples.jsonl",
    )

    recipe_path = _resolve_project_input(config["idsafe_recipe"], label="idsafe recipe")
    recipe_snapshot = ledger.capture(recipe_path, label="idsafe recipe", load=True, max_bytes=_MAX_METADATA)
    assert recipe_snapshot.raw is not None
    _record_matches(recipe_snapshot.binding, recipe_record, label="idsafe recipe")
    recipe = _parse_yaml(recipe_snapshot.raw, label="idsafe recipe")
    derived = recipe.get("derived_pack")
    if type(derived) is not dict:
        raise ValueError("idsafe recipe derived_pack must be a mapping")
    required_recipe = {
        "name": logical_root,
        "logical_root": logical_root,
        "source_pack_config": source_config_record["logical_path"],
        "source_root": "datasets/motion_samples/public_video_v2",
        "canonical_target": config["idsafe_data_manifest"].rsplit("/", 1)[0],
        "tracker_type": "byte_track",
    }
    for key, expected in required_recipe.items():
        if derived.get(key) != expected:
            raise ValueError(f"idsafe recipe {key} mismatch")
    if type(derived.get("manifest_schema_version")) is not int or derived["manifest_schema_version"] != 2:
        raise ValueError("idsafe recipe manifest_schema_version mismatch")
    if not _same_exact_value(derived.get("expected_tracker_contract"), manifest["tracker_contract"]):
        raise ValueError("idsafe recipe tracker contract mismatch")

    source_config_path = _resolve_project_input(source_config_record["logical_path"], label="idsafe source config")
    source_config_snapshot = ledger.capture(
        source_config_path, label="idsafe source config", load=True, max_bytes=_MAX_METADATA
    )
    assert source_config_snapshot.raw is not None
    _record_matches(source_config_snapshot.binding, source_config_record, label="idsafe source config")
    source_config = _parse_yaml(source_config_snapshot.raw, label="idsafe source config")
    pack = source_config.get("pack")
    if type(pack) is not dict or pack.get("output_root") != derived["source_root"]:
        raise ValueError("source_config.pack.output_root must equal recipe source_root")
    if pack.get("name") != source_pack["name"]:
        raise ValueError("source_config.pack.name must equal manifest source_pack.name")
    source_clips = source_config.get("clips")
    if type(source_clips) is not list or len(source_clips) != 10:
        raise ValueError("source config must declare exactly ten clips")
    source_clip_authority: dict[str, dict[str, object]] = {}
    for index, item in enumerate(source_clips):
        if type(item) is not dict:
            raise ValueError(f"source config clip[{index}] must be a mapping")
        sid = _portable_component(item.get("id"), label=f"source config clip[{index}].id")
        usage = item.get("usage")
        tags = item.get("scene_tags")
        if sid in source_clip_authority or type(usage) is not str or usage not in _USAGES:
            raise ValueError("source config clip identity/usage mismatch")
        if type(tags) is not list or any(type(tag) is not str or not tag for tag in tags):
            raise ValueError(f"source config clip {sid} scene_tags mismatch")
        canonical_tags = sorted(set(tags))
        if len(canonical_tags) != len(tags):
            raise ValueError(f"source config clip {sid} scene_tags must be unique")
        source_clip_authority[sid] = {"usage": usage, "scene_tags": canonical_tags}
    source_root_logical = _portable_path(derived["source_root"], label="recipe source_root")
    source_root = PROJECT_ROOT.joinpath(*PurePosixPath(source_root_logical).parts)
    _require_plain_chain(PROJECT_ROOT, source_root, file=False, label="raw source root")

    clips_raw = manifest["clips"]
    if type(clips_raw) is not list or len(clips_raw) != 10:
        raise ValueError("idsafe manifest must contain exactly ten clips")
    clips: list[dict[str, Any]] = []
    source_frames: list[dict[str, Any]] = []
    sessions: dict[str, str] = {}
    usage_counts: Counter[str] = Counter()
    prior_sid = ""
    for index, raw_clip in enumerate(clips_raw):
        clip = _exact_dict(raw_clip, _CLIP_KEYS, label=f"idsafe clip[{index}]")
        sid = _portable_component(clip["session_id"], label=f"idsafe clip[{index}].session_id")
        if clip["id"] != sid or (prior_sid and sid <= prior_sid) or sid in sessions:
            raise ValueError("idsafe clips must have unique sorted id/session_id")
        prior_sid = sid
        usage = clip["usage"]
        if type(usage) is not str or usage not in _USAGES:
            raise ValueError(f"idsafe clip {sid} usage is invalid")
        scene_tags = clip["scene_tags"]
        if type(scene_tags) is not list or scene_tags != sorted(set(scene_tags)) or any(
            type(tag) is not str or not tag for tag in scene_tags
        ):
            raise ValueError(f"idsafe clip {sid} scene_tags are invalid")
        if source_clip_authority.get(sid) != {"usage": usage, "scene_tags": scene_tags}:
            raise ValueError(f"idsafe clip {sid} usage/scene tags drifted from source config")
        if clip["tracker_contract"] != manifest["tracker_contract"] or type(clip["parameters"]) is not dict:
            raise ValueError(f"idsafe clip {sid} contract/parameters mismatch")
        if clip["status"] != "derived_from_frozen_frames":
            raise ValueError(f"idsafe clip {sid} status mismatch")
        frames_logical = f"clips/{sid}/frames.jsonl"
        source_record = _validate_safe_object(
            clip["source_frames"],
            label=f"idsafe clip {sid} source_frames",
            expected_schema="frame_detections_jsonl_v1",
            expected_logical_path=frames_logical,
        )
        _validate_safe_object(
            clip["frames"],
            label=f"idsafe clip {sid} canonical frames",
            expected_schema="frame_detections_jsonl_v1",
            expected_logical_path=frames_logical,
        )
        motion_record = _validate_safe_object(
            clip["motion_samples"],
            label=f"idsafe clip {sid} motion samples",
            expected_schema="motion_prediction_samples_jsonl_v1",
            expected_logical_path=f"clips/{sid}/motion_samples.jsonl",
        )
        _validate_safe_object(
            clip["track_diagnostics"],
            label=f"idsafe clip {sid} diagnostics",
            expected_schema="track_diagnostics_json_v1",
            expected_logical_path=f"clips/{sid}/track_diagnostics.json",
            expected_row_count=1,
        )
        raw_path = _resolve_raw_source_object(source_root, frames_logical, label=f"source_frames {sid}")
        raw_snapshot = ledger.capture(raw_path, label=f"raw source_frames {sid}", load=True)
        _record_matches(raw_snapshot.binding, source_record, label=f"raw source_frames {sid}")
        sessions[sid] = usage
        usage_counts[usage] += 1
        clips.append({**clip, "session_id": sid, "usage": usage})
        source_frames.append({"session_id": sid, "object": source_record})
    if (
        type(manifest["usage_counts"]) is not dict
        or any(type(key) is not str or type(value) is not int or value < 0 for key, value in manifest["usage_counts"].items())
        or not _same_exact_value(manifest["usage_counts"], dict(sorted(usage_counts.items())))
    ):
        raise ValueError("idsafe manifest usage_counts mismatch")

    merged_path = _resolve_idsafe_pack_object(pack_root, merged_record["logical_path"], label="merged samples")
    merged_snapshot = ledger.capture(merged_path, label="idsafe merged samples", load=False)
    _record_matches(merged_snapshot.binding, merged_record, label="idsafe merged samples")

    split_locator_path = _resolve_project_input(config["idsafe_split_manifest"], label="idsafe split manifest locator")
    expected_split_path = _resolve_idsafe_pack_object(
        pack_root, "splits/motion_samples_split_manifest.json", label="formal split manifest"
    )
    if split_locator_path.absolute() != expected_split_path.absolute():
        raise ValueError("idsafe split manifest locator crossed resolver domains")
    split_snapshot = ledger.capture(
        split_locator_path, label="idsafe split manifest", load=True, max_bytes=_MAX_METADATA
    )
    assert split_snapshot.raw is not None
    split_manifest = _exact_dict(
        _parse_canonical_json(split_snapshot.raw, label="idsafe split manifest"),
        _FORMAL_SPLIT_KEYS,
        label="idsafe split manifest",
    )
    if split_manifest["artifact_kind"] != "idsafe_motion_samples_split_manifest":
        raise ValueError("idsafe split manifest artifact_kind mismatch")
    if type(split_manifest["schema_version"]) is not int or split_manifest["schema_version"] != 1:
        raise ValueError("idsafe split manifest schema_version mismatch")
    if split_manifest["logical_root"] != logical_root:
        raise ValueError("idsafe split manifest logical_root mismatch")
    embedded_data_manifest = _validate_safe_object(
        split_manifest["data_manifest"],
        label="split_manifest.data_manifest",
        expected_schema="idsafe_motion_pack_manifest_v2",
        expected_logical_path="manifest.json",
        expected_row_count=1,
    )
    if not _same_exact_value(embedded_data_manifest, envelope_manifest):
        raise ValueError("split_manifest.data_manifest does not equal authenticated envelope manifest")
    embedded_pack_config = _validate_safe_object(
        split_manifest["pack_config"],
        label="split_manifest.pack_config",
        expected_schema="source_pack_config_yaml_v1",
        expected_logical_path="configs/public_video_v2.yaml",
        expected_row_count=1,
    )
    if not _same_exact_value(embedded_pack_config, source_config_record):
        raise ValueError("split_manifest.pack_config mismatch")
    embedded_merged = _validate_safe_object(
        split_manifest["source_merged"],
        label="split_manifest.source_merged",
        expected_schema="motion_prediction_samples_jsonl_v1",
        expected_logical_path="merged_motion_samples.jsonl",
    )
    if not _same_exact_value(embedded_merged, merged_record):
        raise ValueError("split_manifest.source_merged mismatch")
    if split_manifest["include_qualitative"] is not manifest["include_qualitative"]:
        raise ValueError("split_manifest.include_qualitative mismatch")

    declared_sessions = split_manifest["sessions"]
    if type(declared_sessions) is not list or len(declared_sessions) != len(clips):
        raise ValueError("split manifest sessions mismatch")
    role_counts = Counter()
    excluded = 0
    for index, (item_raw, clip) in enumerate(zip(declared_sessions, clips, strict=True)):
        item = _exact_dict(
            item_raw,
            {"session_id", "usage", "source_motion_samples", "input_row_count", "excluded_row_count"},
            label=f"split session[{index}]",
        )
        usage = clip["usage"]
        rows = clip["motion_samples"]["row_count"]
        expected = {
            "session_id": clip["session_id"],
            "usage": usage,
            "source_motion_samples": clip["motion_samples"],
            "input_row_count": rows,
            "excluded_row_count": rows if usage == "qualitative_only" else 0,
        }
        for count_key in ("input_row_count", "excluded_row_count"):
            _exact_int(item[count_key], label=f"split session[{index}].{count_key}")
        if not _same_exact_value(item, expected):
            raise ValueError(f"split session authority mismatch: {clip['session_id']}")
        if usage == "qualitative_only":
            excluded += rows
        else:
            role_counts[usage] += rows
    count_closure = _exact_dict(
        split_manifest["count_closure"],
        {"merged_row_count", "train_row_count", "val_row_count", "test_row_count", "excluded_row_count"},
        label="split count_closure",
    )
    expected_closure = {
        "merged_row_count": merged_record["row_count"],
        "train_row_count": role_counts["train"],
        "val_row_count": role_counts["val"],
        "test_row_count": role_counts["test"],
        "excluded_row_count": excluded,
    }
    for key, value in count_closure.items():
        _exact_int(value, label=f"split count_closure.{key}")
    if not _same_exact_value(count_closure, expected_closure) or sum(role_counts.values()) + excluded != merged_record["row_count"]:
        raise ValueError("split count closure mismatch")

    outputs_raw = _exact_dict(split_manifest["outputs"], {"train", "val", "test"}, label="split outputs")
    split_records: dict[str, dict[str, Any]] = {}
    split_bytes: dict[str, bytes | None] = {}
    for usage in ("train", "val", "test"):
        record = _validate_split_object(outputs_raw[usage], usage, label=f"idsafe split {usage}")
        if record["logical_path"] != f"splits/motion_samples_{usage}.jsonl":
            raise ValueError(f"idsafe split {usage} logical_path mismatch")
        if record["row_count"] != role_counts[usage]:
            raise ValueError(f"idsafe split {usage} row_count authority mismatch")
        path = _resolve_idsafe_pack_object(pack_root, record["logical_path"], label=f"split {usage}")
        snapshot = ledger.capture(
            path,
            label=f"idsafe split {usage}",
            load=usage != "test",
        )
        _record_matches(snapshot.binding, record, label=f"idsafe split {usage}")
        split_records[usage] = record
        split_bytes[usage] = snapshot.raw

    return {
        "pack_root": pack_root,
        "manifest": manifest,
        "manifest_raw": manifest_snapshot.raw,
        "manifest_record_embedded": envelope_manifest,
        "manifest_record_project": _project_record(envelope_manifest, config["idsafe_data_manifest"]),
        "split_manifest": split_manifest,
        "split_manifest_raw": split_snapshot.raw,
        "split_manifest_record_project": _record_for_bytes(
            config["idsafe_split_manifest"],
            split_snapshot.raw,
            rows=1,
            schema="idsafe_motion_samples_split_manifest_v1",
        ),
        "recipe_record": recipe_record,
        "source_config_record": source_config_record,
        "merged_record": merged_record,
        "splits": split_records,
        "split_bytes": split_bytes,
        "source_frames": source_frames,
        "session_usage": dict(sorted(sessions.items())),
        "tracker_contract": dict(manifest["tracker_contract"]),
        "clips": clips,
        "source_root": source_root,
    }


def _load_legacy_authority(
    ledger: _InputLedger,
    config: Mapping[str, Any],
    idsafe: Mapping[str, Any],
) -> dict[str, Any]:
    lock_path = _resolve_project_input(config["legacy_inventory_lock"], label="legacy inventory lock")
    lock_snapshot = ledger.capture(lock_path, label="legacy inventory lock", load=True, max_bytes=_MAX_METADATA)
    assert lock_snapshot.raw is not None
    lock = _exact_dict(
        _parse_yaml(lock_snapshot.raw, label="legacy inventory lock"),
        _LOCK_KEYS,
        label="legacy inventory lock",
    )
    if lock["artifact_kind"] != "idsafe_legacy_inventory_lock":
        raise ValueError("legacy lock artifact_kind mismatch")
    if type(lock["schema_version"]) is not int or lock["schema_version"] != 1:
        raise ValueError("legacy lock schema_version mismatch")
    if lock["logical_root"] != config["expected_legacy_logical_root"]:
        raise ValueError("legacy lock logical_root mismatch")
    if lock["legacy_checkpoint_input_provenance"] != "legacy_unbound":
        raise ValueError("legacy checkpoint provenance mismatch")
    session_usage = lock["session_usage"]
    if type(session_usage) is not dict or len(session_usage) != 10:
        raise ValueError("legacy session_usage must have exactly ten entries")
    normalized_usage: dict[str, str] = {}
    for sid, usage in session_usage.items():
        sid = _portable_component(sid, label="legacy session_usage session")
        if type(usage) is not str or usage not in _USAGES:
            raise ValueError("legacy session_usage role is invalid")
        normalized_usage[sid] = usage
    normalized_usage = dict(sorted(normalized_usage.items()))
    if list(session_usage) != sorted(session_usage) or not _same_exact_value(normalized_usage, session_usage):
        raise ValueError("legacy session_usage must use canonical sorted order")
    if Counter(normalized_usage.values()) != Counter({"train": 5, "val": 2, "test": 2, "qualitative_only": 1}):
        raise ValueError("legacy session_usage role counts mismatch")
    if not _same_exact_value(lock["tracker_projection"], _TRACKER_PROJECTION):
        raise ValueError("legacy tracker_projection mismatch")

    objects = _exact_dict(
        lock["objects"],
        {"source_config", "recipe", "pack_manifest", "merged_samples", "split_manifest", "splits"},
        label="legacy lock objects",
    )
    fixed = {
        "source_config": (
            "configs/public_video_v2.yaml",
            "source_pack_config_yaml_v1",
            1,
        ),
        "recipe": (
            "configs/public_video_v2_bytetrack.yaml",
            "derived_pack_recipe_yaml_v1",
            1,
        ),
        "pack_manifest": (
            "datasets/motion_samples/public_video_v2_bytetrack/manifest.json",
            "legacy_motion_pack_manifest_v1",
            1,
        ),
        "merged_samples": (
            "datasets/motion_samples/public_video_v2_bytetrack/merged_motion_samples.jsonl",
            "motion_prediction_samples_jsonl_v1",
            None,
        ),
        "split_manifest": (
            "datasets/motion_samples/public_video_v2_bytetrack/splits/motion_samples_split_manifest.json",
            "legacy_motion_split_manifest_v1",
            1,
        ),
    }
    records: dict[str, dict[str, Any]] = {}
    snapshots: dict[str, _Snapshot] = {}
    for key, (logical, schema, rows) in fixed.items():
        record = _validate_safe_object(
            objects[key],
            label=f"legacy {key}",
            expected_schema=schema,
            expected_logical_path=logical,
            expected_row_count=rows,
        )
        path = _resolve_project_input(logical, label=f"legacy {key}")
        load = key in {"source_config", "recipe"}
        snapshot = ledger.capture(path, label=f"legacy {key}", load=load, max_bytes=_MAX_BINARY)
        _record_matches(snapshot.binding, record, label=f"legacy {key}")
        records[key] = record
        snapshots[key] = snapshot

    assert snapshots["recipe"].raw is not None
    legacy_recipe = _parse_yaml(snapshots["recipe"].raw, label="legacy recipe")
    derived = legacy_recipe.get("derived_pack")
    if type(derived) is not dict:
        raise ValueError("legacy recipe derived_pack must be a mapping")
    recipe_projection = {
        key: derived.get(key)
        for key in (
            "tracker_type",
            "byte_track_frame_rate",
            "byte_track_high_threshold",
            "byte_track_low_threshold",
            "byte_track_new_track_threshold",
            "byte_track_buffer",
            "byte_track_match_threshold",
            "byte_track_fuse_score",
        )
    }
    if not _same_exact_value(
        recipe_projection, {key: _TRACKER_PROJECTION[key] for key in recipe_projection}
    ):
        raise ValueError("legacy recipe tracker values mismatch the frozen projection")

    split_values = _exact_dict(objects["splits"], {"train", "val", "test"}, label="legacy splits")
    split_records: dict[str, dict[str, Any]] = {}
    split_bytes: dict[str, bytes | None] = {}
    for usage in ("train", "val", "test"):
        record = _validate_split_object(split_values[usage], usage, label=f"legacy split {usage}")
        expected_path = (
            f"datasets/motion_samples/public_video_v2_bytetrack/splits/motion_samples_{usage}.jsonl"
        )
        if record["logical_path"] != expected_path:
            raise ValueError(f"legacy split {usage} logical_path mismatch")
        path = _resolve_project_input(record["logical_path"], label=f"legacy split {usage}")
        snapshot = ledger.capture(path, label=f"legacy split {usage}", load=usage != "test")
        _record_matches(snapshot.binding, record, label=f"legacy split {usage}")
        split_records[usage] = record
        split_bytes[usage] = snapshot.raw

    source_by_session = {item["session_id"]: item["object"] for item in idsafe["source_frames"]}
    frozen_raw = lock["frozen_frames"]
    if type(frozen_raw) is not list or len(frozen_raw) != 10:
        raise ValueError("legacy frozen_frames must contain exactly ten records")
    frozen: list[dict[str, Any]] = []
    previous = ""
    for index, item_raw in enumerate(frozen_raw):
        item = _exact_dict(item_raw, {"session_id", "object"}, label=f"legacy frozen_frames[{index}]")
        sid = _portable_component(item["session_id"], label=f"legacy frozen_frames[{index}].session_id")
        if sid not in normalized_usage or (previous and sid <= previous):
            raise ValueError("legacy frozen_frames order/session mapping mismatch")
        previous = sid
        record = _validate_safe_object(
            item["object"],
            label=f"legacy frozen frame {sid}",
            expected_schema="frame_detections_jsonl_v1",
            expected_logical_path=(
                f"datasets/motion_samples/public_video_v2_bytetrack/clips/{sid}/frames.jsonl"
            ),
        )
        source_record = source_by_session.get(sid)
        if source_record is None:
            raise ValueError(f"legacy frame {sid} has no schema-v2 source_frames authority")
        if {
            key: record[key] for key in ("sha256", "size_bytes", "row_count", "schema")
        } != {key: source_record[key] for key in ("sha256", "size_bytes", "row_count", "schema")}:
            raise ValueError(f"legacy frame {sid} does not bind source_frames authority")
        old_path = _resolve_project_input(record["logical_path"], label=f"legacy frozen frame {sid}")
        old_snapshot = ledger.capture(old_path, label=f"legacy frozen frame {sid}", load=True)
        _record_matches(old_snapshot.binding, record, label=f"legacy frozen frame {sid}")
        raw_logical = source_record["logical_path"]
        # Re-resolve only through the authenticated raw-source domain; never the idsafe pack.
        raw_path = _resolve_raw_source_object(
            idsafe["source_root"], raw_logical, label=f"raw source frame {sid}"
        )
        raw_snapshot = ledger.capture(raw_path, label=f"raw source_frames {sid}", load=True)
        _record_matches(raw_snapshot.binding, source_record, label=f"raw source_frames {sid}")
        if old_snapshot.raw != raw_snapshot.raw:
            raise ValueError(f"legacy frame {sid} is not byte-equal to raw source_frames")
        frozen.append({"session_id": sid, "object": record})
    if set(source_by_session) != set(normalized_usage) or len(frozen) != len(source_by_session):
        raise ValueError("legacy/source_frames binding is not exactly 10/10")
    if records["merged_samples"]["row_count"] != sum(
        split_records[role]["row_count"] for role in ("train", "val", "test")
    ):
        raise ValueError("legacy merged/split row-count closure mismatch")

    return {
        "lock_record": _record_for_bytes(
            config["legacy_inventory_lock"],
            lock_snapshot.raw,
            rows=1,
            schema="idsafe_legacy_inventory_lock_yaml_v1",
        ),
        "logical_root": lock["logical_root"],
        "source_config": records["source_config"],
        "recipe": records["recipe"],
        "pack_manifest": records["pack_manifest"],
        "merged_samples": records["merged_samples"],
        "split_manifest": records["split_manifest"],
        "splits": split_records,
        "split_bytes": split_bytes,
        "frozen_frames": frozen,
        "session_usage": normalized_usage,
        "tracker_projection": dict(_TRACKER_PROJECTION),
        "legacy_checkpoint_input_provenance": "legacy_unbound",
    }


def _parse_jsonl_statistics(raw: bytes, *, usage: str, label: str) -> dict[str, object]:
    if usage not in {"train", "val"}:
        raise AssertionError("row-level statistics are permitted only for train/val")
    if not raw.endswith(b"\n"):
        raise ValueError(f"{label} must end in LF")
    sessions: set[str] = set()
    class_counts: Counter[str] = Counter()
    history_counts: Counter[int] = Counter()
    future_counts: Counter[int] = Counter()
    rows = 0
    for line_number, raw_line in enumerate(io.BytesIO(raw), start=1):
        if raw_line in {b"", b"\n"}:
            raise ValueError(f"{label} contains an empty JSONL row")
        if not raw_line.endswith(b"\n"):
            raise ValueError(f"{label} row {line_number} lacks LF")
        payload = _parse_strict_json(raw_line, label=f"{label} row {line_number}")
        if type(payload) is not dict:
            raise ValueError(f"{label} row {line_number} must be an object")
        sid = _portable_component(payload.get("session_id"), label=f"{label} row session_id")
        history = payload.get("history")
        future = payload.get("future")
        if type(history) is not list or not history or type(future) is not list:
            raise ValueError(f"{label} row history/future is invalid")
        last = history[-1]
        if type(last) is not dict or type(last.get("class_name")) is not str or not last["class_name"]:
            raise ValueError(f"{label} row last history class_name is invalid")
        sessions.add(sid)
        class_counts[last["class_name"]] += 1
        history_counts[len(history)] += 1
        future_counts[len(future)] += 1
        rows += 1
    return {
        "row_count": rows,
        "session_count": len(sessions),
        "session_ids": sorted(sessions),
        "class_counts": dict(sorted(class_counts.items())),
        "history_length_counts": dict(
            sorted((str(key), history_counts[key]) for key in history_counts)
        ),
        "future_length_counts": dict(
            sorted((str(key), future_counts[key]) for key in future_counts)
        ),
    }


def _validate_summary(value: object, *, label: str) -> dict[str, Any]:
    summary = _exact_dict(value, _SUMMARY_KEYS, label=label)
    _exact_int(summary["row_count"], label=f"{label}.row_count")
    _exact_int(summary["session_count"], label=f"{label}.session_count")
    if type(summary["session_ids"]) is not list or summary["session_ids"] != sorted(set(summary["session_ids"])):
        raise ValueError(f"{label}.session_ids mismatch")
    if summary["session_count"] != len(summary["session_ids"]):
        raise ValueError(f"{label}.session_count mismatch")
    for key in ("class_counts", "history_length_counts", "future_length_counts"):
        mapping = summary[key]
        if type(mapping) is not dict or list(mapping) != sorted(mapping):
            raise ValueError(f"{label}.{key} must use sorted keys")
        for name, count in mapping.items():
            if type(name) is not str or not name:
                raise ValueError(f"{label}.{key} key mismatch")
            _exact_int(count, label=f"{label}.{key}.{name}")
    return summary


def validate_pack_comparison(value: object) -> dict[str, Any]:
    payload = _exact_dict(value, _COMPARISON_KEYS, label="pack comparison")
    if payload["artifact_kind"] != "idsafe_pack_comparison":
        raise ValueError("pack comparison artifact_kind mismatch")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("pack comparison schema_version mismatch")
    _validate_safe_object(
        payload["comparison_config"],
        label="pack comparison config",
        expected_schema="idsafe_pack_comparison_config_yaml_v1",
    )
    _validate_safe_object(
        payload["legacy_inventory_lock"],
        label="pack comparison legacy lock",
        expected_schema="idsafe_legacy_inventory_lock_yaml_v1",
    )
    legacy = _exact_dict(
        payload["legacy"],
        {
            "logical_root",
            "source_config",
            "recipe",
            "pack_manifest",
            "merged_samples",
            "split_manifest",
            "splits",
            "frozen_frames",
            "session_usage",
            "tracker_projection",
            "legacy_checkpoint_input_provenance",
        },
        label="pack comparison legacy",
    )
    idsafe = _exact_dict(
        payload["idsafe"],
        {
            "logical_root",
            "source_config",
            "recipe",
            "data_manifest",
            "merged_samples",
            "split_manifest",
            "splits",
            "source_frames",
            "session_usage",
            "tracker_contract",
        },
        label="pack comparison idsafe",
    )
    if legacy["legacy_checkpoint_input_provenance"] != "legacy_unbound":
        raise ValueError("pack comparison legacy provenance mismatch")
    if not _same_exact_value(legacy["tracker_projection"], _TRACKER_PROJECTION):
        raise ValueError("pack comparison tracker projection mismatch")
    if _portable_component(legacy["logical_root"], label="legacy logical_root") != "public_video_v2_bytetrack":
        raise ValueError("pack comparison legacy logical_root mismatch")
    if _portable_component(idsafe["logical_root"], label="idsafe logical_root") != "public_video_v2_bytetrack_idsafe_v2":
        raise ValueError("pack comparison idsafe logical_root mismatch")
    fixed_records = (
        (legacy["source_config"], "legacy source_config", "source_pack_config_yaml_v1"),
        (legacy["recipe"], "legacy recipe", "derived_pack_recipe_yaml_v1"),
        (legacy["pack_manifest"], "legacy pack_manifest", "legacy_motion_pack_manifest_v1"),
        (legacy["merged_samples"], "legacy merged_samples", "motion_prediction_samples_jsonl_v1"),
        (legacy["split_manifest"], "legacy split_manifest", "legacy_motion_split_manifest_v1"),
        (idsafe["source_config"], "idsafe source_config", "source_pack_config_yaml_v1"),
        (idsafe["recipe"], "idsafe recipe", "derived_pack_recipe_yaml_v1"),
        (idsafe["data_manifest"], "idsafe data_manifest", "idsafe_motion_pack_manifest_v2"),
        (idsafe["merged_samples"], "idsafe merged_samples", "motion_prediction_samples_jsonl_v1"),
        (idsafe["split_manifest"], "idsafe split_manifest", "idsafe_motion_samples_split_manifest_v1"),
    )
    for record, label, schema in fixed_records:
        _validate_safe_object(record, label=label, expected_schema=schema)
    for generation, section in (("legacy", legacy), ("idsafe", idsafe)):
        splits = _exact_dict(section["splits"], {"train", "val", "test"}, label=f"{generation} splits")
        for role in ("train", "val", "test"):
            _validate_split_object(splits[role], role, label=f"{generation} split {role}")
        frames_key = "frozen_frames" if generation == "legacy" else "source_frames"
        frames = section[frames_key]
        if type(frames) is not list or len(frames) != 10:
            raise ValueError(f"{generation} frames inventory mismatch")
        frame_sessions: list[str] = []
        for index, item in enumerate(frames):
            frame = _exact_dict(item, {"session_id", "object"}, label=f"{generation} {frames_key}[{index}]")
            sid = _portable_component(frame["session_id"], label=f"{generation} frame session_id")
            _validate_safe_object(
                frame["object"],
                label=f"{generation} frame {sid}",
                expected_schema="frame_detections_jsonl_v1",
            )
            frame_sessions.append(sid)
        if frame_sessions != sorted(set(frame_sessions)):
            raise ValueError(f"{generation} frames inventory order mismatch")
        usage = section["session_usage"]
        if type(usage) is not dict or list(usage) != sorted(usage) or set(usage) != set(frame_sessions):
            raise ValueError(f"{generation} session_usage inventory mismatch")
        for sid, role in usage.items():
            _portable_component(sid, label=f"{generation} session_usage session")
            if type(role) is not str or role not in _USAGES:
                raise ValueError(f"{generation} session_usage role mismatch")
    if type(idsafe["tracker_contract"]) is not dict or not idsafe["tracker_contract"]:
        raise ValueError("idsafe tracker_contract must be a non-empty object")
    equivalence = _exact_dict(
        payload["byte_equivalence"],
        {
            "merged_bytes_equal",
            "train_bytes_equal",
            "val_bytes_equal",
            "test_bytes_equal",
            "session_usage_equal",
            "all_data_bytes_and_sessions_equal",
        },
        label="byte equivalence",
    )
    parts = [
        equivalence[key]
        for key in (
            "merged_bytes_equal",
            "train_bytes_equal",
            "val_bytes_equal",
            "test_bytes_equal",
            "session_usage_equal",
        )
    ]
    if any(type(item) is not bool for item in [*parts, equivalence["all_data_bytes_and_sessions_equal"]]):
        raise ValueError("byte equivalence values must be exact bool")
    if equivalence["all_data_bytes_and_sessions_equal"] is not all(parts):
        raise ValueError("all_data_bytes_and_sessions_equal is not the exact conjunction")
    statistics = _exact_dict(payload["train_val_statistics"], {"legacy", "idsafe"}, label="statistics")
    for generation in ("legacy", "idsafe"):
        generation_stats = _exact_dict(statistics[generation], {"train", "val"}, label=f"{generation} statistics")
        for role in ("train", "val"):
            _validate_summary(generation_stats[role], label=f"{generation} {role} summary")
    policy = _exact_dict(
        payload["test_policy"],
        {"mode", "old_row_count_authority", "new_row_count_authority", "rows_decoded"},
        label="test policy",
    )
    if policy != {
        "mode": "bounded_binary_structural_only",
        "old_row_count_authority": "legacy_inventory_lock.objects.splits.test.row_count",
        "new_row_count_authority": "data_manifest.clips[].motion_samples.row_count",
        "rows_decoded": False,
    }:
        raise ValueError("test policy mismatch")
    return payload


def _same_bytes(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return left["sha256"] == right["sha256"] and left["size_bytes"] == right["size_bytes"]


def _materialize_payloads(
    ledger: _InputLedger,
    config: Mapping[str, Any],
    config_raw: bytes,
    legacy: Mapping[str, Any],
    idsafe: Mapping[str, Any],
) -> tuple[dict[str, bytes], dict[str, dict[str, Any]]]:
    stats: dict[str, dict[str, dict[str, object]]] = {"legacy": {}, "idsafe": {}}
    for generation, authority in (("legacy", legacy), ("idsafe", idsafe)):
        for role in ("train", "val"):
            raw = authority["split_bytes"][role]
            if raw is None:
                raise AssertionError("train/val snapshot bytes are required")
            summary = _parse_jsonl_statistics(raw, usage=role, label=f"{generation} {role}")
            record = authority["splits"][role]
            expected_sessions = sorted(
                sid for sid, usage in authority["session_usage"].items() if usage == role
            )
            if summary["row_count"] != record["row_count"] or summary["session_ids"] != expected_sessions:
                raise ValueError(f"{generation} {role} statistics authority mismatch")
            stats[generation][role] = summary
            # The terminal ledger retains descriptor identity/hash/size; row bytes are
            # no longer needed after this authenticated aggregate-only statistic pass.
            if type(authority["split_bytes"]) is dict:
                authority["split_bytes"][role] = None

    equivalence = {
        "merged_bytes_equal": _same_bytes(legacy["merged_samples"], idsafe["merged_record"]),
        "train_bytes_equal": _same_bytes(legacy["splits"]["train"], idsafe["splits"]["train"]),
        "val_bytes_equal": _same_bytes(legacy["splits"]["val"], idsafe["splits"]["val"]),
        "test_bytes_equal": _same_bytes(legacy["splits"]["test"], idsafe["splits"]["test"]),
        "session_usage_equal": legacy["session_usage"] == idsafe["session_usage"],
    }
    equivalence["all_data_bytes_and_sessions_equal"] = all(equivalence.values())
    comparison_config_record = _record_for_bytes(
        "configs/idsafe_pack_comparison.yaml",
        config_raw,
        rows=1,
        schema="idsafe_pack_comparison_config_yaml_v1",
    )
    comparison_payload = {
        "artifact_kind": "idsafe_pack_comparison",
        "schema_version": 1,
        "comparison_config": comparison_config_record,
        "legacy_inventory_lock": legacy["lock_record"],
        "legacy": {
            "logical_root": legacy["logical_root"],
            "source_config": legacy["source_config"],
            "recipe": legacy["recipe"],
            "pack_manifest": legacy["pack_manifest"],
            "merged_samples": legacy["merged_samples"],
            "split_manifest": legacy["split_manifest"],
            "splits": legacy["splits"],
            "frozen_frames": legacy["frozen_frames"],
            "session_usage": legacy["session_usage"],
            "tracker_projection": legacy["tracker_projection"],
            "legacy_checkpoint_input_provenance": "legacy_unbound",
        },
        "idsafe": {
            "logical_root": config["expected_idsafe_logical_root"],
            "source_config": idsafe["source_config_record"],
            "recipe": idsafe["recipe_record"],
            "data_manifest": idsafe["manifest_record_project"],
            "merged_samples": idsafe["merged_record"],
            "split_manifest": idsafe["split_manifest_record_project"],
            "splits": idsafe["splits"],
            "source_frames": idsafe["source_frames"],
            "session_usage": idsafe["session_usage"],
            "tracker_contract": idsafe["tracker_contract"],
        },
        "byte_equivalence": equivalence,
        "train_val_statistics": stats,
        "test_policy": {
            "mode": "bounded_binary_structural_only",
            "old_row_count_authority": "legacy_inventory_lock.objects.splits.test.row_count",
            "new_row_count_authority": "data_manifest.clips[].motion_samples.row_count",
            "rows_decoded": False,
        },
    }
    validate_pack_comparison(comparison_payload)
    comparison_raw = _canonical_json_bytes(comparison_payload)
    comparison_record = _record_for_bytes(
        "pack_comparison/pack_comparison.json",
        comparison_raw,
        rows=1,
        schema="idsafe_pack_comparison_v1",
    )

    val_sessions = [
        {
            "session_id": clip["session_id"],
            "scene_tags": list(clip["scene_tags"]),
            "source_motion_samples": dict(clip["motion_samples"]),
        }
        for clip in idsafe["clips"]
        if clip["usage"] == "val"
    ]
    val_scene: dict[str, list[str]] = defaultdict(list)
    for item in val_sessions:
        for tag in item["scene_tags"]:
            val_scene[tag].append(item["session_id"])
    view_payload = {
        "artifact_kind": "val_only_selection_view",
        "schema_version": 1,
        "full_comparison": comparison_record,
        "data_manifest": idsafe["manifest_record_project"],
        "split_manifest": idsafe["split_manifest_record_project"],
        "val_split": idsafe["splits"]["val"],
        "val_sessions": val_sessions,
        "val_session_membership_sha256": hashlib.sha256(_canonical_json_bytes(val_sessions)).hexdigest(),
        "val_class_membership": sorted(stats["idsafe"]["val"]["class_counts"]),
        "val_scene_membership": {
            key: sorted(value) for key, value in sorted(val_scene.items())
        },
        "val_summary": stats["idsafe"]["val"],
    }
    view_raw = _canonical_json_bytes(view_payload)
    view_record = _record_for_bytes(
        "pack_comparison/selection_pack_view.json",
        view_raw,
        rows=1,
        schema="val_only_selection_view_v1",
    )

    legacy_identity = {
        "merged_samples": legacy["merged_samples"],
        "splits": legacy["splits"],
        "session_usage": legacy["session_usage"],
        "legacy_checkpoint_input_provenance": "legacy_unbound",
    }
    idsafe_identity = {
        "merged_samples": idsafe["merged_record"],
        "splits": idsafe["splits"],
        "session_usage": idsafe["session_usage"],
    }
    initial_state = classify_initial_lineage(legacy_identity, idsafe_identity)
    initial_payload = {
        "artifact_kind": "idsafe_initial_lineage_state",
        "schema_version": 1,
        "initial_state": initial_state,
        "allowed_next_states": ["candidate_trained_selection_required"],
        "pack_comparison": comparison_record,
        "selection_pack_view": view_record,
        "legacy_inventory_lock_sha256": legacy["lock_record"]["sha256"],
        "data_manifest_sha256": idsafe["manifest_record_project"]["sha256"],
        "split_manifest_sha256": idsafe["split_manifest_record_project"]["sha256"],
        "data_equivalence": equivalence["all_data_bytes_and_sessions_equal"],
        "legacy_checkpoint_input_provenance": "legacy_unbound",
    }
    validate_initial_lineage_state(initial_payload)
    initial_raw = _canonical_json_bytes(initial_payload)
    initial_record = _record_for_bytes(
        "pack_comparison/initial_lineage_state.json",
        initial_raw,
        rows=1,
        schema="idsafe_initial_lineage_state_v1",
    )
    control_payload = {
        "artifact_kind": "idsafe_pack_comparison_control_record",
        "schema_version": 1,
        "status": "pass",
        "comparison_config": comparison_config_record,
        "legacy_inventory_lock": legacy["lock_record"],
        "data_manifest": idsafe["manifest_record_project"],
        "split_manifest": idsafe["split_manifest_record_project"],
        "pack_comparison": comparison_record,
        "selection_pack_view": view_record,
        "initial_lineage_state": initial_record,
    }
    validate_selection_pack_view(
        view_raw,
        control_payload,
        pack_comparison_raw=comparison_raw,
        data_manifest_raw=idsafe["manifest_raw"],
        split_manifest_raw=idsafe["split_manifest_raw"],
    )
    control_raw = _canonical_json_bytes(control_payload)
    control_record = _record_for_bytes(
        "pack_comparison/control_record.json",
        control_raw,
        rows=1,
        schema="idsafe_pack_comparison_control_record_v1",
    )
    return (
        {
            "pack_comparison.json": comparison_raw,
            "selection_pack_view.json": view_raw,
            "initial_lineage_state.json": initial_raw,
            "control_record.json": control_raw,
        },
        {
            "comparison": comparison_record,
            "view": view_record,
            "initial": initial_record,
            "control": control_record,
        },
    )


def _git(args: Sequence[str]) -> bytes:
    completed = subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return completed.stdout


def _capture_git_state() -> dict[str, object]:
    revision = _git(["rev-parse", "HEAD"]).decode("ascii").strip()
    if _HEX40.fullmatch(revision) is None:
        raise RuntimeError("git revision is not lowercase 40-hex")
    raw = _git(["status", "--porcelain=v1", "-z", "--untracked-files=all"])
    fields = raw.split(b"\0")
    entries: list[dict[str, str]] = []
    index = 0
    while index < len(fields) and fields[index]:
        field = fields[index]
        if len(field) < 4 or field[2:3] != b" ":
            raise RuntimeError("unexpected git porcelain record")
        status_value = field[:2].decode("ascii")
        path_text = field[3:].decode("utf-8", errors="strict")
        if status_value[0] in {"R", "C"} or status_value[1] in {"R", "C"}:
            raise ValueError("renamed/copied dirty paths are not accepted for formal runs")
        logical = _portable_path(path_text, label="git dirty path")
        path = PROJECT_ROOT.joinpath(*PurePosixPath(logical).parts)
        if path.exists():
            snapshot = _snapshot_file(path, label=f"git dirty path {logical}", load=False, max_bytes=_MAX_BINARY)
            blob = snapshot.binding.sha256
        else:
            blob = hashlib.sha256(b"<missing>\n").hexdigest()
        entries.append({"path": logical, "status": status_value, "blob_sha256": blob})
        index += 1
    entries.sort(key=lambda item: item["path"])
    paths = [item["path"] for item in entries]
    if len(paths) != len(set(paths)):
        raise RuntimeError("duplicate git dirty path")
    return {
        "git_revision": revision,
        "git_dirty": bool(entries),
        "git_dirty_paths": paths,
        "git_dirty_content_sha256": hashlib.sha256(_canonical_json_bytes(entries)).hexdigest(),
    }


def _run_context(run_id: str, owner_mode: str, git_state: Mapping[str, object]) -> dict[str, object]:
    return {
        "artifact_kind": "idsafe_run_context",
        "schema_version": 1,
        "run_id": run_id,
        "git_revision": git_state["git_revision"],
        "git_dirty": git_state["git_dirty"],
        "git_dirty_paths": git_state["git_dirty_paths"],
        "git_dirty_content_sha256": git_state["git_dirty_content_sha256"],
        "owner_mode": owner_mode,
    }


@dataclass
class _RunOwnership:
    run_root: Path
    run_identity: tuple[int, int, int]
    context_raw: bytes
    context_identity: tuple[int, int, int]
    bootstrapped: bool


def _write_exclusive(path: Path, raw: bytes) -> tuple[int, int, int]:
    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
        identity = _identity(os.fstat(handle.fileno()))
    snapshot = _snapshot_file(path, label=f"published {path.name}", load=True, max_bytes=_MAX_METADATA)
    if snapshot.raw != raw or snapshot.binding.identity != identity:
        raise RuntimeError(f"exclusive write verification failed: {path}")
    return identity


def _prepare_run_root(
    output_root_arg: str,
    run_id: str,
    owner_mode: str,
    git_state: Mapping[str, object],
) -> _RunOwnership:
    output_logical = _portable_path(output_root_arg, label="--output-root")
    if output_logical != "outputs" and not output_logical.startswith("outputs/"):
        raise ValueError("--output-root must remain below PROJECT_ROOT/outputs")
    output_root = PROJECT_ROOT.joinpath(*PurePosixPath(output_logical).parts)
    _require_plain_chain(PROJECT_ROOT, output_root, file=False, label="output root")
    run_root = output_root / run_id
    context_payload = _run_context(run_id, owner_mode, git_state)
    context_raw = _canonical_json_bytes(context_payload)
    bootstrapped = False
    written_context_identity: tuple[int, int, int] | None = None
    if not os.path.lexists(run_root):
        if owner_mode == "authority_parent":
            raise FileNotFoundError("authority_parent requires an existing parent-owned run root")
        run_root.mkdir(exist_ok=False)
        bootstrapped = True
        run_info = _require_plain_directory(run_root, label="bootstrapped run root")
        try:
            written_context_identity = _write_exclusive(
                run_root / "run_context.json", context_raw
            )
        except Exception:
            if _identity(_require_plain_directory(run_root, label="failed run root")) == _identity(run_info):
                try:
                    run_root.rmdir()
                except OSError:
                    pass
            raise
    run_info = _require_plain_directory(run_root, label="run root")
    context_path = run_root / "run_context.json"
    context_snapshot = _snapshot_file(
        context_path, label="run context", load=True, max_bytes=_MAX_METADATA
    )
    if context_snapshot.raw != context_raw:
        try:
            existing = _parse_canonical_json(context_snapshot.raw or b"", label="run context")
        except ValueError:
            existing = None
        if type(existing) is dict and existing.get("artifact_kind") == "idsafe_release_run_context":
            expected_mode = {
                "authority_parent": "authority",
                "selection_staging": "selection_staging",
            }.get(owner_mode)
            if expected_mode is None or existing.get("mode") != expected_mode:
                raise ValueError("run_context owner_mode mismatch")
            if (
                set(existing)
                != {
                    "artifact_kind",
                    "environment",
                    "mode",
                    "run_id",
                    "schema_version",
                    "source",
                }
                or existing.get("run_id") != run_id
                or existing.get("schema_version") != 1
                or type(existing.get("environment")) is not dict
                or existing.get("source") != dict(git_state)
            ):
                raise ValueError(
                    "run_context does not match current run/revision/dirty snapshot"
                )
            context_raw = context_snapshot.raw or b""
        else:
            if type(existing) is dict and existing.get("owner_mode") != owner_mode:
                raise ValueError("run_context owner_mode mismatch")
            raise ValueError("run_context does not match current run/revision/dirty snapshot")
    if (
        written_context_identity is not None
        and context_snapshot.binding.identity != written_context_identity
    ):
        raise RuntimeError("bootstrapped run_context identity changed")
    for sealed in ("run_manifest.json", "selection_staging_manifest.json", ".closed"):
        if os.path.lexists(run_root / sealed):
            raise ValueError("cannot append pack_comparison to a closed or sealed run")
    component = run_root / "pack_comparison"
    if os.path.lexists(component):
        raise FileExistsError(f"pack_comparison component already exists: {component}")
    return _RunOwnership(
        run_root=run_root,
        run_identity=_identity(run_info),
        context_raw=context_raw,
        context_identity=context_snapshot.binding.identity,
        bootstrapped=bootstrapped,
    )


def _cleanup_owned_run(
    ownership: _RunOwnership,
    component: Path | None,
    expected: Mapping[str, bytes],
    *,
    component_identity: tuple[int, int, int] | None = None,
    file_identities: Mapping[str, tuple[int, int, int]] | None = None,
) -> None:
    def owned_file_matches(item: Path, raw: bytes, identity: tuple[int, int, int]) -> bool:
        try:
            snapshot = _snapshot_file(
                item,
                label="owned failed artifact",
                load=True,
                max_bytes=_MAX_METADATA,
            )
        except (OSError, ValueError, RuntimeError):
            return False
        return snapshot.binding.identity == identity and snapshot.raw == raw

    if component is not None and os.path.lexists(component):
        try:
            info = _require_plain_directory(component, label="failed component")
            entries = list(component.iterdir())
            identities = {} if file_identities is None else file_identities
            if (
                component_identity is not None
                and _identity(info) == component_identity
                and all(
                    item.name in expected
                    and item.name in identities
                    and owned_file_matches(
                        item, expected[item.name], identities[item.name]
                    )
                    for item in entries
                )
                and _identity(
                    _require_plain_directory(component, label="owned failed component")
                )
                == component_identity
                and {item.name for item in component.iterdir()}
                == {item.name for item in entries}
            ):
                for item in entries:
                    identity = identities[item.name]
                    if not owned_file_matches(item, expected[item.name], identity):
                        return
                    item.unlink()
                if (
                    _identity(
                        _require_plain_directory(
                            component, label="owned failed component"
                        )
                    )
                    == component_identity
                    and not any(component.iterdir())
                ):
                    component.rmdir()
        except (OSError, ValueError):
            pass
    if not ownership.bootstrapped:
        return
    try:
        if _identity(_require_plain_directory(ownership.run_root, label="owned run root")) != ownership.run_identity:
            return
        entries = list(ownership.run_root.iterdir())
        context = ownership.run_root / "run_context.json"
        context_snapshot = _snapshot_file(
            context,
            label="owned run context",
            load=True,
            max_bytes=_MAX_METADATA,
        )
        if (
            entries == [context]
            and context_snapshot.binding.identity == ownership.context_identity
            and context_snapshot.raw == ownership.context_raw
            and list(ownership.run_root.iterdir()) == [context]
            and _identity(_require_plain_directory(ownership.run_root, label="owned run root"))
            == ownership.run_identity
        ):
            context.unlink()
            ownership.run_root.rmdir()
    except (OSError, ValueError):
        return


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _before_publication_hook() -> None:
    """Test seam executed before the terminal immutable-input snapshot."""


def _publish_component(
    ownership: _RunOwnership,
    payloads: Mapping[str, bytes],
    records: Mapping[str, Mapping[str, Any]],
    *,
    run_id: str,
    command: Sequence[str],
    started_at: str,
    git_state: Mapping[str, object],
    ledger: _InputLedger,
) -> Path:
    component = ownership.run_root / "pack_comparison"
    expected = dict(payloads)
    component_created = False
    component_identity: tuple[int, int, int] | None = None
    written_identities: dict[str, tuple[int, int, int]] = {}
    try:
        _before_publication_hook()
        ledger.verify_terminal()
        terminal_git_state = _capture_git_state()
        if not _same_exact_value(terminal_git_state, dict(git_state)):
            raise RuntimeError("git state drifted before component publication")
        component.mkdir(exist_ok=False)
        component_created = True
        component_identity = _identity(_require_plain_directory(component, label="pack comparison component"))
        for name in (
            "pack_comparison.json",
            "selection_pack_view.json",
            "initial_lineage_state.json",
            "control_record.json",
        ):
            written_identities[name] = _write_exclusive(component / name, payloads[name])
            if _identity(_require_plain_directory(component, label="pack comparison component")) != component_identity:
                raise RuntimeError("pack comparison component identity changed")
        completed_at = _utc_now()
        envelope = {
            "artifact_kind": "idsafe_pack_comparison_run_envelope",
            "schema_version": 1,
            "status": "pass",
            "run_id": run_id,
            "component": "pack_comparison",
            "command": list(command),
            "started_at_utc": started_at,
            "completed_at_utc": completed_at,
            "git_revision": git_state["git_revision"],
            "git_dirty": git_state["git_dirty"],
            "control_record": dict(records["control"]),
        }
        envelope_raw = _canonical_json_bytes(envelope)
        expected["run_envelope.json"] = envelope_raw
        written_identities["run_envelope.json"] = _write_exclusive(
            component / "run_envelope.json", envelope_raw
        )
        if _identity(_require_plain_directory(component, label="pack comparison component")) != component_identity:
            raise RuntimeError("pack comparison component identity changed after envelope")
        if {item.name for item in component.iterdir()} != set(expected):
            raise RuntimeError("pack comparison component inventory mismatch")
        # Final generated-artifact descriptor check. No callback or mutation follows it.
        for name, raw in expected.items():
            resolved = _resolve_run_artifact(
                ownership.run_root,
                f"pack_comparison/{name}",
                label=f"final generated artifact {name}",
            )
            snapshot = _snapshot_file(
                resolved,
                label=f"final generated artifact {name}",
                load=True,
                max_bytes=_MAX_METADATA,
            )
            if snapshot.raw != raw:
                raise RuntimeError(f"generated artifact changed before completion: {name}")
        return component
    except Exception:
        _cleanup_owned_run(
            ownership,
            component if component_created else None,
            expected,
            component_identity=component_identity,
            file_identities=written_identities,
        )
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--run-owner-mode", choices=sorted(_RUN_MODES), required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_argv)
    run_id = _portable_component(args.run_id, label="--run-id")
    started_at = _utc_now()
    ledger = _InputLedger()
    config, config_raw, _ = _load_configuration(ledger, args.config)
    idsafe = _load_idsafe_authority(ledger, config)
    legacy = _load_legacy_authority(ledger, config, idsafe)
    if not _same_exact_value(legacy["session_usage"], idsafe["session_usage"]):
        raise ValueError("legacy/idsafe session usage drift is not a valid comparison input")
    payloads, records = _materialize_payloads(ledger, config, config_raw, legacy, idsafe)
    git_state = _capture_git_state()
    ownership = _prepare_run_root(args.output_root, run_id, args.run_owner_mode, git_state)
    command = [str(sys.argv[0]) if argv is None else "scripts/compare_motion_packs.py", *raw_argv]
    try:
        component = _publish_component(
            ownership,
            payloads,
            records,
            run_id=run_id,
            command=command,
            started_at=started_at,
            git_state=git_state,
            ledger=ledger,
        )
    except Exception:
        _cleanup_owned_run(ownership, None, payloads)
        raise
    result = {
        "status": "pass",
        "run_id": run_id,
        "component": str(component),
        "initial_state": json.loads(payloads["initial_lineage_state.json"])["initial_state"],
        "test_rows_decoded": False,
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return result


if __name__ == "__main__":
    main()
