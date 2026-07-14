#!/usr/bin/env python3
"""Split motion sample JSONL by session to avoid trajectory leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import stat
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Dict, Iterable, List, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_FORMAL_USAGES = frozenset({"train", "val", "test", "qualitative_only"})
_OBJECT_RECORD_KEYS = frozenset(
    {"logical_path", "sha256", "size_bytes", "row_count", "schema"}
)
_FORMAL_MANIFEST_KEYS = frozenset(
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
_FORMAL_CLIP_KEYS = frozenset(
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
_BINARY_CHUNK_SIZE = 1024 * 1024
_MAX_CANONICAL_JSON_BYTES = 32 * 1024 * 1024
_WINDOWS_RESERVED_COMPONENTS = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{index}" for index in range(1, 10)),
        *(f"LPT{index}" for index in range(1, 10)),
    }
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--input", type=Path, required=True, help="Input motion_samples.jsonl.")
    p.add_argument("--output-dir", type=Path, required=True, help="Directory for train/val/test JSONL and manifest.")
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prefix", type=str, default="motion_samples")
    p.add_argument("--pack-config", type=Path, default=None, help="Optional public-video pack config with per-session usage roles.")
    p.add_argument("--data-manifest", type=Path, default=None)
    p.add_argument("--require-versioned-manifest", action="store_true")
    p.add_argument("--verify-existing", action="store_true")
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--output-root", type=Path, default=None)
    args = p.parse_args(raw_argv)
    if args.require_versioned_manifest:
        if args.data_manifest is None or args.pack_config is None:
            p.error(
                "--require-versioned-manifest requires both --data-manifest and --pack-config"
            )
        if (args.run_id is None) != (args.output_root is None):
            p.error("--run-id and --output-root must be provided together")
        if args.run_id is not None and not args.verify_existing:
            p.error("paired --run-id/--output-root are allowed only with --verify-existing")
        if args.prefix != "motion_samples":
            p.error("formal split uses the fixed motion_samples output prefix")
        explicit_legacy_allocation = [
            flag
            for flag in ("--seed", "--val-ratio", "--test-ratio")
            if any(token == flag or token.startswith(flag + "=") for token in raw_argv)
        ]
        if explicit_legacy_allocation:
            p.error(
                "formal split rejects legacy allocation flags: "
                + ", ".join(explicit_legacy_allocation)
            )
    else:
        formal_only = []
        if args.data_manifest is not None:
            formal_only.append("--data-manifest")
        if args.verify_existing:
            formal_only.append("--verify-existing")
        if args.run_id is not None:
            formal_only.append("--run-id")
        if args.output_root is not None:
            formal_only.append("--output-root")
        if formal_only:
            p.error(
                "formal-only flags require --require-versioned-manifest: "
                + ", ".join(formal_only)
            )
    return args


def read_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def session_id(row: Dict[str, Any]) -> str:
    value = row.get("session_id", row.get("sessionId"))
    if value is None or str(value).strip() == "":
        return "__missing_session__"
    return str(value)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    n = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def allocate_sessions(sessions: List[str], val_ratio: float, test_ratio: float, seed: int) -> Dict[str, str]:
    if len(sessions) < 2:
        raise ValueError("session split requires at least 2 distinct session_id values")
    rng = random.Random(seed)
    shuffled = sessions[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_test = int(round(n * max(0.0, min(0.8, test_ratio))))
    n_val = int(round(n * max(0.0, min(0.8, val_ratio))))
    if test_ratio > 0:
        n_test = max(1, n_test)
    if val_ratio > 0:
        n_val = max(1, n_val)
    while n_test + n_val >= n:
        if n_test >= n_val and n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            break
    roles: Dict[str, str] = {}
    for sid in shuffled[:n_test]:
        roles[sid] = "test"
    for sid in shuffled[n_test : n_test + n_val]:
        roles[sid] = "val"
    for sid in shuffled[n_test + n_val :]:
        roles[sid] = "train"
    return roles


def load_pack_roles(path: Path, sessions: List[str]) -> Dict[str, str]:
    import yaml

    with path.open("r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    configured: Dict[str, str] = {}
    for clip in cfg.get("clips", []):
        sid = str(clip.get("session_id") or clip.get("id") or "").strip()
        usage = str(clip.get("usage", "train")).strip().lower()
        if usage == "qualitative_only":
            usage = "ignore"
        if sid:
            configured[sid] = usage
    allowed = {"train", "val", "test", "ignore"}
    bad_roles = {sid: role for sid, role in configured.items() if role not in allowed}
    if bad_roles:
        raise ValueError(f"Unknown usage roles in {path}: {bad_roles}")
    missing = [sid for sid in sessions if sid not in configured]
    if missing:
        raise ValueError(f"Sessions missing from pack config usage roles: {missing}")
    return {sid: configured[sid] for sid in sessions}


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    classes: Counter[str] = Counter()
    sessions = set()
    history_lengths: Counter[int] = Counter()
    future_lengths: Counter[int] = Counter()
    for row in rows:
        sessions.add(session_id(row))
        history = row.get("history") or []
        future = row.get("future") or []
        history_lengths[len(history)] += 1
        future_lengths[len(future)] += 1
        if history:
            classes[str(history[-1].get("class_name", "unknown"))] += 1
    return {
        "num_samples": len(rows),
        "num_sessions": len(sessions),
        "class_counts": dict(sorted(classes.items())),
        "history_lengths": {str(k): v for k, v in sorted(history_lengths.items())},
        "future_lengths": {str(k): v for k, v in sorted(future_lengths.items())},
    }


def _canonical_json_bytes(payload: object) -> bytes:
    try:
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
    except (TypeError, ValueError) as exc:
        raise ValueError(f"payload is not canonical JSON: {exc}") from exc


def _require_exact_dict(value: object, keys: set[str] | frozenset[str], *, label: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise ValueError(f"{label} must be an object")
    actual = set(value)
    if actual != set(keys):
        raise ValueError(
            f"{label} schema keys mismatch: actual={sorted(actual)} expected={sorted(keys)}"
        )
    return dict(value)


def _require_exact_int(value: object, *, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an exact integer >= {minimum}")
    return value


def _require_sha256(value: object, *, label: str) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _portable_component(value: object, *, label: str) -> str:
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{label} must be an exact non-empty string")
    pure = PurePosixPath(value)
    if (
        pure.is_absolute()
        or len(pure.parts) != 1
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or re.match(r"^[A-Za-z]:", value)
        or re.search(r'[\x00-\x1f<>:"|?*]', value)
        or value.endswith((" ", "."))
        or value.split(".", 1)[0].upper() in _WINDOWS_RESERVED_COMPONENTS
    ):
        raise ValueError(f"{label} must be one portable path component: {value!r}")
    return value


def _portable_logical_path(value: object, *, label: str) -> str:
    if type(value) is not str or not value or value != value.strip() or "\\" in value:
        raise ValueError(f"{label} must be a portable POSIX relative path")
    if value.startswith(("//", "\\\\")) or re.match(r"^[A-Za-z]:", value):
        raise ValueError(f"{label} must not be drive-qualified or UNC")
    pure = PurePosixPath(value)
    if (
        pure.is_absolute()
        or pure.as_posix() != value
        or any(part in {"", ".", ".."} for part in pure.parts)
    ):
        raise ValueError(f"{label} must be canonical and relative: {value!r}")
    for index, part in enumerate(pure.parts):
        _portable_component(part, label=f"{label} component[{index}]")
    return value


def _is_link_or_reparse(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_reparse_tag", 0))


def _require_plain_directory(path: Path, *, label: str) -> os.stat_result:
    try:
        info = os.stat(path, follow_symlinks=False)
    except OSError as exc:
        raise FileNotFoundError(f"{label} is missing or unresolvable: {path}") from exc
    if _is_link_or_reparse(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"{label} must be a plain directory: {path}")
    return info


def _require_plain_file(path: Path, *, label: str) -> os.stat_result:
    try:
        info = os.stat(path, follow_symlinks=False)
    except OSError as exc:
        raise FileNotFoundError(f"{label} is missing or unresolvable: {path}") from exc
    if _is_link_or_reparse(info) or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{label} must be a plain file: {path}")
    return info


def _require_plain_directory_ancestry(path: Path, *, label: str) -> os.stat_result:
    absolute = Path(os.path.abspath(path))
    for ancestor in reversed(absolute.parents):
        _require_plain_directory(ancestor, label=f"{label} ancestor")
    return _require_plain_directory(absolute, label=label)


def _require_plain_file_ancestry(path: Path, *, label: str) -> os.stat_result:
    absolute = Path(os.path.abspath(path))
    _require_plain_directory_ancestry(absolute.parent, label=f"{label} parent")
    return _require_plain_file(absolute, label=label)


def _stat_identity(info: os.stat_result) -> tuple[int, int]:
    return int(info.st_dev), int(info.st_ino)


def _require_bound_open_file(
    fp: BinaryIO,
    expected: os.stat_result,
    *,
    label: str,
) -> tuple[int, int]:
    opened = os.fstat(fp.fileno())
    if not stat.S_ISREG(opened.st_mode):
        raise ValueError(f"{label} opened descriptor must be a regular file")
    opened_identity = _stat_identity(opened)
    if opened_identity != _stat_identity(expected):
        raise RuntimeError(
            f"{label} opened descriptor identity differs from the authenticated path"
        )
    return opened_identity


def _requested_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _same_lexical_path(left: Path, right: Path) -> bool:
    return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))


def _pack_object_path(pack_root: Path, logical_path: object, *, label: str) -> Path:
    logical = _portable_logical_path(logical_path, label=label)
    return pack_root / Path(*PurePosixPath(logical).parts)


def _require_plain_pack_file(pack_root: Path, logical_path: object, *, label: str) -> Path:
    candidate = _pack_object_path(pack_root, logical_path, label=label)
    current = pack_root
    parts = PurePosixPath(str(logical_path)).parts
    for index, part in enumerate(parts):
        current = current / part
        if index == len(parts) - 1:
            _require_plain_file(current, label=label)
        else:
            _require_plain_directory(current, label=f"{label} parent")
    return candidate


def _read_bounded_bytes(path: Path, *, label: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    before = _require_plain_file_ancestry(path, label=label)
    with open(path, "rb") as fp:
        opened_identity = _require_bound_open_file(fp, before, label=label)
        while True:
            chunk = fp.read(_BINARY_CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_CANONICAL_JSON_BYTES:
                raise ValueError(f"{label} exceeds {_MAX_CANONICAL_JSON_BYTES} bytes")
            chunks.append(bytes(chunk))
        if _stat_identity(os.fstat(fp.fileno())) != opened_identity:
            raise RuntimeError(f"{label} opened descriptor identity changed during read")
    after = _require_plain_file_ancestry(path, label=label)
    if _stat_identity(after) != opened_identity:
        raise RuntimeError(f"{label} path identity changed during bounded read")
    return b"".join(chunks)


def _parse_canonical_json(raw: bytes, *, path: Path, label: str) -> dict[str, Any]:
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
        raise ValueError(f"{label} must be canonical UTF-8/LF JSON: {path}")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid {label}: {path}: {exc}") from exc
    if type(payload) is not dict:
        raise ValueError(f"{label} root must be an object: {path}")
    if _canonical_json_bytes(payload) != raw:
        raise ValueError(f"{label} is not canonical JSON: {path}")
    return dict(payload)


def _write_exclusive_bytes(path: Path, raw: bytes) -> None:
    with open(path, "xb") as fp:
        fp.write(raw)


def _validate_object_record(
    value: object,
    *,
    label: str,
    expected_logical_path: str | None = None,
    expected_schema: str | None = None,
    expected_row_count: int | None = None,
) -> dict[str, Any]:
    record = _require_exact_dict(value, _OBJECT_RECORD_KEYS, label=label)
    logical_path = _portable_logical_path(record["logical_path"], label=f"{label}.logical_path")
    _require_sha256(record["sha256"], label=f"{label}.sha256")
    _require_exact_int(record["size_bytes"], label=f"{label}.size_bytes")
    row_count = _require_exact_int(record["row_count"], label=f"{label}.row_count")
    if type(record["schema"]) is not str or not record["schema"]:
        raise ValueError(f"{label}.schema must be a non-empty string")
    if expected_logical_path is not None and logical_path != expected_logical_path:
        raise ValueError(f"{label}.logical_path mismatch")
    if expected_schema is not None and record["schema"] != expected_schema:
        raise ValueError(f"{label}.schema mismatch")
    if expected_row_count is not None and row_count != expected_row_count:
        raise ValueError(f"{label}.row_count mismatch")
    return record


def _sha256_and_size(path: Path, *, sink: BinaryIO | None = None, aggregate: Any = None) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    before = _require_plain_file_ancestry(path, label="binary object")
    with open(path, "rb") as fp:
        opened_identity = _require_bound_open_file(
            fp,
            before,
            label="binary object",
        )
        while True:
            chunk = fp.read(_BINARY_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
            if aggregate is not None:
                aggregate.update(chunk)
            if sink is not None:
                sink.write(chunk)
        if _stat_identity(os.fstat(fp.fileno())) != opened_identity:
            raise RuntimeError(
                f"binary object opened descriptor identity changed during read: {path}"
            )
    after = _require_plain_file_ancestry(path, label="binary object")
    if _stat_identity(after) != opened_identity:
        raise RuntimeError(f"binary object path identity changed during read: {path}")
    return digest.hexdigest(), size


def _verify_digest_record(path: Path, record: Mapping[str, Any], *, label: str) -> tuple[str, int]:
    actual_sha256, actual_size = _sha256_and_size(path)
    if actual_sha256 != record["sha256"] or actual_size != record["size_bytes"]:
        raise ValueError(f"{label} SHA-256/size mismatch")
    return actual_sha256, actual_size


def _validate_envelope(
    envelope: object,
    *,
    manifest_raw: bytes,
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = _require_exact_dict(
        envelope,
        {"logical_root", "manifest", "schema_version", "staging_ownership"},
        label="build_envelope",
    )
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("build_envelope.schema_version must be exact integer 1")
    logical_root = _portable_component(payload["logical_root"], label="build_envelope.logical_root")
    ownership = _require_exact_dict(
        payload["staging_ownership"],
        {"nonce"},
        label="build_envelope.staging_ownership",
    )
    if type(ownership["nonce"]) is not str or re.fullmatch(r"[0-9a-f]{32}", ownership["nonce"]) is None:
        raise ValueError("build_envelope staging nonce is invalid")
    record = _validate_object_record(
        payload["manifest"],
        label="build_envelope.manifest",
        expected_logical_path="manifest.json",
        expected_schema="idsafe_motion_pack_manifest_v2",
        expected_row_count=1,
    )
    if record["sha256"] != hashlib.sha256(manifest_raw).hexdigest():
        raise ValueError("build_envelope manifest SHA-256 mismatch")
    if record["size_bytes"] != len(manifest_raw):
        raise ValueError("build_envelope manifest size mismatch")
    return {**payload, "logical_root": logical_root}, record


def _load_manifest_authority(data_manifest_arg: Path) -> dict[str, Any]:
    manifest_path = _requested_path(data_manifest_arg)
    if manifest_path.name != "manifest.json":
        raise ValueError("--data-manifest must name pack-root manifest.json")
    pack_root = manifest_path.parent
    _require_plain_directory(pack_root, label="pack root")
    _require_plain_file(manifest_path, label="data manifest")
    envelope_path = pack_root / "build_envelope.json"
    _require_plain_file(envelope_path, label="build envelope")
    envelope_raw = _read_bounded_bytes(envelope_path, label="build envelope")
    manifest_raw = _read_bounded_bytes(manifest_path, label="data manifest")
    envelope = _parse_canonical_json(
        envelope_raw,
        path=envelope_path,
        label="build envelope",
    )
    envelope, manifest_record = _validate_envelope(
        envelope,
        manifest_raw=manifest_raw,
    )
    manifest = _parse_canonical_json(
        manifest_raw,
        path=manifest_path,
        label="data manifest",
    )
    manifest = _require_exact_dict(manifest, _FORMAL_MANIFEST_KEYS, label="data manifest")
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 2:
        raise ValueError("data manifest schema_version must be exact integer 2")
    logical_root = _portable_component(manifest["logical_root"], label="data manifest logical_root")
    if logical_root != envelope["logical_root"] or logical_root != pack_root.name:
        raise ValueError("envelope/data manifest logical_root mismatch")
    if type(manifest["name"]) is not str or manifest["name"] != logical_root:
        raise ValueError("data manifest name must equal logical_root")
    _validate_object_record(
        manifest["recipe"],
        label="data manifest recipe",
        expected_schema="derived_pack_recipe_yaml_v1",
        expected_row_count=1,
    )
    if type(manifest["tracker_type"]) is not str or manifest["tracker_type"] != "byte_track":
        raise ValueError("data manifest tracker_type must be byte_track")
    if type(manifest["tracker_contract"]) is not dict:
        raise ValueError("data manifest tracker_contract must be an object")
    if type(manifest["include_qualitative"]) is not bool:
        raise ValueError("data manifest include_qualitative must be an exact bool")
    source_pack = _require_exact_dict(
        manifest["source_pack"],
        {"name", "config"},
        label="data manifest source_pack",
    )
    if type(source_pack["name"]) is not str or not source_pack["name"]:
        raise ValueError("data manifest source_pack.name must be a non-empty string")
    config_record = _validate_object_record(
        source_pack["config"],
        label="data manifest source_pack.config",
        expected_schema="source_pack_config_yaml_v1",
        expected_row_count=1,
    )
    merged_record = _validate_object_record(
        manifest["merged_samples"],
        label="data manifest merged_samples",
        expected_logical_path="merged_motion_samples.jsonl",
        expected_schema="motion_prediction_samples_jsonl_v1",
    )
    raw_clips = manifest["clips"]
    if type(raw_clips) is not list:
        raise ValueError("data manifest clips must be a list")
    clips: list[dict[str, Any]] = []
    seen: set[str] = set()
    ordered_sessions: list[str] = []
    usage_counts: Counter[str] = Counter()
    for index, raw_clip in enumerate(raw_clips):
        clip = _require_exact_dict(raw_clip, _FORMAL_CLIP_KEYS, label=f"clip[{index}]")
        sid = _portable_component(clip["session_id"], label=f"clip[{index}].session_id")
        if clip["id"] != sid or type(clip["id"]) is not str:
            raise ValueError(f"clip[{index}] id/session_id mismatch")
        if sid in seen:
            raise ValueError(f"duplicate data manifest session_id: {sid}")
        seen.add(sid)
        ordered_sessions.append(sid)
        usage = clip["usage"]
        if type(usage) is not str or usage not in _FORMAL_USAGES:
            raise ValueError(f"clip {sid} usage is invalid")
        scene_tags = clip["scene_tags"]
        if (
            type(scene_tags) is not list
            or any(type(tag) is not str or not tag for tag in scene_tags)
            or scene_tags != sorted(set(scene_tags))
        ):
            raise ValueError(f"clip {sid} scene_tags must be unique sorted strings")
        if type(clip["tracker_contract"]) is not dict:
            raise ValueError(f"clip {sid} tracker_contract must be an object")
        if clip["tracker_contract"] != manifest["tracker_contract"]:
            raise ValueError(f"clip {sid} tracker_contract mismatch")
        if type(clip["parameters"]) is not dict:
            raise ValueError(f"clip {sid} parameters must be an object")
        if type(clip["status"]) is not str or clip["status"] != "derived_from_frozen_frames":
            raise ValueError(f"clip {sid} status mismatch")
        frames_logical = f"clips/{sid}/frames.jsonl"
        _validate_object_record(
            clip["source_frames"],
            label=f"clip {sid} source_frames",
            expected_logical_path=frames_logical,
            expected_schema="frame_detections_jsonl_v1",
        )
        _validate_object_record(
            clip["frames"],
            label=f"clip {sid} frames",
            expected_logical_path=frames_logical,
            expected_schema="frame_detections_jsonl_v1",
        )
        motion = _validate_object_record(
            clip["motion_samples"],
            label=f"clip {sid} motion_samples",
            expected_logical_path=f"clips/{sid}/motion_samples.jsonl",
            expected_schema="motion_prediction_samples_jsonl_v1",
        )
        _validate_object_record(
            clip["track_diagnostics"],
            label=f"clip {sid} track_diagnostics",
            expected_logical_path=f"clips/{sid}/track_diagnostics.json",
            expected_schema="track_diagnostics_json_v1",
            expected_row_count=1,
        )
        usage_counts[usage] += 1
        clips.append({**clip, "session_id": sid, "usage": usage, "motion_samples": motion})
    if ordered_sessions != sorted(ordered_sessions):
        raise ValueError("data manifest clips must use canonical session_id order")
    declared_usage = manifest["usage_counts"]
    if type(declared_usage) is not dict or any(
        type(key) is not str or type(value) is not int or value < 0
        for key, value in declared_usage.items()
    ):
        raise ValueError("data manifest usage_counts must use exact string/integer types")
    if declared_usage != dict(sorted(usage_counts.items())):
        raise ValueError("data manifest usage_counts mismatch")
    return {
        "pack_root": pack_root,
        "manifest_path": manifest_path,
        "envelope_path": envelope_path,
        "manifest_raw": manifest_raw,
        "envelope_raw": envelope_raw,
        "manifest": manifest,
        "manifest_record": manifest_record,
        "logical_root": logical_root,
        "config_record": config_record,
        "merged_record": merged_record,
        "clips": clips,
        "include_qualitative": manifest["include_qualitative"],
    }


def _load_pack_config_authority(
    authority: Mapping[str, Any],
    explicit_path: Path,
) -> tuple[bytes, dict[str, str]]:
    record = authority["config_record"]
    logical = _portable_logical_path(record["logical_path"], label="pack_config.logical_path")
    if logical != "configs/public_video_v2.yaml":
        raise ValueError(
            "pack_config.logical_path must be exactly configs/public_video_v2.yaml"
        )
    project_path = PROJECT_ROOT / Path(*PurePosixPath(logical).parts)
    explicit = _requested_path(explicit_path)
    _require_plain_directory_ancestry(PROJECT_ROOT, label="project root")
    _require_plain_pack_file(
        PROJECT_ROOT,
        logical,
        label="authenticated pack config",
    )
    _require_plain_file_ancestry(explicit, label="explicit pack config")
    if project_path.resolve(strict=True) != explicit.resolve(strict=True):
        raise ValueError("explicit --pack-config does not match authenticated project input")
    raw = _read_bounded_bytes(project_path, label="pack config")
    if hashlib.sha256(raw).hexdigest() != record["sha256"] or len(raw) != record["size_bytes"]:
        raise ValueError("pack config SHA-256/size mismatch")
    try:
        payload = yaml.safe_load(raw.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid pack config: {exc}") from exc
    if type(payload) is not dict or type(payload.get("clips")) is not list:
        raise ValueError("pack config clips must be a list")
    roles: dict[str, str] = {}
    for index, item in enumerate(payload["clips"]):
        if type(item) is not dict:
            raise ValueError(f"pack config clip[{index}] must be an object")
        sid = item.get("session_id", item.get("id"))
        sid = _portable_component(sid, label=f"pack config clip[{index}] session")
        if "id" in item and (type(item["id"]) is not str or item["id"] != sid):
            raise ValueError(f"pack config clip[{index}] id/session mismatch")
        if "session_id" in item and (
            type(item["session_id"]) is not str or item["session_id"] != sid
        ):
            raise ValueError(f"pack config clip[{index}] id/session mismatch")
        usage = item.get("usage")
        if type(usage) is not str or usage not in _FORMAL_USAGES:
            raise ValueError(f"pack config clip {sid} usage is invalid")
        if sid in roles:
            raise ValueError(f"duplicate pack config session: {sid}")
        roles[sid] = usage
    manifest_roles = {item["session_id"]: item["usage"] for item in authority["clips"]}
    if roles != manifest_roles:
        raise ValueError("pack config session/usage mapping differs from data manifest")
    return raw, roles


def _preflight_formal_paths(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = _requested_path(args.data_manifest)
    if manifest_path.name != "manifest.json":
        raise ValueError("--data-manifest must name manifest.json")
    pack_root = manifest_path.parent
    _require_plain_directory_ancestry(pack_root, label="pack root")
    expected_output = pack_root / "splits"
    requested_output = _requested_path(args.output_dir)
    if not _same_lexical_path(requested_output, expected_output):
        raise ValueError("formal output directory must be the fixed pack-local splits path")
    target_exists = os.path.lexists(expected_output)
    if args.verify_existing:
        if not target_exists:
            raise FileNotFoundError(f"formal split target is missing: {expected_output}")
        _require_plain_directory(expected_output, label="formal split target")
    elif target_exists:
        raise FileExistsError(f"formal split target already exists: {expected_output}")
    return {"pack_root": pack_root, "output_dir": expected_output}


def _validate_merged_input(
    authority: Mapping[str, Any],
    explicit_input: Path,
) -> tuple[Path, tuple[str, int]]:
    record = authority["merged_record"]
    expected = _require_plain_pack_file(
        authority["pack_root"],
        record["logical_path"],
        label="source merged samples",
    )
    requested = _requested_path(explicit_input)
    if not _same_lexical_path(requested, expected):
        raise ValueError("--input does not match data manifest merged_samples logical path")
    digest = _verify_digest_record(expected, record, label="source merged samples")
    return expected, digest


def _consume_clip_objects(
    authority: Mapping[str, Any],
    *,
    destinations: Mapping[str, BinaryIO] | None,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, dict[str, Any]], list[tuple[Path, str, int]]]:
    hashers = {role: hashlib.sha256() for role in ("train", "val", "test")}
    sizes = {role: 0 for role in ("train", "val", "test")}
    counts = {role: 0 for role in ("train", "val", "test")}
    excluded_count = 0
    sessions: list[dict[str, Any]] = []
    snapshots: list[tuple[Path, str, int]] = []
    include_qualitative = authority["include_qualitative"]
    for clip in authority["clips"]:
        sid = clip["session_id"]
        usage = clip["usage"]
        source_record = clip["motion_samples"]
        input_count = 0
        excluded = 0
        if usage == "qualitative_only" and not include_qualitative:
            pass
        else:
            source = _require_plain_pack_file(
                authority["pack_root"],
                source_record["logical_path"],
                label=f"clip {sid} motion samples",
            )
            if usage == "qualitative_only":
                actual_sha, actual_size = _sha256_and_size(source)
                input_count = source_record["row_count"]
                excluded = input_count
                excluded_count += excluded
            else:
                actual_sha, actual_size = _sha256_and_size(
                    source,
                    sink=None if destinations is None else destinations[usage],
                    aggregate=hashers[usage],
                )
                sizes[usage] += actual_size
                input_count = source_record["row_count"]
                counts[usage] += input_count
            if actual_sha != source_record["sha256"] or actual_size != source_record["size_bytes"]:
                raise ValueError(f"clip {sid} motion samples SHA-256/size mismatch")
            snapshots.append((source, actual_sha, actual_size))
        sessions.append(
            {
                "session_id": sid,
                "usage": usage,
                "source_motion_samples": dict(source_record),
                "input_row_count": input_count,
                "excluded_row_count": excluded,
            }
        )
    merged_count = authority["merged_record"]["row_count"]
    count_closure = {
        "merged_row_count": merged_count,
        "train_row_count": counts["train"],
        "val_row_count": counts["val"],
        "test_row_count": counts["test"],
        "excluded_row_count": excluded_count,
    }
    if sum(counts.values()) + excluded_count != merged_count:
        raise ValueError("formal split manifest-declared row-count closure mismatch")
    outputs = {
        role: {
            "logical_path": f"splits/motion_samples_{role}.jsonl",
            "sha256": hashers[role].hexdigest(),
            "size_bytes": sizes[role],
            "row_count": counts[role],
            "schema": "motion_prediction_samples_jsonl_v1",
            "usage": role,
        }
        for role in ("train", "val", "test")
    }
    return sessions, count_closure, outputs, snapshots


def _split_manifest_payload(
    authority: Mapping[str, Any],
    *,
    sessions: list[dict[str, Any]],
    count_closure: dict[str, int],
    outputs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    return {
        "artifact_kind": "idsafe_motion_samples_split_manifest",
        "count_closure": count_closure,
        "data_manifest": dict(authority["manifest_record"]),
        "include_qualitative": authority["include_qualitative"],
        "logical_root": authority["logical_root"],
        "outputs": outputs,
        "pack_config": dict(authority["config_record"]),
        "schema_version": 1,
        "sessions": sessions,
        "source_merged": dict(authority["merged_record"]),
    }


DirectoryIdentity = tuple[int, int]


def _directory_identity(path: Path) -> DirectoryIdentity:
    info = _require_plain_directory(path, label="owned staging")
    return int(info.st_dev), int(info.st_ino)


def _same_directory_identity(path: Path, expected: DirectoryIdentity) -> bool:
    try:
        return _directory_identity(path) == expected
    except (FileNotFoundError, OSError, ValueError):
        return False


def _assert_owned_directory(
    path: Path,
    expected: DirectoryIdentity,
    *,
    label: str,
) -> None:
    if not _same_directory_identity(path, expected):
        raise RuntimeError(f"{label} identity changed or became a reparse point")


def _create_owned_staging(target: Path) -> tuple[Path, str, DirectoryIdentity]:
    nonce = uuid.uuid4().hex
    staging = target.parent / f".{target.name}.staging-{nonce}"
    staging.mkdir(exist_ok=False)
    identity = _directory_identity(staging)
    try:
        _assert_owned_directory(staging, identity, label="owned split staging")
        _write_exclusive_bytes(
            staging / ".idsafe-split-staging-owner.json",
            _canonical_json_bytes({"nonce": nonce}),
        )
        _assert_owned_directory(staging, identity, label="owned split staging")
        if not _owned_marker_matches(staging, nonce):
            raise RuntimeError("owned split staging marker mismatch after creation")
    except Exception:
        if _same_directory_identity(staging, identity):
            shutil.rmtree(staging)
        raise
    return staging, nonce, identity


def _assert_owned_staging_ready(
    staging: Path,
    nonce: str,
    identity: DirectoryIdentity,
) -> None:
    _assert_owned_directory(staging, identity, label="owned split staging")
    if not _owned_marker_matches(staging, nonce):
        raise RuntimeError("owned split staging marker mismatch")
    _assert_owned_directory(staging, identity, label="owned split staging")


def _assert_owned_staging_inventory(
    staging: Path,
    identity: DirectoryIdentity,
) -> None:
    _assert_owned_directory(staging, identity, label="owned split staging")
    expected = {
        ".idsafe-split-staging-owner.json",
        "motion_samples_split_manifest.json",
        "motion_samples_train.jsonl",
        "motion_samples_val.jsonl",
        "motion_samples_test.jsonl",
    }
    actual: set[str] = set()
    for entry in os.scandir(staging):
        info = entry.stat(follow_symlinks=False)
        if _is_link_or_reparse(info) or not entry.is_file(follow_symlinks=False):
            raise ValueError(f"owned split staging contains a non-file/link: {entry.path}")
        actual.add(entry.name)
    if actual != expected:
        raise ValueError(
            "owned split staging inventory mismatch: "
            f"actual={sorted(actual)} expected={sorted(expected)}"
        )
    _assert_owned_directory(staging, identity, label="owned split staging")


def _owned_marker_matches(staging: Path, nonce: str) -> bool:
    marker = staging / ".idsafe-split-staging-owner.json"
    try:
        raw = _read_bounded_bytes(marker, label="split staging marker")
    except (FileNotFoundError, OSError, ValueError):
        return False
    return raw == _canonical_json_bytes({"nonce": nonce})


def _cleanup_owned_staging(
    staging: Path,
    nonce: str,
    identity: DirectoryIdentity,
    *,
    require_marker: bool,
) -> None:
    if not _same_directory_identity(staging, identity):
        return
    if require_marker and not _owned_marker_matches(staging, nonce):
        return
    if not _same_directory_identity(staging, identity):
        return
    shutil.rmtree(staging)


def _assert_bytes_snapshot(path: Path, expected: bytes, *, label: str) -> None:
    before = _require_plain_file_ancestry(path, label=label)
    actual = _read_bounded_bytes(path, label=label)
    after = _require_plain_file_ancestry(path, label=label)
    if (int(before.st_dev), int(before.st_ino)) != (
        int(after.st_dev),
        int(after.st_ino),
    ):
        raise RuntimeError(f"{label} identity changed during terminal snapshot")
    if actual != expected:
        raise RuntimeError(f"{label} changed after formal input snapshot")


def _assert_binary_snapshots(snapshots: Iterable[tuple[Path, str, int]]) -> None:
    for path, expected_sha, expected_size in snapshots:
        before = _require_plain_file_ancestry(path, label="formal binary snapshot")
        actual_sha, actual_size = _sha256_and_size(path)
        after = _require_plain_file_ancestry(path, label="formal binary snapshot")
        if (int(before.st_dev), int(before.st_ino)) != (
            int(after.st_dev),
            int(after.st_ino),
        ):
            raise RuntimeError(
                f"formal binary input identity changed during snapshot: {path}"
            )
        if actual_sha != expected_sha or actual_size != expected_size:
            raise RuntimeError(f"formal binary input changed after snapshot: {path}")


def _assert_staged_split_bytes(
    staging: Path,
    *,
    identity: DirectoryIdentity,
    split_manifest_raw: bytes,
    outputs: Mapping[str, Mapping[str, Any]],
) -> None:
    _assert_owned_directory(staging, identity, label="owned split staging")
    _assert_bytes_snapshot(
        staging / "motion_samples_split_manifest.json",
        split_manifest_raw,
        label="staged formal split manifest",
    )
    _assert_binary_snapshots(
        (
            (
                staging / f"motion_samples_{role}.jsonl",
                str(outputs[role]["sha256"]),
                int(outputs[role]["size_bytes"]),
            )
            for role in ("train", "val", "test")
        )
    )
    _assert_owned_directory(staging, identity, label="owned split staging")


def _validate_split_output_record(value: object, role: str) -> dict[str, Any]:
    record = _require_exact_dict(
        value,
        {"logical_path", "sha256", "size_bytes", "row_count", "schema", "usage"},
        label=f"split outputs.{role}",
    )
    if record["usage"] != role or type(record["usage"]) is not str:
        raise ValueError(f"split outputs.{role}.usage mismatch")
    base = {key: record[key] for key in _OBJECT_RECORD_KEYS}
    _validate_object_record(
        base,
        label=f"split outputs.{role}",
        expected_logical_path=f"splits/motion_samples_{role}.jsonl",
        expected_schema="motion_prediction_samples_jsonl_v1",
    )
    return record


def _read_formal_split_manifest(path: Path) -> tuple[dict[str, Any], bytes]:
    _require_plain_file(path, label="formal split manifest")
    raw = _read_bounded_bytes(path, label="formal split manifest")
    payload = _parse_canonical_json(raw, path=path, label="formal split manifest")
    payload = _require_exact_dict(payload, _FORMAL_SPLIT_KEYS, label="formal split manifest")
    if payload["artifact_kind"] != "idsafe_motion_samples_split_manifest":
        raise ValueError("formal split manifest artifact_kind mismatch")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("formal split manifest schema_version must be exact integer 1")
    outputs = _require_exact_dict(payload["outputs"], {"train", "val", "test"}, label="split outputs")
    for role in ("train", "val", "test"):
        _validate_split_output_record(outputs[role], role)
    return payload, raw


def _paths_overlap(left: Path, right: Path) -> bool:
    left_resolved = left.resolve(strict=True)
    right_resolved = right.resolve(strict=True)
    return (
        left_resolved == right_resolved
        or left_resolved in right_resolved.parents
        or right_resolved in left_resolved.parents
    )


def _preflight_audit_component(
    args: argparse.Namespace,
    *,
    pack_root: Path,
) -> tuple[Path, DirectoryIdentity] | None:
    if args.run_id is None:
        return None
    run_id = _portable_component(args.run_id, label="--run-id")
    output_root = _requested_path(args.output_root)
    _require_plain_directory_ancestry(output_root, label="audit output root")
    if _paths_overlap(output_root, pack_root):
        raise ValueError("audit output root must not overlap the authenticated pack")
    run_root = output_root / run_id
    _require_plain_directory(run_root, label="audit run root")
    if _paths_overlap(run_root, pack_root):
        raise ValueError("audit run root must not overlap the authenticated pack")
    component = run_root / "formal_split_audit"
    if os.path.lexists(component):
        raise FileExistsError(f"formal split audit component already exists: {component}")
    return component, _directory_identity(run_root)


def _assert_formal_split_inventory(target: Path) -> None:
    expected_files = {
        "motion_samples_split_manifest.json",
        "motion_samples_train.jsonl",
        "motion_samples_val.jsonl",
        "motion_samples_test.jsonl",
    }
    actual_files: set[str] = set()
    for entry in os.scandir(target):
        info = entry.stat(follow_symlinks=False)
        if _is_link_or_reparse(info) or not entry.is_file(follow_symlinks=False):
            raise ValueError(f"formal split target contains non-file/link entry: {entry.path}")
        actual_files.add(entry.name)
    if actual_files != expected_files:
        raise ValueError("formal split target file inventory mismatch")


def _formal_split_audit_payload(
    split_payload: Mapping[str, Any],
    *,
    split_manifest_raw: bytes,
) -> dict[str, Any]:
    return {
        "artifact_kind": "formal_split_audit",
        "count_closure": dict(split_payload["count_closure"]),
        "data_manifest": dict(split_payload["data_manifest"]),
        "schema_version": 1,
        "split_manifest": {
            "logical_path": "splits/motion_samples_split_manifest.json",
            "sha256": hashlib.sha256(split_manifest_raw).hexdigest(),
            "size_bytes": len(split_manifest_raw),
            "row_count": 1,
            "schema": "idsafe_motion_samples_split_manifest_v1",
        },
        "status": "pass",
        "test_policy": {
            "mode": "bounded_binary_structural_only",
            "row_count_authority": "data_manifest.clips[].motion_samples.row_count",
            "rows_decoded": False,
        },
        "verified_outputs": {
            role: dict(split_payload["outputs"][role])
            for role in ("train", "val", "test")
        },
    }


def _publish_formal_split_audit(
    component: Path,
    *,
    run_id: str,
    run_root_identity: DirectoryIdentity,
    split_payload: Mapping[str, Any],
    split_manifest_raw: bytes,
) -> Path:
    audit_raw = _canonical_json_bytes(
        _formal_split_audit_payload(
            split_payload,
            split_manifest_raw=split_manifest_raw,
        )
    )
    audit_path = component / "split_audit.json"
    _assert_owned_directory(
        component.parent,
        run_root_identity,
        label="formal split audit run root",
    )
    component.mkdir(exist_ok=False)
    identity = _directory_identity(component)
    try:
        _assert_owned_directory(
            component.parent,
            run_root_identity,
            label="formal split audit run root",
        )
        _assert_owned_directory(
            component,
            identity,
            label="formal split audit component",
        )
        _write_exclusive_bytes(audit_path, audit_raw)
        _assert_owned_directory(
            component,
            identity,
            label="formal split audit component",
        )
        envelope = {
            "artifact_kind": "formal_split_audit_run_envelope",
            "component": "formal_split_audit",
            "run_id": run_id,
            "schema_version": 1,
            "status": "pass",
            "audit": {
                "logical_path": "formal_split_audit/split_audit.json",
                "sha256": hashlib.sha256(audit_raw).hexdigest(),
                "size_bytes": len(audit_raw),
                "row_count": 1,
                "schema": "formal_split_audit_v1",
            },
        }
        envelope_raw = _canonical_json_bytes(envelope)
        _assert_bytes_snapshot(
            audit_path,
            audit_raw,
            label="formal split audit payload",
        )
        _assert_owned_directory(
            component.parent,
            run_root_identity,
            label="formal split audit run root",
        )
        _assert_owned_directory(
            component,
            identity,
            label="formal split audit component",
        )
        envelope_path = component / "run_envelope.json"
        _write_exclusive_bytes(envelope_path, envelope_raw)
        _assert_owned_directory(
            component,
            identity,
            label="formal split audit component",
        )
        actual_files: set[str] = set()
        for entry in os.scandir(component):
            info = entry.stat(follow_symlinks=False)
            if _is_link_or_reparse(info) or not entry.is_file(follow_symlinks=False):
                raise ValueError(
                    f"formal split audit component contains a non-file/link: {entry.path}"
                )
            actual_files.add(entry.name)
        if actual_files != {"split_audit.json", "run_envelope.json"}:
            raise ValueError("formal split audit component file inventory mismatch")
        _assert_owned_directory(
            component,
            identity,
            label="formal split audit component",
        )
        _assert_bytes_snapshot(
            envelope_path,
            envelope_raw,
            label="formal split audit run envelope",
        )
        _assert_bytes_snapshot(
            audit_path,
            audit_raw,
            label="formal split audit payload",
        )
    except Exception:
        if _same_directory_identity(component, identity):
            shutil.rmtree(component)
        raise
    return audit_path


def _load_formal_context(args: argparse.Namespace) -> dict[str, Any]:
    preflight = _preflight_formal_paths(args)
    authority = _load_manifest_authority(args.data_manifest)
    if not _same_lexical_path(preflight["pack_root"], authority["pack_root"]):
        raise ValueError("formal data-manifest pack root changed during preflight")
    config_raw, _roles = _load_pack_config_authority(authority, args.pack_config)
    audit_reservation = None
    if args.verify_existing:
        audit_reservation = _preflight_audit_component(
            args,
            pack_root=authority["pack_root"],
        )
    merged_path, merged_digest = _validate_merged_input(authority, args.input)
    return {
        **authority,
        "output_dir": preflight["output_dir"],
        "config_path": _requested_path(args.pack_config),
        "config_raw": config_raw,
        "merged_path": merged_path,
        "merged_digest": merged_digest,
        "audit_reservation": audit_reservation,
    }


def _assert_formal_context_unchanged(
    context: Mapping[str, Any],
    source_snapshots: Iterable[tuple[Path, str, int]],
) -> None:
    _assert_bytes_snapshot(
        context["envelope_path"],
        context["envelope_raw"],
        label="build envelope",
    )
    _assert_bytes_snapshot(
        context["manifest_path"],
        context["manifest_raw"],
        label="data manifest",
    )
    _assert_bytes_snapshot(
        context["config_path"],
        context["config_raw"],
        label="pack config",
    )
    _assert_binary_snapshots(
        [
            (context["merged_path"], context["merged_digest"][0], context["merged_digest"][1]),
            *source_snapshots,
        ]
    )


def _build_formal_split(args: argparse.Namespace) -> dict[str, Any]:
    context = _load_formal_context(args)
    target = context["output_dir"]
    staging, nonce, identity = _create_owned_staging(target)
    marker_removed = False
    try:
        output_paths = {
            role: staging / f"motion_samples_{role}.jsonl"
            for role in ("train", "val", "test")
        }
        _assert_owned_staging_ready(staging, nonce, identity)
        with open(output_paths["train"], "xb") as train_fp:
            _assert_owned_staging_ready(staging, nonce, identity)
            with open(output_paths["val"], "xb") as val_fp:
                _assert_owned_staging_ready(staging, nonce, identity)
                with open(output_paths["test"], "xb") as test_fp:
                    _assert_owned_staging_ready(staging, nonce, identity)
                    sessions, count_closure, outputs, source_snapshots = (
                        _consume_clip_objects(
                            context,
                            destinations={
                                "train": train_fp,
                                "val": val_fp,
                                "test": test_fp,
                            },
                        )
                    )
            _assert_owned_staging_ready(staging, nonce, identity)
        _assert_owned_staging_ready(staging, nonce, identity)
        payload = _split_manifest_payload(
            context,
            sessions=sessions,
            count_closure=count_closure,
            outputs=outputs,
        )
        split_manifest_raw = _canonical_json_bytes(payload)
        _assert_owned_staging_ready(staging, nonce, identity)
        _write_exclusive_bytes(
            staging / "motion_samples_split_manifest.json",
            split_manifest_raw,
        )
        _assert_owned_staging_ready(staging, nonce, identity)
        _assert_formal_context_unchanged(context, source_snapshots)
        if os.path.lexists(target):
            raise FileExistsError(f"formal split target appeared before publication: {target}")
        _assert_owned_staging_ready(staging, nonce, identity)
        _assert_owned_staging_inventory(staging, identity)
        _assert_staged_split_bytes(
            staging,
            identity=identity,
            split_manifest_raw=split_manifest_raw,
            outputs=outputs,
        )
        (staging / ".idsafe-split-staging-owner.json").unlink()
        marker_removed = True
        os.rename(staging, target)
        counts = {
            role: count_closure[f"{role}_row_count"]
            for role in ("train", "val", "test")
        }
        result = {
            "manifest": str(target / "motion_samples_split_manifest.json"),
            "counts": counts,
            "verified_existing": False,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result
    except Exception:
        _cleanup_owned_staging(
            staging,
            nonce,
            identity,
            require_marker=not marker_removed,
        )
        raise


def _verify_formal_split(args: argparse.Namespace) -> dict[str, Any]:
    context = _load_formal_context(args)
    target = context["output_dir"]
    audit_reservation = context["audit_reservation"]
    sessions, count_closure, expected_outputs, source_snapshots = _consume_clip_objects(
        context,
        destinations=None,
    )
    expected_payload = _split_manifest_payload(
        context,
        sessions=sessions,
        count_closure=count_closure,
        outputs=expected_outputs,
    )
    actual_payload, split_manifest_raw = _read_formal_split_manifest(
        target / "motion_samples_split_manifest.json"
    )
    if actual_payload != expected_payload:
        raise ValueError("published formal split manifest differs from authenticated authority")
    _assert_formal_split_inventory(target)
    output_snapshots: list[tuple[Path, str, int]] = []
    for role in ("train", "val", "test"):
        record = expected_outputs[role]
        path = _require_plain_pack_file(
            context["pack_root"],
            record["logical_path"],
            label=f"published {role} split",
        )
        digest = _verify_digest_record(path, record, label=f"published {role} split")
        output_snapshots.append((path, digest[0], digest[1]))
    _assert_formal_context_unchanged(context, source_snapshots)
    _assert_bytes_snapshot(
        target / "motion_samples_split_manifest.json",
        split_manifest_raw,
        label="formal split manifest",
    )
    _assert_binary_snapshots(output_snapshots)
    _assert_formal_split_inventory(target)
    audit_path = None
    if audit_reservation is not None:
        audit_component, run_root_identity = audit_reservation
        audit_path = _publish_formal_split_audit(
            audit_component,
            run_id=args.run_id,
            run_root_identity=run_root_identity,
            split_payload=actual_payload,
            split_manifest_raw=split_manifest_raw,
        )
    counts = {
        role: count_closure[f"{role}_row_count"]
        for role in ("train", "val", "test")
    }
    result = {
        "manifest": str(target / "motion_samples_split_manifest.json"),
        "counts": counts,
        "verified_existing": True,
    }
    if audit_path is not None:
        result["audit"] = str(audit_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _run_formal(args: argparse.Namespace) -> dict[str, Any]:
    if args.verify_existing:
        return _verify_formal_split(args)
    return _build_formal_split(args)


def _run_legacy(args: argparse.Namespace) -> dict[str, Any]:
    rows = read_rows(args.input.resolve())
    by_session: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_session[session_id(row)].append(row)
    if args.pack_config is not None:
        roles = load_pack_roles(args.pack_config.resolve(), sorted(by_session))
    else:
        roles = allocate_sessions(sorted(by_session), args.val_ratio, args.test_ratio, args.seed)
    splits = {"train": [], "val": [], "test": []}
    ignored: Dict[str, int] = {}
    for sid, bucket in by_session.items():
        role = roles[sid]
        if role == "ignore":
            ignored[sid] = len(bucket)
            continue
        splits[role].extend(bucket)

    output_dir = args.output_dir.resolve()
    paths = {
        split: output_dir / f"{args.prefix}_{split}.jsonl"
        for split in ("train", "val", "test")
    }
    counts = {split: write_jsonl(paths[split], splits[split]) for split in paths}
    manifest = {
        "input": str(args.input.resolve()),
        "seed": int(args.seed),
        "val_ratio": float(args.val_ratio),
        "test_ratio": float(args.test_ratio),
        "pack_config": None if args.pack_config is None else str(args.pack_config.resolve()),
        "session_roles": dict(sorted(roles.items())),
        "ignored_sessions": dict(sorted(ignored.items())),
        "outputs": {split: str(path) for split, path in paths.items()},
        "counts": counts,
        "summary": {split: summarize(splits[split]) for split in splits},
    }
    manifest_path = output_dir / f"{args.prefix}_split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    result = {"manifest": str(manifest_path), "counts": counts}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.require_versioned_manifest:
        return _run_formal(args)
    return _run_legacy(args)


if __name__ == "__main__":
    main()
