#!/usr/bin/env python3
"""Build a versioned motion-sample pack from existing standardized frames."""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
import os
import re
import shutil
import stat
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_diagnostic_set import (  # noqa: E402
    summarize_frames,
    summarize_samples,
    summarize_track_diagnostics,
)
from scripts.build_motion_prediction_dataset import (  # noqa: E402
    build_samples,
    group_by_session,
    load_frames,
    save_samples,
)
from src.tracking.byte_track import get_byte_track_contract  # noqa: E402
from src.tracking.tracker import normalize_tracker_type  # noqa: E402


_FORMAL_CLIP_TRACKER_KEYS = frozenset(
    {
        "byte_track",
        "center_fallback",
        "expected_tracker_contract",
        "sort",
        "tracker",
        "tracker_config",
        "tracker_contract",
        "tracker_parameters",
        "tracker_params",
        "tracking",
        "lifecycle",
        "max_history",
        "max_missed_frames",
        "min_track_age",
        "max_velocity_delta_norm",
        "track_buffer",
    }
)
_FORMAL_CLIP_TRACKER_PREFIXES = (
    "tracker_",
    "tracking_",
    "lifecycle_",
    "byte_track_",
    "sort_",
    "center_fallback_",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Derived-pack YAML recipe.")
    parser.add_argument("--output-root", type=Path, default=None, help="Override derived_pack.output_root.")
    parser.add_argument(
        "--include-qualitative",
        action="store_true",
        help="Include qualitative_only clip samples in the merged JSONL.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate and print the plan without writing files.")
    mode.add_argument(
        "--verify-existing",
        action="store_true",
        help="Read-only verification of an existing immutable schema-v2 pack.",
    )
    return parser.parse_args()


def _load_yaml_snapshot(path: Path) -> tuple[Dict[str, Any], bytes]:
    import yaml

    raw = path.read_bytes()
    payload = yaml.safe_load(raw) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return dict(payload), raw


def _load_yaml(path: Path) -> Dict[str, Any]:
    payload, _raw = _load_yaml_snapshot(path)
    return payload


def _resolve_project_path(raw: str | Path) -> Path:
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _value(clip: Dict[str, Any], derived: Dict[str, Any], source: Dict[str, Any], key: str, default: Any) -> Any:
    if key in clip:
        return clip[key]
    if key in derived:
        return derived[key]
    return source.get(key, default)


def _clip_session_id(clip: Dict[str, Any]) -> str:
    session_id = str(clip.get("session_id") or clip.get("id") or "").strip()
    if not session_id:
        raise ValueError(f"clip is missing id/session_id: {clip}")
    return session_id


def _merge_jsonl(paths: Iterable[Path], output: Path) -> int:
    total = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as out:
        for path in paths:
            with path.open("r", encoding="utf-8") as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    out.write(line + "\n")
                    total += 1
    return total


def _guard_output_root(source_root: Path, output_root: Path) -> None:
    if output_root == source_root or source_root in output_root.parents:
        raise ValueError(
            "derived output_root must differ from and must not be inside source_root"
        )


def _formal_clip_overrides(clip: Dict[str, Any]) -> List[str]:
    return sorted(
        key
        for key in clip
        if key in _FORMAL_CLIP_TRACKER_KEYS
        or key.startswith(_FORMAL_CLIP_TRACKER_PREFIXES)
    )


def _validate_tracker_contract(
    actual: Dict[str, object],
    expected: object,
) -> None:
    if type(expected) is not dict:
        raise ValueError("expected_tracker_contract must be a mapping")
    if set(actual) != set(expected):
        raise ValueError(
            "tracker contract key set mismatch: "
            f"actual={sorted(map(repr, actual))} "
            f"expected={sorted(map(repr, expected))}"
        )
    for key, actual_value in actual.items():
        expected_value = expected[key]
        if type(actual_value) is not type(expected_value):
            raise ValueError(
                f"tracker contract type mismatch for {key}: "
                f"actual={type(actual_value).__name__} "
                f"expected={type(expected_value).__name__}"
            )
        if actual_value != expected_value:
            raise ValueError(
                f"tracker contract value mismatch for {key}: "
                f"actual={actual_value!r} expected={expected_value!r}"
            )


def _resolve_formal_tracker_contract(
    derived_pack: Dict[str, Any],
    clips: List[Dict[str, Any]],
) -> Dict[str, object] | None:
    if "expected_tracker_contract" not in derived_pack:
        return None
    if type(derived_pack.get("tracker_type")) is not str or derived_pack["tracker_type"] != "byte_track":
        raise ValueError("formal recipe top-level tracker_type must be byte_track")
    for clip in clips:
        overrides = _formal_clip_overrides(clip)
        if overrides:
            raise ValueError(
                f"clip {_clip_session_id(clip)!r} contains forbidden tracker/lifecycle override: "
                + ", ".join(overrides)
            )
    actual = get_byte_track_contract()
    _validate_tracker_contract(actual, derived_pack["expected_tracker_contract"])
    return actual


def _looks_unc(value: str | Path) -> bool:
    raw = str(value)
    return raw.startswith(("\\\\", "//", "\\\\?\\", "\\\\.\\"))


def _is_link_or_reparse(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_reparse_tag", 0))


def _require_plain_directory(path: Path, *, label: str) -> os.stat_result:
    try:
        info = os.stat(path, follow_symlinks=False)
    except OSError as exc:
        raise FileNotFoundError(f"{label} is missing or unresolvable: {path}") from exc
    if _is_link_or_reparse(info):
        raise ValueError(f"{label} must not be a link or reparse point: {path}")
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"{label} must be a plain directory: {path}")
    return info


def _paths_overlap(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


def _portable_component(value: object, *, label: str) -> str:
    text = str(value).strip()
    path = PurePosixPath(text)
    if (
        not text
        or text in {".", ".."}
        or path.is_absolute()
        or len(path.parts) != 1
        or "/" in text
        or "\\" in text
        or re.match(r"^[A-Za-z]:", text)
    ):
        raise ValueError(f"{label} must be one portable path component: {value!r}")
    return text


def _logical_object_path(*parts: object) -> str:
    cleaned = [_portable_component(part, label="logical object path component") for part in parts]
    path = PurePosixPath(*cleaned)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"logical object path must be pack-relative: {path}")
    return path.as_posix()


_ALLOWED_FORMAL_USAGES = frozenset({"train", "val", "test", "qualitative_only"})


def _validate_formal_source_clip_metadata(clips: Sequence[Dict[str, Any]]) -> None:
    seen_sessions: set[str] = set()
    for index, clip in enumerate(clips):
        if type(clip) is not dict:
            raise TypeError(f"source clip {index} must be a mapping")

        identities: list[tuple[str, str]] = []
        for key in ("id", "session_id"):
            if key not in clip:
                continue
            value = clip[key]
            if type(value) is not str or not value.strip() or value != value.strip():
                raise ValueError(f"source clip {index} {key}/session identity must be a non-empty string")
            identities.append((key, _portable_component(value, label=f"source clip {index} {key}")))
        if not identities:
            raise ValueError(f"source clip {index} is missing id/session_id")
        session_id = identities[0][1]
        if any(value != session_id for _, value in identities[1:]):
            raise ValueError(f"source clip {index} id/session_id mismatch")
        if session_id in seen_sessions:
            raise ValueError(f"duplicate source session_id: {session_id}")
        seen_sessions.add(session_id)

        usage = clip.get("usage")
        if type(usage) is not str or usage not in _ALLOWED_FORMAL_USAGES:
            raise ValueError(
                f"source clip {session_id} usage must be exactly one of "
                f"{sorted(_ALLOWED_FORMAL_USAGES)}"
            )

        scene_tags = clip.get("scene_tags")
        if type(scene_tags) is not list:
            raise TypeError(f"source clip {session_id} scene_tags must be a list")
        for tag_index, tag in enumerate(scene_tags):
            if type(tag) is not str or not tag.strip():
                raise ValueError(
                    f"source clip {session_id} scene_tags[{tag_index}] "
                    "must be a non-empty string"
                )


def _validate_portable_payload(
    payload: object,
    *,
    forbidden_physical_paths: Sequence[Path | str],
    location: str = "$",
) -> None:
    forbidden: list[str] = []
    for item in forbidden_physical_paths:
        raw = str(item).strip()
        if not raw:
            continue
        forbidden.extend((raw.casefold(), raw.replace("\\", "/").casefold()))

    def valid_url_hostname(hostname: str | None) -> bool:
        if not hostname:
            return False
        try:
            ipaddress.ip_address(hostname)
            return True
        except ValueError:
            pass
        candidate = hostname[:-1] if hostname.endswith(".") else hostname
        if not candidate:
            return False
        try:
            encoded = candidate.encode("idna").decode("ascii")
        except UnicodeError:
            return False
        if len(encoded) > 253:
            return False
        return all(
            len(label) <= 63
            and re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?", label)
            for label in encoded.split(".")
        )

    def validate_text(value: str, current: str, *, kind: str) -> None:
        normalized = value.replace("\\", "/")
        folded = value.casefold()
        normalized_folded = normalized.casefold()
        scheme_match = re.match(
            r"^[\x00-\x20\s]*([A-Za-z][A-Za-z0-9+.-]*):",
            value,
        )
        scheme = scheme_match.group(1).casefold() if scheme_match else ""
        parsed = None
        valid_remote_url = False
        if scheme in {"http", "https"}:
            try:
                parsed = urlsplit(value)
                hostname = parsed.hostname
                parsed.port
            except ValueError:
                hostname = None
            valid_remote_url = bool(
                parsed is not None
                and parsed.scheme.casefold() == scheme
                and parsed.netloc
                and valid_url_hostname(hostname)
                and value == value.strip()
                and not any(
                    character.isspace()
                    or ord(character) < 32
                    or 0x7F <= ord(character) <= 0x9F
                    for character in value
                )
            )
        embedded_drive = re.search(
            r"(?<![A-Za-z0-9])[A-Za-z]:(?:[\\/]|[^\s/\\:]+)",
            value,
        )
        embedded_posix = re.search(
            r"(?:^|[\s'\"(=,:;])/(?!/)[A-Za-z0-9._~-]",
            value,
        )
        embedded_unc = re.search(r"(?<!:)//[^/]", normalized)
        looks_host_path = bool(
            "\\" in value
            or scheme == "file"
            or ".staging-" in folded
            or (scheme in {"http", "https"} and not valid_remote_url)
            or (
                not valid_remote_url
                and (embedded_drive or embedded_posix or embedded_unc)
            )
        )
        contains_physical = any(
            candidate and (candidate in folded or candidate in normalized_folded)
            for candidate in forbidden
        )
        if looks_host_path or contains_physical:
            raise ValueError(f"non-portable path-like {kind} at {current}: {value!r}")

    def visit(value: object, current: str) -> None:
        if isinstance(value, Mapping):
            for key, nested in value.items():
                if type(key) is not str:
                    raise TypeError(
                        f"canonical JSON object key at {current} must be a string, "
                        f"got {type(key).__name__}"
                    )
                key_location = f"{current}[{key!r}]"
                validate_text(key, key_location, kind="key")
                visit(nested, key_location)
            return
        if isinstance(value, (list, tuple)):
            for index, nested in enumerate(value):
                visit(nested, f"{current}[{index}]")
            return
        if not isinstance(value, str):
            return
        validate_text(value, current, kind="value")

    visit(payload, location)


def _canonical_json_bytes(
    payload: object,
    *,
    forbidden_physical_paths: Sequence[Path | str] = (),
) -> bytes:
    _validate_portable_payload(
        payload,
        forbidden_physical_paths=forbidden_physical_paths,
    )
    try:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"payload is not canonical JSON: {exc}") from exc
    return encoded + b"\n"


def _write_canonical_json(
    path: Path,
    payload: object,
    *,
    forbidden_physical_paths: Sequence[Path | str] = (),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        _canonical_json_bytes(
            payload,
            forbidden_physical_paths=forbidden_physical_paths,
        )
    )


def _frame_sort_key(row: Mapping[str, Any]) -> tuple[object, ...]:
    session_id = row.get("session_id")
    frame_index = row.get("frame_index")
    frame_timestamp = row.get("frame_timestamp")
    if type(session_id) is not str:
        raise TypeError("frame session_id must be an exact string")
    if not session_id or session_id != session_id.strip():
        raise ValueError("frame session_id must be non-empty without surrounding whitespace")
    if type(frame_index) is not int:
        raise TypeError("frame frame_index must be an exact integer")
    if frame_index < 0:
        raise ValueError("frame frame_index must be >= 0")
    if type(frame_timestamp) not in (int, float):
        raise TypeError("frame frame_timestamp must be an exact integer or float")
    if not math.isfinite(frame_timestamp) or frame_timestamp < 0:
        raise ValueError("frame frame_timestamp must be finite and >= 0")
    return (
        session_id,
        frame_index,
        frame_timestamp,
        _canonical_json_bytes(dict(row)).rstrip(b"\n"),
    )


def _sample_sort_key(row: Mapping[str, Any]) -> tuple[object, ...]:
    session_id = row.get("session_id")
    sample_id = row.get("sample_id")
    track_id = row.get("track_id")
    history = row.get("history")
    if type(session_id) is not str or not session_id:
        raise ValueError("sample session_id must be a non-empty string")
    if type(sample_id) is not str or not sample_id:
        raise ValueError("sample sample_id must be a non-empty string")
    if type(track_id) is not int:
        raise TypeError("sample track_id must be an exact integer")
    if type(history) is not list or not history:
        raise ValueError("sample history must be a non-empty list")
    last_history = history[-1]
    if type(last_history) is not dict:
        raise TypeError("sample history[-1] must be an object")
    frame_index = last_history.get("frame_index")
    if type(frame_index) is not int:
        raise TypeError("sample history[-1].frame_index must be an exact integer")
    return (
        session_id,
        frame_index,
        track_id,
        sample_id,
        _canonical_json_bytes(dict(row)).rstrip(b"\n"),
    )


def _require_exact_session_closure(
    rows: Iterable[Mapping[str, Any]],
    session_id: str,
    *,
    label: str,
) -> None:
    for row in rows:
        actual = row.get("session_id")
        if type(actual) is not str or actual != session_id:
            raise ValueError(f"{label} session mismatch: {session_id}")


def _read_jsonl_rows_from_bytes(raw: bytes, path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    text = raw.decode("utf-8-sig")
    for line_number, line in enumerate(re.split(r"\r\n|\n|\r", text), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if type(value) is not dict:
            raise ValueError(f"JSONL row must be an object: {path}:{line_number}")
        rows.append(dict(value))
    return rows


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    return _read_jsonl_rows_from_bytes(path.read_bytes(), path)


def _canonical_jsonl_bytes(
    rows: Iterable[Mapping[str, Any]],
    *,
    sort_key: Callable[[Mapping[str, Any]], tuple[object, ...]],
    forbidden_physical_paths: Sequence[Path | str] = (),
) -> bytes:
    ordered = sorted((dict(row) for row in rows), key=sort_key)
    chunks = [
        _canonical_json_bytes(
            row,
            forbidden_physical_paths=forbidden_physical_paths,
        ).rstrip(b"\n")
        for row in ordered
    ]
    return b"\n".join(chunks) + (b"\n" if chunks else b"")


def _write_canonical_jsonl(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    sort_key: Callable[[Mapping[str, Any]], tuple[object, ...]],
    forbidden_physical_paths: Sequence[Path | str] = (),
) -> int:
    materialized = [dict(row) for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        _canonical_jsonl_bytes(
            materialized,
            sort_key=sort_key,
            forbidden_physical_paths=forbidden_physical_paths,
        )
    )
    return len(materialized)


def _read_canonical_json(
    path: Path,
    *,
    forbidden_physical_paths: Sequence[Path | str],
) -> dict[str, Any]:
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
        raise ValueError(f"JSON file is not canonical UTF-8/LF: {path}")
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON file {path}: {exc}") from exc
    if type(value) is not dict:
        raise ValueError(f"JSON root must be an object: {path}")
    expected = _canonical_json_bytes(
        value,
        forbidden_physical_paths=forbidden_physical_paths,
    )
    if raw != expected:
        raise ValueError(f"JSON file is not canonical: {path}")
    return dict(value)


def _read_canonical_jsonl(
    path: Path,
    *,
    sort_key: Callable[[Mapping[str, Any]], tuple[object, ...]],
    forbidden_physical_paths: Sequence[Path | str],
) -> list[dict[str, Any]]:
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
        raise ValueError(f"JSONL file is not canonical UTF-8/LF: {path}")
    rows = _read_jsonl_rows(path)
    expected = _canonical_jsonl_bytes(
        rows,
        sort_key=sort_key,
        forbidden_physical_paths=forbidden_physical_paths,
    )
    if raw != expected:
        raise ValueError(f"JSONL file is not canonical or stably ordered: {path}")
    return rows


def _resolve_formal_path(
    raw: object,
    *,
    label: str,
    must_exist: bool,
) -> Path:
    if type(raw) not in {str, Path} or not str(raw).strip():
        raise ValueError(f"{label} is required")
    if _looks_unc(str(raw)):
        raise ValueError(f"{label} cannot be an UNC/device path")
    unresolved = Path(raw)
    unresolved = unresolved if unresolved.is_absolute() else PROJECT_ROOT / unresolved
    if must_exist:
        try:
            resolved = unresolved.resolve(strict=True)
        except (FileNotFoundError, OSError) as exc:
            raise FileNotFoundError(f"{label} is missing or unresolvable: {unresolved}") from exc
        if not resolved.is_dir():
            raise ValueError(f"{label} must be a directory: {resolved}")
        return resolved
    parent = unresolved.parent
    try:
        resolved_parent = parent.resolve(strict=True)
    except (FileNotFoundError, OSError) as exc:
        raise FileNotFoundError(f"canonical target parent is missing or unresolvable: {parent}") from exc
    if not resolved_parent.is_dir():
        raise ValueError(f"canonical target parent must be a directory: {resolved_parent}")
    if _looks_unc(resolved_parent):
        raise ValueError("canonical target parent cannot be UNC")
    return resolved_parent / unresolved.name


def _formal_preflight(
    *,
    derived_pack: Mapping[str, Any],
    source_pack: Mapping[str, Any],
    mode: str,
) -> dict[str, Any]:
    if type(derived_pack.get("manifest_schema_version")) is not int or derived_pack["manifest_schema_version"] != 2:
        raise ValueError("formal manifest_schema_version must be integer 2")
    logical_root = _portable_component(derived_pack.get("logical_root"), label="logical_root")
    source_raw = derived_pack.get("source_root") or source_pack.get("output_root")
    source_root = _resolve_formal_path(source_raw, label="source_root", must_exist=True)
    target_raw = derived_pack.get("canonical_target")
    if not target_raw:
        raise ValueError("derived_pack.canonical_target is required")
    if _looks_unc(str(target_raw)):
        raise ValueError("canonical target cannot be UNC")
    unresolved_target = Path(target_raw)
    unresolved_target = unresolved_target if unresolved_target.is_absolute() else PROJECT_ROOT / unresolved_target
    target_exists = os.path.lexists(unresolved_target)
    if target_exists:
        _require_plain_directory(unresolved_target, label="canonical target")
    canonical_target = _resolve_formal_path(
        target_raw,
        label="canonical target",
        must_exist=target_exists,
    )
    historical_raw = derived_pack.get("historical_canonical_roots")
    if type(historical_raw) is not list or not historical_raw:
        raise ValueError("historical_canonical_roots must be a non-empty list")
    historical_roots = [
        _resolve_formal_path(item, label="historical canonical root", must_exist=True)
        for item in historical_raw
    ]
    for protected in [source_root, *historical_roots]:
        if _paths_overlap(canonical_target, protected):
            raise ValueError(
                f"canonical target collision with protected source/historical root: "
                f"{canonical_target} <-> {protected}"
            )
    if mode in {"build", "dry_run"} and target_exists:
        raise FileExistsError(f"canonical target already exists: {canonical_target}")
    if mode == "verify_existing" and not target_exists:
        raise FileNotFoundError(f"canonical target is missing: {canonical_target}")
    return {
        "logical_root": logical_root,
        "source_root": source_root,
        "canonical_target": canonical_target,
        "historical_roots": historical_roots,
    }


def _formal_params(
    clip: Dict[str, Any],
    derived_pack: Dict[str, Any],
    source_pack: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "history_size": int(_value(clip, derived_pack, source_pack, "history_size", 8)),
        "future_steps": int(_value(clip, derived_pack, source_pack, "future_steps", 5)),
        "confidence_threshold": float(_value(clip, derived_pack, source_pack, "confidence_threshold", 0.0)),
        "min_bbox_area_ratio": float(_value(clip, derived_pack, source_pack, "min_bbox_area_ratio", 0.0)),
        "max_bbox_area_ratio": float(_value(clip, derived_pack, source_pack, "max_bbox_area_ratio", 1.0)),
        "tracker_type": normalize_tracker_type(str(_value(clip, derived_pack, source_pack, "tracker_type", "simple_iou"))),
        "tracker_iou_threshold": float(_value(clip, derived_pack, source_pack, "tracker_iou_threshold", 0.3)),
        "max_missed_frames": int(_value(clip, derived_pack, source_pack, "max_missed_frames", 6)),
        "min_track_age": int(_value(clip, derived_pack, source_pack, "min_track_age", 1)),
        "max_velocity_delta_norm": float(_value(clip, derived_pack, source_pack, "max_velocity_delta_norm", 0.0)),
        "sort_second_stage_iou": float(_value(clip, derived_pack, source_pack, "sort_second_stage_iou", 0.15)),
        "sort_high_confidence": float(_value(clip, derived_pack, source_pack, "sort_high_confidence", 0.5)),
        "sort_max_center_distance": float(_value(clip, derived_pack, source_pack, "sort_max_center_distance", 180.0)),
        "center_fallback_distance": float(_value(clip, derived_pack, source_pack, "center_fallback_distance", 0.0)),
        "center_fallback_min_iou": float(_value(clip, derived_pack, source_pack, "center_fallback_min_iou", 0.0)),
        "center_fallback_max_speed": float(_value(clip, derived_pack, source_pack, "center_fallback_max_speed", 0.0)),
        "center_fallback_max_scale_ratio": float(_value(clip, derived_pack, source_pack, "center_fallback_max_scale_ratio", 0.0)),
        "center_fallback_min_velocity_cosine": float(_value(clip, derived_pack, source_pack, "center_fallback_min_velocity_cosine", -1.0)),
        "byte_track_frame_rate": int(_value(clip, derived_pack, source_pack, "byte_track_frame_rate", 30)),
        "byte_track_high_threshold": float(_value(clip, derived_pack, source_pack, "byte_track_high_threshold", 0.25)),
        "byte_track_low_threshold": float(_value(clip, derived_pack, source_pack, "byte_track_low_threshold", 0.10)),
        "byte_track_new_track_threshold": float(_value(clip, derived_pack, source_pack, "byte_track_new_track_threshold", 0.25)),
        "byte_track_buffer": int(_value(clip, derived_pack, source_pack, "byte_track_buffer", 30)),
        "byte_track_match_threshold": float(_value(clip, derived_pack, source_pack, "byte_track_match_threshold", 0.80)),
        "byte_track_fuse_score": bool(_value(clip, derived_pack, source_pack, "byte_track_fuse_score", True)),
    }


def _capture_input_snapshot(
    config_path: Path,
    source_config_path: Path,
    source_root: Path,
    clips: Sequence[Dict[str, Any]],
    *,
    parsed_yaml_bytes: Mapping[Path, bytes],
) -> dict[Path, bytes]:
    snapshot: dict[Path, bytes] = {}
    for path in (config_path, source_config_path):
        expected = parsed_yaml_bytes.get(path)
        if type(expected) is not bytes:
            raise TypeError(f"parsed YAML snapshot must contain exact bytes for {path}")
        if not path.is_file() or path.read_bytes() != expected:
            raise RuntimeError(f"parsed YAML input changed before snapshot: {path}")
        snapshot[path] = expected
    seen: set[str] = set()
    for clip in sorted(clips, key=_clip_session_id):
        session_id = _portable_component(_clip_session_id(clip), label="session_id")
        if session_id in seen:
            raise ValueError(f"duplicate session_id in source pack: {session_id}")
        seen.add(session_id)
        frames = source_root / "clips" / session_id / "frames.jsonl"
        if not frames.is_file():
            raise FileNotFoundError(f"source frames not found: {frames}")
        snapshot[frames] = frames.read_bytes()
    return snapshot


def _assert_input_snapshot(snapshot: object) -> None:
    if type(snapshot) is not dict:
        raise TypeError("input snapshot must be a mapping")
    for raw_path, expected_bytes in snapshot.items():
        path = Path(raw_path)
        if type(expected_bytes) is not bytes:
            raise TypeError(f"input snapshot must contain exact bytes for {path}")
        if not path.is_file() or path.read_bytes() != expected_bytes:
            raise RuntimeError(f"source input changed before publication: {path}")


DirectoryIdentity = tuple[int, int]


def _directory_identity(path: Path) -> DirectoryIdentity:
    info = _require_plain_directory(path, label="staging path")
    return int(info.st_dev), int(info.st_ino)


def _same_directory_identity(path: Path, expected: DirectoryIdentity) -> bool:
    try:
        return _directory_identity(path) == expected
    except (FileNotFoundError, OSError, ValueError):
        return False


def _create_owned_staging(canonical_target: Path) -> tuple[Path, str, DirectoryIdentity]:
    nonce = uuid.uuid4().hex
    staging = canonical_target.parent / f".{canonical_target.name}.staging-{nonce}"
    staging.mkdir(exist_ok=False)
    identity = _directory_identity(staging)
    try:
        _write_canonical_json(
            staging / ".idsafe-staging-owner.json",
            {"nonce": nonce},
        )
    except Exception:
        _cleanup_owned_staging(
            staging,
            nonce,
            identity,
            require_marker=False,
        )
        raise
    return staging, nonce, identity


def _staging_marker_matches(staging: Path, nonce: str) -> bool:
    marker = staging / ".idsafe-staging-owner.json"
    if not marker.is_file():
        return False
    try:
        payload = json.loads(marker.read_bytes())
    except (OSError, json.JSONDecodeError):
        return False
    return type(payload) is dict and payload.get("nonce") == nonce


def _cleanup_owned_staging(
    staging: Path,
    nonce: str,
    identity: DirectoryIdentity,
    *,
    require_marker: bool,
) -> None:
    if not _same_directory_identity(staging, identity):
        return
    if require_marker and not _staging_marker_matches(staging, nonce):
        return
    if not _same_directory_identity(staging, identity):
        return
    shutil.rmtree(staging)


def _build_samples_for_formal_clip(
    frames_path: Path,
    params: Mapping[str, Any],
) -> tuple[list[Any], list[dict[str, Any]]]:
    frames = load_frames(
        frames_path,
        min_confidence=params["confidence_threshold"],
        min_bbox_area_ratio=params["min_bbox_area_ratio"],
        max_bbox_area_ratio=params["max_bbox_area_ratio"],
    )
    samples = build_samples(
        frames_by_session=group_by_session(frames),
        history_size=params["history_size"],
        future_size=params["future_steps"],
        iou_threshold=params["tracker_iou_threshold"],
        max_missed_frames=params["max_missed_frames"],
        tracker_type=params["tracker_type"],
        sort_second_stage_iou=params["sort_second_stage_iou"],
        sort_high_confidence=params["sort_high_confidence"],
        sort_max_center_distance=params["sort_max_center_distance"],
        center_fallback_distance=params["center_fallback_distance"],
        center_fallback_min_iou=params["center_fallback_min_iou"],
        center_fallback_max_speed=params["center_fallback_max_speed"],
        center_fallback_max_scale_ratio=params["center_fallback_max_scale_ratio"],
        center_fallback_min_velocity_cosine=params["center_fallback_min_velocity_cosine"],
        byte_track_frame_rate=params["byte_track_frame_rate"],
        byte_track_high_threshold=params["byte_track_high_threshold"],
        byte_track_low_threshold=params["byte_track_low_threshold"],
        byte_track_new_track_threshold=params["byte_track_new_track_threshold"],
        byte_track_buffer=params["byte_track_buffer"],
        byte_track_match_threshold=params["byte_track_match_threshold"],
        byte_track_fuse_score=params["byte_track_fuse_score"],
        min_track_age=params["min_track_age"],
        max_bbox_area_ratio=params["max_bbox_area_ratio"],
        max_velocity_delta_norm=params["max_velocity_delta_norm"],
    )
    return frames, [sample.to_dict() for sample in samples]


def _summarize_formal_track_diagnostics(
    frames_path: Path,
    samples_path: Path,
    params: Mapping[str, Any],
) -> dict[str, Any]:
    track_diagnostics = summarize_track_diagnostics(
        frames_path,
        tracker_type=params["tracker_type"],
        iou_threshold=params["tracker_iou_threshold"],
        max_missed_frames=params["max_missed_frames"],
        max_history=max(params["history_size"] + params["future_steps"], 32),
        short_track_age=params["min_track_age"],
        velocity_jump_threshold=params["max_velocity_delta_norm"],
        min_confidence=params["confidence_threshold"],
        min_bbox_area_ratio=params["min_bbox_area_ratio"],
        max_bbox_area_ratio_filter=params["max_bbox_area_ratio"],
        sort_second_stage_iou=params["sort_second_stage_iou"],
        sort_high_confidence=params["sort_high_confidence"],
        sort_max_center_distance=params["sort_max_center_distance"],
        center_fallback_distance=params["center_fallback_distance"],
        center_fallback_min_iou=params["center_fallback_min_iou"],
        center_fallback_max_speed=params["center_fallback_max_speed"],
        center_fallback_max_scale_ratio=params["center_fallback_max_scale_ratio"],
        center_fallback_min_velocity_cosine=params["center_fallback_min_velocity_cosine"],
        byte_track_frame_rate=params["byte_track_frame_rate"],
        byte_track_high_threshold=params["byte_track_high_threshold"],
        byte_track_low_threshold=params["byte_track_low_threshold"],
        byte_track_new_track_threshold=params["byte_track_new_track_threshold"],
        byte_track_buffer=params["byte_track_buffer"],
        byte_track_match_threshold=params["byte_track_match_threshold"],
        byte_track_fuse_score=params["byte_track_fuse_score"],
    )
    frames_summary = summarize_frames(frames_path)
    samples_summary = summarize_samples(samples_path)
    for summary in (frames_summary, samples_summary, track_diagnostics):
        summary.pop("path", None)
    return {
        "frames": frames_summary,
        "samples": samples_summary,
        "track_diagnostics": track_diagnostics,
    }


def _canonical_logical_path(logical_path: str) -> str:
    if type(logical_path) is not str or not logical_path or "\\" in logical_path:
        raise ValueError(f"logical path must be portable and relative: {logical_path!r}")
    pure = PurePosixPath(logical_path)
    if (
        pure.is_absolute()
        or ".." in pure.parts
        or pure.as_posix() != logical_path
        or re.match(r"^[A-Za-z]:(?:/|$)", logical_path)
    ):
        raise ValueError(f"logical path must be canonical and relative: {logical_path!r}")
    return pure.as_posix()


def _object_record_from_bytes(
    logical_path: str,
    raw: bytes,
    rows: int,
    *,
    schema: str,
) -> dict[str, Any]:
    return {
        "logical_path": _canonical_logical_path(logical_path),
        "row_count": int(rows),
        "schema": str(schema),
        "sha256": _sha256_bytes(raw),
        "size_bytes": len(raw),
    }


def _object_record(
    logical_path: str,
    physical_path: Path,
    rows: int,
    *,
    schema: str,
) -> dict[str, Any]:
    return {
        "logical_path": _canonical_logical_path(logical_path),
        "row_count": int(rows),
        "schema": str(schema),
        "sha256": _sha256(physical_path),
        "size_bytes": physical_path.stat().st_size,
    }


def _logical_input_record_from_bytes(
    path: Path,
    raw: bytes,
    *,
    schema: str,
) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    try:
        relative = resolved.relative_to(PROJECT_ROOT)
    except ValueError:
        logical_path = _portable_component(resolved.name, label="external input basename")
    else:
        logical_path = PurePosixPath(*relative.parts).as_posix()
    return _object_record_from_bytes(
        logical_path,
        raw,
        1,
        schema=schema,
    )


def _logical_input_record(path: Path, *, schema: str) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    return _logical_input_record_from_bytes(
        resolved,
        resolved.read_bytes(),
        schema=schema,
    )


def _verify_logical_input_record(
    record: object,
    *,
    path: Path,
    schema: str,
    label: str,
    raw: bytes | None = None,
) -> dict[str, Any]:
    actual = _require_exact_keys(
        record,
        {"logical_path", "row_count", "schema", "sha256", "size_bytes"},
        label=label,
    )
    expected = (
        _logical_input_record(path, schema=schema)
        if raw is None
        else _logical_input_record_from_bytes(path, raw, schema=schema)
    )
    for integer_key in ("row_count", "size_bytes"):
        if type(actual[integer_key]) is not int:
            raise ValueError(f"{label}.{integer_key} must be an exact integer")
    for string_key in ("logical_path", "schema", "sha256"):
        if type(actual[string_key]) is not str:
            raise ValueError(f"{label}.{string_key} must be a string")
    if actual != expected:
        raise ValueError(f"{label} does not match the current logical input")
    return actual


def _build_formal_clip_v2(
    *,
    clip: Dict[str, Any],
    source_pack: Dict[str, Any],
    derived_pack: Dict[str, Any],
    source_root: Path,
    staging_root: Path,
    tracker_contract: Dict[str, object],
    input_snapshot: Mapping[Path, bytes],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    session_id = _portable_component(_clip_session_id(clip), label="session_id")
    source_frames = source_root / "clips" / session_id / "frames.jsonl"
    params = _formal_params(clip, derived_pack, source_pack)
    if params["tracker_type"] != "byte_track":
        raise ValueError(f"formal clip {session_id} did not resolve byte_track")
    frames_logical = _logical_object_path("clips", session_id, "frames.jsonl")
    samples_logical = _logical_object_path("clips", session_id, "motion_samples.jsonl")
    diagnostics_logical = _logical_object_path("clips", session_id, "track_diagnostics.json")
    frames_path = staging_root / Path(*PurePosixPath(frames_logical).parts)
    samples_path = staging_root / Path(*PurePosixPath(samples_logical).parts)
    diagnostics_path = staging_root / Path(*PurePosixPath(diagnostics_logical).parts)
    forbidden_paths = (source_root, staging_root)

    source_bytes = input_snapshot[source_frames]
    source_rows = _read_jsonl_rows_from_bytes(source_bytes, source_frames)
    _require_exact_session_closure(source_rows, session_id, label="frame")
    frame_rows = _write_canonical_jsonl(
        frames_path,
        source_rows,
        sort_key=_frame_sort_key,
        forbidden_physical_paths=forbidden_paths,
    )
    _frames, sample_rows = _build_samples_for_formal_clip(frames_path, params)
    _require_exact_session_closure(sample_rows, session_id, label="sample")
    sample_count = _write_canonical_jsonl(
        samples_path,
        sample_rows,
        sort_key=_sample_sort_key,
        forbidden_physical_paths=forbidden_paths,
    )
    frames_record = _object_record(
        frames_logical,
        frames_path,
        frame_rows,
        schema="frame_detections_jsonl_v1",
    )
    samples_record = _object_record(
        samples_logical,
        samples_path,
        sample_count,
        schema="motion_prediction_samples_jsonl_v1",
    )
    usage = clip["usage"]
    object_lineage = {
        "frames": dict(frames_record),
        "motion_samples": dict(samples_record),
    }
    if usage.lower() == "test":
        diagnostics = {
            "artifact_kind": "track_diagnostics",
            "status": "deferred",
            "derived_statistics_status": "deferred_until_final_test_grant",
            "object_lineage": object_lineage,
        }
    else:
        diagnostics = {
            "artifact_kind": "track_diagnostics",
            "status": "complete",
            "derived_statistics_status": "materialized",
            "object_lineage": object_lineage,
            "statistics": _summarize_formal_track_diagnostics(
                frames_path,
                samples_path,
                params,
            ),
        }
    _write_canonical_json(
        diagnostics_path,
        diagnostics,
        forbidden_physical_paths=forbidden_paths,
    )
    record = {
        "id": session_id,
        "session_id": session_id,
        "usage": usage,
        "scene_tags": sorted(clip["scene_tags"]),
        "source_frames": _object_record_from_bytes(
            frames_logical,
            source_bytes,
            len(source_rows),
            schema="frame_detections_jsonl_v1",
        ),
        "tracker_contract": dict(tracker_contract),
        "parameters": dict(params),
        "frames": frames_record,
        "motion_samples": samples_record,
        "track_diagnostics": _object_record(
            diagnostics_logical,
            diagnostics_path,
            1,
            schema="track_diagnostics_json_v1",
        ),
        "status": "derived_from_frozen_frames",
    }
    _validate_portable_payload(
        record,
        forbidden_physical_paths=forbidden_paths,
    )
    return record, sample_rows


def _build_formal_manifest_v2(
    *,
    config_path: Path,
    source_config_path: Path,
    source_pack: Dict[str, Any],
    derived_pack: Dict[str, Any],
    clips: list[Dict[str, Any]],
    context: Mapping[str, Any],
    tracker_contract: Dict[str, object],
    input_snapshot: Mapping[Path, bytes],
    staging: Path,
    staging_nonce: str,
    include_qualitative: bool,
) -> dict[str, Any]:
    built_clips: list[dict[str, Any]] = []
    merged_rows: list[dict[str, Any]] = []
    for clip in sorted(clips, key=_clip_session_id):
        built, sample_rows = _build_formal_clip_v2(
            clip=clip,
            source_pack=source_pack,
            derived_pack=derived_pack,
            source_root=context["source_root"],
            staging_root=staging,
            tracker_contract=tracker_contract,
            input_snapshot=input_snapshot,
        )
        built_clips.append(built)
        if include_qualitative or built["usage"].lower() != "qualitative_only":
            merged_rows.extend(sample_rows)
    merged_logical = _logical_object_path("merged_motion_samples.jsonl")
    merged_path = staging / merged_logical
    merged_count = _write_canonical_jsonl(
        merged_path,
        merged_rows,
        sort_key=_sample_sort_key,
        forbidden_physical_paths=(context["source_root"], context["canonical_target"], staging),
    )
    usage_counts = Counter(str(item["usage"]) for item in built_clips)
    manifest = {
        "schema_version": 2,
        "logical_root": context["logical_root"],
        "name": str(derived_pack.get("name") or context["logical_root"]),
        "recipe": _logical_input_record_from_bytes(
            config_path,
            input_snapshot[config_path],
            schema="derived_pack_recipe_yaml_v1",
        ),
        "tracker_type": "byte_track",
        "tracker_contract": dict(tracker_contract),
        "source_pack": {
            "name": str(source_pack.get("name", source_config_path.stem)),
            "config": _logical_input_record_from_bytes(
                source_config_path,
                input_snapshot[source_config_path],
                schema="source_pack_config_yaml_v1",
            ),
        },
        "include_qualitative": bool(include_qualitative),
        "usage_counts": dict(sorted(usage_counts.items())),
        "clips": built_clips,
        "merged_samples": _object_record(
            merged_logical,
            merged_path,
            merged_count,
            schema="motion_prediction_samples_jsonl_v1",
        ),
    }
    forbidden_paths = (context["source_root"], context["canonical_target"], staging)
    _write_canonical_json(
        staging / "manifest.json",
        manifest,
        forbidden_physical_paths=forbidden_paths,
    )
    envelope = {
        "schema_version": 1,
        "logical_root": context["logical_root"],
        "staging_ownership": {"nonce": staging_nonce},
        "manifest": {
            "logical_path": _logical_object_path("manifest.json"),
            "row_count": 1,
            "schema": "idsafe_motion_pack_manifest_v2",
            "sha256": _sha256(staging / "manifest.json"),
            "size_bytes": (staging / "manifest.json").stat().st_size,
        },
    }
    _write_canonical_json(
        staging / "build_envelope.json",
        envelope,
        forbidden_physical_paths=forbidden_paths,
    )
    return manifest


def _require_exact_keys(value: object, expected: set[str], *, label: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise ValueError(f"{label} must be an object")
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{label} schema keys mismatch: actual={sorted(actual)} expected={sorted(expected)}"
        )
    return dict(value)


def _safe_pack_file(root: Path, logical_path: str) -> Path:
    if type(logical_path) is not str or not logical_path or "\\" in logical_path:
        raise ValueError(f"pack object path must be portable POSIX relative: {logical_path!r}")
    pure = PurePosixPath(logical_path)
    if pure.is_absolute() or ".." in pure.parts or pure.as_posix() != logical_path:
        raise ValueError(f"pack object path must be canonical and relative: {logical_path!r}")
    candidate = root / Path(*pure.parts)
    if not candidate.is_file():
        raise FileNotFoundError(f"pack object is missing: {logical_path}")
    resolved = candidate.resolve(strict=True)
    if root != resolved and root not in resolved.parents:
        raise ValueError(f"pack object escapes canonical target: {logical_path}")
    return candidate


def _scan_pack_tree_without_following_links(root: Path) -> tuple[set[str], set[str]]:
    _require_plain_directory(root, label="canonical pack root")
    files: set[str] = set()
    directories: set[str] = set()

    def scan(current: Path, relative: PurePosixPath) -> None:
        try:
            entries = list(os.scandir(current))
        except OSError as exc:
            raise ValueError(f"cannot audit canonical pack tree at {current}: {exc}") from exc
        for entry in entries:
            logical = (relative / entry.name).as_posix()
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError as exc:
                raise ValueError(f"unresolvable entry in canonical pack tree: {logical}") from exc
            if _is_link_or_reparse(info):
                raise ValueError(f"link or reparse entry in canonical pack tree: {logical}")
            if stat.S_ISDIR(info.st_mode):
                directories.add(logical)
                scan(Path(entry.path), relative / entry.name)
            elif stat.S_ISREG(info.st_mode):
                files.add(logical)
            else:
                raise ValueError(f"non-regular entry in canonical pack tree: {logical}")

    scan(root, PurePosixPath())
    return files, directories


def _verify_object_record(
    *,
    record: object,
    expected_path: str,
    target: Path,
    sort_key: Callable[[Mapping[str, Any]], tuple[object, ...]] | None,
    expected_schema: str,
    forbidden_paths: Sequence[Path | str],
) -> tuple[Path, list[dict[str, Any]] | dict[str, Any]]:
    item = _require_exact_keys(
        record,
        {"logical_path", "row_count", "schema", "sha256", "size_bytes"},
        label=expected_path,
    )
    if item["logical_path"] != expected_path:
        raise ValueError(
            f"logical path mismatch: {item['logical_path']!r} != {expected_path!r}"
        )
    if item["schema"] != expected_schema:
        raise ValueError(f"object schema mismatch for {expected_path}")
    path = _safe_pack_file(target, item["logical_path"])
    if _sha256(path) != item["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {expected_path}")
    if type(item["size_bytes"]) is not int or item["size_bytes"] != path.stat().st_size:
        raise ValueError(f"size mismatch for {expected_path}")
    if sort_key is None:
        payload: list[dict[str, Any]] | dict[str, Any] = _read_canonical_json(
            path,
            forbidden_physical_paths=forbidden_paths,
        )
        rows = 1
    else:
        payload = _read_canonical_jsonl(
            path,
            sort_key=sort_key,
            forbidden_physical_paths=forbidden_paths,
        )
        rows = len(payload)
    if type(item["row_count"]) is not int or item["row_count"] != rows:
        raise ValueError(f"row count mismatch for {expected_path}")
    return path, payload


def _verify_formal_pack_v2(
    *,
    config_path: Path,
    source_config_path: Path,
    source_pack: Dict[str, Any],
    derived_pack: Dict[str, Any],
    clips: list[Dict[str, Any]],
    context: Mapping[str, Any],
    tracker_contract: Dict[str, object],
    input_snapshot: Mapping[Path, bytes],
    include_qualitative: bool,
) -> dict[str, Any]:
    target: Path = context["canonical_target"]
    forbidden_paths = (context["source_root"], target)
    manifest_path = _safe_pack_file(target, "manifest.json")
    envelope_path = _safe_pack_file(target, "build_envelope.json")
    manifest = _read_canonical_json(
        manifest_path,
        forbidden_physical_paths=forbidden_paths,
    )
    envelope = _read_canonical_json(
        envelope_path,
        forbidden_physical_paths=forbidden_paths,
    )
    _require_exact_keys(
        manifest,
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
        },
        label="manifest",
    )
    if manifest["schema_version"] != 2 or type(manifest["schema_version"]) is not int:
        raise ValueError("manifest schema_version must be integer 2")
    if manifest["logical_root"] != context["logical_root"]:
        raise ValueError("manifest logical_root mismatch")
    if manifest["name"] != str(derived_pack.get("name") or context["logical_root"]):
        raise ValueError("manifest pack name mismatch")
    _verify_logical_input_record(
        manifest["recipe"],
        path=config_path,
        schema="derived_pack_recipe_yaml_v1",
        label="recipe",
        raw=input_snapshot[config_path],
    )
    if manifest["tracker_type"] != "byte_track":
        raise ValueError("manifest tracker_type mismatch")
    _validate_tracker_contract(tracker_contract, manifest["tracker_contract"])
    if type(manifest["include_qualitative"]) is not bool or manifest["include_qualitative"] != bool(include_qualitative):
        raise ValueError("manifest include_qualitative mismatch")
    source_record = _require_exact_keys(
        manifest["source_pack"],
        {"name", "config"},
        label="source_pack",
    )
    if source_record["name"] != str(source_pack.get("name", source_config_path.stem)):
        raise ValueError("source pack name mismatch")
    _verify_logical_input_record(
        source_record["config"],
        path=source_config_path,
        schema="source_pack_config_yaml_v1",
        label="source_pack.config",
        raw=input_snapshot[source_config_path],
    )
    envelope = _require_exact_keys(
        envelope,
        {"schema_version", "logical_root", "manifest", "staging_ownership"},
        label="build_envelope",
    )
    if type(envelope["schema_version"]) is not int or envelope["schema_version"] != 1:
        raise ValueError("build envelope schema_version must be integer 1")
    if envelope["logical_root"] != context["logical_root"]:
        raise ValueError("build envelope identity mismatch")
    envelope_manifest = _require_exact_keys(
        envelope["manifest"],
        {"logical_path", "row_count", "schema", "sha256", "size_bytes"},
        label="build_envelope.manifest",
    )
    if envelope_manifest["logical_path"] != "manifest.json":
        raise ValueError("build envelope manifest logical path mismatch")
    if type(envelope_manifest["row_count"]) is not int or envelope_manifest["row_count"] != 1:
        raise ValueError("build envelope manifest row_count must be integer 1")
    if envelope_manifest["schema"] != "idsafe_motion_pack_manifest_v2":
        raise ValueError("build envelope manifest schema/count mismatch")
    if envelope_manifest["sha256"] != _sha256(manifest_path):
        raise ValueError("build envelope manifest SHA-256 mismatch")
    if (
        type(envelope_manifest["size_bytes"]) is not int
        or envelope_manifest["size_bytes"] != manifest_path.stat().st_size
    ):
        raise ValueError("build envelope manifest size mismatch")
    staging_ownership = _require_exact_keys(
        envelope["staging_ownership"],
        {"nonce"},
        label="build_envelope.staging_ownership",
    )
    if type(staging_ownership["nonce"]) is not str or not re.fullmatch(
        r"[0-9a-f]{32}",
        staging_ownership["nonce"],
    ):
        raise ValueError("build envelope staging nonce is invalid")

    source_clips = sorted(clips, key=_clip_session_id)
    manifest_clips = manifest["clips"]
    if type(manifest_clips) is not list or len(manifest_clips) != len(source_clips):
        raise ValueError("manifest clip count mismatch")
    usage_counts: Counter[str] = Counter()
    merged_rows: list[dict[str, Any]] = []
    expected_files = {"manifest.json", "build_envelope.json", "merged_motion_samples.jsonl"}
    expected_directories = {"clips"}
    seen_sessions: set[str] = set()
    for source_clip, raw_clip in zip(source_clips, manifest_clips):
        clip = _require_exact_keys(
            raw_clip,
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
            },
            label="clip",
        )
        session_id = _portable_component(_clip_session_id(source_clip), label="session_id")
        if session_id in seen_sessions:
            raise ValueError(f"duplicate source session_id: {session_id}")
        seen_sessions.add(session_id)
        if clip["id"] != session_id or clip["session_id"] != session_id:
            raise ValueError(f"clip session identity mismatch: {session_id}")
        expected_usage = source_clip["usage"]
        if clip["usage"] != expected_usage:
            raise ValueError(f"clip usage mismatch: {session_id}")
        if clip["scene_tags"] != sorted(source_clip["scene_tags"]):
            raise ValueError(f"clip scene_tags mismatch: {session_id}")
        usage_counts[expected_usage] += 1
        _validate_tracker_contract(tracker_contract, clip["tracker_contract"])
        expected_params = _formal_params(source_clip, derived_pack, source_pack)
        if clip["parameters"] != expected_params:
            raise ValueError(f"clip parameter contract mismatch: {session_id}")
        source_frames = context["source_root"] / "clips" / session_id / "frames.jsonl"
        frames_logical = _logical_object_path("clips", session_id, "frames.jsonl")
        samples_logical = _logical_object_path("clips", session_id, "motion_samples.jsonl")
        diagnostics_logical = _logical_object_path("clips", session_id, "track_diagnostics.json")
        source_inventory = _require_exact_keys(
            clip["source_frames"],
            {"logical_path", "row_count", "schema", "sha256", "size_bytes"},
            label=f"source_frames:{session_id}",
        )
        if source_inventory["logical_path"] != frames_logical:
            raise ValueError(f"source frames logical path mismatch: {session_id}")
        if source_inventory["schema"] != "frame_detections_jsonl_v1":
            raise ValueError(f"source frames schema mismatch: {session_id}")
        source_bytes = input_snapshot[source_frames]
        if source_inventory["sha256"] != _sha256_bytes(source_bytes):
            raise ValueError(f"source frames SHA-256 mismatch: {session_id}")
        if (
            type(source_inventory["size_bytes"]) is not int
            or source_inventory["size_bytes"] != len(source_bytes)
        ):
            raise ValueError(f"source frames size mismatch: {session_id}")
        source_rows = _read_jsonl_rows_from_bytes(source_bytes, source_frames)
        if (
            type(source_inventory["row_count"]) is not int
            or source_inventory["row_count"] != len(source_rows)
        ):
            raise ValueError(f"source frames row count mismatch: {session_id}")
        published_frames_path, frame_rows = _verify_object_record(
            record=clip["frames"],
            expected_path=frames_logical,
            target=target,
            sort_key=_frame_sort_key,
            expected_schema="frame_detections_jsonl_v1",
            forbidden_paths=forbidden_paths,
        )
        expected_frames_bytes = _canonical_jsonl_bytes(
            source_rows,
            sort_key=_frame_sort_key,
            forbidden_physical_paths=forbidden_paths,
        )
        if published_frames_path.read_bytes() != expected_frames_bytes:
            raise ValueError(
                f"published canonical frames differ from frozen source frames: {session_id}"
            )
        _, sample_rows = _verify_object_record(
            record=clip["motion_samples"],
            expected_path=samples_logical,
            target=target,
            sort_key=_sample_sort_key,
            expected_schema="motion_prediction_samples_jsonl_v1",
            forbidden_paths=forbidden_paths,
        )
        _, diagnostics_payload = _verify_object_record(
            record=clip["track_diagnostics"],
            expected_path=diagnostics_logical,
            target=target,
            sort_key=None,
            expected_schema="track_diagnostics_json_v1",
            forbidden_paths=forbidden_paths,
        )
        if type(diagnostics_payload) is not dict:
            raise ValueError(f"track diagnostics payload must be an object: {session_id}")
        expected_lineage = {
            "frames": clip["frames"],
            "motion_samples": clip["motion_samples"],
        }
        if expected_usage.lower() == "test":
            deferred = _require_exact_keys(
                diagnostics_payload,
                {
                    "artifact_kind",
                    "status",
                    "derived_statistics_status",
                    "object_lineage",
                },
                label=f"test diagnostics:{session_id}",
            )
            if (
                deferred["artifact_kind"] != "track_diagnostics"
                or deferred["status"] != "deferred"
                or deferred["derived_statistics_status"]
                != "deferred_until_final_test_grant"
                or deferred["object_lineage"] != expected_lineage
            ):
                raise ValueError(f"test diagnostics deferral contract mismatch: {session_id}")
        else:
            materialized = _require_exact_keys(
                diagnostics_payload,
                {
                    "artifact_kind",
                    "status",
                    "derived_statistics_status",
                    "object_lineage",
                    "statistics",
                },
                label=f"materialized diagnostics:{session_id}",
            )
            if (
                materialized["artifact_kind"] != "track_diagnostics"
                or materialized["status"] != "complete"
                or materialized["derived_statistics_status"] != "materialized"
                or materialized["object_lineage"] != expected_lineage
            ):
                raise ValueError(f"materialized diagnostics contract mismatch: {session_id}")
            _require_exact_keys(
                materialized["statistics"],
                {"frames", "samples", "track_diagnostics"},
                label=f"diagnostic statistics:{session_id}",
            )
        expected_files.update((frames_logical, samples_logical, diagnostics_logical))
        expected_directories.add(_logical_object_path("clips", session_id))
        _require_exact_session_closure(frame_rows, session_id, label="frame")
        _require_exact_session_closure(sample_rows, session_id, label="sample")
        if clip["status"] != "derived_from_frozen_frames":
            raise ValueError(f"clip status mismatch: {session_id}")
        if include_qualitative or expected_usage.lower() != "qualitative_only":
            merged_rows.extend(sample_rows)
    declared_usage_counts = manifest["usage_counts"]
    if type(declared_usage_counts) is not dict or any(
        type(usage) is not str or type(count) is not int
        for usage, count in declared_usage_counts.items()
    ):
        raise ValueError("manifest usage_counts keys and counts must use exact string/integer types")
    if declared_usage_counts != dict(sorted(usage_counts.items())):
        raise ValueError("manifest usage_counts mismatch")
    _, actual_merged_rows = _verify_object_record(
        record=manifest["merged_samples"],
        expected_path="merged_motion_samples.jsonl",
        target=target,
        sort_key=_sample_sort_key,
        expected_schema="motion_prediction_samples_jsonl_v1",
        forbidden_paths=forbidden_paths,
    )
    expected_merged_bytes = _canonical_jsonl_bytes(
        merged_rows,
        sort_key=_sample_sort_key,
        forbidden_physical_paths=forbidden_paths,
    )
    if (target / "merged_motion_samples.jsonl").read_bytes() != expected_merged_bytes:
        raise ValueError("merged motion samples do not match declared clip objects")
    if len(actual_merged_rows) != len(merged_rows):
        raise ValueError("merged motion sample count mismatch")
    actual_files, actual_directories = _scan_pack_tree_without_following_links(target)
    if actual_files != expected_files or actual_directories != expected_directories:
        raise ValueError(
            "published pack tree mismatch: "
            f"files={sorted(actual_files)} expected_files={sorted(expected_files)} "
            f"directories={sorted(actual_directories)} "
            f"expected_directories={sorted(expected_directories)}"
        )
    _assert_input_snapshot(input_snapshot)
    return {
        **manifest,
        "verified_existing": True,
        "canonical_target": str(target),
    }


def _run_formal_pack_v2(
    *,
    config_path: Path,
    source_config_path: Path,
    source_pack: Dict[str, Any],
    derived_pack: Dict[str, Any],
    clips: list[Dict[str, Any]],
    parsed_yaml_bytes: Mapping[Path, bytes],
    include_qualitative: bool,
    mode: str,
) -> dict[str, Any]:
    context = _formal_preflight(
        derived_pack=derived_pack,
        source_pack=source_pack,
        mode=mode,
    )
    _validate_formal_source_clip_metadata(clips)
    tracker_contract = _resolve_formal_tracker_contract(derived_pack, clips)
    if tracker_contract is None:
        raise ValueError("schema-v2 formal recipe requires expected_tracker_contract")
    input_snapshot = _capture_input_snapshot(
        config_path,
        source_config_path,
        context["source_root"],
        clips,
        parsed_yaml_bytes=parsed_yaml_bytes,
    )
    if mode == "dry_run":
        return {
            "schema_version": 2,
            "dry_run": True,
            "logical_root": context["logical_root"],
            "canonical_target": str(context["canonical_target"]),
            "staging_pattern": str(
                context["canonical_target"].parent
                / f".{context['canonical_target'].name}.staging-<uuid>"
            ),
            "tracker_type": "byte_track",
            "tracker_contract": dict(tracker_contract),
            "clips": [
                {
                    "session_id": _clip_session_id(clip),
                    "source_frames_sha256": _sha256_bytes(
                        input_snapshot[
                            context["source_root"]
                            / "clips"
                            / _clip_session_id(clip)
                            / "frames.jsonl"
                        ]
                    ),
                }
                for clip in sorted(clips, key=_clip_session_id)
            ],
            "merged_sample_count": None,
        }
    if mode == "verify_existing":
        return _verify_formal_pack_v2(
            config_path=config_path,
            source_config_path=source_config_path,
            source_pack=source_pack,
            derived_pack=derived_pack,
            clips=clips,
            context=context,
            tracker_contract=tracker_contract,
            input_snapshot=input_snapshot,
            include_qualitative=include_qualitative,
        )

    staging, nonce, staging_identity = _create_owned_staging(context["canonical_target"])
    marker_removed = False
    try:
        manifest = _build_formal_manifest_v2(
            config_path=config_path,
            source_config_path=source_config_path,
            source_pack=source_pack,
            derived_pack=derived_pack,
            clips=clips,
            context=context,
            tracker_contract=tracker_contract,
            input_snapshot=input_snapshot,
            staging=staging,
            staging_nonce=nonce,
            include_qualitative=include_qualitative,
        )
        _assert_input_snapshot(input_snapshot)
        if os.path.lexists(context["canonical_target"]):
            raise FileExistsError(
                f"canonical target appeared before publication: {context['canonical_target']}"
            )
        if not _staging_marker_matches(staging, nonce):
            raise RuntimeError(f"owned staging marker mismatch: {staging}")
        (staging / ".idsafe-staging-owner.json").unlink()
        marker_removed = True
        os.rename(staging, context["canonical_target"])
        return {
            **manifest,
            "verified_existing": False,
            "canonical_target": str(context["canonical_target"]),
        }
    except Exception:
        _cleanup_owned_staging(
            staging,
            nonce,
            staging_identity,
            require_marker=not marker_removed,
        )
        raise


def _build_clip(
    *,
    clip: Dict[str, Any],
    source_pack: Dict[str, Any],
    derived_pack: Dict[str, Any],
    source_root: Path,
    output_root: Path,
    tracker_contract: Dict[str, object] | None,
    dry_run: bool,
) -> Dict[str, Any]:
    session_id = _clip_session_id(clip)
    source_dir = source_root / "clips" / session_id
    target_dir = output_root / "clips" / session_id
    source_frames = source_dir / "frames.jsonl"
    target_frames = target_dir / "frames.jsonl"
    samples_path = target_dir / "motion_samples.jsonl"
    diagnostics_path = target_dir / "diagnostics.json"
    if not source_frames.is_file():
        raise FileNotFoundError(f"source frames not found: {source_frames}")

    frames_hash = _sha256(source_frames)
    tracker_type = normalize_tracker_type(
        str(_value(clip, derived_pack, source_pack, "tracker_type", "simple_iou"))
    )
    params = {
        "history_size": int(_value(clip, derived_pack, source_pack, "history_size", 8)),
        "future_steps": int(_value(clip, derived_pack, source_pack, "future_steps", 5)),
        "confidence_threshold": float(_value(clip, derived_pack, source_pack, "confidence_threshold", 0.0)),
        "min_bbox_area_ratio": float(_value(clip, derived_pack, source_pack, "min_bbox_area_ratio", 0.0)),
        "max_bbox_area_ratio": float(_value(clip, derived_pack, source_pack, "max_bbox_area_ratio", 1.0)),
        "tracker_type": tracker_type,
        "tracker_iou_threshold": float(_value(clip, derived_pack, source_pack, "tracker_iou_threshold", 0.3)),
        "max_missed_frames": int(_value(clip, derived_pack, source_pack, "max_missed_frames", 6)),
        "min_track_age": int(_value(clip, derived_pack, source_pack, "min_track_age", 1)),
        "max_velocity_delta_norm": float(_value(clip, derived_pack, source_pack, "max_velocity_delta_norm", 0.0)),
        "sort_second_stage_iou": float(_value(clip, derived_pack, source_pack, "sort_second_stage_iou", 0.15)),
        "sort_high_confidence": float(_value(clip, derived_pack, source_pack, "sort_high_confidence", 0.5)),
        "sort_max_center_distance": float(_value(clip, derived_pack, source_pack, "sort_max_center_distance", 180.0)),
        "center_fallback_distance": float(_value(clip, derived_pack, source_pack, "center_fallback_distance", 0.0)),
        "center_fallback_min_iou": float(_value(clip, derived_pack, source_pack, "center_fallback_min_iou", 0.0)),
        "center_fallback_max_speed": float(_value(clip, derived_pack, source_pack, "center_fallback_max_speed", 0.0)),
        "center_fallback_max_scale_ratio": float(_value(clip, derived_pack, source_pack, "center_fallback_max_scale_ratio", 0.0)),
        "center_fallback_min_velocity_cosine": float(_value(clip, derived_pack, source_pack, "center_fallback_min_velocity_cosine", -1.0)),
        "byte_track_frame_rate": int(_value(clip, derived_pack, source_pack, "byte_track_frame_rate", 30)),
        "byte_track_high_threshold": float(_value(clip, derived_pack, source_pack, "byte_track_high_threshold", 0.25)),
        "byte_track_low_threshold": float(_value(clip, derived_pack, source_pack, "byte_track_low_threshold", 0.10)),
        "byte_track_new_track_threshold": float(_value(clip, derived_pack, source_pack, "byte_track_new_track_threshold", 0.25)),
        "byte_track_buffer": int(_value(clip, derived_pack, source_pack, "byte_track_buffer", 30)),
        "byte_track_match_threshold": float(_value(clip, derived_pack, source_pack, "byte_track_match_threshold", 0.80)),
        "byte_track_fuse_score": bool(_value(clip, derived_pack, source_pack, "byte_track_fuse_score", True)),
    }
    if dry_run:
        planned_clip = {
            "id": str(clip.get("id", session_id)),
            "session_id": session_id,
            "usage": str(clip.get("usage", "train")),
            "scene_tags": list(clip.get("scene_tags", [])),
            "source_frames": str(source_frames),
            "frames": str(target_frames),
            "samples": str(samples_path),
            "frames_sha256": frames_hash,
            "params": params,
            "status": "planned",
        }
        if tracker_contract is not None:
            planned_clip["tracker_contract"] = dict(tracker_contract)
        return planned_clip

    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_frames, target_frames)
    if _sha256(target_frames) != frames_hash or _sha256(source_frames) != frames_hash:
        raise RuntimeError(f"frames integrity check failed for {session_id}")
    source_note = source_dir / "source_note.txt"
    if source_note.is_file():
        shutil.copy2(source_note, target_dir / "source_note.txt")

    frames = load_frames(
        target_frames,
        min_confidence=params["confidence_threshold"],
        min_bbox_area_ratio=params["min_bbox_area_ratio"],
        max_bbox_area_ratio=params["max_bbox_area_ratio"],
    )
    frames_by_session = group_by_session(frames)
    samples = build_samples(
        frames_by_session=frames_by_session,
        history_size=params["history_size"],
        future_size=params["future_steps"],
        iou_threshold=params["tracker_iou_threshold"],
        max_missed_frames=params["max_missed_frames"],
        tracker_type=params["tracker_type"],
        sort_second_stage_iou=params["sort_second_stage_iou"],
        sort_high_confidence=params["sort_high_confidence"],
        sort_max_center_distance=params["sort_max_center_distance"],
        center_fallback_distance=params["center_fallback_distance"],
        center_fallback_min_iou=params["center_fallback_min_iou"],
        center_fallback_max_speed=params["center_fallback_max_speed"],
        center_fallback_max_scale_ratio=params["center_fallback_max_scale_ratio"],
        center_fallback_min_velocity_cosine=params["center_fallback_min_velocity_cosine"],
        byte_track_frame_rate=params["byte_track_frame_rate"],
        byte_track_high_threshold=params["byte_track_high_threshold"],
        byte_track_low_threshold=params["byte_track_low_threshold"],
        byte_track_new_track_threshold=params["byte_track_new_track_threshold"],
        byte_track_buffer=params["byte_track_buffer"],
        byte_track_match_threshold=params["byte_track_match_threshold"],
        byte_track_fuse_score=params["byte_track_fuse_score"],
        min_track_age=params["min_track_age"],
        max_bbox_area_ratio=params["max_bbox_area_ratio"],
        max_velocity_delta_norm=params["max_velocity_delta_norm"],
    )
    save_samples(samples_path, samples)
    track_diagnostics = summarize_track_diagnostics(
        target_frames,
        tracker_type=params["tracker_type"],
        iou_threshold=params["tracker_iou_threshold"],
        max_missed_frames=params["max_missed_frames"],
        max_history=max(params["history_size"] + params["future_steps"], 32),
        short_track_age=params["min_track_age"],
        velocity_jump_threshold=params["max_velocity_delta_norm"],
        min_confidence=params["confidence_threshold"],
        min_bbox_area_ratio=params["min_bbox_area_ratio"],
        max_bbox_area_ratio_filter=params["max_bbox_area_ratio"],
        sort_second_stage_iou=params["sort_second_stage_iou"],
        sort_high_confidence=params["sort_high_confidence"],
        sort_max_center_distance=params["sort_max_center_distance"],
        center_fallback_distance=params["center_fallback_distance"],
        center_fallback_min_iou=params["center_fallback_min_iou"],
        center_fallback_max_speed=params["center_fallback_max_speed"],
        center_fallback_max_scale_ratio=params["center_fallback_max_scale_ratio"],
        center_fallback_min_velocity_cosine=params["center_fallback_min_velocity_cosine"],
        byte_track_frame_rate=params["byte_track_frame_rate"],
        byte_track_high_threshold=params["byte_track_high_threshold"],
        byte_track_low_threshold=params["byte_track_low_threshold"],
        byte_track_new_track_threshold=params["byte_track_new_track_threshold"],
        byte_track_buffer=params["byte_track_buffer"],
        byte_track_match_threshold=params["byte_track_match_threshold"],
        byte_track_fuse_score=params["byte_track_fuse_score"],
    )
    diagnostics = {
        "frames": summarize_frames(target_frames),
        "samples": summarize_samples(samples_path),
        "track_diagnostics": track_diagnostics,
    }
    diagnostics_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    built_clip = {
        "id": str(clip.get("id", session_id)),
        "session_id": session_id,
        "usage": str(clip.get("usage", "train")),
        "scene_tags": list(clip.get("scene_tags", [])),
        "source_page": str(clip.get("source_page", "")),
        "source_frames": str(source_frames),
        "source_video": str(source_dir / "source.mp4"),
        "frames": str(target_frames),
        "samples": str(samples_path),
        "diagnostics": str(diagnostics_path),
        "frames_sha256": frames_hash,
        "num_frames": len(frames),
        "num_samples": len(samples),
        "params": params,
        "track_diagnostics": track_diagnostics,
        "status": "derived_from_frames",
    }
    if tracker_contract is not None:
        built_clip["tracker_contract"] = dict(tracker_contract)
    return built_clip


def build_derived_pack(
    config_path: Path,
    *,
    output_root_override: Path | None = None,
    include_qualitative: bool = False,
    dry_run: bool = False,
    verify_existing: bool = False,
) -> Dict[str, Any]:
    if dry_run and verify_existing:
        raise ValueError("dry_run and verify_existing are mutually exclusive")
    config_path = config_path.resolve()
    config, config_bytes = _load_yaml_snapshot(config_path)
    derived_pack = dict(config.get("derived_pack") or {})
    if not derived_pack:
        raise ValueError(f"missing derived_pack mapping in {config_path}")
    source_config_raw = derived_pack.get("source_pack_config")
    if not source_config_raw:
        raise ValueError("derived_pack.source_pack_config is required")
    source_config_path = _resolve_project_path(source_config_raw)
    source_config, source_config_bytes = _load_yaml_snapshot(source_config_path)
    source_pack = dict(source_config.get("pack") or {})
    clips = list(source_config.get("clips") or [])
    if not clips:
        raise ValueError(f"source pack has no clips: {source_config_path}")
    if derived_pack.get("manifest_schema_version") == 2:
        if output_root_override is not None:
            configured_target = _resolve_project_path(derived_pack.get("canonical_target", ""))
            if output_root_override.resolve() != configured_target:
                raise ValueError("schema-v2 formal recipe forbids canonical target override")
        mode = "verify_existing" if verify_existing else "dry_run" if dry_run else "build"
        return _run_formal_pack_v2(
            config_path=config_path,
            source_config_path=source_config_path,
            source_pack=source_pack,
            derived_pack=derived_pack,
            clips=clips,
            parsed_yaml_bytes={
                config_path: config_bytes,
                source_config_path: source_config_bytes,
            },
            include_qualitative=include_qualitative,
            mode=mode,
        )
    if verify_existing:
        raise ValueError("--verify-existing requires a schema-v2 formal recipe")
    tracker_contract = _resolve_formal_tracker_contract(derived_pack, clips)

    source_root_raw = derived_pack.get("source_root") or source_pack.get("output_root")
    output_root_raw = output_root_override or derived_pack.get("output_root")
    if not source_root_raw or not output_root_raw:
        raise ValueError("derived pack requires source_root and output_root")
    source_root = _resolve_project_path(source_root_raw)
    output_root = _resolve_project_path(output_root_raw)
    _guard_output_root(source_root, output_root)

    built_clips = [
        _build_clip(
            clip=clip,
            source_pack=source_pack,
            derived_pack=derived_pack,
            source_root=source_root,
            output_root=output_root,
            tracker_contract=tracker_contract,
            dry_run=dry_run,
        )
        for clip in clips
    ]
    merged_paths = [
        Path(item["samples"])
        for item in built_clips
        if include_qualitative or str(item.get("usage", "train")).lower() != "qualitative_only"
    ]
    merged_path = output_root / "merged_motion_samples.jsonl"
    merged_count = None if dry_run else _merge_jsonl(merged_paths, merged_path)
    usage_counts = Counter(str(item.get("usage", "train")) for item in built_clips)
    tracker_type = normalize_tracker_type(str(derived_pack.get("tracker_type", source_pack.get("tracker_type", "simple_iou"))))
    manifest_pack: Dict[str, Any] = {
        **derived_pack,
        "tracker_type": tracker_type,
        "source_root": str(source_root),
        "output_root": str(output_root),
    }
    if tracker_contract is not None:
        manifest_pack["tracker_contract"] = dict(tracker_contract)
    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "pack": manifest_pack,
        "source_pack": {
            "name": str(source_pack.get("name", source_config_path.stem)),
            "config": str(source_config_path),
            "config_sha256": _sha256(source_config_path),
            "root": str(source_root),
        },
        "include_qualitative": bool(include_qualitative),
        "merged_samples": str(merged_path),
        "merged_sample_count": merged_count,
        "usage_counts": dict(sorted(usage_counts.items())),
        "clips": built_clips,
        "dry_run": bool(dry_run),
    }
    if not dry_run:
        output_root.mkdir(parents=True, exist_ok=True)
        manifest["merged_samples_sha256"] = _sha256(merged_path)
        (output_root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return manifest


def main() -> None:
    args = parse_args()
    manifest = build_derived_pack(
        args.config,
        output_root_override=args.output_root,
        include_qualitative=args.include_qualitative,
        dry_run=args.dry_run,
        verify_existing=args.verify_existing,
    )
    if manifest.get("schema_version") == 2:
        canonical_target = manifest["canonical_target"]
        summary = {
            "manifest": str(Path(canonical_target) / "manifest.json"),
            "logical_root": manifest["logical_root"],
            "canonical_target": canonical_target,
            "staging_pattern": manifest.get("staging_pattern"),
            "tracker_type": manifest["tracker_type"],
            "num_clips": len(manifest["clips"]),
            "merged_sample_count": (
                manifest.get("merged_samples", {}).get("row_count")
                if isinstance(manifest.get("merged_samples"), dict)
                else manifest.get("merged_sample_count")
            ),
            "dry_run": bool(manifest.get("dry_run", False)),
            "verified_existing": bool(manifest.get("verified_existing", False)),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    print(
        json.dumps(
            {
                "manifest": str(Path(manifest["pack"]["output_root"]) / "manifest.json"),
                "tracker_type": manifest["pack"]["tracker_type"],
                "num_clips": len(manifest["clips"]),
                "merged_sample_count": manifest["merged_sample_count"],
                "dry_run": manifest["dry_run"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
