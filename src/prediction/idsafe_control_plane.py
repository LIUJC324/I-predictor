"""Fail-closed publication controls for idsafe evidence.

This module deliberately owns only fixed, repository-relative publication
targets.  Formal children write run-local evidence; a parent process calls the
control plane after the child exits to re-authenticate the complete source
chain and publish a small, non-authoritative pointer.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import stat
import subprocess
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterator, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]

_SAFE_KEYS = frozenset({"logical_path", "sha256", "size_bytes", "row_count", "schema"})
_SPLIT_KEYS = _SAFE_KEYS | {"usage"}
_GENERATED_FILES = frozenset(
    {
        "pack_comparison.json",
        "selection_pack_view.json",
        "initial_lineage_state.json",
        "control_record.json",
        "run_envelope.json",
    }
)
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
_CHUNK = 1024 * 1024
_MAX_METADATA = 32 * 1024 * 1024
_EMPTY_DIRTY_SHA256 = hashlib.sha256(b"[]\n").hexdigest()

_SCHEMAS = {
    "comparison_config": "idsafe_pack_comparison_config_yaml_v1",
    "legacy_lock": "idsafe_legacy_inventory_lock_yaml_v1",
    "legacy_manifest": "legacy_motion_pack_manifest_v1",
    "legacy_split_manifest": "legacy_motion_split_manifest_v1",
    "data_manifest": "idsafe_motion_pack_manifest_v2",
    "split_manifest": "idsafe_motion_samples_split_manifest_v1",
    "motion": "motion_prediction_samples_jsonl_v1",
    "frames": "frame_detections_jsonl_v1",
    "recipe": "derived_pack_recipe_yaml_v1",
    "source_config": "source_pack_config_yaml_v1",
    "comparison": "idsafe_pack_comparison_v1",
    "view": "val_only_selection_view_v1",
    "initial": "idsafe_initial_lineage_state_v1",
    "control": "idsafe_pack_comparison_control_record_v1",
    "index": "idsafe_pack_comparison_index_v1",
    "candidate_manifest": "idsafe_candidate_bundle_manifest_v1",
    "candidate_provenance": "idsafe_training_input_provenance_v1",
    "candidate_envelope": "idsafe_candidate_sealed_bundle_envelope_v1",
    "candidate_control": "idsafe_candidate_control_record_v1",
    "candidate_index": "idsafe_candidate_index_v1",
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


def _exact_dict(value: object, keys: Sequence[str] | set[str] | frozenset[str], *, label: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise ValueError(f"{label} must be an object")
    expected = set(keys)
    if set(value) != expected:
        raise ValueError(
            f"{label} keys mismatch: actual={sorted(value)} expected={sorted(expected)}"
        )
    return dict(value)


def _exact_int(value: object, *, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an exact integer >= {minimum}")
    return value


def _exact_bool(value: object, *, label: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{label} must be an exact bool")
    return value


def _sha256(value: object, *, label: str) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _portable_component(value: object, *, label: str) -> str:
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty portable component")
    pure = PurePosixPath(value)
    if (
        pure.is_absolute()
        or len(pure.parts) != 1
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or ":" in value
        or re.search(r'[\x00-\x1f<>"|?*]', value)
        or value.endswith((" ", "."))
        or value.split(".", 1)[0].upper() in _WINDOWS_RESERVED
    ):
        raise ValueError(f"{label} is not one portable component: {value!r}")
    return value


def _portable_path(value: object, *, label: str) -> str:
    if type(value) is not str or not value or value != value.strip() or "\\" in value:
        raise ValueError(f"{label} must be a portable POSIX relative path")
    if value.startswith(("//", "\\\\")) or re.match(r"^[A-Za-z]:", value):
        raise ValueError(f"{label} must not be absolute, drive-qualified, or UNC")
    pure = PurePosixPath(value)
    if pure.is_absolute() or pure.as_posix() != value or any(
        part in {"", ".", ".."} for part in pure.parts
    ):
        raise ValueError(f"{label} must be canonical and relative")
    for index, part in enumerate(pure.parts):
        _portable_component(part, label=f"{label}[{index}]")
    return value


def _safe_record(
    value: object,
    *,
    label: str,
    schema: str,
    logical_path: str | None = None,
    row_count: int | None = None,
) -> dict[str, Any]:
    record = _exact_dict(value, _SAFE_KEYS, label=label)
    logical = _portable_path(record["logical_path"], label=f"{label}.logical_path")
    _sha256(record["sha256"], label=f"{label}.sha256")
    _exact_int(record["size_bytes"], label=f"{label}.size_bytes")
    count = _exact_int(record["row_count"], label=f"{label}.row_count")
    if record["schema"] != schema or type(record["schema"]) is not str:
        raise ValueError(f"{label}.schema must be {schema!r}")
    if logical_path is not None and logical != logical_path:
        raise ValueError(f"{label}.logical_path mismatch")
    if row_count is not None and count != row_count:
        raise ValueError(f"{label}.row_count mismatch")
    return record


def _split_record(value: object, role: str, *, label: str) -> dict[str, Any]:
    record = _exact_dict(value, _SPLIT_KEYS, label=label)
    if type(record["usage"]) is not str or record["usage"] != role:
        raise ValueError(f"{label}.usage mismatch")
    _safe_record(
        {key: record[key] for key in _SAFE_KEYS},
        label=label,
        schema=_SCHEMAS["motion"],
        logical_path=f"splits/motion_samples_{role}.jsonl",
    )
    return record


def _is_link_or_reparse(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_reparse_tag", 0))


def _plain_dir(path: Path, *, label: str) -> os.stat_result:
    try:
        info = os.stat(path, follow_symlinks=False)
    except OSError as exc:
        raise FileNotFoundError(f"{label} is missing or unresolvable: {path}") from exc
    if _is_link_or_reparse(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"{label} must be a plain directory: {path}")
    return info


def _plain_file(path: Path, *, label: str) -> os.stat_result:
    try:
        info = os.stat(path, follow_symlinks=False)
    except OSError as exc:
        raise FileNotFoundError(f"{label} is missing or unresolvable: {path}") from exc
    if _is_link_or_reparse(info) or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{label} must be a plain regular file: {path}")
    return info


def _plain_dir_ancestry(path: Path, *, label: str) -> os.stat_result:
    absolute = Path(os.path.abspath(path))
    for ancestor in reversed(absolute.parents):
        _plain_dir(ancestor, label=f"{label} ancestor")
    return _plain_dir(absolute, label=label)


def _plain_file_ancestry(path: Path, *, label: str) -> os.stat_result:
    absolute = Path(os.path.abspath(path))
    _plain_dir_ancestry(absolute.parent, label=f"{label} parent")
    return _plain_file(absolute, label=label)


def _identity(info: os.stat_result) -> tuple[int, int]:
    return int(info.st_dev), int(info.st_ino)


def _path_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(path))


@dataclass(frozen=True, slots=True)
class _BoundEntry:
    path_key: str
    kind: str
    identity: tuple[int, int]
    sha256: str | None
    size_bytes: int | None


class _SnapshotCollector:
    def __init__(self) -> None:
        self._entries: dict[str, _BoundEntry] = {}

    def observe_directory(self, path: Path, *, label: str) -> None:
        info = _plain_dir_ancestry(path, label=label)
        entry = _BoundEntry(_path_key(path), "directory", _identity(info), None, None)
        self._add(entry)

    def read(
        self,
        path: Path,
        *,
        label: str,
        metadata: bool = False,
        capture: bool = True,
        max_bytes: int | None = None,
    ) -> bytes:
        before = _plain_file_ancestry(path, label=label)
        chunks: list[bytes] = []
        digest = hashlib.sha256()
        total = 0
        with open(path, "rb") as fp:
            opened = os.fstat(fp.fileno())
            if not stat.S_ISREG(opened.st_mode) or _identity(opened) != _identity(before):
                raise RuntimeError(f"{label} opened descriptor identity mismatch")
            opened_identity = _identity(opened)
            while True:
                chunk = fp.read(_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if metadata and total > _MAX_METADATA:
                    raise ValueError(f"{label} exceeds metadata size limit")
                if max_bytes is not None and total > max_bytes:
                    raise ValueError(f"{label} exceeds its declared byte size")
                digest.update(chunk)
                if capture:
                    chunks.append(bytes(chunk))
            if _identity(os.fstat(fp.fileno())) != opened_identity:
                raise RuntimeError(f"{label} descriptor identity changed during read")
        after = _plain_file_ancestry(path, label=label)
        if _identity(after) != opened_identity:
            raise RuntimeError(f"{label} path identity changed during read")
        entry = _BoundEntry(
            _path_key(path), "file", opened_identity, digest.hexdigest(), total
        )
        self._add(entry)
        return b"".join(chunks)

    def entry_for(self, path: Path) -> _BoundEntry:
        try:
            return self._entries[_path_key(path)]
        except KeyError as exc:
            raise RuntimeError(f"source object was not observed: {path}") from exc

    def _add(self, entry: _BoundEntry) -> None:
        previous = self._entries.get(entry.path_key)
        if previous is not None and previous != entry:
            raise RuntimeError(f"source object drifted inside snapshot: {entry.path_key}")
        self._entries[entry.path_key] = entry

    def signature(self) -> tuple[_BoundEntry, ...]:
        return tuple(self._entries[key] for key in sorted(self._entries))


def _parse_strict_json(raw: bytes, *, label: str) -> object:
    def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} contains duplicate JSON key: {key}")
            result[key] = value
        return result

    def finite_float(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"{label} contains a non-finite number")
        return value

    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)),
            parse_float=finite_float,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid {label}: {exc}") from exc


def _parse_canonical_json(raw: bytes, *, label: str) -> dict[str, Any]:
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
        raise ValueError(f"{label} must be canonical UTF-8/LF JSON")
    payload = _parse_strict_json(raw, label=label)
    if type(payload) is not dict or _canonical_json_bytes(payload) != raw:
        raise ValueError(f"{label} is not canonical JSON")
    return dict(payload)


def _read_json(collector: _SnapshotCollector, path: Path, *, label: str) -> tuple[dict[str, Any], bytes]:
    raw = collector.read(path, label=label, metadata=True)
    return _parse_canonical_json(raw, label=label), raw


def _read_yaml(collector: _SnapshotCollector, path: Path, *, label: str) -> tuple[dict[str, Any], bytes]:
    raw = collector.read(path, label=label, metadata=True)

    class UniqueSafeLoader(yaml.SafeLoader):
        pass

    def construct_unique_mapping(
        loader: yaml.SafeLoader,
        node: yaml.nodes.MappingNode,
        deep: bool = False,
    ) -> dict[object, object]:
        result: dict[object, object] = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in result:
                raise ValueError(f"{label} contains duplicate YAML key: {key!r}")
            result[key] = loader.construct_object(value_node, deep=deep)
        return result

    UniqueSafeLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
        construct_unique_mapping,
    )
    try:
        value = yaml.load(raw.decode("utf-8"), Loader=UniqueSafeLoader)
    except (UnicodeDecodeError, yaml.YAMLError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid {label}: {exc}") from exc
    if type(value) is not dict:
        raise ValueError(f"{label} must decode to an object")
    return dict(value), raw


def _verify_raw_record(raw: bytes, record: Mapping[str, Any], *, label: str) -> None:
    if hashlib.sha256(raw).hexdigest() != record["sha256"] or len(raw) != record["size_bytes"]:
        raise ValueError(f"{label} SHA-256/size mismatch")


def _domain_path(root: Path, logical_path: object, *, label: str) -> Path:
    logical = _portable_path(logical_path, label=label)
    return root / Path(*PurePosixPath(logical).parts)


def _verify_record_at(
    collector: _SnapshotCollector,
    root: Path,
    record: Mapping[str, Any],
    *,
    label: str,
    metadata: bool = False,
    capture: bool = False,
) -> bytes | None:
    if type(record.get("size_bytes")) is not int or record["size_bytes"] <= 0:
        raise ValueError(f"{label} must declare a positive byte size")
    path = _domain_path(root, record["logical_path"], label=f"{label}.logical_path")
    raw = collector.read(
        path,
        label=label,
        metadata=metadata,
        capture=capture,
        max_bytes=record["size_bytes"],
    )
    entry = collector.entry_for(path)
    if entry.sha256 != record["sha256"] or entry.size_bytes != record["size_bytes"]:
        raise ValueError(f"{label} SHA-256/size mismatch")
    return raw if capture else None


def _verify_and_summarize_train_val(
    collector: _SnapshotCollector,
    root: Path,
    record: Mapping[str, Any],
    *,
    usage: str,
    label: str,
) -> dict[str, Any]:
    if usage not in {"train", "val"}:
        raise AssertionError("row-level summaries are permitted only for train/val")
    if type(record.get("size_bytes")) is not int or record["size_bytes"] <= 0:
        raise ValueError(f"{label} must declare a positive byte size")
    path = _domain_path(root, record["logical_path"], label=f"{label}.logical_path")
    before = _plain_file_ancestry(path, label=label)
    digest = hashlib.sha256()
    total = 0
    rows = 0
    sessions: set[str] = set()
    class_counts: Counter[str] = Counter()
    history_counts: Counter[int] = Counter()
    future_counts: Counter[int] = Counter()
    with open(path, "rb") as fp:
        opened = os.fstat(fp.fileno())
        if not stat.S_ISREG(opened.st_mode) or _identity(opened) != _identity(before):
            raise RuntimeError(f"{label} opened descriptor identity mismatch")
        opened_identity = _identity(opened)
        for line_number, raw_line in enumerate(fp, start=1):
            total += len(raw_line)
            if total > record["size_bytes"]:
                raise ValueError(f"{label} exceeds its declared byte size")
            digest.update(raw_line)
            if len(raw_line) > _MAX_METADATA:
                raise ValueError(f"{label} JSONL row exceeds metadata size limit")
            if raw_line in {b"", b"\n"} or not raw_line.endswith(b"\n"):
                raise ValueError(f"{label} contains an invalid JSONL row")
            row = _parse_strict_json(raw_line, label=f"{label} row {line_number}")
            if type(row) is not dict:
                raise ValueError(f"{label} row {line_number} must be an object")
            sid = _portable_component(row.get("session_id"), label=f"{label} session_id")
            history = row.get("history")
            future = row.get("future")
            if type(history) is not list or not history or type(future) is not list:
                raise ValueError(f"{label} history/future is invalid")
            last = history[-1]
            if type(last) is not dict or type(last.get("class_name")) is not str or not last["class_name"]:
                raise ValueError(f"{label} last history class_name is invalid")
            sessions.add(sid)
            class_counts[last["class_name"]] += 1
            history_counts[len(history)] += 1
            future_counts[len(future)] += 1
            rows += 1
        if _identity(os.fstat(fp.fileno())) != opened_identity:
            raise RuntimeError(f"{label} descriptor identity changed during read")
    after = _plain_file_ancestry(path, label=label)
    if _identity(after) != opened_identity:
        raise RuntimeError(f"{label} path identity changed during read")
    entry = _BoundEntry(
        _path_key(path), "file", opened_identity, digest.hexdigest(), total
    )
    collector._add(entry)
    if (
        entry.sha256 != record["sha256"]
        or entry.size_bytes != record["size_bytes"]
        or rows != record["row_count"]
    ):
        raise ValueError(f"{label} SHA-256/size/row-count mismatch")
    return {
        "row_count": rows,
        "session_count": len(sessions),
        "session_ids": sorted(sessions),
        "class_counts": dict(sorted(class_counts.items())),
        "history_length_counts": dict(
            sorted((str(key), count) for key, count in history_counts.items())
        ),
        "future_length_counts": dict(
            sorted((str(key), count) for key, count in future_counts.items())
        ),
    }


def _record_for_bytes(logical_path: str, raw: bytes, schema: str) -> dict[str, Any]:
    return {
        "logical_path": logical_path,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
        "row_count": 1,
        "schema": schema,
    }


def _bundle_record_for_bytes(logical_path: str, raw: bytes) -> dict[str, Any]:
    _portable_path(logical_path, label="candidate bundle logical path")
    return {
        "logical_path": logical_path,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
    }


def _candidate_object_record(
    value: object,
    *,
    label: str,
    logical_path: str | None = None,
) -> dict[str, Any]:
    record = _exact_dict(
        value,
        {"logical_path", "sha256", "size_bytes"},
        label=label,
    )
    logical = _portable_path(record["logical_path"], label=f"{label}.logical_path")
    _sha256(record["sha256"], label=f"{label}.sha256")
    _exact_int(record["size_bytes"], label=f"{label}.size_bytes")
    if logical_path is not None and logical != logical_path:
        raise ValueError(f"{label}.logical_path mismatch")
    return record


def candidate_bundle_target(sha256: str, *, project_root: Path = PROJECT_ROOT) -> Path:
    """Resolve the only candidate bundle namespace without touching the filesystem."""

    digest = _sha256(sha256, label="candidate bundle SHA-256")
    return Path(project_root) / "outputs" / "idsafe_candidates" / "sha256" / digest


def _git_state(project_root: Path) -> dict[str, Any]:
    def run(*args: str) -> bytes:
        result = subprocess.run(
            ["git", "-C", str(project_root), *args],
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"git {' '.join(args)} failed: {result.stderr.decode('utf-8', 'replace').strip()}"
            )
        return result.stdout

    revision = run("rev-parse", "HEAD").decode("ascii").strip()
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("current git revision is not a lowercase 40-hex commit")
    status_raw = run("status", "--porcelain=v1", "-z", "--untracked-files=all")
    items = status_raw.split(b"\0")
    entries: list[dict[str, str]] = []
    collector = _SnapshotCollector()
    index = 0
    while index < len(items) and items[index]:
        item = items[index]
        if len(item) < 4 or item[2:3] != b" ":
            raise ValueError("unsupported git porcelain status entry")
        status_code = item[:2].decode("ascii")
        path = item[3:].decode("utf-8")
        if "R" in status_code or "C" in status_code:
            raise ValueError("renamed/copied dirty paths are not accepted for publication")
        logical = _portable_path(path, label="dirty path")
        physical = _domain_path(project_root, logical, label="dirty path")
        if os.path.lexists(physical):
            collector.read(
                physical,
                label=f"dirty path {logical}",
                capture=False,
            )
            digest = collector.entry_for(physical).sha256
            assert digest is not None
        else:
            digest = hashlib.sha256(b"<missing>\n").hexdigest()
        entries.append({"path": logical, "status": status_code, "blob_sha256": digest})
        index += 1
    entries.sort(key=lambda item: item["path"])
    paths = [item["path"] for item in entries]
    if len(paths) != len(set(paths)):
        raise ValueError("git dirty paths must be unique")
    return {
        "git_revision": revision,
        "git_dirty": bool(entries),
        "git_dirty_paths": paths,
        "git_dirty_content_sha256": hashlib.sha256(_canonical_json_bytes(entries)).hexdigest(),
    }


def _validate_run_context(payload: object, *, run_id: str, git_state: Mapping[str, Any]) -> dict[str, Any]:
    value = _exact_dict(
        payload,
        {
            "artifact_kind",
            "schema_version",
            "run_id",
            "git_revision",
            "git_dirty",
            "git_dirty_paths",
            "git_dirty_content_sha256",
            "owner_mode",
        },
        label="run_context",
    )
    if value["artifact_kind"] != "idsafe_run_context":
        raise ValueError("run_context artifact_kind mismatch")
    if _exact_int(value["schema_version"], label="run_context.schema_version") != 1:
        raise ValueError("run_context schema_version mismatch")
    if _portable_component(value["run_id"], label="run_context.run_id") != run_id:
        raise ValueError("run_context run_id mismatch")
    if value["owner_mode"] != "standalone_pretraining":
        raise ValueError("run_context owner_mode must be standalone_pretraining")
    _exact_bool(value["git_dirty"], label="run_context.git_dirty")
    _sha256(value["git_dirty_content_sha256"], label="run_context.git_dirty_content_sha256")
    if type(value["git_dirty_paths"]) is not list or any(
        type(item) is not str for item in value["git_dirty_paths"]
    ):
        raise ValueError("run_context.git_dirty_paths must be a list of strings")
    paths = [
        _portable_path(item, label="run_context.git_dirty_paths item")
        for item in value["git_dirty_paths"]
    ]
    if paths != sorted(set(paths)):
        raise ValueError("run_context.git_dirty_paths must be sorted and unique")
    for key in (
        "git_revision",
        "git_dirty",
        "git_dirty_paths",
        "git_dirty_content_sha256",
    ):
        if value[key] != git_state[key]:
            raise ValueError(f"run_context current {key} mismatch")
    return value


def _validate_comparison_config(payload: object) -> dict[str, Any]:
    value = _exact_dict(
        payload,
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
        },
        label="comparison config",
    )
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
    if value != expected:
        raise ValueError("comparison config values differ from the frozen schema")
    for key in ("legacy_inventory_lock", "idsafe_recipe", "idsafe_data_manifest", "idsafe_split_manifest"):
        _portable_path(value[key], label=f"comparison config.{key}")
    return value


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


def _validate_legacy_lock(payload: object) -> dict[str, Any]:
    lock = _exact_dict(
        payload,
        {
            "artifact_kind",
            "schema_version",
            "logical_root",
            "objects",
            "frozen_frames",
            "session_usage",
            "tracker_projection",
            "legacy_checkpoint_input_provenance",
        },
        label="legacy inventory lock",
    )
    if (
        lock["artifact_kind"] != "idsafe_legacy_inventory_lock"
        or _exact_int(lock["schema_version"], label="legacy lock.schema_version") != 1
        or lock["logical_root"] != "public_video_v2_bytetrack"
        or lock["legacy_checkpoint_input_provenance"] != "legacy_unbound"
    ):
        raise ValueError("legacy inventory lock header mismatch")
    objects = _exact_dict(
        lock["objects"],
        {"source_config", "recipe", "pack_manifest", "merged_samples", "split_manifest", "splits"},
        label="legacy lock.objects",
    )
    _safe_record(objects["source_config"], label="legacy source config", schema=_SCHEMAS["source_config"], row_count=1)
    _safe_record(objects["recipe"], label="legacy recipe", schema=_SCHEMAS["recipe"], row_count=1)
    _safe_record(objects["pack_manifest"], label="legacy manifest", schema=_SCHEMAS["legacy_manifest"], row_count=1)
    _safe_record(objects["merged_samples"], label="legacy merged", schema=_SCHEMAS["motion"])
    _safe_record(objects["split_manifest"], label="legacy split manifest", schema=_SCHEMAS["legacy_split_manifest"], row_count=1)
    splits = _exact_dict(objects["splits"], {"train", "val", "test"}, label="legacy splits")
    for role in ("train", "val", "test"):
        record = _exact_dict(splits[role], _SPLIT_KEYS, label=f"legacy splits.{role}")
        if record["usage"] != role:
            raise ValueError(f"legacy splits.{role}.usage mismatch")
        _safe_record(
            {key: record[key] for key in _SAFE_KEYS},
            label=f"legacy splits.{role}",
            schema=_SCHEMAS["motion"],
        )
    usage = lock["session_usage"]
    if type(usage) is not dict or len(usage) != 10:
        raise ValueError("legacy session_usage must contain exactly ten sessions")
    normalized_usage: dict[str, str] = {}
    for sid, role in usage.items():
        session = _portable_component(sid, label="legacy session_usage session")
        if type(role) is not str or role not in _USAGES:
            raise ValueError("legacy session usage role is invalid")
        normalized_usage[session] = role
    if list(normalized_usage) != sorted(normalized_usage):
        raise ValueError("legacy session_usage must use sorted session order")
    frames = lock["frozen_frames"]
    if type(frames) is not list or len(frames) != 10:
        raise ValueError("legacy frozen_frames must contain exactly ten records")
    seen: list[str] = []
    for index, item_raw in enumerate(frames):
        item = _exact_dict(item_raw, {"session_id", "object"}, label=f"legacy frozen_frames[{index}]")
        sid = _portable_component(item["session_id"], label=f"legacy frozen_frames[{index}].session_id")
        if sid not in normalized_usage:
            raise ValueError("legacy frozen frame session is not declared")
        _safe_record(
            item["object"],
            label=f"legacy frozen_frames[{index}].object",
            schema=_SCHEMAS["frames"],
            logical_path=f"datasets/motion_samples/public_video_v2_bytetrack/clips/{sid}/frames.jsonl",
        )
        seen.append(sid)
    if seen != sorted(normalized_usage):
        raise ValueError("legacy frozen_frames must be sorted and cover session_usage")
    if lock["tracker_projection"] != _TRACKER_PROJECTION:
        raise ValueError("legacy tracker_projection mismatch")
    return lock


def _validate_data_manifest(payload: object, *, expected_root: str) -> dict[str, Any]:
    manifest = _exact_dict(
        payload,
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
        label="idsafe data manifest",
    )
    if (
        _exact_int(manifest["schema_version"], label="data manifest.schema_version") != 2
        or manifest["logical_root"] != expected_root
        or manifest["name"] != expected_root
        or manifest["tracker_type"] != "byte_track"
    ):
        raise ValueError("idsafe data manifest header mismatch")
    _safe_record(manifest["recipe"], label="data manifest.recipe", schema=_SCHEMAS["recipe"], row_count=1)
    if type(manifest["tracker_contract"]) is not dict:
        raise ValueError("data manifest.tracker_contract must be an object")
    _exact_bool(manifest["include_qualitative"], label="data manifest.include_qualitative")
    source_pack = _exact_dict(manifest["source_pack"], {"name", "config"}, label="data manifest.source_pack")
    _portable_component(source_pack["name"], label="data manifest.source_pack.name")
    _safe_record(source_pack["config"], label="data manifest.source_pack.config", schema=_SCHEMAS["source_config"], row_count=1)
    _safe_record(
        manifest["merged_samples"],
        label="data manifest.merged_samples",
        schema=_SCHEMAS["motion"],
        logical_path="merged_motion_samples.jsonl",
    )
    clips = manifest["clips"]
    if type(clips) is not list or len(clips) != 10:
        raise ValueError("data manifest.clips must contain exactly ten sessions")
    sessions: list[str] = []
    counts: dict[str, int] = {}
    for index, raw_item in enumerate(clips):
        item = _exact_dict(
            raw_item,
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
            label=f"data manifest.clips[{index}]",
        )
        sid = _portable_component(item["session_id"], label=f"clip[{index}].session_id")
        if item["id"] != sid or type(item["id"]) is not str:
            raise ValueError("clip id/session mismatch")
        role = item["usage"]
        if type(role) is not str or role not in _USAGES:
            raise ValueError("clip usage is invalid")
        tags = item["scene_tags"]
        if type(tags) is not list or any(type(tag) is not str or not tag for tag in tags) or tags != sorted(set(tags)):
            raise ValueError("clip scene_tags must be sorted unique strings")
        if item["tracker_contract"] != manifest["tracker_contract"] or type(item["parameters"]) is not dict:
            raise ValueError("clip tracker/parameters mismatch")
        if item["status"] != "derived_from_frozen_frames":
            raise ValueError("clip status mismatch")
        frames_path = f"clips/{sid}/frames.jsonl"
        _safe_record(item["source_frames"], label=f"clip {sid}.source_frames", schema=_SCHEMAS["frames"], logical_path=frames_path)
        _safe_record(item["frames"], label=f"clip {sid}.frames", schema=_SCHEMAS["frames"], logical_path=frames_path)
        _safe_record(item["motion_samples"], label=f"clip {sid}.motion_samples", schema=_SCHEMAS["motion"], logical_path=f"clips/{sid}/motion_samples.jsonl")
        _safe_record(item["track_diagnostics"], label=f"clip {sid}.track_diagnostics", schema="track_diagnostics_json_v1", logical_path=f"clips/{sid}/track_diagnostics.json", row_count=1)
        sessions.append(sid)
        counts[role] = counts.get(role, 0) + 1
    if sessions != sorted(set(sessions)):
        raise ValueError("data manifest clips must be unique and sorted")
    if manifest["usage_counts"] != dict(sorted(counts.items())):
        raise ValueError("data manifest usage_counts mismatch")
    return manifest


def _validate_split_manifest(payload: object, *, manifest: Mapping[str, Any], manifest_record: Mapping[str, Any]) -> dict[str, Any]:
    split = _exact_dict(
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
        label="idsafe split manifest",
    )
    if (
        split["artifact_kind"] != "idsafe_motion_samples_split_manifest"
        or _exact_int(split["schema_version"], label="split manifest.schema_version") != 1
        or split["logical_root"] != manifest["logical_root"]
        or split["include_qualitative"] is not manifest["include_qualitative"]
        or split["data_manifest"] != manifest_record
        or split["pack_config"] != manifest["source_pack"]["config"]
        or split["source_merged"] != manifest["merged_samples"]
    ):
        raise ValueError("idsafe split-manifest authority relation mismatch")
    outputs = _exact_dict(split["outputs"], {"train", "val", "test"}, label="split outputs")
    for role in ("train", "val", "test"):
        _split_record(outputs[role], role, label=f"split outputs.{role}")
    sessions = split["sessions"]
    clips = manifest["clips"]
    if type(sessions) is not list or len(sessions) != len(clips):
        raise ValueError("split sessions must match data manifest clips")
    role_counts = {"train": 0, "val": 0, "test": 0}
    excluded = 0
    for index, (raw_session, clip) in enumerate(zip(sessions, clips)):
        session = _exact_dict(
            raw_session,
            {"session_id", "usage", "source_motion_samples", "input_row_count", "excluded_row_count"},
            label=f"split sessions[{index}]",
        )
        if session["session_id"] != clip["session_id"] or session["usage"] != clip["usage"] or session["source_motion_samples"] != clip["motion_samples"]:
            raise ValueError("split session authority mismatch")
        input_count = _exact_int(session["input_row_count"], label="split session.input_row_count")
        excluded_count = _exact_int(session["excluded_row_count"], label="split session.excluded_row_count")
        source_count = clip["motion_samples"]["row_count"]
        if clip["usage"] in role_counts:
            if input_count != source_count or excluded_count != 0:
                raise ValueError("split included session count mismatch")
            role_counts[clip["usage"]] += input_count
        else:
            expected = source_count if split["include_qualitative"] else 0
            if input_count != expected or excluded_count != expected:
                raise ValueError("split qualitative session count mismatch")
            excluded += excluded_count
    for role in role_counts:
        if outputs[role]["row_count"] != role_counts[role]:
            raise ValueError(f"split output {role} row_count mismatch")
    closure = _exact_dict(
        split["count_closure"],
        {"merged_row_count", "train_row_count", "val_row_count", "test_row_count", "excluded_row_count"},
        label="split count_closure",
    )
    for key in closure:
        _exact_int(closure[key], label=f"split count_closure.{key}")
    expected_closure = {
        "merged_row_count": manifest["merged_samples"]["row_count"],
        "train_row_count": role_counts["train"],
        "val_row_count": role_counts["val"],
        "test_row_count": role_counts["test"],
        "excluded_row_count": excluded,
    }
    if closure != expected_closure or closure["merged_row_count"] != sum(role_counts.values()) + excluded:
        raise ValueError("split count closure mismatch")
    return split


def _validate_summary(value: object, *, label: str) -> dict[str, Any]:
    summary = _exact_dict(
        value,
        {"row_count", "session_count", "session_ids", "class_counts", "history_length_counts", "future_length_counts"},
        label=label,
    )
    _exact_int(summary["row_count"], label=f"{label}.row_count")
    _exact_int(summary["session_count"], label=f"{label}.session_count")
    sessions = summary["session_ids"]
    if type(sessions) is not list:
        raise ValueError(f"{label}.session_ids must be a list")
    normalized = [_portable_component(item, label=f"{label}.session_id") for item in sessions]
    if normalized != sorted(set(normalized)) or len(normalized) != summary["session_count"]:
        raise ValueError(f"{label}.session_ids mismatch")
    for key in ("class_counts", "history_length_counts", "future_length_counts"):
        mapping = summary[key]
        if type(mapping) is not dict or list(mapping) != sorted(mapping):
            raise ValueError(f"{label}.{key} must have sorted keys")
        for item_key, item_value in mapping.items():
            if type(item_key) is not str or not item_key:
                raise ValueError(f"{label}.{key} key must be a string")
            _exact_int(item_value, label=f"{label}.{key}[{item_key}]")
        if sum(mapping.values()) != summary["row_count"]:
            raise ValueError(f"{label}.{key} does not close to row_count")
    return summary


def _validate_comparison(payload: object) -> dict[str, Any]:
    comparison = _exact_dict(
        payload,
        {"artifact_kind", "schema_version", "comparison_config", "legacy_inventory_lock", "legacy", "idsafe", "byte_equivalence", "train_val_statistics", "test_policy"},
        label="pack comparison",
    )
    if comparison["artifact_kind"] != "idsafe_pack_comparison" or _exact_int(comparison["schema_version"], label="comparison.schema_version") != 1:
        raise ValueError("pack comparison header mismatch")
    _safe_record(comparison["comparison_config"], label="comparison.comparison_config", schema=_SCHEMAS["comparison_config"], row_count=1)
    _safe_record(comparison["legacy_inventory_lock"], label="comparison.legacy_inventory_lock", schema=_SCHEMAS["legacy_lock"], row_count=1)
    legacy = _exact_dict(
        comparison["legacy"],
        {"logical_root", "source_config", "recipe", "pack_manifest", "merged_samples", "split_manifest", "splits", "frozen_frames", "session_usage", "tracker_projection", "legacy_checkpoint_input_provenance"},
        label="comparison.legacy",
    )
    idsafe = _exact_dict(
        comparison["idsafe"],
        {"logical_root", "source_config", "recipe", "data_manifest", "merged_samples", "split_manifest", "splits", "source_frames", "session_usage", "tracker_contract"},
        label="comparison.idsafe",
    )
    for key, schema in (
        ("source_config", _SCHEMAS["source_config"]),
        ("recipe", _SCHEMAS["recipe"]),
        ("pack_manifest", _SCHEMAS["legacy_manifest"]),
        ("merged_samples", _SCHEMAS["motion"]),
        ("split_manifest", _SCHEMAS["legacy_split_manifest"]),
    ):
        _safe_record(legacy[key], label=f"comparison.legacy.{key}", schema=schema)
    for key, schema in (
        ("source_config", _SCHEMAS["source_config"]),
        ("recipe", _SCHEMAS["recipe"]),
        ("data_manifest", _SCHEMAS["data_manifest"]),
        ("merged_samples", _SCHEMAS["motion"]),
        ("split_manifest", _SCHEMAS["split_manifest"]),
    ):
        _safe_record(idsafe[key], label=f"comparison.idsafe.{key}", schema=schema)
    for generation_name, generation in (("legacy", legacy), ("idsafe", idsafe)):
        splits = _exact_dict(generation["splits"], {"train", "val", "test"}, label=f"comparison.{generation_name}.splits")
        for role in ("train", "val", "test"):
            record = _exact_dict(splits[role], _SPLIT_KEYS, label=f"comparison.{generation_name}.splits.{role}")
            if record["usage"] != role:
                raise ValueError("comparison split usage mismatch")
            _safe_record({key: record[key] for key in _SAFE_KEYS}, label=f"comparison.{generation_name}.splits.{role}", schema=_SCHEMAS["motion"])
    for list_name, generation, key in (("legacy.frozen_frames", legacy, "frozen_frames"), ("idsafe.source_frames", idsafe, "source_frames")):
        items = generation[key]
        if type(items) is not list or len(items) != 10:
            raise ValueError(f"comparison.{list_name} must contain ten items")
        seen: list[str] = []
        for index, raw_item in enumerate(items):
            item = _exact_dict(raw_item, {"session_id", "object"}, label=f"comparison.{list_name}[{index}]")
            sid = _portable_component(item["session_id"], label=f"comparison.{list_name}[{index}].session_id")
            _safe_record(item["object"], label=f"comparison.{list_name}[{index}].object", schema=_SCHEMAS["frames"])
            seen.append(sid)
        if seen != sorted(set(seen)):
            raise ValueError(f"comparison.{list_name} must be sorted and unique")
    for generation_name, generation in (("legacy", legacy), ("idsafe", idsafe)):
        usage = generation["session_usage"]
        if type(usage) is not dict or len(usage) != 10 or list(usage) != sorted(usage):
            raise ValueError(f"comparison.{generation_name}.session_usage invalid")
        for sid, role in usage.items():
            _portable_component(sid, label=f"comparison.{generation_name}.session")
            if type(role) is not str or role not in _USAGES:
                raise ValueError("comparison session usage invalid")
    if type(idsafe["tracker_contract"]) is not dict or legacy["tracker_projection"] != _TRACKER_PROJECTION or legacy["legacy_checkpoint_input_provenance"] != "legacy_unbound":
        raise ValueError("comparison tracker/provenance mismatch")
    equivalence = _exact_dict(
        comparison["byte_equivalence"],
        {"merged_bytes_equal", "train_bytes_equal", "val_bytes_equal", "test_bytes_equal", "session_usage_equal", "all_data_bytes_and_sessions_equal"},
        label="comparison.byte_equivalence",
    )
    for key in equivalence:
        _exact_bool(equivalence[key], label=f"comparison.byte_equivalence.{key}")
    derived = {
        "merged_bytes_equal": (
            legacy["merged_samples"]["sha256"], legacy["merged_samples"]["size_bytes"]
        ) == (idsafe["merged_samples"]["sha256"], idsafe["merged_samples"]["size_bytes"]),
        "train_bytes_equal": (
            legacy["splits"]["train"]["sha256"], legacy["splits"]["train"]["size_bytes"]
        ) == (idsafe["splits"]["train"]["sha256"], idsafe["splits"]["train"]["size_bytes"]),
        "val_bytes_equal": (
            legacy["splits"]["val"]["sha256"], legacy["splits"]["val"]["size_bytes"]
        ) == (idsafe["splits"]["val"]["sha256"], idsafe["splits"]["val"]["size_bytes"]),
        "test_bytes_equal": (
            legacy["splits"]["test"]["sha256"], legacy["splits"]["test"]["size_bytes"]
        ) == (idsafe["splits"]["test"]["sha256"], idsafe["splits"]["test"]["size_bytes"]),
        "session_usage_equal": legacy["session_usage"] == idsafe["session_usage"],
    }
    derived["all_data_bytes_and_sessions_equal"] = all(derived.values())
    if equivalence != derived:
        raise ValueError("comparison byte_equivalence is not the exact derived conjunction")
    statistics = _exact_dict(comparison["train_val_statistics"], {"legacy", "idsafe"}, label="comparison.train_val_statistics")
    for generation_name in ("legacy", "idsafe"):
        partitions = _exact_dict(statistics[generation_name], {"train", "val"}, label=f"comparison.statistics.{generation_name}")
        for role in ("train", "val"):
            summary = _validate_summary(partitions[role], label=f"comparison.statistics.{generation_name}.{role}")
            if summary["row_count"] != comparison[generation_name]["splits"][role]["row_count"]:
                raise ValueError("comparison summary row_count mismatch")
            expected_sessions = sorted(
                sid
                for sid, declared_role in comparison[generation_name]["session_usage"].items()
                if declared_role == role
            )
            if summary["session_ids"] != expected_sessions:
                raise ValueError("comparison summary session membership mismatch")
    if comparison["test_policy"] != {
        "mode": "bounded_binary_structural_only",
        "old_row_count_authority": "legacy_inventory_lock.objects.splits.test.row_count",
        "new_row_count_authority": "data_manifest.clips[].motion_samples.row_count",
        "rows_decoded": False,
    }:
        raise ValueError("comparison test_policy mismatch")
    return comparison


def _validate_control(payload: object) -> dict[str, Any]:
    control = _exact_dict(
        payload,
        {"artifact_kind", "schema_version", "status", "comparison_config", "legacy_inventory_lock", "data_manifest", "split_manifest", "pack_comparison", "selection_pack_view", "initial_lineage_state"},
        label="comparison control record",
    )
    if control["artifact_kind"] != "idsafe_pack_comparison_control_record" or _exact_int(control["schema_version"], label="control.schema_version") != 1 or control["status"] != "pass":
        raise ValueError("comparison control record header mismatch")
    fields = (
        ("comparison_config", _SCHEMAS["comparison_config"], None),
        ("legacy_inventory_lock", _SCHEMAS["legacy_lock"], None),
        ("data_manifest", _SCHEMAS["data_manifest"], None),
        ("split_manifest", _SCHEMAS["split_manifest"], None),
        ("pack_comparison", _SCHEMAS["comparison"], "pack_comparison/pack_comparison.json"),
        ("selection_pack_view", _SCHEMAS["view"], "pack_comparison/selection_pack_view.json"),
        ("initial_lineage_state", _SCHEMAS["initial"], "pack_comparison/initial_lineage_state.json"),
    )
    for key, schema, logical in fields:
        _safe_record(control[key], label=f"control.{key}", schema=schema, logical_path=logical, row_count=1)
    return control


def _validate_run_envelope(payload: object, *, run_id: str, context: Mapping[str, Any], control_record: Mapping[str, Any]) -> dict[str, Any]:
    envelope = _exact_dict(
        payload,
        {"artifact_kind", "schema_version", "status", "run_id", "component", "command", "started_at_utc", "completed_at_utc", "git_revision", "git_dirty", "control_record"},
        label="comparison run envelope",
    )
    if (
        envelope["artifact_kind"] != "idsafe_pack_comparison_run_envelope"
        or _exact_int(envelope["schema_version"], label="run envelope.schema_version") != 1
        or envelope["status"] != "pass"
        or envelope["run_id"] != run_id
        or envelope["component"] != "pack_comparison"
        or envelope["git_revision"] != context["git_revision"]
        or envelope["git_dirty"] is not context["git_dirty"]
    ):
        raise ValueError("comparison run envelope header mismatch")
    command = envelope["command"]
    if type(command) is not list or not command or any(type(item) is not str or not item for item in command):
        raise ValueError("run envelope.command must be a non-empty string list")
    timestamp = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z")
    for key in ("started_at_utc", "completed_at_utc"):
        if type(envelope[key]) is not str or timestamp.fullmatch(envelope[key]) is None:
            raise ValueError(f"run envelope.{key} must be RFC3339 UTC")
    _safe_record(envelope["control_record"], label="run envelope.control_record", schema=_SCHEMAS["control"], logical_path="pack_comparison/control_record.json", row_count=1)
    if envelope["control_record"] != control_record:
        raise ValueError("run envelope control_record binding mismatch")
    return envelope


def _component_inventory(collector: _SnapshotCollector, component: Path) -> None:
    collector.observe_directory(component, label="pack comparison component")
    found: set[str] = set()
    for entry in os.scandir(component):
        info = entry.stat(follow_symlinks=False)
        if _is_link_or_reparse(info) or not entry.is_file(follow_symlinks=False):
            raise ValueError("pack comparison component contains a non-plain-file entry")
        _portable_component(entry.name, label="component entry")
        found.add(entry.name)
    if found != set(_GENERATED_FILES):
        raise ValueError("pack comparison component inventory mismatch")


def _validate_recipe_and_source_config(
    recipe: Mapping[str, Any],
    source_config: Mapping[str, Any],
    *,
    comparison_config: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> tuple[str, str]:
    recipe_top = _exact_dict(recipe, {"derived_pack"}, label="idsafe recipe")
    derived = recipe_top["derived_pack"]
    if type(derived) is not dict:
        raise ValueError("idsafe recipe.derived_pack must be an object")
    required = {
        "name",
        "manifest_schema_version",
        "logical_root",
        "source_pack_config",
        "source_root",
        "canonical_target",
    }
    if not required.issubset(derived):
        raise ValueError("idsafe recipe is missing authority fields")
    source_config_logical = _portable_path(derived["source_pack_config"], label="idsafe recipe.source_pack_config")
    source_root_logical = _portable_path(derived["source_root"], label="idsafe recipe.source_root")
    target_logical = _portable_path(derived["canonical_target"], label="idsafe recipe.canonical_target")
    if (
        derived["logical_root"] != comparison_config["expected_idsafe_logical_root"]
        or derived["name"] != derived["logical_root"]
        or type(derived["manifest_schema_version"]) is not int
        or derived["manifest_schema_version"] != 2
        or target_logical != str(PurePosixPath(comparison_config["idsafe_data_manifest"]).parent)
        or source_config_logical != manifest["source_pack"]["config"]["logical_path"]
    ):
        raise ValueError("idsafe recipe authority binding mismatch")
    source_top = _exact_dict(source_config, {"pack", "clips"}, label="source pack config")
    pack = source_top["pack"]
    if type(pack) is not dict or _portable_path(pack.get("output_root"), label="source pack output_root") != source_root_logical:
        raise ValueError("source pack output_root does not bind recipe source_root")
    raw_clips = source_top["clips"]
    if type(raw_clips) is not list:
        raise ValueError("source pack config.clips must be a list")
    roles: dict[str, str] = {}
    for index, item in enumerate(raw_clips):
        if type(item) is not dict:
            raise ValueError(f"source pack config.clips[{index}] must be an object")
        sid = item.get("session_id", item.get("id"))
        session = _portable_component(sid, label=f"source pack clip[{index}].session")
        if "id" in item and item["id"] != session:
            raise ValueError("source pack clip id/session mismatch")
        if "session_id" in item and item["session_id"] != session:
            raise ValueError("source pack clip id/session mismatch")
        usage = item.get("usage")
        if type(usage) is not str or usage not in _USAGES or session in roles:
            raise ValueError("source pack clip usage/session mismatch")
        roles[session] = usage
    manifest_roles = {item["session_id"]: item["usage"] for item in manifest["clips"]}
    if roles != manifest_roles:
        raise ValueError("source pack config session usage differs from data manifest")
    return source_root_logical, target_logical


@dataclass(frozen=True, slots=True)
class _SourceSnapshot:
    index_payload: dict[str, Any]
    signature: tuple[_BoundEntry, ...]


@dataclass(frozen=True, slots=True)
class _CandidateSourceSnapshot:
    bundle_sha256: str
    checkpoint_id: str
    index_payload: dict[str, Any]
    published_files: tuple[tuple[str, bytes], ...]
    signature: tuple[_BoundEntry, ...]


_TEST_RESERVATION_SECRET = object()


class TestAccessReservation:
    """Parent-only live capability retaining the per-test-split process lock."""

    __slots__ = (
        "_active",
        "_lock_context",
        "_owner",
        "_reserved_raw",
        "_target",
        "reservation_nonce",
        "run_id",
        "selection_decision_sha256",
        "test_split_sha256",
    )

    def __init__(
        self,
        *,
        _secret: object,
        owner: "IdsafeControlPlane",
        lock_context: Any,
        target: Path,
        reserved_raw: bytes,
        test_split_sha256: str,
        run_id: str,
        selection_decision_sha256: str,
        reservation_nonce: str,
    ) -> None:
        if _secret is not _TEST_RESERVATION_SECRET:
            raise TypeError("TestAccessReservation cannot be constructed by callers")
        self._active = True
        self._lock_context = lock_context
        self._owner = owner
        self._reserved_raw = reserved_raw
        self._target = target
        self.test_split_sha256 = test_split_sha256
        self.run_id = run_id
        self.selection_decision_sha256 = selection_decision_sha256
        self.reservation_nonce = reservation_nonce

    @property
    def active(self) -> bool:
        return self._active

    def _release(self) -> None:
        if not self._active:
            return
        self._active = False
        self._lock_context.__exit__(None, None, None)

    def __del__(self) -> None:  # pragma: no cover - crash/abandonment safety net.
        try:
            self._release()
        except Exception:
            pass


class IdsafeControlPlane:
    """Fixed-target publisher for idsafe evidence control records."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = Path(os.path.abspath(project_root))

    def resolve_pack_comparison_index(self) -> Path:
        return self.project_root / "outputs" / "idsafe_pretraining" / "pack_comparison_index.json"

    def publish_pack_comparison_index(self, source: Path | str) -> Path:
        run_id, source_path = self._source_identity(source)
        first = self._snapshot_source(run_id, source_path)
        target = self.resolve_pack_comparison_index()
        self._ensure_publication_parent(target.parent)
        lock_path = target.parent / ".locks" / "pack_comparison_index.lock"
        self._ensure_publication_parent(lock_path.parent)
        with _per_key_lock(lock_path):
            second = self._snapshot_source(run_id, source_path)
            if first.index_payload != second.index_payload or first.signature != second.signature:
                raise RuntimeError("pack comparison source drifted while waiting for publication lock")
            raw = _canonical_json_bytes(second.index_payload)
            _publish_immutable_file(target, raw)
        return target

    def resolve_candidate_index(self) -> Path:
        return self.project_root / "outputs" / "idsafe_candidates" / "candidate_index.json"

    def resolve_test_access_ledger(self, test_split_sha256: str) -> Path:
        digest = _sha256(test_split_sha256, label="test split SHA-256")
        return (
            self.project_root
            / "outputs"
            / "idsafe_test_evaluation_access"
            / f"{digest}.json"
        )

    def reserve_test_access(
        self,
        test_split_sha256: str,
        run_id: str,
        selection_decision_sha256: str,
    ) -> TestAccessReservation:
        digest = _sha256(test_split_sha256, label="test split SHA-256")
        normalized_run_id = _portable_component(run_id, label="test access run_id")
        decision_digest = _sha256(
            selection_decision_sha256, label="selection decision SHA-256"
        )
        target = self.resolve_test_access_ledger(digest)
        self._ensure_publication_parent(target.parent)
        lock_path = target.parent / ".locks" / f"{digest}.lock"
        self._ensure_publication_parent(lock_path.parent)
        lock_context = _per_key_lock(lock_path)
        lock_context.__enter__()
        try:
            if os.path.lexists(target):
                raise FileExistsError(
                    f"test_already_accessed: immutable ledger already exists for {digest}"
                )
            nonce = uuid.uuid4().hex
            payload = {
                "artifact_kind": "idsafe_test_access_ledger",
                "reservation_nonce": nonce,
                "run_id": normalized_run_id,
                "schema_version": 1,
                "selection_decision_sha256": decision_digest,
                "status": "reserved",
                "test_split_sha256": digest,
            }
            raw = _canonical_json_bytes(payload)
            _exclusive_create_file(target, raw, label="test access reservation")
            return TestAccessReservation(
                _secret=_TEST_RESERVATION_SECRET,
                owner=self,
                lock_context=lock_context,
                target=target,
                reserved_raw=raw,
                test_split_sha256=digest,
                run_id=normalized_run_id,
                selection_decision_sha256=decision_digest,
                reservation_nonce=nonce,
            )
        except Exception:
            lock_context.__exit__(None, None, None)
            raise

    def finalize_test_access(
        self,
        reservation: TestAccessReservation,
        terminal_payload: Mapping[str, Any],
    ) -> Path:
        if (
            not isinstance(reservation, TestAccessReservation)
            or reservation._owner is not self
            or not reservation.active
        ):
            raise ValueError("test access reservation is not a live matching capability")
        try:
            terminal = _validate_test_terminal_payload(terminal_payload)
            expected_identity = {
                "reservation_nonce": reservation.reservation_nonce,
                "run_id": reservation.run_id,
                "selection_decision_sha256": reservation.selection_decision_sha256,
                "test_split_sha256": reservation.test_split_sha256,
            }
            for key, expected in expected_identity.items():
                if terminal[key] != expected:
                    raise ValueError(f"test access terminal {key} mismatch")
            current = _SnapshotCollector().read(
                reservation._target,
                label="test access reserved ledger",
                metadata=True,
            )
            if current != reservation._reserved_raw:
                raise RuntimeError("test access reserved bytes drifted before finalization")
            raw = _canonical_json_bytes(terminal)
            _atomic_replace_file(
                reservation._target,
                raw,
                label="test access terminal ledger",
            )
            return reservation._target
        finally:
            reservation._release()

    def publish_candidate(self, source: Path | str) -> Path:
        """Authenticate one run-local candidate and publish only fixed targets."""

        run_id, source_path = self._candidate_source_identity(source)
        first = self._snapshot_candidate_source(run_id, source_path)
        bundle_target = candidate_bundle_target(
            first.bundle_sha256, project_root=self.project_root
        )
        bundle_parent = bundle_target.parent
        self._ensure_publication_parent(bundle_parent)
        bundle_lock = bundle_parent.parent / ".locks" / f"{first.bundle_sha256}.lock"
        self._ensure_publication_parent(bundle_lock.parent)
        with _per_key_lock(bundle_lock):
            second = self._snapshot_candidate_source(run_id, source_path)
            if (
                first.bundle_sha256 != second.bundle_sha256
                or first.index_payload != second.index_payload
                or first.published_files != second.published_files
                or first.signature != second.signature
            ):
                raise RuntimeError("candidate source drifted while waiting for bundle lock")
            _publish_immutable_directory(bundle_target, dict(second.published_files))

        index_target = self.resolve_candidate_index()
        self._ensure_publication_parent(index_target.parent)
        index_lock = index_target.parent / ".locks" / "candidate_index.lock"
        self._ensure_publication_parent(index_lock.parent)
        with _per_key_lock(index_lock):
            terminal = self._snapshot_candidate_source(run_id, source_path)
            if (
                second.bundle_sha256 != terminal.bundle_sha256
                or second.index_payload != terminal.index_payload
                or second.published_files != terminal.published_files
                or second.signature != terminal.signature
            ):
                raise RuntimeError("candidate source drifted before index publication")
            _verify_published_directory(bundle_target, dict(terminal.published_files))
            _publish_immutable_file(
                index_target, _canonical_json_bytes(terminal.index_payload)
            )
        return index_target

    def _candidate_source_identity(self, source: Path | str) -> tuple[str, Path]:
        if not isinstance(source, (str, os.PathLike)):
            raise TypeError("candidate source must be a filesystem path")
        requested = Path(source)
        absolute = Path(
            os.path.abspath(
                requested if requested.is_absolute() else self.project_root / requested
            )
        )
        runs_root = self.project_root / "outputs" / "idsafe_candidate_runs"
        try:
            relative = absolute.relative_to(runs_root)
        except ValueError as exc:
            raise ValueError("candidate source must match the fixed candidate run shape") from exc
        parts = relative.parts
        if len(parts) != 3:
            raise ValueError(
                "candidate source must match <run_id>/candidate/control_record.json"
            )
        run_id = _portable_component(parts[0], label="candidate source run_id")
        if parts[1:] != ("candidate", "control_record.json"):
            raise ValueError("candidate source must be the fixed candidate control record")
        expected = runs_root / run_id / "candidate" / "control_record.json"
        if _path_key(absolute) != _path_key(expected):
            raise ValueError("candidate source lexical identity differs from fixed shape")
        return run_id, absolute

    def _snapshot_candidate_source(
        self, run_id: str, source: Path
    ) -> _CandidateSourceSnapshot:
        collector = _SnapshotCollector()
        collector.observe_directory(self.project_root, label="project root")
        component = source.parent
        run_root = component.parent
        collector.observe_directory(run_root, label="candidate run root")
        collector.observe_directory(component, label="candidate component")

        control, control_raw = _read_json(
            collector, source, label="candidate control record"
        )
        control = _exact_dict(
            control,
            {
                "artifact_kind",
                "candidate_bundle_manifest",
                "candidate_bundle_sha256",
                "input_provenance",
                "schema_version",
                "sealed_bundle_envelope",
                "status",
            },
            label="candidate control record",
        )
        if (
            control["artifact_kind"] != "idsafe_candidate_control_record"
            or _exact_int(
                control["schema_version"], label="candidate control schema_version"
            )
            != 1
            or control["status"] != "pass"
        ):
            raise ValueError("candidate control record header mismatch")
        bundle_sha256 = _sha256(
            control["candidate_bundle_sha256"], label="candidate bundle SHA-256"
        )

        paths = {
            "candidate_bundle_manifest.json": component
            / "candidate_bundle_manifest.json",
            "input_provenance.json": component / "input_provenance.json",
            "best.pt": component / "best.pt",
            "last.pt": component / "last.pt",
            "sealed_bundle_envelope.json": component / "sealed_bundle_envelope.json",
            "control_record.json": source,
        }
        manifest, manifest_raw = _read_json(
            collector,
            paths["candidate_bundle_manifest.json"],
            label="candidate bundle manifest",
        )
        provenance, provenance_raw = _read_json(
            collector,
            paths["input_provenance.json"],
            label="candidate input provenance",
        )
        envelope, envelope_raw = _read_json(
            collector,
            paths["sealed_bundle_envelope.json"],
            label="candidate sealed bundle envelope",
        )
        best_raw = collector.read(paths["best.pt"], label="candidate best checkpoint")
        last_raw = collector.read(paths["last.pt"], label="candidate last checkpoint")

        actual_records = {
            name: _bundle_record_for_bytes(name, raw)
            for name, raw in (
                ("candidate_bundle_manifest.json", manifest_raw),
                ("input_provenance.json", provenance_raw),
                ("best.pt", best_raw),
                ("last.pt", last_raw),
                ("sealed_bundle_envelope.json", envelope_raw),
                ("control_record.json", control_raw),
            )
        }
        for key, logical in (
            ("candidate_bundle_manifest", "candidate_bundle_manifest.json"),
            ("input_provenance", "input_provenance.json"),
            ("sealed_bundle_envelope", "sealed_bundle_envelope.json"),
        ):
            record = _candidate_object_record(
                control[key], label=f"candidate control.{key}", logical_path=logical
            )
            if record != actual_records[logical]:
                raise ValueError(f"candidate control {key} binding mismatch")

        manifest = _exact_dict(
            manifest,
            {
                "artifact_kind",
                "best_checkpoint",
                "best_metrics",
                "checkpoint_id",
                "input_provenance",
                "last_checkpoint",
                "lineage_transition",
                "schema_version",
                "state",
            },
            label="candidate bundle manifest",
        )
        if (
            manifest["artifact_kind"] != "idsafe_candidate_bundle_manifest"
            or _exact_int(
                manifest["schema_version"], label="candidate manifest schema_version"
            )
            != 1
            or manifest["state"] != "candidate_trained_selection_required"
        ):
            raise ValueError("candidate bundle manifest header mismatch")
        if "candidate_bundle_sha256" in manifest:
            raise ValueError("candidate bundle manifest must not self-hash")
        from src.prediction.idsafe_lineage import validate_transition

        transition_raw = _exact_dict(
            manifest["lineage_transition"],
            {"from_state", "to_state"},
            label="candidate lineage transition",
        )
        transition = validate_transition(
            transition_raw["from_state"], transition_raw["to_state"]
        )
        if transition["to_state"] != "candidate_trained_selection_required":
            raise ValueError("candidate lineage target mismatch")
        for key, logical in (
            ("best_checkpoint", "best.pt"),
            ("last_checkpoint", "last.pt"),
            ("input_provenance", "input_provenance.json"),
        ):
            record = _candidate_object_record(
                manifest[key], label=f"candidate manifest.{key}", logical_path=logical
            )
            if record != actual_records[logical]:
                raise ValueError(f"candidate manifest {key} binding mismatch")
        checkpoint_id = manifest["checkpoint_id"]
        expected_checkpoint_id = (
            "public_v2_bytetrack_idsafe_v2_"
            + str(actual_records["best.pt"]["sha256"])[:12]
        )
        if type(checkpoint_id) is not str or checkpoint_id != expected_checkpoint_id:
            raise ValueError("candidate checkpoint ID does not match best checkpoint")
        if type(manifest["best_metrics"]) is not dict:
            raise ValueError("candidate best_metrics must be an object")

        provenance = _exact_dict(
            provenance,
            {
                "artifact_kind",
                "command",
                "config",
                "contracts",
                "data",
                "lineage",
                "resume",
                "runtime",
                "schema_version",
                "source",
            },
            label="candidate input provenance",
        )
        if (
            provenance["artifact_kind"] != "idsafe_training_input_provenance"
            or _exact_int(
                provenance["schema_version"], label="candidate provenance schema_version"
            )
            != 1
        ):
            raise ValueError("candidate input provenance header mismatch")
        source_state = _exact_dict(
            provenance["source"],
            {
                "git_dirty",
                "git_dirty_content_sha256",
                "git_dirty_paths",
                "git_revision",
            },
            label="candidate provenance source",
        )
        if (
            source_state["git_dirty"] is not False
            or source_state["git_dirty_paths"] != []
            or source_state["git_dirty_content_sha256"] != _EMPTY_DIRTY_SHA256
        ):
            raise ValueError("candidate provenance source is not clean")
        current_git = _git_state(self.project_root)
        if current_git != source_state:
            raise RuntimeError("candidate source git revision/state no longer matches")
        lineage = _exact_dict(
            provenance["lineage"],
            {"decision", "decision_record", "transition"},
            label="candidate provenance lineage",
        )
        if lineage["transition"] != transition:
            raise ValueError("candidate provenance transition mismatch")

        input_sha256 = hashlib.sha256(provenance_raw).hexdigest()
        try:
            import torch

            checkpoints = {
                "best.pt": torch.load(io.BytesIO(best_raw), map_location="cpu", weights_only=False),
                "last.pt": torch.load(io.BytesIO(last_raw), map_location="cpu", weights_only=False),
            }
        except Exception as exc:
            raise ValueError(f"candidate checkpoint decoding failed: {exc}") from exc
        for name, checkpoint in checkpoints.items():
            if (
                type(checkpoint) is not dict
                or checkpoint.get("training_provenance") != provenance
                or checkpoint.get("input_provenance_sha256") != input_sha256
            ):
                raise ValueError(f"{name} embedded provenance mismatch")

        envelope = _exact_dict(
            envelope,
            {
                "artifact_kind",
                "candidate_bundle_sha256",
                "digest_payload",
                "schema_version",
            },
            label="candidate sealed bundle envelope",
        )
        if (
            envelope["artifact_kind"]
            != "idsafe_candidate_sealed_bundle_envelope"
            or _exact_int(
                envelope["schema_version"], label="candidate envelope schema_version"
            )
            != 1
            or envelope["candidate_bundle_sha256"] != bundle_sha256
        ):
            raise ValueError("candidate sealed bundle envelope header mismatch")
        digest_payload = _exact_dict(
            envelope["digest_payload"],
            {"candidate_bundle_manifest_sha256", "objects", "schema_version"},
            label="candidate digest payload",
        )
        if (
            _exact_int(
                digest_payload["schema_version"], label="candidate digest schema_version"
            )
            != 1
            or _sha256(
                digest_payload["candidate_bundle_manifest_sha256"],
                label="candidate manifest SHA-256",
            )
            != actual_records["candidate_bundle_manifest.json"]["sha256"]
        ):
            raise ValueError("candidate digest manifest binding mismatch")
        digest_objects = digest_payload["objects"]
        if type(digest_objects) is not list:
            raise ValueError("candidate digest objects must be a list")
        expected_digest_objects = [
            actual_records[name]
            for name in sorted(
                (
                    "best.pt",
                    "candidate_bundle_manifest.json",
                    "input_provenance.json",
                    "last.pt",
                )
            )
        ]
        checked_objects = [
            _candidate_object_record(item, label="candidate digest object")
            for item in digest_objects
        ]
        if checked_objects != expected_digest_objects:
            raise ValueError("candidate digest object preimage mismatch")
        recomputed_digest = hashlib.sha256(
            _canonical_json_bytes(digest_payload)
        ).hexdigest()
        if recomputed_digest != bundle_sha256:
            raise ValueError("candidate bundle digest mismatch")

        run_envelope, _ = _read_json(
            collector, component / "run_envelope.json", label="candidate run envelope"
        )
        run_envelope = _exact_dict(
            run_envelope,
            {
                "artifact_kind",
                "candidate_bundle_sha256",
                "command",
                "component",
                "git_dirty",
                "git_revision",
                "input_provenance_sha256",
                "run_id",
                "schema_version",
                "status",
            },
            label="candidate run envelope",
        )
        if (
            run_envelope["artifact_kind"] != "idsafe_candidate_training_run_envelope"
            or run_envelope["candidate_bundle_sha256"] != bundle_sha256
            or run_envelope["component"] != "candidate"
            or run_envelope["git_dirty"] is not False
            or run_envelope["git_revision"] != source_state["git_revision"]
            or run_envelope["input_provenance_sha256"] != input_sha256
            or run_envelope["run_id"] != run_id
            or _exact_int(
                run_envelope["schema_version"], label="candidate run schema_version"
            )
            != 1
            or run_envelope["status"] != "pass"
        ):
            raise ValueError("candidate run envelope binding mismatch")

        published_files = tuple(
            (name, raw)
            for name, raw in sorted(
                (
                    ("best.pt", best_raw),
                    ("candidate_bundle_manifest.json", manifest_raw),
                    ("control_record.json", control_raw),
                    ("input_provenance.json", provenance_raw),
                    ("last.pt", last_raw),
                    ("sealed_bundle_envelope.json", envelope_raw),
                )
            )
        )
        prefix = f"sha256/{bundle_sha256}/"
        index_payload = {
            "artifact_kind": "idsafe_candidate_index",
            "candidate_bundle_sha256": bundle_sha256,
            "checkpoint_id": checkpoint_id,
            "objects": [
                {
                    **actual_records[name],
                    "logical_path": prefix + name,
                }
                for name, _ in published_files
            ],
            "schema_version": 1,
        }
        terminal_git = _git_state(self.project_root)
        if terminal_git != current_git:
            raise RuntimeError("git state drifted during candidate source snapshot")
        return _CandidateSourceSnapshot(
            bundle_sha256=bundle_sha256,
            checkpoint_id=checkpoint_id,
            index_payload=index_payload,
            published_files=published_files,
            signature=collector.signature(),
        )

    def _source_identity(self, source: Path | str) -> tuple[str, Path]:
        if not isinstance(source, (str, os.PathLike)):
            raise TypeError("source must be a filesystem path")
        requested = Path(source)
        absolute = Path(os.path.abspath(requested if requested.is_absolute() else self.project_root / requested))
        runs_root = self.project_root / "outputs" / "idsafe_pretraining" / "runs"
        try:
            relative = absolute.relative_to(runs_root)
        except ValueError as exc:
            raise ValueError("source must match the fixed idsafe pretraining run shape") from exc
        parts = relative.parts
        if len(parts) != 3:
            raise ValueError("source must match runs/<run_id>/pack_comparison/control_record.json")
        run_id = _portable_component(parts[0], label="source run_id")
        if parts[1:] != ("pack_comparison", "control_record.json"):
            raise ValueError("source must be the fixed pack_comparison control record")
        if _path_key(absolute) != _path_key(runs_root / run_id / "pack_comparison" / "control_record.json"):
            raise ValueError("source lexical identity differs from the fixed shape")
        return run_id, absolute

    def _snapshot_source(self, run_id: str, source: Path) -> _SourceSnapshot:
        collector = _SnapshotCollector()
        collector.observe_directory(self.project_root, label="project root")
        run_root = source.parent.parent
        component = source.parent
        collector.observe_directory(run_root, label="comparison run root")
        _component_inventory(collector, component)
        git_state = _git_state(self.project_root)
        context, _ = _read_json(collector, run_root / "run_context.json", label="run context")
        context = _validate_run_context(context, run_id=run_id, git_state=git_state)

        control, control_raw = _read_json(collector, source, label="comparison control record")
        control = _validate_control(control)

        comparison_path = component / "pack_comparison.json"
        view_path = component / "selection_pack_view.json"
        initial_path = component / "initial_lineage_state.json"
        envelope_path = component / "run_envelope.json"
        comparison, comparison_raw = _read_json(collector, comparison_path, label="pack comparison")
        comparison = _validate_comparison(comparison)
        view, view_raw = _read_json(collector, view_path, label="selection pack view")
        initial, initial_raw = _read_json(collector, initial_path, label="initial lineage state")
        envelope, _ = _read_json(collector, envelope_path, label="comparison run envelope")

        actual_generated = {
            "pack_comparison": _record_for_bytes("pack_comparison/pack_comparison.json", comparison_raw, _SCHEMAS["comparison"]),
            "selection_pack_view": _record_for_bytes("pack_comparison/selection_pack_view.json", view_raw, _SCHEMAS["view"]),
            "initial_lineage_state": _record_for_bytes("pack_comparison/initial_lineage_state.json", initial_raw, _SCHEMAS["initial"]),
        }
        for key, record in actual_generated.items():
            if control[key] != record:
                raise ValueError(f"control record {key} binding mismatch")
        control_record = _record_for_bytes("pack_comparison/control_record.json", control_raw, _SCHEMAS["control"])
        _validate_run_envelope(envelope, run_id=run_id, context=context, control_record=control_record)

        # Pure in-memory schema/cross-object validators intentionally execute only
        # after every generated file is bound to its actual descriptor bytes.
        from src.prediction.idsafe_lineage import (
            validate_initial_lineage_state,
            validate_selection_pack_view,
        )

        validate_initial_lineage_state(initial)
        if initial["pack_comparison"] != control["pack_comparison"] or initial["selection_pack_view"] != control["selection_pack_view"]:
            raise ValueError("initial lineage generated-artifact binding mismatch")

        config_record = control["comparison_config"]
        lock_record = control["legacy_inventory_lock"]
        data_record = control["data_manifest"]
        split_record = control["split_manifest"]
        config_path = _domain_path(self.project_root, config_record["logical_path"], label="comparison config path")
        lock_path = _domain_path(self.project_root, lock_record["logical_path"], label="legacy lock path")
        data_path = _domain_path(self.project_root, data_record["logical_path"], label="idsafe data manifest path")
        split_path = _domain_path(self.project_root, split_record["logical_path"], label="idsafe split manifest path")
        config, config_raw = _read_yaml(collector, config_path, label="comparison config")
        lock, lock_raw = _read_yaml(collector, lock_path, label="legacy inventory lock")
        data_manifest, data_raw = _read_json(collector, data_path, label="idsafe data manifest")
        split_manifest, split_raw = _read_json(collector, split_path, label="idsafe split manifest")
        for raw, record, label in (
            (config_raw, config_record, "comparison config"),
            (lock_raw, lock_record, "legacy inventory lock"),
            (data_raw, data_record, "idsafe data manifest"),
            (split_raw, split_record, "idsafe split manifest"),
        ):
            _verify_raw_record(raw, record, label=label)
        config = _validate_comparison_config(config)
        lock = _validate_legacy_lock(lock)
        if config_record["logical_path"] != "configs/idsafe_pack_comparison.yaml" or lock_record["logical_path"] != config["legacy_inventory_lock"] or data_record["logical_path"] != config["idsafe_data_manifest"] or split_record["logical_path"] != config["idsafe_split_manifest"]:
            raise ValueError("control input locator binding mismatch")

        pack_root = data_path.parent
        if _path_key(split_path) != _path_key(pack_root / "splits" / "motion_samples_split_manifest.json"):
            raise ValueError("idsafe split manifest is outside its authenticated pack root")
        envelope_payload, envelope_raw = _read_json(collector, pack_root / "build_envelope.json", label="idsafe build envelope")
        envelope_payload = _exact_dict(envelope_payload, {"logical_root", "manifest", "schema_version", "staging_ownership"}, label="idsafe build envelope")
        if _exact_int(envelope_payload["schema_version"], label="build envelope.schema_version") != 1 or envelope_payload["logical_root"] != config["expected_idsafe_logical_root"]:
            raise ValueError("idsafe build envelope header mismatch")
        ownership = _exact_dict(envelope_payload["staging_ownership"], {"nonce"}, label="build envelope.staging_ownership")
        if type(ownership["nonce"]) is not str or re.fullmatch(r"[0-9a-f]{32}", ownership["nonce"]) is None:
            raise ValueError("build envelope nonce mismatch")
        manifest_record = _safe_record(envelope_payload["manifest"], label="build envelope.manifest", schema=_SCHEMAS["data_manifest"], logical_path="manifest.json", row_count=1)
        _verify_raw_record(data_raw, manifest_record, label="build envelope manifest")
        if manifest_record != split_manifest["data_manifest"]:
            raise ValueError("build envelope to split manifest data authority mismatch")
        data_manifest = _validate_data_manifest(data_manifest, expected_root=config["expected_idsafe_logical_root"])
        split_manifest = _validate_split_manifest(split_manifest, manifest=data_manifest, manifest_record=manifest_record)
        validate_selection_pack_view(
            view_raw,
            control,
            pack_comparison_raw=comparison_raw,
            data_manifest_raw=data_raw,
            split_manifest_raw=split_raw,
        )

        recipe_record = data_manifest["recipe"]
        source_config_record = data_manifest["source_pack"]["config"]
        if recipe_record["logical_path"] != config["idsafe_recipe"]:
            raise ValueError("data manifest recipe locator mismatch")
        recipe_path = _domain_path(self.project_root, recipe_record["logical_path"], label="idsafe recipe path")
        source_config_path = _domain_path(self.project_root, source_config_record["logical_path"], label="source config path")
        recipe, recipe_raw = _read_yaml(collector, recipe_path, label="idsafe recipe")
        source_config, source_config_raw = _read_yaml(collector, source_config_path, label="source pack config")
        _verify_raw_record(recipe_raw, recipe_record, label="idsafe recipe")
        _verify_raw_record(source_config_raw, source_config_record, label="source pack config")
        source_root_logical, target_logical = _validate_recipe_and_source_config(recipe, source_config, comparison_config=config, manifest=data_manifest)
        if _path_key(pack_root) != _path_key(_domain_path(self.project_root, target_logical, label="idsafe target root")):
            raise ValueError("idsafe pack root differs from recipe canonical target")
        source_root = _domain_path(self.project_root, source_root_logical, label="raw source root")
        collector.observe_directory(pack_root, label="idsafe pack root")
        collector.observe_directory(source_root, label="raw source pack root")

        if comparison["comparison_config"] != config_record or comparison["legacy_inventory_lock"] != lock_record:
            raise ValueError("comparison tracked-input record mismatch")
        legacy = comparison["legacy"]
        idsafe = comparison["idsafe"]
        if (
            legacy["logical_root"] != lock["logical_root"]
            or legacy["source_config"] != lock["objects"]["source_config"]
            or legacy["recipe"] != lock["objects"]["recipe"]
            or legacy["pack_manifest"] != lock["objects"]["pack_manifest"]
            or legacy["merged_samples"] != lock["objects"]["merged_samples"]
            or legacy["split_manifest"] != lock["objects"]["split_manifest"]
            or legacy["splits"] != lock["objects"]["splits"]
            or legacy["frozen_frames"] != lock["frozen_frames"]
            or legacy["session_usage"] != lock["session_usage"]
            or legacy["tracker_projection"] != lock["tracker_projection"]
            or idsafe["logical_root"] != data_manifest["logical_root"]
            or idsafe["source_config"] != source_config_record
            or idsafe["recipe"] != recipe_record
            or idsafe["data_manifest"] != data_record
            or idsafe["merged_samples"] != data_manifest["merged_samples"]
            or idsafe["split_manifest"] != split_record
            or idsafe["splits"] != split_manifest["outputs"]
            or idsafe["session_usage"] != {clip["session_id"]: clip["usage"] for clip in data_manifest["clips"]}
            or idsafe["tracker_contract"] != data_manifest["tracker_contract"]
        ):
            raise ValueError("comparison input-authority projection mismatch")
        expected_source_frames = [
            {"session_id": clip["session_id"], "object": clip["source_frames"]}
            for clip in data_manifest["clips"]
        ]
        if idsafe["source_frames"] != expected_source_frames:
            raise ValueError("comparison source_frames projection mismatch")

        # Legacy paths are PROJECT_ROOT-relative.  The two legacy manifest
        # objects and test split are intentionally never decoded here.
        legacy_objects = lock["objects"]
        for key in ("source_config", "recipe", "pack_manifest", "merged_samples", "split_manifest"):
            _verify_record_at(collector, self.project_root, legacy_objects[key], label=f"legacy {key}")
        for role in ("train", "val", "test"):
            if role == "test":
                _verify_record_at(
                    collector,
                    self.project_root,
                    legacy_objects["splits"][role],
                    label="legacy test split",
                )
            else:
                summary = _verify_and_summarize_train_val(
                    collector,
                    self.project_root,
                    legacy_objects["splits"][role],
                    usage=role,
                    label=f"legacy {role} split",
                )
                if summary != comparison["train_val_statistics"]["legacy"][role]:
                    raise ValueError(f"legacy {role} comparison statistics mismatch")

        # Idsafe pack records are pack-relative.  Test remains a bounded binary
        # digest; no row parser or newline counter is reachable from this path.
        _verify_record_at(collector, pack_root, data_manifest["merged_samples"], label="idsafe merged samples")
        for role in ("train", "val", "test"):
            if role == "test":
                _verify_record_at(
                    collector,
                    pack_root,
                    split_manifest["outputs"][role],
                    label="idsafe test split",
                )
            else:
                summary = _verify_and_summarize_train_val(
                    collector,
                    pack_root,
                    split_manifest["outputs"][role],
                    usage=role,
                    label=f"idsafe {role} split",
                )
                if summary != comparison["train_val_statistics"]["idsafe"][role]:
                    raise ValueError(f"idsafe {role} comparison statistics mismatch")

        legacy_by_session = {item["session_id"]: item["object"] for item in lock["frozen_frames"]}
        for clip in data_manifest["clips"]:
            sid = clip["session_id"]
            source_frames_record = clip["source_frames"]
            source_raw = _verify_record_at(
                collector,
                source_root,
                source_frames_record,
                label=f"raw source frames {sid}",
                capture=True,
            )
            legacy_record = legacy_by_session[sid]
            legacy_raw = _verify_record_at(
                collector,
                self.project_root,
                legacy_record,
                label=f"legacy frozen frames {sid}",
                capture=True,
            )
            if (
                source_frames_record["sha256"] != legacy_record["sha256"]
                or source_frames_record["size_bytes"] != legacy_record["size_bytes"]
                or source_frames_record["row_count"] != legacy_record["row_count"]
                or source_frames_record["schema"] != legacy_record["schema"]
                or source_raw != legacy_raw
            ):
                raise ValueError("legacy frozen frames do not equal raw source_frames authority")

        if initial["legacy_inventory_lock_sha256"] != lock_record["sha256"] or initial["data_manifest_sha256"] != data_record["sha256"] or initial["split_manifest_sha256"] != split_record["sha256"] or initial["data_equivalence"] is not comparison["byte_equivalence"]["all_data_bytes_and_sessions_equal"]:
            raise ValueError("initial lineage input hash/equivalence mismatch")

        prefix = f"runs/{run_id}/"
        index_payload = {
            "artifact_kind": "idsafe_pack_comparison_index",
            "schema_version": 1,
            "control_record": {**control_record, "logical_path": prefix + control_record["logical_path"]},
            "pack_comparison": {**control["pack_comparison"], "logical_path": prefix + control["pack_comparison"]["logical_path"]},
            "selection_pack_view": {**control["selection_pack_view"], "logical_path": prefix + control["selection_pack_view"]["logical_path"]},
            "initial_lineage_state": {**control["initial_lineage_state"], "logical_path": prefix + control["initial_lineage_state"]["logical_path"]},
        }
        _validate_index(index_payload)
        _component_inventory(collector, component)
        terminal_git_state = _git_state(self.project_root)
        if terminal_git_state != git_state:
            raise RuntimeError("git state drifted during complete source snapshot")
        # Include the build envelope bytes in the signature even though it is
        # not itself copied into the index.
        del envelope_raw
        return _SourceSnapshot(index_payload=index_payload, signature=collector.signature())

    def _ensure_publication_parent(self, target: Path) -> None:
        _plain_dir_ancestry(self.project_root, label="project root")
        try:
            relative = target.relative_to(self.project_root)
        except ValueError as exc:
            raise ValueError("publication target escapes project root") from exc
        current = self.project_root
        for index, part in enumerate(relative.parts):
            _portable_component(part, label=f"publication directory[{index}]")
            current = current / part
            try:
                os.mkdir(current)
            except FileExistsError:
                pass
            _plain_dir(current, label="publication directory")


def _validate_index(payload: object) -> dict[str, Any]:
    index = _exact_dict(payload, {"artifact_kind", "schema_version", "control_record", "pack_comparison", "selection_pack_view", "initial_lineage_state"}, label="comparison index")
    if index["artifact_kind"] != "idsafe_pack_comparison_index" or _exact_int(index["schema_version"], label="index.schema_version") != 1:
        raise ValueError("comparison index header mismatch")
    for key, schema in (("control_record", _SCHEMAS["control"]), ("pack_comparison", _SCHEMAS["comparison"]), ("selection_pack_view", _SCHEMAS["view"]), ("initial_lineage_state", _SCHEMAS["initial"])):
        record = _safe_record(index[key], label=f"index.{key}", schema=schema, row_count=1)
        parts = PurePosixPath(record["logical_path"]).parts
        if len(parts) != 4 or parts[0] != "runs" or parts[2] != "pack_comparison" or parts[3] != f"{key}.json":
            raise ValueError(f"index.{key}.logical_path is outside the fixed run shape")
        _portable_component(parts[1], label=f"index.{key} run_id")
    run_ids = {PurePosixPath(index[key]["logical_path"]).parts[1] for key in ("control_record", "pack_comparison", "selection_pack_view", "initial_lineage_state")}
    if len(run_ids) != 1:
        raise ValueError("comparison index records must reference one run")
    return index


def _open_lock_file(path: Path) -> BinaryIO:
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    fp = os.fdopen(fd, "r+b", buffering=0)
    opened = os.fstat(fp.fileno())
    if not stat.S_ISREG(opened.st_mode):
        fp.close()
        raise ValueError("publication lock must be a regular file")
    path_info = os.stat(path, follow_symlinks=False)
    if _is_link_or_reparse(path_info) or _identity(path_info) != _identity(opened):
        fp.close()
        raise ValueError("publication lock descriptor/path identity mismatch")
    fp.seek(0, os.SEEK_END)
    if fp.tell() == 0:
        fp.write(b"\0")
    fp.seek(0)
    return fp


@contextmanager
def _per_key_lock(path: Path) -> Iterator[None]:
    _plain_dir_ancestry(path.parent, label="publication lock parent")
    fp = _open_lock_file(path)
    try:
        if os.name == "nt":
            import msvcrt

            fp.seek(0)
            msvcrt.locking(fp.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                fp.seek(0)
                msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
    finally:
        fp.close()


def _validate_test_terminal_payload(value: object) -> dict[str, Any]:
    terminal = _exact_dict(
        value,
        {
            "artifact_kind",
            "final_test_data_audit_sha256",
            "final_test_regression_report_sha256",
            "reservation_nonce",
            "run_id",
            "schema_version",
            "selection_decision_sha256",
            "status",
            "test_split_sha256",
        },
        label="test access terminal",
    )
    if (
        terminal["artifact_kind"] != "idsafe_test_access_ledger"
        or _exact_int(terminal["schema_version"], label="test terminal schema_version")
        != 1
        or terminal["status"] not in {"consumed_pass", "consumed_failed"}
    ):
        raise ValueError("test access terminal header mismatch")
    _sha256(terminal["test_split_sha256"], label="test terminal split SHA-256")
    _sha256(
        terminal["selection_decision_sha256"],
        label="test terminal decision SHA-256",
    )
    _portable_component(terminal["run_id"], label="test terminal run_id")
    nonce = terminal["reservation_nonce"]
    if type(nonce) is not str or re.fullmatch(r"[0-9a-f]{32}", nonce) is None:
        raise ValueError("test terminal reservation_nonce mismatch")
    report_keys = (
        "final_test_data_audit_sha256",
        "final_test_regression_report_sha256",
    )
    if terminal["status"] == "consumed_pass":
        for key in report_keys:
            _sha256(terminal[key], label=f"test terminal {key}")
    else:
        for key in report_keys:
            if terminal[key] is not None:
                _sha256(terminal[key], label=f"test terminal {key}")
    return terminal


def _exclusive_create_file(target: Path, raw: bytes, *, label: str) -> None:
    _plain_dir_ancestry(target.parent, label=f"{label} parent")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(target, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as fp:
            fd = -1
            fp.write(raw)
            fp.flush()
            os.fsync(fp.fileno())
    finally:
        if fd >= 0:
            os.close(fd)
    published = _SnapshotCollector().read(target, label=label, metadata=True)
    if published != raw:
        raise RuntimeError(f"{label} bytes mismatch after exclusive create")


def _atomic_replace_file(target: Path, raw: bytes, *, label: str) -> None:
    _plain_dir_ancestry(target.parent, label=f"{label} parent")
    temporary = target.parent / f".{target.name}.tmp-{uuid.uuid4().hex}"
    try:
        _exclusive_create_file(temporary, raw, label=f"{label} temporary")
        os.replace(temporary, target)
        published = _SnapshotCollector().read(target, label=label, metadata=True)
        if published != raw:
            raise RuntimeError(f"{label} bytes mismatch after atomic replace")
    finally:
        if os.path.lexists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass


def _publish_immutable_file(target: Path, raw: bytes) -> None:
    if os.path.lexists(target):
        existing = _SnapshotCollector().read(target, label="existing comparison index", metadata=True)
        if existing != raw:
            raise FileExistsError("pack comparison index conflicts with existing canonical bytes")
        return
    parent_info = _plain_dir_ancestry(target.parent, label="comparison index parent")
    temporary: Path | None = target.parent / f".{target.name}.tmp-{uuid.uuid4().hex}"
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY
        fd = os.open(temporary, flags, 0o600)
        with os.fdopen(fd, "wb") as fp:
            fp.write(raw)
            fp.flush()
            os.fsync(fp.fileno())
        temp_raw = _SnapshotCollector().read(temporary, label="comparison index temporary", metadata=True)
        if temp_raw != raw:
            raise RuntimeError("comparison index temporary verification failed")
        if _identity(_plain_dir_ancestry(target.parent, label="comparison index parent")) != _identity(parent_info):
            raise RuntimeError("comparison index parent identity changed")
        if os.path.lexists(target):
            raise FileExistsError("pack comparison index appeared during publication")
        os.rename(temporary, target)
        temporary = None
        published = _SnapshotCollector().read(target, label="published comparison index", metadata=True)
        if published != raw:
            raise RuntimeError("published comparison index bytes mismatch")
    finally:
        if temporary is not None and os.path.lexists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass


def _verify_published_directory(target: Path, files: Mapping[str, bytes]) -> None:
    _plain_dir_ancestry(target, label="published candidate bundle")
    actual_names = {entry.name for entry in os.scandir(target)}
    if actual_names != set(files):
        raise FileExistsError("candidate bundle directory inventory conflicts")
    collector = _SnapshotCollector()
    for name, expected in sorted(files.items()):
        _portable_component(name, label="candidate published filename")
        actual = collector.read(
            target / name,
            label=f"published candidate {name}",
            metadata=name.endswith(".json"),
        )
        if actual != expected:
            raise FileExistsError(f"candidate bundle {name} conflicts with source bytes")


def _publish_immutable_directory(target: Path, files: Mapping[str, bytes]) -> None:
    if os.path.lexists(target):
        _verify_published_directory(target, files)
        return
    parent_info = _plain_dir_ancestry(target.parent, label="candidate bundle parent")
    temporary = target.parent / f".{target.name}.tmp-{uuid.uuid4().hex}"
    created_names: list[str] = []
    try:
        os.mkdir(temporary)
        for name, raw in sorted(files.items()):
            _portable_component(name, label="candidate staging filename")
            path = temporary / name
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_BINARY"):
                flags |= os.O_BINARY
            fd = os.open(path, flags, 0o600)
            with os.fdopen(fd, "wb") as fp:
                fp.write(raw)
                fp.flush()
                os.fsync(fp.fileno())
            created_names.append(name)
        _verify_published_directory(temporary, files)
        if _identity(
            _plain_dir_ancestry(target.parent, label="candidate bundle parent")
        ) != _identity(parent_info):
            raise RuntimeError("candidate bundle parent identity changed")
        if os.path.lexists(target):
            raise FileExistsError("candidate bundle appeared during publication")
        os.rename(temporary, target)
        temporary = Path()
        _verify_published_directory(target, files)
    finally:
        if temporary != Path() and os.path.lexists(temporary):
            try:
                actual_names = {entry.name for entry in os.scandir(temporary)}
                if actual_names == set(created_names):
                    for name in created_names:
                        os.unlink(temporary / name)
                    os.rmdir(temporary)
            except OSError:
                pass


def publish_pack_comparison_index(
    source: Path | str,
    *,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Thin module-level wrapper around :class:`IdsafeControlPlane`."""

    return IdsafeControlPlane(project_root=project_root).publish_pack_comparison_index(source)


def publish_candidate(
    source: Path | str,
    *,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Publish one validated candidate to the fixed content-addressed namespace."""

    return IdsafeControlPlane(project_root=project_root).publish_candidate(source)


__all__ = [
    "IdsafeControlPlane",
    "TestAccessReservation",
    "candidate_bundle_target",
    "publish_candidate",
    "publish_pack_comparison_index",
]
